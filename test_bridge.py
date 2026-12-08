#!/usr/bin/env python3
"""Offline tests for the Discord bridge file protocol.

Tests format/parse round-trips, sent-tracking, and the server addressing
rule (6 Dec 2026: in a server channel the bot replies only when addressed
to IT by name, @mention, or reply to one of its own messages) without
connecting to Discord. Run: .venv/bin/python test_bridge.py
"""

import asyncio
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bot  # noqa: E402


def main() -> int:
    failures = 0

    with tempfile.TemporaryDirectory() as tmp:
        bot.init_paths("otherbot")
        # Point the bridge files at the temp dir.
        bot.PATHS["inbox"] = Path(tmp) / "inbox-otherbot.md"
        bot.PATHS["outbox"] = Path(tmp) / "outbox-otherbot.md"
        bot.PATHS["state"] = Path(tmp) / "state-otherbot.json"

        # 1. Inbox block formats and parses back.
        block = bot.format_inbox_block("m-test123", "Ben (id 999)", "999", "dm",
                                       "Hello from a DM\nsecond line")
        bot.append_inbox(block)
        text = bot.PATHS["inbox"].read_text()
        assert "## msg m-test123" in text and "Hello from a DM" in text
        print("ok: inbox append/format")

        # 2. Outbox parsing: two replies, comments ignored, multi-line text.
        bot.PATHS["outbox"].write_text(
            "# a comment line\n"
            "## reply r-1\n"
            "in-reply-to: m-test123\n"
            "to: dm\n"
            "text: |\n"
            "Hi Ben.\n"
            "Second line here.\n"
            "---\n"
            "## reply r-2\n"
            "in-reply-to: m-other\n"
            "to: 123456789\n"
            "text: |\n"
            "Channel reply.\n"
            "---\n"
            "trailing note, ignored\n"
        )
        replies = bot.parse_outbox_blocks(bot.PATHS["outbox"].read_text())
        assert len(replies) == 2, replies
        assert replies[0]["id"] == "r-1" and replies[0]["to"] == "dm"
        assert replies[0]["text"] == "Hi Ben.\nSecond line here.", repr(replies[0]["text"])
        assert replies[1]["to"] == "123456789" and replies[1]["text"] == "Channel reply."
        print("ok: outbox parse (2 replies, comments ignored)")

        # 3. Sent-tracking: mark_sent persists and load_state reads it back.
        bot.mark_sent("r-1")
        state = bot.load_state()
        assert state["sent_replies"] == ["r-1"], state
        bot.mark_sent("r-1")  # duplicate must not double-record
        assert bot.load_state()["sent_replies"] == ["r-1"]
        print("ok: sent-tracking (no duplicates)")

        # 4. Malformed blocks are skipped, not fatal.
        bad = bot.parse_outbox_blocks("## reply \nto: dm\ntext: |\nno id\n---\n")
        assert bad == [], bad
        print("ok: malformed blocks skipped")

    # 5. Both bot configs load.
    cfg = bot.load_config()
    for name in bot.BOT_NAMES:
        bcfg = bot.bot_config(cfg, name)
        assert bcfg["token_env"] and bcfg["name"], name
    print("ok: both bot configs load (otherbot, jarvis)")

    # 6. Server addressing rule (6 Dec 2026): in a server channel the bot
    # replies ONLY when addressed to IT — by name, @mention, or reply to
    # one of its own messages. Ben's unaddressed messages are ignored too.
    # Handlers are exercised with fake messages; GEMINI_API_KEY is unset in
    # this process, so direct replies are None and nothing goes to the net.
    with tempfile.TemporaryDirectory() as tmp:
        bot.init_paths("otherbot")
        bot.PATHS["inbox"] = Path(tmp) / "inbox-otherbot.md"
        bot.PATHS["outbox"] = Path(tmp) / "outbox-otherbot.md"
        bot.PATHS["state"] = Path(tmp) / "state-otherbot.json"
        cfg = bot.load_config()
        cfg["ben_discord_id"] = "999"
        client = bot.BridgeBot(cfg, "otherbot")
        client.gemini_key = ""  # relay-only: no network in tests
        # Fake the logged-in bot user so @mentions can be detected.
        # It needs a name too: the command dispatch strips an
        # @username suffix with self.user.name.
        fake_self = SimpleNamespace(id=12345, name="OtherBot")
        client._connection.user = fake_self

        def inbox_text():
            p = bot.PATHS["inbox"]
            return p.read_text() if p.exists() else ""

        def server_message(author_id, content, mentions=None, reference=None):
            sent = []
            reactions = []
            server_message.counter[0] += 1

            async def _send(text, _store=sent):
                _store.append(text)

            async def _react(emoji, _store=reactions):
                _store.append(emoji)

            channel = SimpleNamespace(name="general", id=123, send=_send)
            msg = SimpleNamespace(
                id=server_message.counter[0],
                author=SimpleNamespace(bot=False, id=author_id, voice=None),
                guild=SimpleNamespace(name="TestServer"),
                channel=channel,
                content=content,
                mentions=mentions or [],
                attachments=[],
                reference=reference,
                add_reaction=_react,
            )
            return msg, sent, reactions
        server_message.counter = [0]

        # 6a. Ben, no addressing -> ignored (new rule).
        before = inbox_text()
        msg, sent, reactions = server_message(999, "hello bot")
        asyncio.run(client.on_message(msg))
        assert inbox_text() == before and sent == [] and reactions == []
        print("ok: server message from Ben without addressing -> ignored")

        # 6b. Non-Ben, no @mention -> ignored.
        before = inbox_text()
        msg, _, _ = server_message(111, "hello bot")
        asyncio.run(client.on_message(msg))
        assert inbox_text() == before
        print("ok: server message from non-Ben without @mention -> ignored")

        # 6c. Ben with @mention -> still processed (mention stripped).
        msg, _, _ = server_message(999, "<@12345> hello again", mentions=[fake_self])
        asyncio.run(client.on_message(msg))
        assert "hello again" in inbox_text()
        print("ok: server message from Ben with @mention -> processed")

        # 6d. Non-Ben with @mention -> still ignored.
        before = inbox_text()
        msg, _, _ = server_message(111, "<@12345> hello again", mentions=[fake_self])
        asyncio.run(client.on_message(msg))
        assert inbox_text() == before
        print("ok: server message from non-Ben with @mention -> ignored")

        # 6e. Ben DM without @mention -> still processed (unchanged).
        msg, sent, _ = server_message(999, "hello in dm")
        msg.guild = None
        asyncio.run(client.on_message(msg))
        assert "hello in dm" in inbox_text()
        assert sent == ["Noted — passing that on."]
        print("ok: DM from Ben without @mention -> processed")

        # 6f. Ben by name -> processed (leading name stripped).
        msg, _, _ = server_message(999, "OtherBot hello there")
        asyncio.run(client.on_message(msg))
        assert "hello there" in inbox_text()
        assert "OtherBot hello there" not in inbox_text()
        print("ok: server message from Ben by name -> processed (name stripped)")

        # 6g. Ben naming the OTHER bot -> ignored.
        before = inbox_text()
        msg, _, _ = server_message(999, "Jarvis hello there")
        asyncio.run(client.on_message(msg))
        assert inbox_text() == before
        print("ok: server message from Ben naming the other bot -> ignored")

        # 6h. Ben replying to one of this bot's own messages -> processed.
        ref = SimpleNamespace(resolved=SimpleNamespace(author=fake_self),
                              message_id=555)
        msg, _, _ = server_message(999, "and another thing", reference=ref)
        asyncio.run(client.on_message(msg))
        assert "and another thing" in inbox_text()
        print("ok: server message from Ben replying to the bot -> processed")

        # 6i-6l. Tell-Muse: fake a working direct reply so the tests prove
        # the forward path skips it.
        orig_direct = bot.try_direct_reply

        async def _fake_direct(_bridge, _text, **_kwargs):
            return "hello back"

        bot.try_direct_reply = _fake_direct
        try:
            # 6i. DM "tell Muse ..." -> relayed, ack only.
            msg, sent, _ = server_message(999, "tell Muse check the poll")
            msg.guild = None
            asyncio.run(client.on_message(msg))
            assert "tell Muse check the poll" in inbox_text()
            assert sent == ["Noted — passing that on."]
            print("ok: DM 'tell Muse ...' -> relayed, ack only (no generated reply)")

            # 6j. Server "OtherBot tell Muse ..." -> relayed, ack only.
            msg, sent, _ = server_message(999, "OtherBot tell Muse check the poll")
            asyncio.run(client.on_message(msg))
            assert "tell Muse check the poll" in inbox_text()
            assert sent == ["Noted — passing that on."]
            print("ok: server 'OtherBot tell Muse ...' -> relayed, ack only")

            # 6k. Server "tell Muse ..." with no addressing -> ignored.
            before = inbox_text()
            msg, sent, _ = server_message(999, "tell Muse check the poll")
            asyncio.run(client.on_message(msg))
            assert inbox_text() == before and sent == []
            print("ok: server 'tell Muse ...' without addressing -> ignored")

            # 6l. "Tell OtherBot ..." with no muse/main is NOT a forward.
            msg, sent, _ = server_message(999, "Tell OtherBot what can you do")
            asyncio.run(client.on_message(msg))
            assert sent == ["hello back"]
            print("ok: server 'Tell OtherBot ...' (no muse/main) -> normal direct reply")

            # 6m. Server "both of you" -> processed (both-answer exception).
            msg, sent, _ = server_message(999, "What models are both of you using?")
            asyncio.run(client.on_message(msg))
            assert sent == ["hello back"]
            print("ok: server 'both of you ...' -> processed (both bots answer)")

            # 6n. Server naming BOTH bots -> processed.
            msg, sent, _ = server_message(999, "OtherBot and Jarvis, what models are you using?")
            asyncio.run(client.on_message(msg))
            assert sent == ["hello back"]
            print("ok: server naming both bots -> processed")

            # 6o. Server "you always ..." is NOT "you all" -> ignored.
            before = inbox_text()
            msg, sent, _ = server_message(999, "you always win")
            asyncio.run(client.on_message(msg))
            assert inbox_text() == before and sent == []
            print("ok: server 'you always ...' is not a both-bots address -> ignored")
        finally:
            bot.try_direct_reply = orig_direct

        # 9. /model command and orchestrator wiring (stubbed
        # orchestrate; the orchestrator itself is covered by
        # test_orchestrator.py). No model key is set, so the real
        # fan-out path fails every part and falls back to a single
        # direct answer — which is exactly the behaviour under test.
        from routing import CHEAP_MODEL, FABLE_MODEL  # noqa: E402
        orig_direct9 = bot.try_direct_reply
        orig_orch9 = bot.orchestrate
        direct_calls = []
        decision = {"route": "chat_simple", "model": CHEAP_MODEL,
                    "action": "answer", "text": None, "parts": []}

        async def _fake_direct9(_bridge, text, model=None, annotate=True,
                                strict=False, **_kw):
            # Only the strict /model fable call refuses when Fable is
            # unavailable (no Console credits); ordinary Fable routing
            # would fall back to Argon and still answer.
            if model == FABLE_MODEL and strict:
                return None
            direct_calls.append((text, model, annotate))
            return "direct answer"

        async def _fake_orch9(*_args, **_kwargs):
            return dict(decision)

        bot.try_direct_reply = _fake_direct9
        bot.orchestrate = _fake_orch9
        try:
            def dm9(content):
                sent = []
                edits = []
                dm9.counter[0] += 1

                async def _send(text, _store=sent):
                    _store.append(text)

                async def _reply(text, _store=sent, _edits=edits):
                    _store.append(text)
                    fake_sent = SimpleNamespace()
                    async def _edit(content=None, **_kw):
                        _edits.append(content)
                    fake_sent.edit = _edit
                    return fake_sent

                async def _react(*_a, **_k):
                    return None

                channel = SimpleNamespace(name="dm", id=456, send=_send)
                msg = SimpleNamespace(
                    id=dm9.counter[0],
                    author=SimpleNamespace(bot=False, id=999, voice=None),
                    guild=None, channel=channel, content=content,
                    mentions=[], attachments=[], reference=None,
                    add_reaction=_react, reply=_reply,
                )
                return msg, sent, edits
            dm9.counter = [200]

            def server9(content):
                msg, sent, edits = dm9(content)
                msg.guild = SimpleNamespace(name="TestServer")
                msg.channel = SimpleNamespace(name="general", id=123,
                                              send=msg.channel.send)
                return msg, sent, edits

            fan_parts = [{"title": "lore", "prompt": "Write the lore.",
                          "model": CHEAP_MODEL},
                         {"title": "mechanics", "prompt": "Design mechanics.",
                          "model": bot.strong_model()}]

            # 9a. Bare /model shows the current mode.
            msg, sent, _ = dm9("/model")
            asyncio.run(client.on_message(msg))
            assert sent and "Model routing is automatic" in sent[0]
            assert "Claude Haiku 5.5" in sent[0] and "Fable" in sent[0]
            print("ok: /model alone -> shows current mode")

            # 9b. /model haiku forces Haiku for that message.
            msg, sent, _ = dm9("/model haiku tell me a joke")
            asyncio.run(client.on_message(msg))
            assert sent == ["direct answer"]
            print("ok: /model haiku <message> -> forced Haiku reply")

            # 9c. /model fable with no credits: brief refusal, no fallback.
            msg, sent, _ = dm9("/model fable hello")
            asyncio.run(client.on_message(msg))
            assert sent == [bot.FABLE_REPLY]
            print("ok: /model fable (no credits) -> brief refusal, no silent fallback")

            # 9d. Unknown model name.
            msg, sent, _ = dm9("/model bogus hello")
            asyncio.run(client.on_message(msg))
            assert sent and "don't know that model" in sent[0]
            assert "haiku, argon, fable or auto" in sent[0]
            print("ok: /model bogus -> unknown-model reply")

            # 9e. /model fable with no message.
            msg, sent, _ = dm9("/model fable")
            asyncio.run(client.on_message(msg))
            assert sent and "What should I ask?" in sent[0]
            print("ok: /model fable (no message) -> needs-message reply")

            # 9f. /model haiku tell-Muse: relayed, ack only.
            msg, sent, _ = dm9("/model haiku tell Muse hi")
            asyncio.run(client.on_message(msg))
            assert "tell Muse hi" in inbox_text()
            assert sent == ["Noted — passing that on."]
            print("ok: /model haiku tell Muse ... -> relayed, ack only")

            # 9g. DM, chat_simple -> Haiku direct reply.
            decision.update(route="chat_simple", model=CHEAP_MODEL,
                            action="answer", parts=[])
            direct_calls.clear()
            msg, sent, _ = dm9("hello there")
            asyncio.run(client.on_message(msg))
            assert sent == ["direct answer"]
            assert direct_calls == [("hello there", CHEAP_MODEL, True)]
            print("ok: DM chat_simple -> direct reply via Haiku")

            # 9h. DM, forward_to_muse (a phrasing the regex misses) ->
            # relayed, ack only, no direct call.
            decision.update(route="forward_to_muse", model=CHEAP_MODEL,
                            action="answer", parts=[])
            direct_calls.clear()
            msg, sent, _ = dm9("Muse should know about the poll")
            asyncio.run(client.on_message(msg))
            assert "Muse should know about the poll" in inbox_text()
            assert sent == ["Noted — passing that on."]
            assert direct_calls == []
            print("ok: DM forward_to_muse -> relayed, ack only (no generated reply)")

            # 9i. DM, fan_out -> runs (all parts fail with no key) and
            # falls back to a single direct answer.
            decision.update(route="chat_hard", model=bot.strong_model(),
                            action="fan_out", parts=fan_parts)
            direct_calls.clear()
            msg, sent, _ = dm9("Design a VR world with lore and mechanics.")
            asyncio.run(client.on_message(msg))
            assert sent == ["direct answer"]
            assert len(direct_calls) == 1 and direct_calls[0][1] == bot.strong_model()
            print("ok: DM fan_out with all parts failing -> single direct answer")

            # 9j. DM, confirm_fan_out -> question sent, pending stored.
            decision.update(route="chat_hard", model=bot.strong_model(),
                            action="confirm_fan_out", parts=fan_parts,
                            reason="This is a big task with separate parts.",
                            confirm_question="Shall I split this into 2 parts? (yes / no)")
            msg, sent, edits_q = dm9("Design a VR world with lore and mechanics.")
            asyncio.run(client.on_message(msg))
            assert sent == ["Shall I split this into 2 parts? (yes / no)"]
            assert 456 in client.pending_fanout
            print("ok: DM confirm_fan_out -> question sent, pending stored")

            # 9k. Next DM "yes" -> fan-out runs (parts fail, no key) and
            # falls back to a single direct answer, editing the question
            # message (the edit lands on the 9j call's fake message).
            direct_calls.clear()
            msg, sent, _ = dm9("yes")
            asyncio.run(client.on_message(msg))
            assert edits_q == ["direct answer"]
            assert direct_calls and direct_calls[0][0] == "Design a VR world with lore and mechanics."
            assert 456 not in client.pending_fanout
            print("ok: DM 'yes' after confirm -> fan-out runs, fallback direct answer")

            # 9l. Confirm again, then "no" -> single direct answer.
            decision.update(route="chat_hard", model=bot.strong_model(),
                            action="confirm_fan_out", parts=fan_parts,
                            reason="This is a big task with separate parts.",
                            confirm_question="Shall I split this into 2 parts? (yes / no)")
            msg, sent, edits_q2 = dm9("Design a VR world with lore and mechanics.")
            asyncio.run(client.on_message(msg))
            assert sent == ["Shall I split this into 2 parts? (yes / no)"]
            direct_calls.clear()
            msg, sent, _ = dm9("no")
            asyncio.run(client.on_message(msg))
            assert edits_q2 == ["direct answer"]
            assert direct_calls and direct_calls[0][0] == "Design a VR world with lore and mechanics."
            assert 456 not in client.pending_fanout
            print("ok: DM 'no' after confirm -> single direct answer, pending cleared")

            # 9m. Server, addressed by name, chat_simple -> direct reply.
            decision.update(route="chat_simple", model=CHEAP_MODEL,
                            action="answer", parts=[])
            direct_calls.clear()
            msg, sent, _ = server9("OtherBot hello there")
            asyncio.run(client.on_message(msg))
            assert sent == ["direct answer"]
            assert direct_calls == [("hello there", CHEAP_MODEL, True)]
            print("ok: server addressed by name, chat_simple -> direct reply")

            # 9n. Server naming the other bot -> ignored entirely.
            before = inbox_text()
            msg, sent, _ = server9("Jarvis hello there")
            asyncio.run(client.on_message(msg))
            assert inbox_text() == before and sent == []
            print("ok: server naming the other bot -> ignored")
        finally:
            bot.try_direct_reply = orig_direct9
            bot.orchestrate = orig_orch9

    # 10. Bot-to-bot visibility, /botchat, /voicereply, /greetings,
    # smart addressing, smart voice trigger, /help and media dispatch
    # (6 Dec 2026 deploy). Two BridgeBot clients share one temp dir
    # (same inbox/outbox/state + botchat state), like the two
    # processes on the VM share one bridge dir.
    import time  # noqa: E402
    import botchat  # noqa: E402
    import media as media_mod  # noqa: E402
    with tempfile.TemporaryDirectory() as tmp:
        bot.init_paths("otherbot")
        bot.PATHS["inbox"] = Path(tmp) / "inbox-otherbot.md"
        bot.PATHS["outbox"] = Path(tmp) / "outbox-otherbot.md"
        bot.PATHS["state"] = Path(tmp) / "state-otherbot.json"
        cfg = bot.load_config()
        cfg["ben_discord_id"] = "999"
        neo = bot.BridgeBot(cfg, "otherbot")
        neo.gemini_key = ""
        jar = bot.BridgeBot(cfg, "jarvis")
        jar.gemini_key = ""
        fake_neo = SimpleNamespace(id=1578782262445609020, name="OtherBot")
        fake_jar = SimpleNamespace(id=1578790788773449888, name="Jarvis")
        neo._connection.user = fake_neo
        jar._connection.user = fake_jar

        def inbox10():
            p = bot.PATHS["inbox"]
            return p.read_text() if p.exists() else ""

        class FakeAtt:
            def __init__(self, filename="voice.ogg",
                         content_type="audio/ogg", data=b"FAKEOGG"):
                self.filename = filename
                self.content_type = content_type
                self._data = data
                self.size = len(data)

            async def read(self):
                return self._data

        msg_counter = {"n": 0}

        def msg10(content, author_id=999, author_bot=False, guild=True,
                  channel_id=123, mentions=None, reference=None,
                  attachments=None, guild_members=None):
            sent = []
            msg_counter["n"] += 1
            msg_id = msg_counter["n"]

            async def _send(text=None, file=None, **kw):
                if file is not None:
                    sent.append(("file", file.filename))
                else:
                    sent.append(("text", text))

            async def _react(*a, **k):
                return None

            async def _reply(text=None, **kw):
                sent.append(("text", text))
                fake_sent = SimpleNamespace()

                async def _edit(content=None, **kw):
                    sent.append(("edit", content))

                fake_sent.edit = _edit
                return fake_sent

            channel = SimpleNamespace(
                name="general" if guild else "dm", id=channel_id,
                send=_send)
            guild_obj = None
            if guild:
                guild_obj = SimpleNamespace(name="TestServer",
                                            members=guild_members)
            msg = SimpleNamespace(
                id=msg_id,
                author=SimpleNamespace(bot=author_bot, id=author_id,
                                       voice=None),
                guild=guild_obj,
                channel=channel, content=content, mentions=mentions or [],
                attachments=attachments or [], reference=reference,
                add_reaction=_react, reply=_reply,
            )
            return msg, sent

        # Shared stubs: direct replies, orchestrator decisions and the
        # smart-addressing judgment are all faked; the media and voice
        # transports are faked too. No network anywhere.
        decision = {"route": "chat_simple", "model": "claude-haiku-5-5",
                    "action": "answer", "text": None, "parts": []}
        direct_calls = []
        judge_calls = []
        judge_verdict = {"value": None}

        async def _fake_direct10(_bridge, text, **kw):
            direct_calls.append((text, kw.get("extra_context"),
                                 kw.get("annotate"),
                                 kw.get("voice_delivery")))
            return "direct answer"

        async def _fake_orch10(*_a, **_k):
            return dict(decision)

        async def _fake_judge10(_bridge, text):
            judge_calls.append((_bridge.bot_name, text))
            return judge_verdict["value"]

        orig_direct10 = bot.try_direct_reply
        orig_orch10 = bot.orchestrate
        orig_judge10 = bot.judge_addressed
        orig_stt = media_mod.stt_text
        orig_tts = media_mod.tts_bytes
        orig_poll = media_mod.pollinations_generate_image
        orig_gen = media_mod.gemini_generate_image
        orig_vid = media_mod.generate_video
        stt10 = {"text": "hello there", "calls": 0}

        def _fake_stt10(*_a, **_k):
            stt10["calls"] += 1
            return stt10["text"]

        bot.try_direct_reply = _fake_direct10
        bot.orchestrate = _fake_orch10
        bot.judge_addressed = _fake_judge10
        media_mod.stt_text = _fake_stt10
        media_mod.tts_bytes = lambda *a, **k: b"FAKEMP3"
        media_mod.pollinations_generate_image = lambda *a, **k: b"\xff\xd8\xffJPEGFAKE"
        media_mod.gemini_generate_image = lambda *a, **k: b"\x89PNGFAKE"
        media_mod.generate_video = lambda *a, **k: b"\x00\x00\x00\x18ftypisomFAKEMP4"
        try:
            # 10a. Peer context: the other bot's recorded server
            # message appears in the answering context; DMs never share.
            botchat.record_group_message(
                bot.bridge_dir(), 123, "jarvis",
                "I use Argon for the hard stuff.")
            direct_calls.clear()
            msg, sent = msg10("OtherBot, what does Jarvis use?")
            asyncio.run(neo.on_message(msg))
            assert sent == [("text", "direct answer")], sent
            assert direct_calls and "I use Argon for the hard stuff." in (
                direct_calls[0][1] or ""), direct_calls
            print("ok: peer context in answer (other bot's server message in extra_context)")
            # 10a-voice. A live-voice turn recorded in the same channel
            # appears in the answering context too, so the text bot can
            # answer about the voice session (6 Dec 2026).
            botchat.record_voice_turn(
                bot.bridge_dir(), 123, "otherbot", "Ben",
                "say hello in the voice channel")
            direct_calls.clear()
            msg, sent = msg10("OtherBot, what did I say in voice?")
            asyncio.run(neo.on_message(msg))
            assert sent == [("text", "direct answer")], sent
            assert direct_calls and "say hello in the voice channel" in (
                direct_calls[0][1] or ""), direct_calls
            print("ok: voice turns in answer (voice-channel turn in extra_context)")
            direct_calls.clear()
            msg, sent = msg10("what does Jarvis use?", guild=False,
                              channel_id=456)
            asyncio.run(neo.on_message(msg))
            assert sent == [("text", "direct answer")], sent
            assert direct_calls and direct_calls[0][1] is None, direct_calls
            print("ok: DM never shares peer context (extra_context None)")

            # 10b. Bot-chat OFF (explicit — the default is on since
            # 6 Dec 2026): never replies to the other bot.
            botchat.set_botchat(bot.bridge_dir(), 123, False)
            before = inbox10()
            msg, sent = msg10("OtherBot, what do you think about VR?",
                              author_id=fake_jar.id, author_bot=True)
            asyncio.run(neo.on_message(msg))
            assert sent == [] and inbox10() == before
            print("ok: bot-chat off = never replies to the other bot")

            # 10c. Ask one-off across BOTH bridges (bot-chat still off):
            # OtherBot posts the question, Jarvis answers once, the
            # second identical message gets silence.
            msg, sent = msg10("OtherBot, ask Jarvis what he thinks about VR?")
            asyncio.run(neo.on_message(msg))
            assert len(sent) == 1 and sent[0][0] == "text", sent
            assert sent[0][1].startswith("Jarvis, Ben asked me to ask you:"), sent
            assert "what do you think about VR?" in sent[0][1], sent
            question = sent[0][1]
            print("ok: ask-one-off posts the relayed question (OtherBot)")
            msg, sent = msg10(question, author_id=fake_neo.id,
                              author_bot=True)
            asyncio.run(jar.on_message(msg))
            assert sent == [("text", "direct answer")], sent
            print("ok: ask-one-off answered once (Jarvis)")
            msg, sent = msg10(question, author_id=fake_neo.id,
                              author_bot=True)
            asyncio.run(jar.on_message(msg))
            assert sent == [], sent
            print("ok: ask-one-off second message gets silence (consumed)")

            # 10d. /botchat on/off/status + plain-word triggers.
            # (Still off from 10b, so status shows OFF first.)
            msg, sent = msg10("OtherBot, /botchat status")
            asyncio.run(neo.on_message(msg))
            assert sent and "OFF" in sent[0][1], sent
            print("ok: /botchat status -> OFF (off from 10b)")
            msg, sent = msg10("OtherBot, /botchat on")
            asyncio.run(neo.on_message(msg))
            assert sent == [("text", "Got it — we can chat to each other in this server now.")], sent
            assert botchat.botchat_on(bot.bridge_dir(), 123) is True
            print("ok: /botchat on -> confirms, flag set")
            # Plain words: only OtherBot acts, Jarvis stays silent.
            msg, sent = msg10("talk to each other")
            asyncio.run(neo.on_message(msg))
            assert sent == [("text", "Got it — we can chat to each other in this server now.")], sent
            msg, sent = msg10("talk to each other")
            asyncio.run(jar.on_message(msg))
            assert sent == [], sent
            print("ok: plain words 'talk to each other' -> OtherBot confirms once, Jarvis silent")

            # 10e. Bot-chat ON: replies when addressed, stops after 3 turns.
            for i in range(3):
                msg, sent = msg10(f"OtherBot, what do you think about VR? ({i})",
                                  author_id=fake_jar.id, author_bot=True)
                asyncio.run(neo.on_message(msg))
                assert sent == [("text", "direct answer")], (i, sent)
            msg, sent = msg10("OtherBot, one more?",
                              author_id=fake_jar.id, author_bot=True)
            asyncio.run(neo.on_message(msg))
            assert sent == [], sent
            print("ok: bot-chat on = replies when addressed, stops after 3 turns")
            msg, sent = msg10("don't talk to each other")
            asyncio.run(neo.on_message(msg))
            assert sent == [("text", "Got it — we'll only talk to you here, not to each other.")], sent
            assert botchat.botchat_on(bot.bridge_dir(), 123) is False
            print("ok: plain words \"don't talk to each other\" -> off")
            # Regression (6 Dec): "/botchat off" as a COMMAND must turn
            # it off — the handler used to re-derive the action from
            # plain-words phrases, and detect_botchat_off("off") is
            # False, so the command turned it ON instead.
            msg, sent = msg10("OtherBot, /botchat on")
            asyncio.run(neo.on_message(msg))
            assert botchat.botchat_on(bot.bridge_dir(), 123) is True
            msg, sent = msg10("OtherBot, /botchat off")
            asyncio.run(neo.on_message(msg))
            assert sent == [("text", "Got it — we'll only talk to you here, not to each other.")], sent
            assert botchat.botchat_on(bot.bridge_dir(), 123) is False
            print("ok: /botchat off command -> confirms, flag cleared")

            # 10f. /voicereply status/set/default.
            msg, sent = msg10("OtherBot, /voicereply status")
            asyncio.run(neo.on_message(msg))
            assert sent and "smart default" in sent[0][1], sent
            msg, sent = msg10("OtherBot, /voicereply both")
            asyncio.run(neo.on_message(msg))
            assert sent and "voice and text" in sent[0][1], sent
            assert botchat.voicereply_setting(bot.bridge_dir(), 123) == "both"
            msg, sent = msg10("OtherBot, /voicereply default")
            asyncio.run(neo.on_message(msg))
            assert botchat.voicereply_setting(bot.bridge_dir(), 123) is None
            print("ok: /voicereply status/set/default")

            # 10g. Bare server voice note answered voice+text (the
            # first-priority bot; OtherBot is the priority bot here,
            # so it answers at once); reply-to-other voice note silent.
            botchat.set_priority(bot.bridge_dir(), 123, "otherbot")
            msg, sent = msg10("", attachments=[FakeAtt()])
            asyncio.run(neo.on_message(msg))
            assert ("text", "direct answer") in sent, sent
            assert ("file", "voice.mp3") in sent, sent
            assert "[voice] hello there" in inbox10()
            print("ok: bare server voice note -> voice+text")
            before = inbox10()
            ref = SimpleNamespace(
                resolved=SimpleNamespace(author=fake_jar), message_id=555)
            msg, sent = msg10("", attachments=[FakeAtt()], reference=ref)
            asyncio.run(neo.on_message(msg))
            assert sent == [] and inbox10() == before
            print("ok: voice note replying to the other bot -> silent")

            # 10h. /greetings status/on + welcome-back after a 7h gap.
            msg, sent = msg10("OtherBot, /greetings status", guild=False,
                              channel_id=456)
            asyncio.run(neo.on_message(msg))
            assert sent and "OFF" in sent[0][1], sent
            msg, sent = msg10("OtherBot, /greetings on", guild=False,
                              channel_id=456)
            asyncio.run(neo.on_message(msg))
            assert sent and "greetings are on" in sent[0][1], sent
            assert botchat.greetings_on(bot.bridge_dir()) is True
            state = botchat._load_state(bot.bridge_dir())
            state["bot"]["last_ben_ts"] = time.time() - 7 * 3600
            botchat._save_state(bot.bridge_dir(), state)
            msg, sent = msg10("hello", guild=False, channel_id=456)
            asyncio.run(neo.on_message(msg))
            assert sent == [("text", "Welcome back, Ben — good to see you again.\ndirect answer")], sent
            msg, sent = msg10("hello again", guild=False, channel_id=456)
            asyncio.run(neo.on_message(msg))
            assert sent == [("text", "direct answer")], sent
            print("ok: /greetings on + welcome-back after 7h gap (once, then gap reset)")

            # 10i. Smart addressing: unnamed question/greeting answered,
            # not-for-bots silent, unsure silent, named-one skips judgment.
            # (OtherBot is the priority bot here, so an unnamed
            # message is answered at once, not via the fallback.)
            botchat.set_priority(bot.bridge_dir(), 123, "otherbot")
            judge_verdict["value"] = {"directed": True, "confidence": 0.9}
            msg, sent = msg10("what are your usage")
            asyncio.run(neo.on_message(msg))
            assert sent == [("text", "direct answer")], sent
            msg, sent = msg10("hello")
            asyncio.run(neo.on_message(msg))
            assert sent == [("text", "direct answer")], sent
            print("ok: smart addressing — unnamed question/greeting answered")
            judge_verdict["value"] = {"directed": False, "confidence": 0.9}
            before = inbox10()
            msg, sent = msg10("the match was great last night")
            asyncio.run(neo.on_message(msg))
            assert sent == [] and inbox10() == before
            judge_verdict["value"] = {"directed": True, "confidence": 0.4}
            msg, sent = msg10("maybe the bots know")
            asyncio.run(neo.on_message(msg))
            assert sent == [] and inbox10() == before
            print("ok: smart addressing — not-for-bots and unsure stay silent")
            judge_calls.clear()
            msg, sent = msg10("OtherBot, hello")
            asyncio.run(neo.on_message(msg))
            assert sent == [("text", "direct answer")], sent
            assert judge_calls == [], judge_calls
            print("ok: smart addressing — named-one skips the judgment")

            # 10j. Smart voice trigger: "say hello" speaks the script
            # itself ("Hello!") as voice+text (6 Dec 2026: an explicit
            # "say ..." asks the bot to SPEAK the content, not to chat
            # about it), opinion stays text-only, explicit text suppresses.
            decision.update(route="voice", model="claude-haiku-5-5",
                            action="answer")
            msg, sent = msg10("OtherBot, say hello")
            asyncio.run(neo.on_message(msg))
            assert ("text", "Hello!") in sent, sent
            assert ("file", "voice.mp3") in sent, sent
            print("ok: smart voice trigger — 'say hello' speaks the script")
            decision.update(route="chat_simple")
            msg, sent = msg10("OtherBot, say what you think about VR")
            asyncio.run(neo.on_message(msg))
            assert sent == [("text", "direct answer")], sent
            msg, sent = msg10("OtherBot, tell me about the poll")
            asyncio.run(neo.on_message(msg))
            assert sent == [("text", "direct answer")], sent
            print("ok: smart voice trigger — opinion/request stays text-only")
            msg, sent = msg10("OtherBot, /voicereply text")
            asyncio.run(neo.on_message(msg))
            assert botchat.voicereply_setting(bot.bridge_dir(), 123) == "text"
            decision.update(route="voice")
            msg, sent = msg10("OtherBot, say hello")
            asyncio.run(neo.on_message(msg))
            assert sent == [("text", "Hello!")], sent
            assert ("file", "voice.mp3") not in sent, sent
            msg, sent = msg10("OtherBot, /voicereply default")
            asyncio.run(neo.on_message(msg))
            assert botchat.voicereply_setting(bot.bridge_dir(), 123) is None
            print("ok: smart voice trigger — explicit /voicereply text suppresses voice")
            decision.update(route="chat_simple")

            # 10k. /help: every command, bare server answered by the
            # first-priority bot only, addressed by one, DM answered,
            # non-Ben silent.
            for cmd in ("/voice", "/model", "/botchat", "/voicereply",
                        "/greetings", "/subagents", "/priority", "/image",
                        "/video", "/search", "/start", "/help"):
                assert cmd in bot.HELP_TEXTS["otherbot"], cmd
            assert "OtherBot" in bot.HELP_TEXTS["otherbot"]
            assert "both of you" in bot.HELP_TEXTS["otherbot"].lower()
            print("ok: /help lists all 12 commands + addressing line")
            # Bare server /help with Jarvis the priority bot: only Jarvis.
            # (Both bots get the SAME Discord message, so the test runs
            # both handlers on one message object; Jarvis claims first.)
            botchat.set_priority(bot.bridge_dir(), 123, "jarvis")
            msg, sent = msg10("/help")
            asyncio.run(jar.on_message(msg))
            assert sent and sent[0][1] == bot.HELP_TEXTS["jarvis"], sent
            sent.clear()
            asyncio.run(neo.on_message(msg))
            assert sent == [], sent
            print("ok: bare server /help answered by the priority bot only")
            msg, sent = msg10("OtherBot, /help")
            asyncio.run(neo.on_message(msg))
            assert sent and sent[0][1] == bot.HELP_TEXTS["otherbot"], sent
            msg, sent = msg10("OtherBot, /help")
            asyncio.run(jar.on_message(msg))
            assert sent == [], sent
            print("ok: addressed /help answered by one, other silent")
            msg, sent = msg10("/help", guild=False, channel_id=456)
            asyncio.run(neo.on_message(msg))
            assert sent and sent[0][1] == bot.HELP_TEXTS["otherbot"], sent
            before = inbox10()
            msg, sent = msg10("/help", author_id=111)
            asyncio.run(neo.on_message(msg))
            assert sent == [] and inbox10() == before
            print("ok: DM /help answered, non-Ben /help silent")

            # 10l. Media dispatch end-to-end: the exact failing message
            # asks + sets pending (no chat reply, no orchestrator call);
            # the follow-up generates image + video.
            orch_calls = []
            direct_calls2 = []

            async def _no_orch(*_a, **_k):
                orch_calls.append(True)
                return dict(decision)

            async def _no_direct(_bridge, text, **_kw):
                direct_calls2.append(text)
                return "direct answer"

            bot.orchestrate = _no_orch
            bot.try_direct_reply = _no_direct
            try:
                msg, sent = msg10("OtherBot, image and video generation pls")
                asyncio.run(neo.on_message(msg))
                assert len(sent) == 1 and sent[0][0] == "text", sent
                assert "description" in sent[0][1].lower(), sent
                assert orch_calls == [] and direct_calls2 == [], (orch_calls, direct_calls2)
                pending = botchat.pending_media(bot.bridge_dir(), 123)
                assert pending is not None and pending["kind"] == "both", pending
                print("ok: media 'Image and video generation pls' -> asks + pending 'both' (no Haiku chat)")
                msg, sent = msg10("OtherBot, whatever you want")
                asyncio.run(neo.on_message(msg))
                files = [f for kind, f in sent if kind == "file"]
                assert "image.jpg" in files and "video.mp4" in files, sent
                assert direct_calls2 == [], direct_calls2
                assert botchat.pending_media(bot.bridge_dir(), 123) is None
                print("ok: media pending 'both' + 'whatever you want' -> 1 image + 1 video")
            finally:
                bot.orchestrate = _fake_orch10
                bot.try_direct_reply = _fake_direct10
            # 10l2. "One of you" (6 Dec 2026): a message asking for a
            # SINGLE actor goes to the priority bot only, even when
            # both names appear; priority "both" keeps both answering.
            botchat.set_priority(bot.bridge_dir(), 123, "jarvis")
            msg, sent = msg10("Hey bots can one of you generate a pic "
                              "for this group (that has me, Jarvis and "
                              "OtherBot obs) thx")
            asyncio.run(neo.on_message(msg))
            assert sent == [], sent
            msg, sent = msg10("Hey bots can one of you generate a pic "
                              "for this group (that has me, Jarvis and "
                              "OtherBot obs) thx")
            asyncio.run(jar.on_message(msg))
            assert ("file", "image.jpg") in sent, sent
            print("ok: one-of-you — non-priority silent, priority answers")
            botchat.set_priority(bot.bridge_dir(), 123, "both")
            msg, sent = msg10("Hey bots can one of you generate a pic "
                              "for this group (that has me, Jarvis and "
                              "OtherBot obs) thx")
            asyncio.run(neo.on_message(msg))
            assert ("file", "image.jpg") in sent, sent
            msg, sent = msg10("Hey bots can one of you generate a pic "
                              "for this group (that has me, Jarvis and "
                              "OtherBot obs) thx")
            asyncio.run(jar.on_message(msg))
            assert ("file", "image.jpg") in sent, sent
            print("ok: one-of-you — priority 'both' keeps both answering")
            # 10m. /priority (6 Dec 2026): general messages are
            # answered by the first-priority bot only; a stale claim
            # with no reply lets the other bot answer; a stale claim
            # WITH a reply keeps it silent; "both of you" and "both"
            # restore two answers; /priority status/command work.
            judge_verdict["value"] = {"directed": True, "confidence": 0.9}
            decision.update(route="chat_simple")
            botchat.set_priority(bot.bridge_dir(), 123, "jarvis")
            msg, sent = msg10("what are your usage")
            asyncio.run(jar.on_message(msg))
            assert sent == [("text", "direct answer")], sent
            sent.clear()
            asyncio.run(neo.on_message(msg))
            assert sent == [], sent
            print("ok: /priority default (jarvis first) — general message, one reply")
            # Flip the priority; OtherBot now answers first.
            msg, sent = msg10("OtherBot, /priority otherbot")
            asyncio.run(neo.on_message(msg))
            assert sent and "I'll answer general messages first" in sent[0][1], sent
            assert botchat.priority_setting(bot.bridge_dir(), 123) == "otherbot"
            msg, sent = msg10("what are your usage")
            asyncio.run(neo.on_message(msg))
            assert sent == [("text", "direct answer")], sent
            sent.clear()
            asyncio.run(jar.on_message(msg))
            assert sent == [], sent
            print("ok: /priority otherbot — general message, one reply")
            # Stale claim, no reply yet: the other bot answers anyway.
            # (The group context is cleared first, so an earlier Jarvis
            # reply does not count as a reply to this message.)
            def clear_context10():
                p = botchat.context_path(bot.bridge_dir(), 123)
                if p.exists():
                    p.unlink()

            botchat.set_priority(bot.bridge_dir(), 123, "jarvis")
            clear_context10()
            msg, sent = msg10("what are your usage")
            botchat.claim_reply(bot.bridge_dir(), 123, msg.id, "jarvis")
            state = botchat._load_state(bot.bridge_dir())
            state["chats"]["123"]["claims"][str(msg.id)]["at"] = (
                time.time() - 30.0)
            botchat._save_state(bot.bridge_dir(), state)
            asyncio.run(neo.on_message(msg))
            assert sent == [("text", "direct answer")], sent
            print("ok: /priority stale claim, no reply — second bot answers")
            # Stale claim WITH a reply in the group context: silent.
            clear_context10()
            msg, sent = msg10("what are your usage")
            botchat.claim_reply(bot.bridge_dir(), 123, msg.id, "jarvis")
            state = botchat._load_state(bot.bridge_dir())
            state["chats"]["123"]["claims"][str(msg.id)]["at"] = (
                time.time() - 30.0)
            botchat._save_state(bot.bridge_dir(), state)
            botchat.record_group_message(
                bot.bridge_dir(), 123, "jarvis", "direct answer")
            asyncio.run(neo.on_message(msg))
            assert sent == [], sent
            print("ok: /priority stale claim WITH reply — second bot silent")
            # "both of you" and /priority both: both answer.
            msg, sent = msg10("both of you, what are your usage")
            asyncio.run(neo.on_message(msg))
            assert sent == [("text", "direct answer")], sent
            msg, sent = msg10("both of you, what are your usage")
            asyncio.run(jar.on_message(msg))
            assert sent == [("text", "direct answer")], sent
            msg, sent = msg10("OtherBot, /priority both")
            asyncio.run(neo.on_message(msg))
            assert sent and "both answer" in sent[0][1], sent
            assert botchat.priority_setting(bot.bridge_dir(), 123) == "both"
            msg, sent = msg10("what are your usage")
            asyncio.run(neo.on_message(msg))
            assert sent == [("text", "direct answer")], sent
            msg, sent = msg10("what are your usage")
            asyncio.run(jar.on_message(msg))
            assert sent == [("text", "direct answer")], sent
            print("ok: /priority both + 'both of you' — both answer")
            # Named message: only the named bot.
            botchat.set_priority(bot.bridge_dir(), 123, "jarvis")
            msg, sent = msg10("Jarvis, hello")
            asyncio.run(jar.on_message(msg))
            assert sent == [("text", "direct answer")], sent
            msg, sent = msg10("Jarvis, hello")
            asyncio.run(neo.on_message(msg))
            assert sent == [], sent
            print("ok: /priority — named message, only the named bot")
            # 10m2. Gate-first (6 Dec 2026): the non-priority bot does
            # NOT judge a neither-named message when the priority bot
            # has claimed it — the gate decides who judges at all, so
            # two independent judgments can never disagree. (Symptom A:
            # Jarvis's judgment timed out while OtherBot's said
            # directed, and OtherBot answered alone.)
            judge_verdict["value"] = {"directed": True, "confidence": 0.9}
            botchat.set_priority(bot.bridge_dir(), 123, "jarvis")
            judge_calls.clear()
            msg, sent = msg10("what are your usage")
            asyncio.run(jar.on_message(msg))
            assert sent == [("text", "direct answer")], sent
            sent.clear()
            asyncio.run(neo.on_message(msg))
            assert sent == [], sent
            assert judge_calls == [("jarvis", "what are your usage")], judge_calls
            print("ok: gate-first (non-priority bot never judges a claimed message)")
            # /priority status shows the current setting.
            msg, sent = msg10("OtherBot, /priority status")
            asyncio.run(neo.on_message(msg))
            assert sent and "Jarvis answers general messages first" in sent[0][1], sent
            msg, sent = msg10("OtherBot, /priority bogus")
            asyncio.run(neo.on_message(msg))
            assert sent and "Usage" in sent[0][1], sent
            print("ok: /priority status + usage")
            # Bare settings command: both bots APPLY it, only the
            # priority bot confirms (no settings drift).
            msg, sent = msg10("/botchat on")
            asyncio.run(jar.on_message(msg))
            assert sent and "talk to each other" in sent[0][1], sent
            sent.clear()
            asyncio.run(neo.on_message(msg))
            assert sent == [], sent
            assert botchat.botchat_on(bot.bridge_dir(), 123) is True
            msg, sent = msg10("/botchat off")
            asyncio.run(jar.on_message(msg))
            sent.clear()
            asyncio.run(neo.on_message(msg))
            assert sent == [], sent
            assert botchat.botchat_on(bot.bridge_dir(), 123) is False
            msg, sent = msg10("/botchat status")
            asyncio.run(jar.on_message(msg))
            assert sent and "OFF" in sent[0][1], sent
            sent.clear()
            asyncio.run(neo.on_message(msg))
            assert sent == [], sent
            print("ok: bare settings command — both apply, priority bot confirms")

            # 10n. Smart presence (6 Dec 2026): Ben's exact screenshot
            # phrasing routes deterministically, answers from live data,
            # and "who is on" is a short summary, not a dump.
            import discord as _discord  # noqa: E402
            members10 = [
                SimpleNamespace(id=999, name="Ben", display_name="Ben",
                                bot=False, status="online",
                                activities=[_discord.Game(
                                    name="Green Hell VR")],
                                voice=SimpleNamespace(channel=SimpleNamespace(
                                    name="General"))),
                SimpleNamespace(id=2, name="Gareth", display_name="Gareth",
                                bot=False, status="online", activities=[],
                                voice=None),
                SimpleNamespace(id=4, name="Ashley", display_name="Ashley",
                                bot=False, status="offline", activities=[],
                                voice=None),
                SimpleNamespace(id=5, name="HelperBot",
                                display_name="HelperBot", bot=True,
                                status="online", activities=[], voice=None),
            ]
            botchat.set_priority(bot.bridge_dir(), 123, "otherbot")
            msg, sent = msg10(
                "Do you know if I am online and what game I am on if any",
                guild_members=members10)
            asyncio.run(neo.on_message(msg))
            assert sent == [("text", "Ben is online, playing Green Hell VR.")], sent
            sent.clear()
            asyncio.run(jar.on_message(msg))
            assert sent == [], sent
            print("ok: presence — Ben's exact phrasing, one bot, status + game")
            msg, sent = msg10("who is on this server",
                              guild_members=members10)
            asyncio.run(neo.on_message(msg))
            assert sent and "2 online on TestServer" in sent[0][1], sent
            assert "Ben (playing Green Hell VR)" in sent[0][1], sent
            assert "Ashley" not in sent[0][1], sent
            assert "HelperBot" not in sent[0][1], sent
            assert "In voice: Ben (in General)." in sent[0][1], sent
            assert "list everyone" in sent[0][1], sent
            print("ok: presence — 'who is on' is a short summary, no dump")
            msg, sent = msg10("list everyone on the server",
                              guild_members=members10)
            asyncio.run(neo.on_message(msg))
            assert sent and sent[0][1].startswith(
                "Members of TestServer (4):"), sent
            assert "Ashley" in sent[0][1] and "HelperBot" in sent[0][1], sent
            print("ok: presence — 'list everyone' gives the full list")

            # 10o. Voice-delivery flag + post-transcript addressing
            # (6 Dec 2026): a voice-delivered reply carries
            # voice_delivery=True; a transcript naming only the other
            # bot stays silent; a bare voice note is answered by the
            # first-priority bot only.
            botchat.set_priority(bot.bridge_dir(), 123, "otherbot")
            direct_calls.clear()
            msg, sent = msg10("", attachments=[FakeAtt()])
            asyncio.run(neo.on_message(msg))
            assert ("text", "direct answer") in sent, sent
            assert ("file", "voice.mp3") in sent, sent
            assert direct_calls and direct_calls[-1][3] is True, direct_calls
            print("ok: voice note reply carries voice_delivery=True")
            # Transcript naming only the other bot: silent (no download
            # is not the point here — STT already ran; the bot must not
            # reply with a deferral).
            stt10["text"] = "Hey Jarvis!"
            stt10["calls"] = 0
            msg, sent = msg10("", attachments=[FakeAtt()])
            asyncio.run(neo.on_message(msg))
            # Silent (no reply sent). The inbox still grows: on Discord
            # the relay happens before the transcript check, by design.
            assert sent == [], sent
            assert stt10["calls"] == 1, stt10
            stt10["text"] = "Hey OtherBot!"
            msg, sent = msg10("", attachments=[FakeAtt()])
            asyncio.run(neo.on_message(msg))
            assert ("text", "direct answer") in sent, sent
            assert ("file", "voice.mp3") in sent, sent
            stt10["text"] = "hello there"
            print("ok: voice note transcript naming only the other bot -> silent")
            # A captioned voice message carries its text, so normal
            # addressing applies (names the other bot -> silent).
            msg, sent = msg10("Hey Jarvis!", attachments=[FakeAtt()])
            asyncio.run(neo.on_message(msg))
            assert sent == [], sent
            msg, sent = msg10("Hey OtherBot!", attachments=[FakeAtt()])
            asyncio.run(neo.on_message(msg))
            assert ("text", "direct answer") in sent, sent
            print("ok: captioned voice message addressed to the other bot -> silent")

            # 10p. /subagents dispatch (6 Dec 2026): status, on/off,
            # max/depth clamping, DM works, non-Ben silent.
            msg, sent = msg10("OtherBot, /subagents status")
            asyncio.run(neo.on_message(msg))
            assert sent and "ON" in sent[0][1] and "up to 3" in sent[0][1], sent
            msg, sent = msg10("OtherBot, /subagents off")
            asyncio.run(neo.on_message(msg))
            assert sent and "off for this channel" in sent[0][1], sent
            assert botchat.subagents_setting(bot.bridge_dir(), 123)["on"] is False
            msg, sent = msg10("OtherBot, /subagents max 99")
            asyncio.run(neo.on_message(msg))
            assert sent and "up to 9" in sent[0][1], sent
            assert botchat.subagents_setting(bot.bridge_dir(), 123)["max"] == 9
            msg, sent = msg10("OtherBot, /subagents depth 5")
            asyncio.run(neo.on_message(msg))
            assert sent and "depth 2" in sent[0][1], sent
            assert botchat.subagents_setting(bot.bridge_dir(), 123)["depth"] == 2
            msg, sent = msg10("OtherBot, /subagents on")
            asyncio.run(neo.on_message(msg))
            assert sent and "on for this channel" in sent[0][1], sent
            assert botchat.subagents_setting(bot.bridge_dir(), 123)["on"] is True
            msg, sent = msg10("/subagents status", guild=False, channel_id=456)
            asyncio.run(neo.on_message(msg))
            assert sent and "ON" in sent[0][1], sent
            before = inbox10()
            msg, sent = msg10("OtherBot, /subagents off", author_id=111)
            asyncio.run(neo.on_message(msg))
            assert sent == [] and inbox10() == before
            print("ok: /subagents dispatch — status/on/off/max/depth, DM, non-Ben silent")
        finally:
            bot.try_direct_reply = orig_direct10
            bot.orchestrate = orig_orch10
            bot.judge_addressed = orig_judge10
            media_mod.stt_text = orig_stt
            media_mod.tts_bytes = orig_tts
            media_mod.pollinations_generate_image = orig_poll
            media_mod.gemini_generate_image = orig_gen
            media_mod.generate_video = orig_vid

    # 11. Reply visibility (6 Dec 2026): same gap as the Telegram
    # bots — a reply's reference was only ever resolved for
    # addressing (who the reply is to), never for content, so a
    # reply like "ignore that" was unresolvable. A reply now quotes
    # its parent (one level, truncated) into the answering LLM's
    # context.
    with tempfile.TemporaryDirectory() as tmp:
        bot.init_paths("otherbot")
        bot.PATHS["inbox"] = Path(tmp) / "inbox-otherbot.md"
        bot.PATHS["outbox"] = Path(tmp) / "outbox-otherbot.md"
        bot.PATHS["state"] = Path(tmp) / "state-otherbot.json"
        cfg = bot.load_config()
        cfg["ben_discord_id"] = "999"
        neo = bot.BridgeBot(cfg, "otherbot")
        neo.gemini_key = ""
        fake_neo = SimpleNamespace(id=1578782262445609020, name="OtherBot")
        neo._connection.user = fake_neo

        # 11a. Helper unit tests: no reference -> (None, None);
        # resolved parent -> (author, text); long parent truncated;
        # parent with no content -> (None, None).
        assert asyncio.run(neo._reply_parent(
            SimpleNamespace(reference=None))) == (None, None)
        parent11 = SimpleNamespace(
            content="That was spellcheck or something pls ignore and "
                    "forget I said thanks",
            author=SimpleNamespace(id=999, display_name="Ben Job",
                                   name="benja_0001"))
        ref11 = SimpleNamespace(message_id=5, resolved=parent11)
        assert asyncio.run(neo._reply_parent(
            SimpleNamespace(reference=ref11))) == ("Ben Job",
                                                   parent11.content)
        long_parent11 = SimpleNamespace(
            content="y" * 600,
            author=SimpleNamespace(id=999, display_name="Ben",
                                   name="ben"))
        _a11, _t11 = asyncio.run(neo._reply_parent(SimpleNamespace(
            reference=SimpleNamespace(message_id=6,
                                      resolved=long_parent11))))
        assert len(_t11) <= bot.REPLY_PARENT_MAX_CHARS + 1
        assert _t11.endswith("…")
        empty_parent11 = SimpleNamespace(
            content="  ",
            author=SimpleNamespace(id=999, display_name="Ben",
                                   name="ben"))
        assert asyncio.run(neo._reply_parent(SimpleNamespace(
            reference=SimpleNamespace(message_id=7,
                                      resolved=empty_parent11)))) == (None, None)
        print("ok: reply-parent helper (none / quote / truncate / empty)")

        # 11b. Incident replay (Telegram shape, Discord path): Ben
        # replies to his own spellcheck message with only the two
        # @mentions. The answering LLM must receive the parent text
        # in extra_context.
        direct11 = []

        async def _fake_direct11(_bridge, text, **kw):
            direct11.append((text, kw.get("extra_context")))
            return "noted — ignoring that, thanks"

        async def _fake_orch11(*_a, **_k):
            return {"route": "chat_simple", "model": "claude-haiku-5-5",
                    "action": "answer", "text": None, "parts": []}

        orig_direct11 = bot.try_direct_reply
        orig_orch11 = bot.orchestrate
        bot.try_direct_reply = _fake_direct11
        bot.orchestrate = _fake_orch11
        try:
            def msg11(content, reference=None, mentions=None):
                sent = []

                async def _send(text=None, file=None, **kw):
                    sent.append(("text", text))

                async def _react(*a, **k):
                    return None

                async def _reply(text=None, **kw):
                    sent.append(("text", text))
                    return SimpleNamespace()

                channel = SimpleNamespace(name="general", id=123,
                                          send=_send)
                msg = SimpleNamespace(
                    id=1,
                    author=SimpleNamespace(bot=False, id=999, voice=None),
                    guild=SimpleNamespace(name="TestServer", members=None),
                    channel=channel, content=content,
                    mentions=mentions or [], attachments=[],
                    reference=reference, add_reaction=_react,
                    reply=_reply)
                return msg, sent

            msg, sent = msg11(
                "<@1578782262445609020> and <@1578790788773449888>",
                reference=ref11, mentions=[fake_neo])
            asyncio.run(neo.on_message(msg))
            assert sent, "OtherBot should answer"
            assert len(direct11) == 1
            assert direct11[0][1] is not None
            assert "That was spellcheck" in direct11[0][1]
            assert "Ben Job" in direct11[0][1]
            print("ok: incident replay — reply quotes parent into "
                  "extra_context")

            # 11c. A non-reply carries no reply block.
            direct11.clear()
            msg, sent = msg11("<@1578782262445609020> hello",
                              mentions=[fake_neo])
            asyncio.run(neo.on_message(msg))
            assert sent
            assert "reply to a message" not in (direct11[0][1] or "")
            print("ok: non-reply carries no reply block")
        finally:
            bot.try_direct_reply = orig_direct11
            bot.orchestrate = orig_orch11

        # 12. Natural-language voice join (6 Dec 2026, #bots-chat
        # incident): "OtherBot can you join voice channel pls" must
        # JOIN, not ask the LLM. Fake guild/author voice state and a
        # fake ConvAI start returning ("live", note); no network.
        assert bot.convai_bridge is not None, \
            "convai_bridge must import for the voice-join tests"
        orig_start12 = bot.convai_bridge.start_convai_session
        start_calls12 = []

        async def _fake_start12(_client, channel, _text_channel, _state):
            start_calls12.append(channel.name)
            return (None, "live",
                    f"Joined voice #{channel.name} — I'm live in the channel now.")

        async def _fake_start_error12(_client, channel, _text_channel, _state):
            start_calls12.append(channel.name)
            return (None, "error",
                    "ConvAI is unavailable right now — the voice service didn't start.")

        bot.convai_bridge.start_convai_session = _fake_start12
        try:
            def chan12(name, cid):
                return SimpleNamespace(name=name, id=cid, guild=None)

            general12 = chan12("General", 111)
            bots12 = chan12("Bots Voice", 112)
            voice_a12 = chan12("Voice A", 113)
            voice_b12 = chan12("Voice B", 114)

            def author12(voice_channel):
                return SimpleNamespace(
                    bot=False, id=999,
                    display_name="Ben - VR and more Group Admin",
                    name="ben", status="online", activities=[],
                    voice=(SimpleNamespace(channel=voice_channel)
                           if voice_channel is not None else None))

            def guild12(channels, author_member):
                g = SimpleNamespace(
                    name="TestServer", id=777, voice_channels=channels,
                    members=[author_member] if author_member else [])
                g.get_member = lambda uid: (author_member
                                            if author_member is not None
                                            and uid == author_member.id
                                            else None)
                for c in channels:
                    c.guild = g
                return g

            def msg12(content, author_member, guild, channel_id=123):
                sent = []
                msg12.counter[0] += 1

                async def _send(text=None, file=None, **kw):
                    sent.append(text)

                async def _react(*a, **k):
                    return None

                async def _reply(text=None, **kw):
                    sent.append(text)
                    return SimpleNamespace()

                channel = SimpleNamespace(name="bots-chat", id=channel_id,
                                          send=_send)
                return SimpleNamespace(
                    id=msg12.counter[0], author=author_member, guild=guild,
                    channel=channel, content=content, mentions=[],
                    attachments=[], reference=None, add_reaction=_react,
                    reply=_reply), sent
            msg12.counter = [100]

            me12 = author12(general12)
            g12 = guild12([general12, bots12, voice_a12, voice_b12], me12)

            # 12a. Incident replay: "can you join voice channel pls"
            # while sitting in General -> joins General, live.
            msg, sent = msg12("OtherBot can you join voice channel pls",
                              me12, g12)
            asyncio.run(client.on_message(msg))
            assert sent == ["Joined voice #General — I'm live in the channel now."], sent
            assert start_calls12 == ["General"], start_calls12
            assert client.pending_voice_join == {}
            print("ok: incident replay — plain-words join joins the author's channel")

            # 12b. Named channel: "join the Bots Voice channel".
            start_calls12.clear()
            msg, sent = msg12("OtherBot join the Bots Voice channel",
                              me12, g12)
            asyncio.run(client.on_message(msg))
            assert sent == ["Joined voice #Bots Voice — I'm live in the channel now."], sent
            assert start_calls12 == ["Bots Voice"], start_calls12
            print("ok: named channel join — 'join the Bots Voice channel'")

            # 12c. "join the voice channel General" names General.
            start_calls12.clear()
            msg, sent = msg12("OtherBot join the voice channel General",
                              me12, g12)
            asyncio.run(client.on_message(msg))
            assert sent == ["Joined voice #General — I'm live in the channel now."], sent
            assert start_calls12 == ["General"], start_calls12
            print("ok: named channel join — 'join the voice channel General'")

            # 12d. Not in a voice channel: asks which channel (once),
            # then the UNADDRESSED reply "General" joins it (the bot
            # asked, so the reply needs no name).
            me_none12 = author12(None)
            g12b = guild12([general12, bots12, voice_a12, voice_b12],
                           me_none12)
            start_calls12.clear()
            msg, sent = msg12("OtherBot join voice pls", me_none12, g12b)
            asyncio.run(client.on_message(msg))
            assert sent == ["You're not in a voice channel right now — which one should I join? Say the channel name."], sent
            assert client.pending_voice_join.get(123) is True
            assert start_calls12 == []
            msg, sent = msg12("General", me_none12, g12b)
            asyncio.run(client.on_message(msg))
            assert sent == ["Joined voice #General — I'm live in the channel now."], sent
            assert start_calls12 == ["General"], start_calls12
            assert client.pending_voice_join == {}
            print("ok: not-in-a-channel — asks once, unaddressed 'General' joins")

            # 12e. Ambiguous name: "Voice" matches Bots Voice + Voice
            # A + Voice B -> asks which, then "Voice B" joins it.
            me_none12b = author12(None)
            g12c = guild12([general12, bots12, voice_a12, voice_b12],
                           me_none12b)
            start_calls12.clear()
            msg, sent = msg12("OtherBot join voice pls", me_none12b, g12c)
            asyncio.run(client.on_message(msg))
            assert client.pending_voice_join.get(123) is True
            msg, sent = msg12("Voice", me_none12b, g12c)
            asyncio.run(client.on_message(msg))
            assert sent == ["More than one voice channel matches 'Voice': Bots Voice, Voice A, Voice B — which one?"], sent
            assert client.pending_voice_join.get(123) is True
            assert start_calls12 == []
            msg, sent = msg12("Voice B", me_none12b, g12c)
            asyncio.run(client.on_message(msg))
            assert sent == ["Joined voice #Voice B — I'm live in the channel now."], sent
            assert start_calls12 == ["Voice B"], start_calls12
            print("ok: ambiguous name — asks which, 'Voice B' joins")

            # 12f. Unknown channel name: one plain reply, no join.
            start_calls12.clear()
            msg, sent = msg12("OtherBot join the voice channel Nope",
                              me12, g12)
            asyncio.run(client.on_message(msg))
            assert sent == ["I don't see a voice channel called 'Nope' here — which one should I join?"], sent
            assert client.pending_voice_join.get(123) is True
            assert start_calls12 == []
            client.pending_voice_join.clear()
            print("ok: unknown channel name — plain reply, no join")

            # 12g. Join failure: ConvAI error -> the failure is said
            # plainly, no second question, no crash.
            bot.convai_bridge.start_convai_session = _fake_start_error12
            start_calls12.clear()
            msg, sent = msg12("OtherBot join voice pls", me12, g12)
            asyncio.run(client.on_message(msg))
            assert sent == ["ConvAI is unavailable right now — the voice service didn't start."], sent
            assert start_calls12 == ["General"], start_calls12
            bot.convai_bridge.start_convai_session = _fake_start12
            print("ok: join failure — plain failure message")

            # 12h. !join regression: still joins the author's channel.
            start_calls12.clear()
            msg, sent = msg12("OtherBot !join", me12, g12)
            asyncio.run(client.on_message(msg))
            assert sent == ["Joined voice #General — I'm live in the channel now."], sent
            assert start_calls12 == ["General"], start_calls12
            print("ok: !join regression — still joins the author's channel")

            # 12i. "join the VR poll" is NOT a voice request: it falls
            # through to the normal chat path (stubbed here).
            orig_direct12 = bot.try_direct_reply
            orig_orch12 = bot.orchestrate

            async def _fake_direct12(_bridge, text, **kw):
                return "poll answer"

            async def _fake_orch12(*_a, **_k):
                return {"route": "chat_simple", "model": "claude-haiku-5-5",
                        "action": "answer", "text": None, "parts": []}

            bot.try_direct_reply = _fake_direct12
            bot.orchestrate = _fake_orch12
            try:
                start_calls12.clear()
                msg, sent = msg12("OtherBot join the VR poll", me12, g12)
                asyncio.run(client.on_message(msg))
                assert sent == ["poll answer"], sent
                assert start_calls12 == []
                assert client.pending_voice_join == {}
                print("ok: 'join the VR poll' falls through to chat, no voice join")
            finally:
                bot.try_direct_reply = orig_direct12
                bot.orchestrate = orig_orch12

            # 12j. "leave voice" when not in a channel: plain reply.
            msg, sent = msg12("OtherBot leave voice", me12, g12)
            asyncio.run(client.on_message(msg))
            assert sent == ["I'm not in a voice channel right now."], sent
            print("ok: 'leave voice' when not joined — plain reply")

            # 12k. DM: voice join is server-only.
            msg, sent = msg12("join voice pls", me12, None, channel_id=456)
            asyncio.run(client.on_message(msg))
            assert sent == ["Voice join only works in a server channel — join a voice "
                            "channel there first, then type !join."], sent
            assert start_calls12 == []
            print("ok: DM voice join — server-only reply")

            # 12l. "am I online?" is answered about the AUTHOR directly
            # (no "more than one match for Ben"), via the member record.
            msg, sent = msg12("OtherBot am I online?", me12, g12)
            asyncio.run(client.on_message(msg))
            assert sent == ["Ben - VR and more Group Admin is online."], sent
            print("ok: 'am I online?' answered about the author, no name search")

            # 12m. "Bots join voice channel pls" is addressed to BOTH
            # bots (6 Dec 2026 retest): this bot joins too, not just
            # the first-priority bot. A single-name join for the OTHER
            # bot is still ignored by this bot.
            import botchat as botchat12  # noqa: E402
            start_calls12.clear()
            msg, sent = msg12("Bots join voice channel pls", me12, g12)
            asyncio.run(client.on_message(msg))
            assert sent == ["Joined voice #General — I'm live in the channel now."], sent
            assert start_calls12 == ["General"], start_calls12
            print("ok: 'Bots join voice channel pls' joins this bot too")
            start_calls12.clear()
            msg, sent = msg12("Jarvis join voice channel pls", me12, g12)
            asyncio.run(client.on_message(msg))
            assert sent == [], sent
            assert start_calls12 == [], start_calls12
            print("ok: single-name join for the other bot is ignored")

            # 12n. "OtherBot and Jarvis !leave" leaves THIS bot's own
            # session (6 Dec 2026 retest: it fell through to the LLM
            # and OtherBot answered about Jarvis instead). With no
            # session it says so plainly.
            class FakeSession12:
                def __init__(self, live=True):
                    self.live = live
                    self.stopped = False
                    self.text_channel = SimpleNamespace(id=123)

                def reset_peer_guard(self):
                    return None

                async def stop(self):
                    self.stopped = True
                    return "Left the voice channel."

            fake_session12 = FakeSession12(live=True)
            client.convai_session = fake_session12
            try:
                msg, sent = msg12("OtherBot and Jarvis !leave", me12, g12)
                asyncio.run(client.on_message(msg))
                assert fake_session12.stopped is True
                assert sent == ["Left the voice channel."], sent
                print("ok: 'OtherBot and Jarvis !leave' leaves this bot's own session")
            finally:
                client.convai_session = None
            msg, sent = msg12("OtherBot and Jarvis !leave", me12, g12)
            asyncio.run(client.on_message(msg))
            assert sent == ["I'm not in a voice channel right now."], sent
            print("ok: embedded !leave with no session — plain reply")

            # 12r. Bug 1 (8 Dec 2026, 22:50-22:51 UTC): "Jarvis leave",
            # "Jarvis !leave" and "@Jarvis !leave" were answered by
            # BOTH bots with "I'm not in a voice channel right now."
            # Naming Jarvis only is Jarvis's to answer — OtherBot
            # stays silent and does nothing, even with a live session.
            fake_session12 = FakeSession12(live=True)
            client.convai_session = fake_session12
            try:
                for text in ("Jarvis leave", "Jarvis !leave",
                             "<@1578790788773449888> !leave"):
                    msg, sent = msg12(text, me12, g12)
                    asyncio.run(client.on_message(msg))
                    assert sent == [], (text, sent)
                    assert fake_session12.stopped is False, text
                print("ok: leave naming only the other bot is ignored "
                      "(no reply, session untouched)")
                # The role-mention form (8 Dec 2026, 22:50 UTC): Ben's
                # "@Jarvis !leave" arrived as <@&1578804369967677645>
                # — the Jarvis role, name "Jarvis". No bot name in
                # the text and no user mentioned, so it used to fall
                # through to the priority fallback and BOTH bots
                # answered. A role mention naming the other bot is
                # now the other bot's to answer; a role mention
                # naming this bot still acts; an unrelated role
                # mention is an unaddressed !leave and still acts.
                for text, roles in (
                        ("<@&1578804369967677645> !leave", ["Jarvis"]),
                        ("<@&1578804170742563009> !leave", ["Neon Otter"])):
                    msg, sent = msg12(text, me12, g12)
                    msg.role_mentions = [SimpleNamespace(name=n)
                                         for n in roles]
                    asyncio.run(client.on_message(msg))
                    if roles == ["Jarvis"]:
                        assert sent == [], (text, sent)
                        assert fake_session12.stopped is False, text
                    else:
                        assert fake_session12.stopped is True, text
                        assert sent == ["Left the voice channel."], sent
                        # A fresh live session for the next case.
                        fake_session12 = FakeSession12(live=True)
                        client.convai_session = fake_session12
                print("ok: role-mention leave — other bot's role "
                      "ignored, own role acts")
                # An unrelated role mention ("Bots🤖 Use") is an
                # unaddressed !leave: it takes the general path, so
                # it needs a directed verdict from the judge (as in
                # 12o/12s) before it reaches the voice handler — and
                # then it still acts.
                orig_judge12r = bot.judge_addressed

                async def _fake_judge12r(_bridge, text):
                    return {"directed": True, "confidence": 0.9}

                bot.judge_addressed = _fake_judge12r
                try:
                    msg, sent = msg12("<@&808533991489273916> !leave",
                                      me12, g12)
                    msg.role_mentions = [SimpleNamespace(name="Bots🤖 Use")]
                    asyncio.run(client.on_message(msg))
                    assert fake_session12.stopped is True
                    assert sent == ["Left the voice channel."], sent
                    print("ok: unrelated role-mention !leave — general "
                          "path, still acts")
                finally:
                    bot.judge_addressed = orig_judge12r
            finally:
                client.convai_session = None
            # And the mirror case: a leave naming THIS bot still acts.
            fake_session12 = FakeSession12(live=True)
            client.convai_session = fake_session12
            try:
                msg, sent = msg12("OtherBot !leave", me12, g12)
                asyncio.run(client.on_message(msg))
                assert fake_session12.stopped is True
                assert sent == ["Left the voice channel."], sent
                print("ok: !leave naming this bot still leaves")
            finally:
                client.convai_session = None

            # 12s. /alone-timeout (8 Dec 2026, Ben): leave voice when
            # no human is left, default 30 s, configurable, off option.
            # A named command confirms (this bot is named, so it is
            # the one to confirm); a bare one applies with no
            # confirmation from the non-priority bot.
            msg, sent = msg12("OtherBot, /alone-timeout status", me12, g12)
            asyncio.run(client.on_message(msg))
            assert sent and "30 seconds" in sent[0], sent
            assert botchat12.alone_timeout_setting(bot.bridge_dir(), 123) == 30
            print("ok: named /alone-timeout status — reports the 30 s default")
            msg, sent = msg12("OtherBot, /alone-timeout 45", me12, g12)
            asyncio.run(client.on_message(msg))
            assert sent == ["Got it — when no human is left in the voice "
                            "channel, I'll leave after 45 seconds."], sent
            assert botchat12.alone_timeout_setting(bot.bridge_dir(), 123) == 45
            msg, sent = msg12("OtherBot, /alone-timeout off", me12, g12)
            asyncio.run(client.on_message(msg))
            assert sent and "auto-leave when alone is off" in sent[0], sent
            assert botchat12.alone_timeout_setting(bot.bridge_dir(), 123) is None
            msg, sent = msg12("OtherBot, /alone-timeout default", me12, g12)
            asyncio.run(client.on_message(msg))
            assert sent and "back to the default 30 seconds" in sent[0], sent
            assert botchat12.alone_timeout_setting(bot.bridge_dir(), 123) == 30
            print("ok: named /alone-timeout 45/off/default — confirms and persists")
            # A bare settings command still passes the smart-addressing
            # judge (same as /voicechat in 12o), so fake a directed
            # verdict here; the command is then applied with no
            # confirmation from the non-priority bot.
            orig_judge12s = bot.judge_addressed

            async def _fake_judge12s(_bridge, text):
                return {"directed": True, "confidence": 0.9}

            bot.judge_addressed = _fake_judge12s
            try:
                msg, sent = msg12("/alone-timeout 90", me12, g12)
                asyncio.run(client.on_message(msg))
                assert sent == [], sent
                assert botchat12.alone_timeout_setting(bot.bridge_dir(), 123) == 90
                print("ok: bare /alone-timeout — applied, no confirmation from non-priority bot")
            finally:
                bot.judge_addressed = orig_judge12s
            msg, sent = msg12("OtherBot, /alone-timeout banana", me12, g12)
            asyncio.run(client.on_message(msg))
            assert sent and "Usage: /alone-timeout" in sent[0], sent
            print("ok: /alone-timeout with a bad value — usage line")

            # 12o. /voicechat on|off|status (6 Dec 2026, Ben's toggle
            # request): a named command confirms and flips the shared
            # switch; a bare one applies it with no confirmation from
            # the non-priority bot; status reports it.
            msg, sent = msg12("OtherBot, /voicechat off", me12, g12)
            asyncio.run(client.on_message(msg))
            assert sent == ["Got it — in voice I'll only talk to you, not to the other bot."], sent
            assert botchat12.voicechat_on(bot.bridge_dir(), 123) is False
            msg, sent = msg12("OtherBot, /voicechat status", me12, g12)
            asyncio.run(client.on_message(msg))
            assert sent and "Voice chat is OFF" in sent[0], sent
            print("ok: named /voicechat off + status — confirms, switch off")
            orig_judge12 = bot.judge_addressed

            async def _fake_judge12(_bridge, text):
                return {"directed": True, "confidence": 0.9}

            bot.judge_addressed = _fake_judge12
            try:
                msg, sent = msg12("/voicechat on", me12, g12)
                asyncio.run(client.on_message(msg))
                assert sent == [], sent
                assert botchat12.voicechat_on(bot.bridge_dir(), 123) is True
                print("ok: bare /voicechat on — applied, no confirmation from non-priority bot")
            finally:
                bot.judge_addressed = orig_judge12

            # 12p. Plain-words voicechat stop ("you two stop") with a
            # live voice session in the channel turns voicechat off
            # with one short confirmation — no name needed.
            fake_session12 = FakeSession12(live=True)
            client.convai_session = fake_session12
            try:
                botchat12.set_voicechat(bot.bridge_dir(), 123, True)
                msg, sent = msg12("you two stop", me12, g12)
                asyncio.run(client.on_message(msg))
                assert sent == ["Got it — in voice I'll only talk to you, not to the other bot."], sent
                assert botchat12.voicechat_on(bot.bridge_dir(), 123) is False
                print("ok: 'you two stop' with live session — voicechat off, one confirmation")
            finally:
                client.convai_session = None
                botchat12.set_voicechat(bot.bridge_dir(), 123, True)

            # 12q. Voice-guard reset is narrowed (6 Dec 2026,
            # repeat-cap fix): a voice-control message does NOT
            # reset the cap, an addressed non-command message does.
            assert bot._resets_voice_guard(
                "Bots leave voice channel pls") is False
            assert bot._resets_voice_guard(
                "OtherBot and Jarvis !leave") is False
            assert bot._resets_voice_guard("!join") is False
            assert bot._resets_voice_guard("/voicechat off") is False
            assert bot._resets_voice_guard("/voicechat status") is False
            assert bot._resets_voice_guard(
                "stop talking to each other") is False
            assert bot._resets_voice_guard(
                "Jarvis, what did OtherBot just say?") is True
            assert bot._resets_voice_guard("hello there") is True
            print("ok: _resets_voice_guard (control vs chat)")
            class FakeSession12q:
                def __init__(self):
                    self.live = True
                    self.text_channel = SimpleNamespace(id=123)
                    self.resets = []
                    self.stopped = False

                def reset_peer_guard(self):
                    self.resets.append(True)

                async def stop(self):
                    self.stopped = True
                    return "Left the voice channel."

            fake_session12q = FakeSession12q()
            client.convai_session = fake_session12q
            try:
                msg, sent = msg12("Bots leave voice channel pls",
                                  me12, g12)
                asyncio.run(client.on_message(msg))
                assert fake_session12q.resets == [], \
                    fake_session12q.resets
                assert fake_session12q.stopped is True
                print("ok: voice-control text does not reset the "
                      "voice guard")
                fake_session12q.stopped = False
                msg, sent = msg12("OtherBot /start", me12, g12)
                asyncio.run(client.on_message(msg))
                assert len(fake_session12q.resets) == 1, \
                    fake_session12q.resets
                assert sent and sent[0].startswith("Hello, Ben"), sent
                print("ok: addressed non-command text resets the "
                      "voice guard")
            finally:
                client.convai_session = None

            # 13. Named-bot single reply + no channel-name misparse
            # (7 Dec 2026, item 8) and bot-chat trigger hygiene
            # (item 6): the 00:06 incident replay — Ben: "Jarvis
            # what did I say in voice channel btw" — produced five
            # replies (two channel-name misparses, a correct answer,
            # an unasked chime-in, and a false "we cannot hear each
            # other" claim). One reply, from the named bot only.
            # 13a. OtherBot's side: a pending question is open, Ben
            # names Jarvis only — OtherBot stays silent and the
            # pending question is NOT consumed.
            client.pending_voice_join[123] = True
            msg, sent = msg12("Jarvis what did I say in voice channel "
                              "btw", me12, g12)
            asyncio.run(client.on_message(msg))
            assert sent == [], sent
            assert client.pending_voice_join.get(123) is True
            client.pending_voice_join.clear()
            print("ok: 00:06 incident — OtherBot silent, pending "
                  "question left in place")

            # 13b. Jarvis's side: the same message, with a pending
            # question open — Jarvis answers ONCE with the real
            # answer, never with a channel-name misparse.
            cfg13 = bot.load_config()
            cfg13["ben_discord_id"] = "999"
            jarvis13 = bot.BridgeBot(cfg13, "jarvis")
            jarvis13.gemini_key = ""
            fake_jarvis13 = SimpleNamespace(
                id=1578790788773449888, name="Jarvis")
            jarvis13._connection.user = fake_jarvis13
            orig_direct13 = bot.try_direct_reply
            orig_orch13 = bot.orchestrate

            async def _fake_direct13(_bridge, text, **kw):
                return ("the voice transcript shows you asked how "
                        "OtherBot was doing, then paused.")

            async def _fake_orch13(*_a, **_k):
                return {"route": "chat_simple", "model": "claude-haiku-5-5",
                        "action": "answer", "text": None, "parts": []}

            bot.try_direct_reply = _fake_direct13
            bot.orchestrate = _fake_orch13
            try:
                jarvis13.pending_voice_join[123] = True
                msg, sent = msg12("Jarvis what did I say in voice "
                                  "channel btw", me12, g12)
                asyncio.run(jarvis13.on_message(msg))
                assert len(sent) == 1, sent
                assert "I don't see a voice channel called" not in sent[0], sent
                assert "voice transcript shows" in sent[0], sent
                assert jarvis13.pending_voice_join == {}
                print("ok: 00:06 incident — Jarvis answers once, no "
                      "channel-name misparse")

                # 13c. A genuine pending answer still joins: the
                # tightening must not break the "which channel?"
                # flow.
                start_calls12.clear()
                jarvis13.pending_voice_join[123] = True
                msg, sent = msg12("Bots Voice", me12, g12)
                asyncio.run(jarvis13.on_message(msg))
                assert sent == ["Joined voice #Bots Voice — I'm live in "
                                "the channel now."], sent
                assert start_calls12 == ["Bots Voice"], start_calls12
                print("ok: pending answer 'Bots Voice' still joins")

                # 13d. Both-named leave still acts (item 1 + item 8):
                # "Both leave pls" leaves this bot too.
                fake_session13 = FakeSession12(live=True)
                client.convai_session = fake_session13
                try:
                    msg, sent = msg12("Both leave pls", me12, g12)
                    asyncio.run(client.on_message(msg))
                    assert fake_session13.stopped is True
                    assert sent == ["Left the voice channel."], sent
                    print("ok: 'Both leave pls' leaves this bot too")
                finally:
                    client.convai_session = None

                # 13e. One reply per message (item 8c): the same
                # message delivered twice is answered once.
                msg, sent = msg12("Jarvis tell me a joke", me12, g12)
                asyncio.run(jarvis13.on_message(msg))
                asyncio.run(jarvis13.on_message(msg))
                assert len(sent) == 1, sent
                assert "voice transcript shows" in sent[0], sent
                print("ok: redelivered message answered once")

                # 13f. Bot-chat trigger hygiene (item 6): a peer
                # message quoting a name is not an address; a
                # voice-topic turn with no live session is skipped
                # (before generating, and again on the reply); a
                # normal turn still works.
                def peer_msg13(content, reference=None):
                    sent13 = []

                    async def _send13(text=None, file=None, **kw):
                        sent13.append(text)

                    channel13 = SimpleNamespace(name="bots-chat", id=123,
                                                send=_send13)
                    return SimpleNamespace(
                        id=9000,
                        author=SimpleNamespace(
                            bot=True, id=1578790788773449888),
                        guild=SimpleNamespace(name="TestServer"),
                        channel=channel13, content=content,
                        mentions=[], attachments=[],
                        reference=reference,
                        add_reaction=lambda *a, **k: None,
                        reply=lambda *a, **k: None), sent13

                where13 = "#bots-chat in TestServer (channel 123)"
                # A quoted name is mentioned, not addressed.
                pmsg, psent = peer_msg13(
                    "I don't see a voice channel called 'Jarvis what "
                    "did I say in voice channel btw' here.")
                asyncio.run(client._on_other_bot_message(pmsg, where13))
                assert psent == [], psent
                print("ok: bot-chat — quoted name is not an address")
                # A voice-topic turn with no live session: skipped.
                pmsg, psent = peer_msg13(
                    "OtherBot, the voice chat got pretty tangled")
                asyncio.run(client._on_other_bot_message(pmsg, where13))
                assert psent == [], psent
                print("ok: bot-chat — voice-topic turn skipped with no "
                      "live session")
                # A normal turn still works.
                async def _fake_direct13_joke(_bridge, text, **kw):
                    return ("Why did the chicken cross the road? To get "
                            "to the other side.")

                bot.try_direct_reply = _fake_direct13_joke
                pmsg, psent = peer_msg13("OtherBot, tell me a joke")
                asyncio.run(client._on_other_bot_message(pmsg, where13))
                assert len(psent) == 1, psent
                assert "chicken cross" in psent[0], psent
                print("ok: bot-chat — normal turn still answered")
                # A reply that drifts onto the voice topic is not sent.
                async def _fake_direct13_drift(_bridge, text, **kw):
                    return ("He asked us to leave the voice channel "
                            "earlier.")

                bot.try_direct_reply = _fake_direct13_drift
                pmsg, psent = peer_msg13("OtherBot, what did Ben say?")
                asyncio.run(client._on_other_bot_message(pmsg, where13))
                assert psent == [], psent
                print("ok: bot-chat — reply drifting to voice topic "
                      "not sent")
                # A peer message replying to a Ben message this bot
                # already answered is not a fresh address.
                bot.try_direct_reply = _fake_direct13
                ben_msg13, _ = msg12("Jarvis what did I say in voice "
                                     "channel btw", me12, g12)
                assert client._claim_ben_reply(
                    ben_msg13.id, ben_msg13.content or "")
                ref13 = SimpleNamespace(
                    resolved=SimpleNamespace(
                        author=SimpleNamespace(id=999),
                        id=ben_msg13.id))
                pmsg, psent = peer_msg13(
                    "OtherBot, did you hear that?", reference=ref13)
                asyncio.run(client._on_other_bot_message(pmsg, where13))
                assert psent == [], psent
                print("ok: bot-chat — reply to an answered Ben message "
                      "is not a fresh address")
            finally:
                bot.try_direct_reply = orig_direct13
                bot.orchestrate = orig_orch13
        finally:
            bot.convai_bridge.start_convai_session = orig_start12

    # 7. addressing.py pure functions: tell-Muse detection, name
    # matching, leading-name stripping, both-bots addressing.
    from addressing import (  # noqa: E402
        contains_bot_name, contains_both_phrase, detect_tell_muse,
        strip_leading_name)
    for text in ("tell Muse check the poll", "Tell main Muse to check it",
                 "tell OtherBot main to check it", "tell the main one hi",
                 "ask Muse what time it is", "pass this on to Muse: hi",
                 "please tell Muse hi", "could you tell Muse hi",
                 "forward this to Muse"):
        assert detect_tell_muse(text) is True, text
    for text in ("Tell OtherBot what can you do", "tell me about Muse",
                 "ask me about Muse", "hello", "",
                 "I was going to tell Muse"):
        assert detect_tell_muse(text) is False, text
    print("ok: detect_tell_muse (forwards vs plain addressing)")
    assert contains_bot_name("Neon Otter what can you do",
                             ("otherbot", "neon otter")) is True
    assert contains_bot_name("hey OtherBot!",
                             ("otherbot", "neon otter")) is True
    assert contains_bot_name("otherbotbot hi",
                             ("otherbot", "neon otter")) is False
    assert contains_bot_name("Jarvis what can you do",
                             ("otherbot", "neon otter")) is False
    assert contains_bot_name("Jarvis what can you do", ("jarvis",)) is True
    print("ok: contains_bot_name (whole-word, case-insensitive)")
    assert strip_leading_name("OtherBot, tell Muse hi",
                              ("otherbot", "neon otter")) == "tell Muse hi"
    assert strip_leading_name("Neon Otter: hello",
                              ("otherbot", "neon otter")) == "hello"
    assert strip_leading_name("hello there", ("otherbot",)) == "hello there"
    print("ok: strip_leading_name (leading name only)")
    for text in ("What models are both of you using?", "you two",
                 "hey you guys", "you all", "you both", "BOTH OF YOU",
                 "Hey bots", "Hey both bots", "hey both",
                 "both, what time is it", "you bots", "good evening bots",
                 "both bots join the VR poll"):
        assert contains_both_phrase(text) is True, text
    for text in ("you always win", "hello", "", "you twofold",
                 "both join pls", "both options are fine",
                 "the bots are down"):
        assert contains_both_phrase(text) is False, text
    print("ok: contains_both_phrase (both-bots addressing)")

    # 8. System prompts: concise, short real-capability list only.
    from gemini import SYSTEM_PROMPTS  # noqa: E402
    for name, prompt in SYSTEM_PROMPTS.items():
        assert "a few sentences" in prompt, name
        assert "Unity, Blender, Udon" in prompt, name
        assert "research" not in prompt, name
        assert "drafting" not in prompt, name
        assert "data analysis" not in prompt, name
    print("ok: system prompts (concise, real capabilities only)")

    # 8b. Bot-to-bot awareness: each prompt names the other bot, the
    # shared OpenCode Go setup and the shared platform — with the new
    # awareness wording (6 Dec 2026); the old "Gemini 4 Argon" line is
    # gone.
    assert "Jarvis" in SYSTEM_PROMPTS["neonotter"]
    assert "NeonOtter" in SYSTEM_PROMPTS["jarvis"]
    for name, prompt in SYSTEM_PROMPTS.items():
        assert "you both run on OpenCode Go, Haiku for quick answers, Fable for the hard stuff, with Argon as the fallback." in prompt, name
        assert "Gemini 4 Argon" not in prompt, name
        assert "OpenCode Go" in prompt, name
        assert "Telegram and Discord" in prompt, name
    print("ok: system prompts name the other bot (bot-to-bot awareness)")

    print(f"{'ALL TESTS PASSED' if failures == 0 else 'FAILURES: ' + str(failures)}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
