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
        bot.init_paths("jarvis")
        # Point the bridge files at the temp dir.
        bot.PATHS["inbox"] = Path(tmp) / "inbox-jarvis.md"
        bot.PATHS["outbox"] = Path(tmp) / "outbox-jarvis.md"
        bot.PATHS["state"] = Path(tmp) / "state-jarvis.json"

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
    print("ok: bot config loads (jarvis)")

    # 6. Server addressing rule (6 Dec 2026): in a server channel the bot
    # replies ONLY when addressed to IT — by name, @mention, or reply to
    # one of its own messages. Ben's unaddressed messages are ignored too.
    # Handlers are exercised with fake messages; GEMINI_API_KEY is unset in
    # this process, so direct replies are None and nothing goes to the net.
    with tempfile.TemporaryDirectory() as tmp:
        bot.init_paths("jarvis")
        bot.PATHS["inbox"] = Path(tmp) / "inbox-jarvis.md"
        bot.PATHS["outbox"] = Path(tmp) / "outbox-jarvis.md"
        bot.PATHS["state"] = Path(tmp) / "state-jarvis.json"
        cfg = bot.load_config()
        cfg["ben_discord_id"] = "999"
        client = bot.BridgeBot(cfg, "jarvis")
        client.gemini_key = ""  # relay-only: no network in tests
        # Fake the logged-in bot user so @mentions can be detected.
        fake_self = SimpleNamespace(id=12345)
        client._connection.user = fake_self

        def inbox_text():
            p = bot.PATHS["inbox"]
            return p.read_text() if p.exists() else ""

        def server_message(author_id, content, mentions=None, reference=None):
            sent = []
            reactions = []

            async def _send(text, _store=sent):
                _store.append(text)

            async def _react(emoji, _store=reactions):
                _store.append(emoji)

            channel = SimpleNamespace(name="general", id=123, send=_send)
            msg = SimpleNamespace(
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
        assert sent == ["Very good, sir — passing that on."]
        print("ok: DM from Ben without @mention -> processed")

        # 6f. Ben by name -> processed (leading name stripped).
        msg, _, _ = server_message(999, "Jarvis hello there")
        asyncio.run(client.on_message(msg))
        assert "hello there" in inbox_text()
        assert "Jarvis hello there" not in inbox_text()
        print("ok: server message from Ben by name -> processed (name stripped)")

        # 6g. Ben naming the OTHER bot -> ignored.
        before = inbox_text()
        msg, _, _ = server_message(999, "OtherBot hello there")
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
            assert sent == ["Very good, sir — passing that on."]
            print("ok: DM 'tell Muse ...' -> relayed, ack only (no generated reply)")

            # 6j. Server "Jarvis tell Muse ..." -> relayed, ack only.
            msg, sent, _ = server_message(999, "Jarvis tell Muse check the poll")
            asyncio.run(client.on_message(msg))
            assert "tell Muse check the poll" in inbox_text()
            assert sent == ["Very good, sir — passing that on."]
            print("ok: server 'Jarvis tell Muse ...' -> relayed, ack only")

            # 6k. Server "tell Muse ..." with no addressing -> ignored.
            before = inbox_text()
            msg, sent, _ = server_message(999, "tell Muse check the poll")
            asyncio.run(client.on_message(msg))
            assert inbox_text() == before and sent == []
            print("ok: server 'tell Muse ...' without addressing -> ignored")

            # 6l. "Tell Jarvis ..." with no muse/main is NOT a forward.
            msg, sent, _ = server_message(999, "Tell Jarvis what can you do")
            asyncio.run(client.on_message(msg))
            assert sent == ["hello back"]
            print("ok: server 'Tell Jarvis ...' (no muse/main) -> normal direct reply")

            # 6m. Server "both of you" -> processed (both-answer exception).
            msg, sent, _ = server_message(999, "What models are both of you using?")
            asyncio.run(client.on_message(msg))
            assert sent == ["hello back"]
            print("ok: server 'both of you ...' -> processed (both bots answer)")

            # 6n. Server naming BOTH bots -> processed.
            msg, sent, _ = server_message(999, "Jarvis and OtherBot, what models are you using?")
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
                    author=SimpleNamespace(bot=False, id=999, voice=None),
                    guild=None, channel=channel, content=content,
                    mentions=[], attachments=[], reference=None,
                    add_reaction=_react, reply=_reply,
                )
                return msg, sent, edits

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
            assert sent == ["Very good, sir — passing that on."]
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
            assert sent == ["Very good, sir — passing that on."]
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
            msg, sent, _ = server9("Jarvis hello there")
            asyncio.run(client.on_message(msg))
            assert sent == ["direct answer"]
            assert direct_calls == [("hello there", CHEAP_MODEL, True)]
            print("ok: server addressed by name, chat_simple -> direct reply")

            # 9n. Server naming the other bot -> ignored entirely.
            before = inbox_text()
            msg, sent, _ = server9("OtherBot hello there")
            asyncio.run(client.on_message(msg))
            assert inbox_text() == before and sent == []
            print("ok: server naming the other bot -> ignored")
        finally:
            bot.try_direct_reply = orig_direct9
            bot.orchestrate = orig_orch9

    # 7. addressing.py pure functions: tell-Muse detection, name
    # matching, leading-name stripping, both-bots addressing.
    from addressing import (  # noqa: E402
        contains_bot_name, contains_both_phrase, detect_tell_muse,
        strip_leading_name)
    for text in ("tell Muse check the poll", "Tell main Muse to check it",
                 "tell Jarvis main to check it", "tell the main one hi",
                 "ask Muse what time it is", "pass this on to Muse: hi",
                 "please tell Muse hi", "could you tell Muse hi",
                 "forward this to Muse"):
        assert detect_tell_muse(text) is True, text
    for text in ("Tell Jarvis what can you do", "tell me about Muse",
                 "ask me about Muse", "hello", "",
                 "I was going to tell Muse"):
        assert detect_tell_muse(text) is False, text
    print("ok: detect_tell_muse (forwards vs plain addressing)")
    assert contains_bot_name("Jarvis what can you do", ("jarvis",)) is True
    assert contains_bot_name("hey Jarvis!", ("jarvis",)) is True
    assert contains_bot_name("jarvisbot hi", ("jarvis",)) is False
    assert contains_bot_name("OtherBot what can you do", ("jarvis",)) is False
    assert contains_bot_name("OtherBot what can you do", ("otherbot",)) is True
    print("ok: contains_bot_name (whole-word, case-insensitive)")
    assert strip_leading_name("Jarvis, tell Muse hi",
                              ("jarvis",)) == "tell Muse hi"
    assert strip_leading_name("Jarvis: hello", ("jarvis",)) == "hello"
    assert strip_leading_name("hello there", ("jarvis",)) == "hello there"
    print("ok: strip_leading_name (leading name only)")
    for text in ("What models are both of you using?", "you two",
                 "hey you guys", "you all", "you both", "BOTH OF YOU"):
        assert contains_both_phrase(text) is True, text
    for text in ("you always win", "hello", "", "you twofold"):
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
    # shared model and the shared platform.
    assert "NeonOtter" in SYSTEM_PROMPTS["jarvis"]
    for name, prompt in SYSTEM_PROMPTS.items():
        assert "Gemini 4 Argon" in prompt, name
        assert "OpenCode Go" in prompt, name
        assert "Telegram and Discord" in prompt, name
    print("ok: system prompts name the other bot (bot-to-bot awareness)")

    print(f"{'ALL TESTS PASSED' if failures == 0 else 'FAILURES: ' + str(failures)}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

