#!/usr/bin/env python3
"""Offline tests for Discord phase 2 (media + voice-channel speak).

Everything is mocked: fake messages/attachments/voice clients, stubbed
media functions, no network, no Discord connection.
Run: .venv/bin/python test_media_phase2.py
"""

import asyncio
import io
import json
import os
import sys
import tempfile
import urllib.error
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bot  # noqa: E402
import media  # noqa: E402

BEN_ID = "12345"
BOT_ID = "999"


class FakeAuthor:
    def __init__(self, user_id=BEN_ID, name="Ben", voice=None):
        self.id = int(user_id)
        self.name = name
        self.bot = False
        self.voice = voice

    def __str__(self):
        return self.name


class FakeBotUser:
    id = int(BOT_ID)


class FakeChannel:
    def __init__(self, name="general", channel_id=111):
        self.name = name
        self.id = channel_id
        self.sent = []  # list of (text, file)

    async def send(self, text=None, **kwargs):
        self.sent.append((text, kwargs.get("file")))
        return None


class FakeGuild:
    name = "Test Server"


class FakeVoiceState:
    def __init__(self, channel=None):
        self.channel = channel


class FakeVoiceClient:
    def __init__(self, channel=None):
        self.channel = channel
        self._connected = True
        self.played = []
        self.disconnected = False

    def is_connected(self):
        return self._connected

    def is_playing(self):
        return False

    def play(self, source, after=None):
        self.played.append(source)
        if after is not None:
            after(None)

    def stop(self):
        pass

    async def disconnect(self):
        self._connected = False
        self.disconnected = True

    async def move_to(self, channel):
        self.channel = channel


class FakeVoiceChannel:
    def __init__(self, name="voice-room"):
        self.name = name
        self.client = FakeVoiceClient(channel=self)

    async def connect(self, **kwargs):
        # Real discord.py connect() takes kwargs (e.g. cls=VoiceRecvClient).
        return self.client


class FakeAttachment:
    def __init__(self, filename, content_type, data, size=None):
        self.filename = filename
        self.content_type = content_type
        self._data = data
        self.size = len(data) if size is None else size

    async def read(self):
        return self._data


class FakeMessage:
    _next_id = 1000

    def __init__(self, author, content="", guild=None, mentions=None,
                 attachments=None, channel=None, msg_id=None):
        self.author = author
        self.content = content
        self.guild = guild
        self.mentions = mentions or []
        self.attachments = attachments or []
        self.channel = channel or FakeChannel()
        self.reactions = []
        if msg_id is None:
            FakeMessage._next_id += 1
            msg_id = FakeMessage._next_id
        self.id = msg_id

    async def add_reaction(self, emoji):
        self.reactions.append(emoji)


def make_bot(tmp, bot_name="otherbot"):
    bot.init_paths(bot_name)
    bot.PATHS["inbox"] = Path(tmp) / f"inbox-{bot_name}.md"
    bot.PATHS["outbox"] = Path(tmp) / f"outbox-{bot_name}.md"
    bot.PATHS["state"] = Path(tmp) / f"state-{bot_name}.json"
    cfg = bot.load_config()
    cfg["ben_discord_id"] = BEN_ID
    b = bot.BridgeBot(cfg, bot_name)
    b._connection.user = FakeBotUser()
    return b


def inbox_text(tmp):
    p = Path(tmp) / "inbox-otherbot.md"
    return p.read_text() if p.exists() else ""


async def run_tests():
    failures = []

    def check(name, cond, extra=""):
        print(("ok: " if cond else "FAIL: ") + name + (f" ({extra})" if extra and not cond else ""))
        if not cond:
            failures.append(name)

    with tempfile.TemporaryDirectory() as tmp:
        # --- 1. Voice note -> STT -> direct reply (and speak if joined) ---
        b = make_bot(tmp)
        b.gemini_key = "fake-key"
        orig_direct = bot.try_direct_reply

        async def fake_direct(bridge, text, **_kw):
            assert "[voice] hello bot" in text, text
            return "Hi Ben, heard you."
        bot.try_direct_reply = fake_direct
        orig_stt = media.stt_text
        media.stt_text = lambda data, mime="audio/ogg": "hello bot"
        orig_tts = media.tts_bytes
        media.tts_bytes = lambda text, voice_id, model_id="eleven_turbo_v2_5": b"FAKEMP3"
        msg = FakeMessage(FakeAuthor(), content="",
                          attachments=[FakeAttachment("voice.ogg", "audio/ogg", b"FAKEOGG")])
        await b.on_message(msg)
        check("voice note transcribed into inbox", "[voice] hello bot" in inbox_text(tmp))
        check("direct reply sent as text", msg.channel.sent and msg.channel.sent[0][0] == "Hi Ben, heard you.")
        check("direct reply appended to inbox", "Hi Ben, heard you." in inbox_text(tmp))
        check("voice note: voice reply file sent too",
              any(f is not None and f.filename == "voice.mp3" for _, f in msg.channel.sent))
        media.stt_text = orig_stt
        media.tts_bytes = orig_tts
        bot.try_direct_reply = orig_direct

        # --- 1b. /voice forces a voice reply (voice note + text) ---
        b = make_bot(tmp)
        b.gemini_key = "fake-key"

        async def fake_direct_plain(bridge, text, **_kw):
            return "A joke for you, sir."
        bot.try_direct_reply = fake_direct_plain
        orig_tts = media.tts_bytes
        media.tts_bytes = lambda text, voice_id, model_id="eleven_turbo_v2_5": b"FAKEMP3"
        msg = FakeMessage(FakeAuthor(), content="/voice tell me a joke")
        await b.on_message(msg)
        check("/voice: text reply sent", msg.channel.sent and msg.channel.sent[0][0] == "A joke for you, sir.")
        check("/voice: voice file sent too",
              any(f is not None and f.filename == "voice.mp3" for _, f in msg.channel.sent))
        bot.try_direct_reply = orig_direct
        media.tts_bytes = orig_tts

        # --- 1c. /voice with no message: plain prompt, no voice file ---
        b = make_bot(tmp)
        b.gemini_key = "fake-key"
        msg = FakeMessage(FakeAuthor(), content="/voice")
        await b.on_message(msg)
        check("/voice empty: prompt sent", msg.channel.sent and "What should I say?" in msg.channel.sent[0][0])
        check("/voice empty: no voice file",
              not any(f is not None for _, f in msg.channel.sent))

        # --- 1d. Typed message: text only, no voice file ---
        b = make_bot(tmp)
        b.gemini_key = "fake-key"
        bot.try_direct_reply = fake_direct_plain
        orig_tts = media.tts_bytes
        media.tts_bytes = lambda text, voice_id, model_id="eleven_turbo_v2_5": b"FAKEMP3"
        msg = FakeMessage(FakeAuthor(), content="hello there")
        await b.on_message(msg)
        check("typed: text reply sent", msg.channel.sent and msg.channel.sent[0][0] == "A joke for you, sir.")
        check("typed: no voice file",
              not any(f is not None for _, f in msg.channel.sent))
        bot.try_direct_reply = orig_direct
        media.tts_bytes = orig_tts

        # --- 2. Fallback (no Gemini key): voice note still relayed, ack sent ---
        b = make_bot(tmp)
        b.gemini_key = ""
        media.stt_text = lambda data, mime="audio/ogg": "fallback test"
        msg = FakeMessage(FakeAuthor(), content="",
                          attachments=[FakeAttachment("voice.ogg", "audio/ogg", b"FAKEOGG")])
        await b.on_message(msg)
        check("fallback: voice note in inbox", "[voice] fallback test" in inbox_text(tmp))
        check("fallback: DM ack sent", msg.channel.sent and "passing that on" in msg.channel.sent[0][0])
        media.stt_text = orig_stt

        # --- 3. Photo with no key: plain message saying what is missing ---
        b = make_bot(tmp)
        b.gemini_key = ""
        msg = FakeMessage(FakeAuthor(), content="",
                          attachments=[FakeAttachment("pic.png", "image/png", b"FAKEPNG")])
        await b.on_message(msg)
        check("no-key photo: plain missing-key message",
              msg.channel.sent and "no LLM API key" in msg.channel.sent[0][0])
        check("no-key photo: incoming message still in inbox",
              "pic.png" in inbox_text(tmp) or "[photo]" in inbox_text(tmp))

        # --- 4. STT failure: plain message saying transcription failed ---
        b = make_bot(tmp)
        b.gemini_key = "fake-key"
        media.stt_text = lambda data, mime="audio/ogg": None
        msg = FakeMessage(FakeAuthor(), content="",
                          attachments=[FakeAttachment("voice.ogg", "audio/ogg", b"FAKEOGG")])
        await b.on_message(msg)
        check("STT failure: plain message",
              msg.channel.sent and "couldn't transcribe" in msg.channel.sent[0][0])
        media.stt_text = orig_stt

        # --- 5. Image generation failure: NEVER a billing message ---
        # 6 Dec 2026: a billing error is never surfaced for image
        # generation — the free Pollinations path exists, so a failure
        # is a generic "try again" answer.
        b = make_bot(tmp)
        b.gemini_key = "fake-key"
        orig_gen = media.gemini_generate_image
        orig_poll = media.pollinations_generate_image
        media.gemini_generate_image = lambda key, prompt, model="gemini-nano-banana-2.1": None
        media.pollinations_generate_image = lambda *a, **k: None
        media.last_error = "billing: needs billing enabled"
        msg = FakeMessage(FakeAuthor(), content="/image a dark navy cyber-otter")
        await b.on_message(msg)
        check("image failure: no billing message",
              msg.channel.sent and "billing" not in msg.channel.sent[0][0].lower())
        check("image failure: request in inbox", "/image a dark navy cyber-otter" in inbox_text(tmp))
        media.gemini_generate_image = orig_gen
        media.pollinations_generate_image = orig_poll
        media.last_error = None

        # --- 5b. Image generation, Pollinations rate limit: busy reply,
        # no Gemini fallback ---
        b = make_bot(tmp)
        b.gemini_key = "fake-key"
        gen_calls = []
        media.gemini_generate_image = lambda *a, **k: gen_calls.append(a) or None

        def _poll_limited(*a, **k):
            media.last_error = ("Pollinations rate limit (free tier, one request "
                                "at a time) — try again in 45")
            return None

        media.pollinations_generate_image = _poll_limited
        msg = FakeMessage(FakeAuthor(), content="draw me a cat")
        await b.on_message(msg)
        check("rate limit: busy reply",
              msg.channel.sent and "busy" in msg.channel.sent[0][0].lower())
        check("rate limit: no billing text",
              msg.channel.sent and "billing" not in msg.channel.sent[0][0].lower())
        check("rate limit: Gemini not called", not gen_calls)
        media.gemini_generate_image = orig_gen
        media.pollinations_generate_image = orig_poll
        media.last_error = None

        # --- 5c. Image generation, Pollinations 503: busy reply, no
        # Gemini fallback (6 Dec 15:42 live failure: a 503 fell through
        # to Gemini, which 402d, and no image came back) ---
        b = make_bot(tmp)
        b.gemini_key = "fake-key"
        gen_calls = []
        media.gemini_generate_image = lambda *a, **k: gen_calls.append(a) or None

        def _poll_503(*a, **k):
            media.last_error = ("Pollinations rate limit (503 service unavailable, "
                                "Classic API at its limit) — try again in 10")
            return None

        media.pollinations_generate_image = _poll_503
        msg = FakeMessage(FakeAuthor(), content="draw me a cat")
        await b.on_message(msg)
        check("503: busy reply",
              msg.channel.sent and "busy" in msg.channel.sent[0][0].lower())
        check("503: no billing text",
              msg.channel.sent and "billing" not in msg.channel.sent[0][0].lower())
        check("503: Gemini not called", not gen_calls)
        media.gemini_generate_image = orig_gen
        media.pollinations_generate_image = orig_poll
        media.last_error = None

        # --- 6. Image generation success via Gemini fallback: file sent, inbox noted ---
        # The inbox [image] block records the BUILT prompt ("cat"),
        # not the raw request — the raw text is relayed separately.
        b = make_bot(tmp)
        b.gemini_key = "fake-key"
        media.pollinations_generate_image = lambda *a, **k: None
        media.gemini_generate_image = lambda key, prompt, model="gemini-nano-banana-2.1": b"\x89PNGFAKE"
        msg = FakeMessage(FakeAuthor(), content="draw me a cat")
        await b.on_message(msg)
        check("image success: file attachment sent",
              msg.channel.sent and msg.channel.sent[0][1] is not None
              and msg.channel.sent[0][1].filename == "image.jpg")
        check("image success: inbox notes built prompt", "[image] cat" in inbox_text(tmp))
        media.gemini_generate_image = orig_gen
        media.pollinations_generate_image = orig_poll

        # --- 6e. Image generation: free Pollinations tier tried first, Gemini not called ---
        b = make_bot(tmp)
        b.gemini_key = "fake-key"
        poll_calls = []
        gen_calls = []

        def fake_poll(*a, **k):
            poll_calls.append(a)
            return b"\xff\xd8\xffJPEGFAKE"

        def fake_gen(*a, **k):
            gen_calls.append(a)
            return b"\x89PNGFAKE"
        media.pollinations_generate_image = fake_poll
        media.gemini_generate_image = fake_gen
        msg = FakeMessage(FakeAuthor(), content="draw me a cat")
        await b.on_message(msg)
        check("pollinations-first: free tier file sent",
              msg.channel.sent and msg.channel.sent[0][1] is not None
              and msg.channel.sent[0][1].filename == "image.jpg")
        check("pollinations-first: Gemini not called", not gen_calls)
        check("pollinations-first: inbox notes free tier", "Pollinations (free tier)" in inbox_text(tmp))
        media.gemini_generate_image = orig_gen
        media.pollinations_generate_image = orig_poll

        # --- 6f. Image triggers: "generate a pic" and "generate a picture" both work ---
        b = make_bot(tmp)
        b.gemini_key = "fake-key"
        media.pollinations_generate_image = lambda *a, **k: b"\xff\xd8\xffJPEGFAKE"
        msg = FakeMessage(FakeAuthor(), content="generate a pic of a cat")
        await b.on_message(msg)
        check("pic trigger: file sent",
              msg.channel.sent and msg.channel.sent[0][1] is not None
              and msg.channel.sent[0][1].filename == "image.jpg")
        check("pic trigger: inbox notes built prompt", "[image] cat" in inbox_text(tmp))
        msg = FakeMessage(FakeAuthor(), content="generate a picture of a dog")
        await b.on_message(msg)
        check("picture trigger: file sent",
              msg.channel.sent and msg.channel.sent[0][1] is not None
              and msg.channel.sent[0][1].filename == "image.jpg")
        check("picture trigger: inbox notes built prompt", "[image] dog" in inbox_text(tmp))
        media.pollinations_generate_image = orig_poll

        # --- 6b. Image generation with no key: free Pollinations tier ---
        b = make_bot(tmp)
        b.gemini_key = ""
        media.pollinations_generate_image = lambda *a, **k: b"\xff\xd8\xffJPEGFAKE"
        msg = FakeMessage(FakeAuthor(), content="draw me a cat")
        await b.on_message(msg)
        check("no-key image: free tier file sent",
              msg.channel.sent and msg.channel.sent[0][1] is not None
              and msg.channel.sent[0][1].filename == "image.jpg")
        media.pollinations_generate_image = orig_poll

        # --- 6c. Search: live results -> direct-LLM answer + sources ---
        b = make_bot(tmp)
        b.gemini_key = "fake-key"
        import search as search_mod
        orig_search = search_mod.web_search
        search_mod.web_search = lambda q, max_results=5: [
            {"title": "Green Hell VR - CO-OP Mode Coming to PCVR on December 10!",
             "url": "https://store.steampowered.com/news/app/1782330/view/699908403098552955",
             "snippet": "Mark your calendars for December 10!"}]

        async def fake_direct_reply(bridge, text, **_kw):
            # Mirror the real try_direct_reply: the search handler
            # passes the sources as `suffix`, appended to the answer.
            return ("Co-op lands on Steam on 10 December."
                    + (_kw.get("suffix") or ""))
        orig_direct_reply = bot.try_direct_reply
        bot.try_direct_reply = fake_direct_reply
        msg = FakeMessage(FakeAuthor(), content="/search when does Green Hell VR co-op come to Steam?")
        await b.on_message(msg)
        check("search: direct-LLM answer sent with sources",
              msg.channel.sent and "10 December" in msg.channel.sent[0][0]
              and "store.steampowered.com" in msg.channel.sent[0][0])
        search_mod.web_search = orig_search
        bot.try_direct_reply = orig_direct_reply

        # --- 6d. Video: free tier file sent ---
        # The handler calls media.generate_video (Agnes first, Pollinations
        # fallback), so stub that wrapper — not the Pollinations function
        # underneath it.
        b = make_bot(tmp)
        b.gemini_key = "fake-key"
        orig_vid = media.generate_video
        media.generate_video = lambda *a, **k: b"\x00\x00\x00\x18ftypisomFAKEMP4"
        msg = FakeMessage(FakeAuthor(), content="/video a dark navy cyber-otter waving")
        await b.on_message(msg)
        check("video: file attachment sent",
              any(f is not None and f.filename == "video.mp4" for _, f in msg.channel.sent))
        # scrub-protect-start
        check("video: inbox notes built prompt",
              "[video] NeonOtter, a dark navy cyber-otter, dark navy waving" in inbox_text(tmp))
        # scrub-protect-end
        media.generate_video = orig_vid

        # --- 7. !join / !leave with a fake voice channel. In a server
        # channel these need addressing too (6 Dec 2026 rule): "OtherBot
        # !join" works, bare "!join" is ignored (see 7b below).
        b = make_bot(tmp)
        vc_channel = FakeVoiceChannel()
        author = FakeAuthor(voice=FakeVoiceState(channel=vc_channel))
        msg = FakeMessage(author, content="OtherBot !join", guild=FakeGuild())
        await b.on_message(msg)
        check("!join connects", b._voice_client is vc_channel.client)
        check("!join confirms in channel",
              msg.channel.sent and "Joined voice-room" in msg.channel.sent[0][0])
        msg2 = FakeMessage(author, content="OtherBot !leave", guild=FakeGuild())
        await b.on_message(msg2)
        check("!leave disconnects", vc_channel.client.disconnected and b._voice_client is None)

        # --- 7b. Bare "!join" in a server channel is ignored now.
        b = make_bot(tmp)
        vc_channel = FakeVoiceChannel()
        author = FakeAuthor(voice=FakeVoiceState(channel=vc_channel))
        msg = FakeMessage(author, content="!join", guild=FakeGuild())
        await b.on_message(msg)
        check("bare !join in server ignored", b._voice_client is None
              and not msg.channel.sent)

        # --- 8. !join when Ben is not in a voice channel ---
        b = make_bot(tmp)
        msg = FakeMessage(FakeAuthor(voice=FakeVoiceState(channel=None)),
                          content="OtherBot !join", guild=FakeGuild())
        await b.on_message(msg)
        check("!join with no channel: plain message",
              msg.channel.sent and "not in a voice channel" in msg.channel.sent[0][0])
        check("!join with no channel: not connected", b._voice_client is None)

        # --- 9. Non-Ben user ignored (even with !join) ---
        b = make_bot(tmp)
        before = inbox_text(tmp)
        msg = FakeMessage(FakeAuthor(user_id="777", name="SomeoneElse"),
                          content="!join", guild=FakeGuild())
        await b.on_message(msg)
        check("non-Ben ignored", inbox_text(tmp) == before and not msg.channel.sent
              and b._voice_client is None)

        # --- 10. Photo described via vision, then direct reply ---
        b = make_bot(tmp)
        b.gemini_key = "fake-key"
        orig_desc = media.gemini_describe_image
        media.gemini_describe_image = lambda *a, **k: "a tabby cat on a sofa"
        seen = {}

        async def fake_direct2(bridge, text, **_kw):
            seen["text"] = text
            return "Cute cat."
        bot.try_direct_reply = fake_direct2
        msg = FakeMessage(FakeAuthor(), content="look at this",
                          attachments=[FakeAttachment("cat.jpg", "image/jpeg", b"FAKEJPG")])
        await b.on_message(msg)
        check("photo described into inbox", "[photo] a tabby cat on a sofa" in inbox_text(tmp))
        check("photo description passed to LLM", "[photo] a tabby cat on a sofa" in seen.get("text", ""))
        check("photo reply sent", msg.channel.sent and msg.channel.sent[0][0] == "Cute cat.")
        media.gemini_describe_image = orig_desc
        bot.try_direct_reply = orig_direct

        # --- 11. Speak: TTS bytes played into the joined voice channel ---
        b = make_bot(tmp)
        vc = FakeVoiceClient()
        b._voice_client = vc
        orig_tts = media.tts_bytes
        media.tts_bytes = lambda text, voice_id, model_id="eleven_turbo_v2_5": b"FAKEMP3"
        import glob
        before = set(glob.glob(str(Path(tempfile.gettempdir()) / "tmp*.mp3")))
        await b._speak_reply("Hello from the voice channel.")
        check("speak: audio played", len(vc.played) == 1)
        after = set(glob.glob(str(Path(tempfile.gettempdir()) / "tmp*.mp3")))
        check("speak: temp file cleaned up", after == before,
              f"new mp3s left in /tmp: {sorted(after - before)}")
        media.tts_bytes = orig_tts

        # --- 12. Oversize attachment skipped, plainly noted ---
        b = make_bot(tmp)
        b.gemini_key = "fake-key"
        msg = FakeMessage(FakeAuthor(), content="",
                          attachments=[FakeAttachment("big.ogg", "audio/ogg", b"x", size=6 * 1024 * 1024)])
        await b.on_message(msg)
        check("oversize attachment: skipped with cap note",
              msg.channel.sent and "5 MB cap" in msg.channel.sent[0][0])

        # --- 12b. Media fix (6 Dec 2026): the exact failing messages.
        # "Image and video generation pls" used to fall through to
        # Haiku chat; now the bot asks for a prompt, remembers the
        # pending "both" request, and "whatever you want" invents a
        # prompt and generates one image AND one video.
        import botchat
        import orchestrator
        b = make_bot(tmp)
        b.gemini_key = "fake-key"
        media.pollinations_generate_image = lambda *a, **k: b"\xff\xd8\xffJPEGFAKE"
        media.gemini_generate_image = lambda *a, **k: b"\x89PNGFAKE"
        media.generate_video = lambda *a, **k: b"\x00\x00\x00\x18ftypisomFAKEMP4"
        orig_orch = bot.orchestrate
        orig_direct_reply = bot.try_direct_reply

        async def _fake_orch(*a, **k):
            return {"action": "answer", "route": "chat_simple",
                    "model": "claude-haiku-5-5", "via": "fast_path"}

        async def _never_reached(bridge, text, **_kw):
            return "This should never be reached."

        bot.orchestrate = _fake_orch
        bot.try_direct_reply = _never_reached
        try:
            msg = FakeMessage(FakeAuthor(), content="OtherBot, image and video generation pls",
                              guild=FakeGuild())
            await b.on_message(msg)
            check("media 'Image and video generation pls' -> asks for a description, no chat",
                  msg.channel.sent and "description" in (msg.channel.sent[0][0] or "").lower()
                  and "This should never be reached" not in (msg.channel.sent[0][0] or ""))
            pending = botchat.pending_media(bot.bridge_dir(), msg.channel.id)
            check("media pending 'both' remembered",
                  pending is not None and pending["kind"] == "both", str(pending))
            msg2 = FakeMessage(FakeAuthor(), content="OtherBot, whatever you want, random even",
                               guild=FakeGuild(), channel=msg.channel)
            await b.on_message(msg2)
            files = [f.filename for _, f in msg2.channel.sent if f is not None]
            check("media pending 'both' + 'whatever you want' -> 1 image + 1 video",
                  "image.jpg" in files and "video.mp4" in files, str(files))
            check("media pending cleared after generation",
                  botchat.pending_media(bot.bridge_dir(), msg.channel.id) is None)
        finally:
            bot.orchestrate = orig_orch
            bot.try_direct_reply = orig_direct_reply
            media.pollinations_generate_image = orig_poll
            media.gemini_generate_image = orig_gen
            media.generate_video = orig_vid

        # --- 12c. Bare /image then a prompt; random image; video
        # prompt; capability question (no generation); cancel.
        b = make_bot(tmp)
        b.gemini_key = "fake-key"
        media.pollinations_generate_image = lambda *a, **k: b"\xff\xd8\xffJPEGFAKE"
        media.gemini_generate_image = lambda *a, **k: b"\x89PNGFAKE"
        media.generate_video = lambda *a, **k: b"\x00\x00\x00\x18ftypisomFAKEMP4"
        bot.orchestrate = _fake_orch

        async def _canned_yes(bridge, text, **_kw):
            return "Yes, I can generate images and short videos — just ask!"
        bot.try_direct_reply = _canned_yes
        try:
            msg = FakeMessage(FakeAuthor(), content="/image")
            await b.on_message(msg)
            check("media bare /image -> asks for a description",
                  msg.channel.sent and "description" in (msg.channel.sent[0][0] or "").lower())
            pending = botchat.pending_media(bot.bridge_dir(), msg.channel.id)
            check("media pending 'image' remembered",
                  pending is not None and pending["kind"] == "image", str(pending))
            msg2 = FakeMessage(FakeAuthor(), content="a cyber-otter on the beach",
                               channel=msg.channel)
            await b.on_message(msg2)
            check("media bare /image + prompt -> image file sent",
                  any(f is not None and f.filename == "image.jpg" for _, f in msg2.channel.sent))
            check("media pending cleared after prompt generation",
                  botchat.pending_media(bot.bridge_dir(), msg.channel.id) is None)

            msg3 = FakeMessage(FakeAuthor(), content="generate a random image")
            await b.on_message(msg3)
            check("media 'generate a random image' -> image file sent",
                  any(f is not None and f.filename == "image.jpg" for _, f in msg3.channel.sent))
            check("media random image used an invented prompt",
                  any(p in inbox_text(tmp) for p in orchestrator.INVENTED_MEDIA_PROMPTS))

            msg4 = FakeMessage(FakeAuthor(), content="make me a video of a cyber-otter surfing")
            await b.on_message(msg4)
            check("media 'make me a video of a cyber-otter surfing' -> video file sent",
                  any(f is not None and f.filename == "video.mp4" for _, f in msg4.channel.sent))

            msg5 = FakeMessage(FakeAuthor(), content="can you generate images?")
            await b.on_message(msg5)
            check("media capability question -> brief chat answer, no file",
                  msg5.channel.sent and "Yes" in (msg5.channel.sent[0][0] or "")
                  and all(f is None for _, f in msg5.channel.sent))

            msg6 = FakeMessage(FakeAuthor(), content="/image")
            await b.on_message(msg6)
            check("media pending set again for cancel test",
                  botchat.pending_media(bot.bridge_dir(), msg6.channel.id) is not None)
            msg7 = FakeMessage(FakeAuthor(), content="never mind", channel=msg6.channel)
            await b.on_message(msg7)
            check("media cancel 'never mind' -> pending cleared, no file",
                  botchat.pending_media(bot.bridge_dir(), msg6.channel.id) is None
                  and all(f is None for _, f in msg7.channel.sent))
        finally:
            bot.orchestrate = orig_orch
            bot.try_direct_reply = orig_direct_reply
            media.pollinations_generate_image = orig_poll
            media.gemini_generate_image = orig_gen
            media.generate_video = orig_vid

    # --- 13. media.py pure bits: billing detection + parsers (no network) ---
    orig_urlopen = media.urllib.request.urlopen

    def billing_urlopen(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 400, "Bad Request", {},
                                     io.BytesIO(b'{"error": {"message": "billing account not enabled"}}'))

    media.urllib.request.urlopen = billing_urlopen
    result = media.gemini_generate_image("fake-key", "a cat")
    check("media: billing error -> None + last_error",
          result is None and (media.last_error or "").startswith("billing:"),
          str(media.last_error))
    media.urllib.request.urlopen = orig_urlopen
    check("media: image parser extracts inlineData",
          media._parse_image({"candidates": [{"content": {"parts": [
              {"text": "here"}, {"inlineData": {"data": "aGVsbG8="}}
          ]}}]}) == b"hello")
    check("media: text parser joins parts",
          media._parse_text({"candidates": [{"content": {"parts": [
              {"text": "Hello "}, {"text": "there"}]}}]}) == "Hello there")
    check("media: VOICE_IDS — OtherBot is Chris, Jarvis keeps the old voice",
          media.VOICE_IDS["otherbot"] == "iP95p4xoKVk53GoZ742B"
          and media.VOICE_IDS["jarvis"] == "wDsJlOXPqcvIUKdLXjDs"
          and media.VOICE_IDS["otherbot"] != media.VOICE_IDS["jarvis"])
    body, ctype = media._multipart_body({"model_id": "scribe_v2"}, "file",
                                        "audio.ogg", "audio/ogg", b"ABC")
    check("media: multipart body well-formed",
          b"scribe_v2" in body and b"ABC" in body and ctype.startswith("multipart/form-data"))

    # --- ElevenLabs auth (6 Dec 2026): env key first (the GCP path —
    # the VM has no surrogate mechanism), surrogate as fallback, and
    # the surrogate import never breaks the env-key path.
    saved_key = os.environ.get("ELEVENLABS_API_KEY")
    os.environ["ELEVENLABS_API_KEY"] = "test-key-123"
    try:
        req = media._elevenlabs_request(
            "https://api.elevenlabs.io/v1/text-to-speech/abc",
            b"{}", "application/json")
        check("elevenlabs: env key sets xi-api-key header, no surrogate needed",
              req.get_header("Xi-api-key") == "test-key-123")
        check("elevenlabs: env key present -> available",
              media.elevenlabs_available() is True)
    finally:
        if saved_key is None:
            os.environ.pop("ELEVENLABS_API_KEY", None)
        else:
            os.environ["ELEVENLABS_API_KEY"] = saved_key
    # Neither source: raises (callers catch it and return None).
    saved_surrogate = media._SURROGATE_OK
    saved_add = media.add_surrogate_to_request
    os.environ.pop("ELEVENLABS_API_KEY", None)
    media._SURROGATE_OK = False
    media.add_surrogate_to_request = None
    try:
        raised = False
        try:
            media._elevenlabs_request(
                "https://api.elevenlabs.io/v1/text-to-speech/abc",
                b"{}", "application/json")
        except ValueError:
            raised = True
        check("elevenlabs: no key and no surrogate -> raises ValueError",
              raised)
        check("elevenlabs: no key and no surrogate -> not available",
              media.elevenlabs_available() is False)
    finally:
        media._SURROGATE_OK = saved_surrogate
        media.add_surrogate_to_request = saved_add
        if saved_key is not None:
            os.environ["ELEVENLABS_API_KEY"] = saved_key

    # --- 14. Smart media prompts + voice scripts + Pollinations retry
    # (6 Dec 2026, Jarvis image incident) ---
    import orchestrator
    # scrub-protect-start
    p1 = orchestrator.build_media_prompt(
        "Hey bots can one of you generate a pic for this group "
        "(that has me, Jarvis and NeonOtter obs) thx", "image")
    check("smart prompt: incident 1 names all three subjects",
          "Ben, a young man" in p1
          and "Jarvis, a silver robot butler in a black tuxedo" in p1
          and "NeonOtter, a dark navy cyber-otter" in p1
          and "Group portrait" in p1
          and "OtherBot" not in p1)
    check("smart prompt: incident 1 drops framing/meta-talk",
          all(w not in p1.lower() for w in
              ("hey bots", "can one of you", "obs", "thx", "generate a pic")))
    p2 = orchestrator.build_media_prompt(
        "Simple icon for telegram group and why this, pls generate better",
        "image",
        reply_parent=("Hey bots can one of you generate a pic for this group "
                      "(that has me, Jarvis and NeonOtter obs) thx"))
    check("smart prompt: incident 2 icon keeps subjects, drops meta-talk",
          "icon" in p2.lower() and "minimal" in p2.lower()
          and "NeonOtter, a dark navy cyber-otter" in p2
          and "Jarvis, a silver robot butler in a black tuxedo" in p2
          and "OtherBot" not in p2
          and all(w not in p2.lower() for w in ("why this", "generate better", "pls")))
    check("smart prompt: clean prompts stay clean",
          orchestrator.build_media_prompt("a cat", "image") == "cat")
    pj = orchestrator.build_media_prompt("generate a pic of Jarvis", "image")
    check("smart prompt: Jarvis alone names Jarvis, never OtherBot",
          "Jarvis" in pj and "OtherBot" not in pj)
    pn = orchestrator.build_media_prompt("generate a pic of NeonOtter", "image")
    check("smart prompt: NeonOtter alone names NeonOtter, never OtherBot",
          "NeonOtter" in pn and "OtherBot" not in pn)
    # scrub-protect-end
    check("voice script: say hello -> Hello!",
          orchestrator.extract_voice_script("say hello") == "Hello!")
    check("voice script: tell the group -> script, audience stripped",
          orchestrator.extract_voice_script(
              "tell the group we're meeting at 10") == "We're meeting at 10!")
    check("voice script: opinion asks and jokes are not scripts",
          orchestrator.extract_voice_script("say what you think about X") is None
          and orchestrator.extract_voice_script("tell me a joke") is None)
    orig_get = media._pollinations_get
    orig_sleep = media._rate_limit_sleep
    retry_calls = {"n": 0, "slept": []}
    try:
        def _fake_get(url, timeout, magic, kind):
            retry_calls["n"] += 1
            if retry_calls["n"] == 1:
                media.last_error = ("Pollinations rate limit (free tier, one request "
                                    "at a time) — try again in 45")
                media.last_retry_after = 45
                return None
            return b"\xff\xd8\xffJPEGDATA"

        media._pollinations_get = _fake_get
        media._rate_limit_sleep = lambda s: retry_calls["slept"].append(s)
        check("pollinations: retries once after the rate-limit wait",
              media.pollinations_generate_image("a cat") == b"\xff\xd8\xffJPEGDATA"
              and retry_calls["n"] == 2 and retry_calls["slept"] == [45])
    finally:
        media._pollinations_get = orig_get
        media._rate_limit_sleep = orig_sleep

    # 6 Dec 15:42 live failure: Pollinations answered 503
    # SERVICE_UNAVAILABLE ("Retry after 10s") and the 402-only retry
    # never fired. A 503 is treated like a 402: wait out the delay
    # and retry once.
    orig_get = media._pollinations_get
    orig_sleep = media._rate_limit_sleep
    retry_calls = {"n": 0, "slept": []}
    try:
        def _fake_get_503(url, timeout, magic, kind):
            retry_calls["n"] += 1
            if retry_calls["n"] == 1:
                media.last_error = ("Pollinations rate limit (503 service unavailable, "
                                    "Classic API at its limit) — try again in 10")
                media.last_retry_after = 10
                return None
            return b"\xff\xd8\xffJPEGDATA"

        media._pollinations_get = _fake_get_503
        media._rate_limit_sleep = lambda s: retry_calls["slept"].append(s)
        check("pollinations 503: retries once after the wait",
              media.pollinations_generate_image("a cat") == b"\xff\xd8\xffJPEGDATA"
              and retry_calls["n"] == 2 and retry_calls["slept"] == [10])
    finally:
        media._pollinations_get = orig_get
        media._rate_limit_sleep = orig_sleep

    # (io and urllib.error are already imported at module level.)
    orig_urlopen = media.urllib.request.urlopen
    body_503 = (b'{"status":503,"success":false,"error":{"code":"SERVICE_UNAVAILABLE",'
                b'"message":"The Classic API is at its limit right now. Retry after 10s, '
                b'or get full access to every model with a Pollinations API key..."}}')
    try:
        def _raise_503(req, timeout=None):
            raise urllib.error.HTTPError(req.full_url, 503, "Service Unavailable",
                                         {}, io.BytesIO(body_503))
        media.urllib.request.urlopen = _raise_503
        check("pollinations 503: records body Retry-After + rate-limit error",
              media._pollinations_get("http://x/", 5, b"\xff\xd8\xff", "image") is None
              and (media.last_error or "").startswith("Pollinations rate limit")
              and media.last_retry_after == 10)

        def _raise_503_header(req, timeout=None):
            raise urllib.error.HTTPError(req.full_url, 503, "Service Unavailable",
                                         {"Retry-After": "7"}, io.BytesIO(body_503))
        media.urllib.request.urlopen = _raise_503_header
        media._pollinations_get("http://x/", 5, b"\xff\xd8\xff", "image")
        check("pollinations 503: Retry-After header wins", media.last_retry_after == 7)

        def _raise_503_bare(req, timeout=None):
            raise urllib.error.HTTPError(req.full_url, 503, "Service Unavailable",
                                         {}, io.BytesIO(b'{"status":503}'))
        media.urllib.request.urlopen = _raise_503_bare
        media._pollinations_get("http://x/", 5, b"\xff\xd8\xff", "image")
        check("pollinations 503: no parseable delay -> default 45",
              media.last_retry_after == 45)
    finally:
        media.urllib.request.urlopen = orig_urlopen
        media.last_error = None
        media.last_retry_after = None

    print(f"{'ALL TESTS PASSED' if not failures else 'FAILURES: ' + str(failures)}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(run_tests()))
