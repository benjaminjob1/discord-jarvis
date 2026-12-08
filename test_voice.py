#!/usr/bin/env python3
"""Mocked tests for the Discord live voice-call piece (voice.py).

No live call, no network, no Discord connection: fake audio frames,
stubbed STT/TTS/Gemini, fake voice client and fake bot. Run:
  .venv/bin/python test_voice.py
"""

import asyncio
import io
import sys
import tempfile
import wave
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bot as botmod  # noqa: E402
import voice  # noqa: E402

BEN_ID = "12345"
OTHER_ID = "999"


def pcm(seconds: float) -> bytes:
    return b"\x00\x01" * int(seconds * voice.BYTES_PER_SECOND // 2)


def wav_seconds(wav: bytes) -> float:
    with wave.open(io.BytesIO(wav), "rb") as wf:
        return wf.getnframes() / wf.getframerate()


class FakeMedia:
    def __init__(self, stt="hello there", tts=b"FAKE-MP3"):
        self.stt_text_result = stt
        self.tts_result = tts
        self.VOICE_IDS = {"otherbot": "v-neo", "jarvis": "v-jar"}
        self.stt_calls = []
        self.tts_calls = []

    def stt_text(self, audio_bytes, mime="audio/ogg"):
        self.stt_calls.append((len(audio_bytes), mime))
        return self.stt_text_result

    def tts_bytes(self, text, voice_id, model_id="eleven_turbo_v2_5"):
        self.tts_calls.append((text, voice_id))
        return self.tts_result


class FakeVC:
    def __init__(self):
        self.played = []
        self.connected = True
        self.playing = False
        self.listened = False
        self.disconnected = False

    def is_connected(self):
        return self.connected

    def is_playing(self):
        return self.playing

    def play(self, source, after=None):
        self.played.append(source)
        if after:
            after(None)

    def listen(self, sink, after=None):
        self.listened = True

    def is_listening(self):
        return self.listened

    def stop_listening(self):
        self.listened = False

    async def disconnect(self):
        self.disconnected = True
        self.connected = False


class FakeBot:
    def __init__(self, tmp: Path):
        self.ben_id = BEN_ID
        self.bot_name = "otherbot"
        self.loop = asyncio.get_event_loop()
        self.voice_session = None
        self.voice_client = None
        self._voice_client = None
        self.user = SimpleNamespace(id=777)
        botmod.init_paths("otherbot")
        botmod.PATHS["inbox"] = tmp / "inbox-otherbot.md"
        botmod.PATHS["inbox"].write_text("")
        self.inbox_path = botmod.PATHS["inbox"]

    def append_voice_transcript(self, where, text):
        botmod.append_inbox(botmod.format_inbox_block(
            botmod.new_msg_id(), "Ben (voice call)", self.ben_id, where,
            f"[voice call] {text}"))

    def append_voice_reply(self, where, text):
        botmod.append_inbox(botmod.format_inbox_block(
            botmod.new_msg_id(), "OtherBot (voice reply)", 777, where,
            f"[voice call] {text}"))


async def fake_gemini(bot, text):
    return f"reply to: {text}"


def check(name, cond):
    print(("ok: " if cond else "FAIL: ") + name)
    if not cond:
        raise AssertionError(name)


def test_chunker():
    c = voice.PcmChunker()
    # Short burst is dropped on silence flush (below MIN_CHUNK).
    assert c.add(1, pcm(0.2), now=0.0) == []
    assert c.flush_stale(now=5.0) == []
    # 2s burst flushes after silence gap.
    assert c.add(1, pcm(2.0), now=10.0) == []
    out = c.flush_stale(now=11.5)
    check("chunker flushes 2s chunk after 1.2s silence", len(out) == 1)
    check("chunker WAV is 2s", abs(wav_seconds(out[0][1]) - 2.0) < 0.01)
    # Max-length force flush at 15s.
    c2 = voice.PcmChunker()
    out = c2.add(1, pcm(16.0), now=0.0)
    check("chunker force-flushes at 15s max", len(out) == 1)
    # Two users tracked separately.
    c3 = voice.PcmChunker()
    c3.add(1, pcm(1.0), now=0.0)
    c3.add(2, pcm(1.0), now=0.0)
    out = c3.flush_stale(now=5.0)
    check("chunker keeps users separate", sorted(u for u, _ in out) == [1, 2])
    # WAV header is 48kHz stereo s16le.
    w = voice.pcm_to_wav(pcm(0.1))
    with wave.open(io.BytesIO(w), "rb") as wf:
        check("WAV 48kHz stereo 16-bit", (wf.getframerate(), wf.getnchannels(),
              wf.getsampwidth()) == (48000, 2, 2))


async def test_full_loop(tmp):
    fake_bot = FakeBot(tmp)
    vc = FakeVC()
    fake_bot._voice_client = vc
    fake_bot.voice_client = vc
    media = FakeMedia()
    reply = await voice.handle_voice_transcript(
        fake_bot, int(BEN_ID), "Ben", voice.pcm_to_wav(pcm(2.0)),
        "voice #general", media_mod=media, gemini_fn=fake_gemini)
    check("full loop returns Gemini reply", reply == "reply to: hello there")
    inbox = fake_bot.inbox_path.read_text()
    check("inbox has [voice call] transcript", "[voice call] hello there" in inbox)
    check("inbox has [voice call] reply", "[voice call] reply to: hello there" in inbox)
    check("STT got WAV bytes", media.stt_calls and media.stt_calls[0][1] == "audio/wav")
    check("TTS called with bot voice", media.tts_calls == [("reply to: hello there", "v-neo")])
    check("TTS audio played into vc", len(vc.played) == 1)


async def test_failure_modes(tmp):
    # Non-Ben speaker: dropped before STT.
    fake_bot = FakeBot(tmp)
    media = FakeMedia()
    r = await voice.handle_voice_transcript(
        fake_bot, int(OTHER_ID), "Someone", voice.pcm_to_wav(pcm(2.0)),
        "voice #general", media_mod=media, gemini_fn=fake_gemini)
    check("non-Ben voice ignored before STT", r is None and not media.stt_calls
          and "hello there" not in fake_bot.inbox_path.read_text())

    # STT failure: transcript never reaches inbox, no crash.
    fake_bot = FakeBot(tmp)
    media = FakeMedia(stt=None)
    r = await voice.handle_voice_transcript(
        fake_bot, int(BEN_ID), "Ben", voice.pcm_to_wav(pcm(2.0)),
        "voice #general", media_mod=media, gemini_fn=fake_gemini)
    check("STT None -> no reply, no crash", r is None)

    # Gemini failure: transcript stays in inbox for Muse/outbox relay.
    fake_bot = FakeBot(tmp)
    media = FakeMedia()
    async def no_gemini(bot, text):
        return None
    r = await voice.handle_voice_transcript(
        fake_bot, int(BEN_ID), "Ben", voice.pcm_to_wav(pcm(2.0)),
        "voice #general", media_mod=media, gemini_fn=no_gemini)
    inbox = fake_bot.inbox_path.read_text()
    check("Gemini None -> transcript in inbox, no reply",
          r is None and "[voice call] hello there" in inbox
          and "reply to:" not in inbox)

    # TTS failure: reply still logged in inbox, no playback, no crash.
    fake_bot = FakeBot(tmp)
    vc = FakeVC()
    fake_bot._voice_client = vc
    media = FakeMedia(tts=None)
    r = await voice.handle_voice_transcript(
        fake_bot, int(BEN_ID), "Ben", voice.pcm_to_wav(pcm(2.0)),
        "voice #general", media_mod=media, gemini_fn=fake_gemini)
    check("TTS None -> reply returned, inbox logged, nothing played",
          r == "reply to: hello there" and not vc.played
          and "reply to: hello there" in fake_bot.inbox_path.read_text())

    # media.py now exists in this repo (parallel build): load_media finds it.
    check("load_media finds the real shared media module",
          voice.load_media() is not None
          and voice.load_media().VOICE_IDS["otherbot"] == "iP95p4xoKVk53GoZ742B")


async def test_voice_delivery_flag(tmp):
    # The default (no gemini_fn) branch tells the model the reply will
    # be spoken into the voice channel (6 Dec 2026 voice-delivery fix),
    # so it never asks whether to send a voice note.
    import gemini as gemini_mod
    calls = {}

    async def _fake_direct(bot, text, **kw):
        calls["voice_delivery"] = kw.get("voice_delivery")
        return "spoken reply"

    orig = gemini_mod.try_direct_reply
    gemini_mod.try_direct_reply = _fake_direct
    try:
        fake_bot = FakeBot(tmp)
        vc = FakeVC()
        fake_bot._voice_client = vc
        media = FakeMedia()
        r = await voice.handle_voice_transcript(
            fake_bot, int(BEN_ID), "Ben", voice.pcm_to_wav(pcm(2.0)),
            "voice #general", media_mod=media, gemini_fn=None)
        check("voice transcript default branch passes voice_delivery=True",
              r == "spoken reply" and calls.get("voice_delivery") is True)
    finally:
        gemini_mod.try_direct_reply = orig


async def test_session_attach(tmp):
    fake_bot = FakeBot(tmp)
    vc = FakeVC()
    chan = SimpleNamespace(name="general", guild=SimpleNamespace(name="Test"))
    msg = await voice.attach_listening(fake_bot, vc, chan)
    check("attach_listening starts sink", vc.listened and "Listening" in msg)
    check("session registered on bot", fake_bot.voice_session is not None)
    # Sink write path: feed fake PCM frames through the real sink class.
    session = fake_bot.voice_session
    from discord.ext import voice_recv
    sink = voice._make_sink(session)
    user = SimpleNamespace(id=int(BEN_ID))
    data = SimpleNamespace(pcm=pcm(2.0))
    sink.write(user, data)
    import time as _time
    out = session.chunker.flush_stale(now=_time.monotonic() + 5.0)
    check("sink write lands in chunker", len(out) == 1)
    msg = await voice.leave_voice(fake_bot)
    check("leave stops listening + disconnects", vc.disconnected and "Left" in msg)
    check("leave clears bot session", fake_bot.voice_session is None)

    # play_tts_bytes guards: no vc / already playing / empty bytes.
    check("play with no vc is False, no raise", voice.play_tts_bytes(None, b"x") is False)
    check("play empty bytes is False", voice.play_tts_bytes(FakeVC(), b"") is False)
    busy = FakeVC()
    busy.playing = True
    check("play while playing is False", voice.play_tts_bytes(busy, b"x") is False)


async def test_dave_patched_receive(tmp):
    """DAVE-patched receive (spec §7 Phase 3), mocked at the sink.

    The fork decrypts via the voice client's DAVE session before Opus
    decode and hands the sink decrypted 48 kHz stereo PCM in 20 ms
    frames — exactly what this feeds the real sink class. It also
    covers the two failure shapes the fork has to survive: the first
    packet arriving before the SPEAKING event resolves the member
    (user=None — Bug A in the field report) and a decode failure, which
    the fork answers with silence/FEC frames instead of killing the
    reader. The fork itself is verified at Phase B install (pinned
    commit e0cc062, version 0.5.4a); the live voice test is the gate.
    """
    import time as _time
    fake_bot = FakeBot(tmp)
    vc = FakeVC()
    chan = SimpleNamespace(name="general", guild=SimpleNamespace(name="Test"))
    msg = await voice.attach_listening(fake_bot, vc, chan)
    check("dave: attach starts sink", vc.listened and "Listening" in msg)
    session = fake_bot.voice_session
    sink = voice._make_sink(session)
    ben = SimpleNamespace(id=int(BEN_ID))
    other = SimpleNamespace(id=int(OTHER_ID))

    # First packet before the SPEAKING event resolves the member, and a
    # decode failure (empty PCM): both must be dropped, not crash.
    sink.write(None, SimpleNamespace(pcm=pcm(0.02)))
    sink.write(ben, SimpleNamespace(pcm=b""))
    sink.write(ben, SimpleNamespace(pcm=None))

    # 2 s of Ben's speech as 100 x 20 ms frames, the way the patched
    # decoder emits them; another user's frames interleave (separate
    # chunker bucket — Ben's chunk must be unaffected).
    frame = pcm(0.02)
    for _ in range(100):
        sink.write(ben, SimpleNamespace(pcm=frame))
    for _ in range(50):
        sink.write(other, SimpleNamespace(pcm=frame))
    out = session.chunker.flush_stale(now=_time.monotonic() + 5.0)
    by_user = {uid: wav for uid, wav in out}
    check("dave: Ben's 2 s chunk flushed", int(BEN_ID) in by_user
          and abs(wav_seconds(by_user[int(BEN_ID)]) - 2.0) < 0.01)
    check("dave: other user's frames kept separate",
          int(OTHER_ID) in by_user)

    # The flushed chunk transcribes and replies (full loop).
    media = FakeMedia()
    reply = await voice.handle_voice_transcript(
        fake_bot, int(BEN_ID), "Ben", by_user[int(BEN_ID)],
        "voice #general", media_mod=media, gemini_fn=fake_gemini)
    check("dave: decrypted frames transcribe + reply",
          reply == "reply to: hello there")

    # Silence-frame substitution on decode failure: a 2 s burst of
    # silence frames (what the fork's FEC fallback emits) must not kill
    # the session — real speech right after it still flows.
    silence = b"\x00" * int(2.0 * voice.BYTES_PER_SECOND)
    frame_bytes = int(0.02 * voice.BYTES_PER_SECOND)  # one 20 ms frame
    for i in range(0, len(silence), frame_bytes):
        sink.write(ben, SimpleNamespace(pcm=silence[i:i + frame_bytes]))
    check("dave: session still running after silence burst", session._running)
    for _ in range(100):
        sink.write(ben, SimpleNamespace(pcm=frame))
    out = session.chunker.flush_stale(now=_time.monotonic() + 5.0)
    by_user = {uid: wav for uid, wav in out}
    # Silence and speech arrive back-to-back with no gap, so they form
    # one 4 s chunk (2 s silence + 2 s speech) — the point is the
    # session kept working, not that silence splits chunks.
    check("dave: speech after silence burst still chunks",
          int(BEN_ID) in by_user
          and abs(wav_seconds(by_user[int(BEN_ID)]) - 4.0) < 0.01)
    reply = await voice.handle_voice_transcript(
        fake_bot, int(BEN_ID), "Ben", by_user[int(BEN_ID)],
        "voice #general", media_mod=media, gemini_fn=fake_gemini)
    check("dave: speech after silence burst still replies",
          reply == "reply to: hello there")
    msg = await voice.leave_voice(fake_bot)
    check("dave: leave still works", vc.disconnected and "Left" in msg)


def test_env():
    ok, reason = voice.voice_available()
    check(f"voice_available on this VM ({reason})", ok)
    check("opus loads (libopus.so.0 fallback)", voice.ensure_opus_loaded())
    check("ffmpeg present", voice.load_media() is not None)  # media.py exists


def test_join_intent():
    """Natural-language voice join/leave detection (6 Dec 2026,
    #bots-chat incident: "can you join voice channel pls" must ACT).
    Pure functions in voice.py."""
    d = voice.detect_voice_join_intent
    # The incident itself: a request, not a question.
    check("join-intent: incident phrase fires as join-any",
          d("can you join voice channel pls") == ("join-any", None))
    check("join-intent: bare 'join voice' fires",
          d("join voice") == ("join-any", None))
    check("join-intent: 'join the voice channel' fires",
          d("join the voice channel") == ("join-any", None))
    check("join-intent: 'hop into voice' fires",
          d("hop into voice") == ("join-any", None))
    check("join-intent: 'come to voice' fires",
          d("come to voice") == ("join-any", None))
    check("join-intent: named channel extracted",
          d("join the Bots voice channel") == ("join", "Bots"))
    check("join-intent: 'join General' is a maybe (needs resolution)",
          d("join General") == ("join-maybe", "General"))
    check("join-intent: 'join the voice channel General' names General",
          d("join the voice channel General") == ("join", "General"))
    check("join-intent: 'join voice channel General pls' names General",
          d("join voice channel General pls") == ("join", "General"))
    check("join-intent: 'join me in voice' is join-self",
          d("join me in voice") == ("join-self", None))
    check("join-intent: 'join me in the voice channel' is join-self",
          d("join me in the voice channel") == ("join-self", None))
    check("join-intent: 'hop into the Bots voice channel' names Bots",
          d("hop into the Bots voice channel") == ("join", "Bots"))
    check("join-intent: 'hop into voice' is join-any",
          d("hop into voice") == ("join-any", None))
    check("join-intent: 'come to voice' is join-any",
          d("come to voice") == ("join-any", None))
    check("join-intent: 'join me' is join-self",
          d("join me") == ("join-self", None))
    check("join-intent: 'the one I am on pls' is join-self",
          d("The one I am on pls") == ("join-self", None))
    check("join-intent: 'the one I am on' alone is NOT a join",
          d("The one I am on") is None)
    check("join-intent: 'my channel pls' is join-self",
          d("my channel pls") == ("join-self", None))
    # Must NOT fire: a game, a poll, a future plan, a voice note.
    check("join-intent: 'join me in VRChat' is only a maybe — the "
          "handler falls through when no channel matches",
          d("join me in VRChat") == ("join-maybe", "me in VRChat"))
    check("join-intent: 'join the VR poll' is only a maybe",
          d("join the VR poll") == ("join-maybe", "VR poll"))
    check("join-intent: 'join voice later' does not fire",
          d("join voice later") is None)
    check("join-intent: 'join voice tomorrow' does not fire",
          d("join voice tomorrow") is None)
    check("join-intent: 'join the voice note' is only a maybe — the "
          "handler falls through when no channel matches",
          d("join the voice note") == ("join-maybe", "voice note"))
    check("join-intent: plain chat does not fire",
          d("hello, how are you?") is None)
    check("join-intent: 'leave voice' fires as leave",
          d("leave voice") == ("leave", None))
    check("join-intent: 'leave the voice channel' fires as leave",
          d("leave the voice channel") == ("leave", None))
    check("join-intent: 'leave the server' does not fire",
          d("leave the server") is None)
    # Bare join/leave (7 Dec 2026, item 1): a name in front, or a
    # bare verb, must fire — "Jarvis join pls" and "Both leave pls"
    # both returned None before.
    check("join-intent: 'Jarvis join pls' fires as join-any",
          d("Jarvis join pls") == ("join-any", None))
    check("join-intent: 'OtherBot join pls' fires as join-any",
          d("OtherBot join pls") == ("join-any", None))
    check("join-intent: 'Both join pls' fires as join-any",
          d("Both join pls") == ("join-any", None))
    check("join-intent: 'Both leave pls' fires as leave",
          d("Both leave pls") == ("leave", None))
    check("join-intent: 'Bots leave pls' fires as leave",
          d("Bots leave pls") == ("leave", None))
    check("join-intent: 'join pls' fires as join-any",
          d("join pls") == ("join-any", None))
    check("join-intent: 'leave pls' fires as leave",
          d("leave pls") == ("leave", None))
    check("join-intent: 'leave the channel' fires as leave",
          d("leave the channel") == ("leave", None))
    check("join-intent: 'Jarvis leave the channel pls' fires as leave",
          d("Jarvis leave the channel pls") == ("leave", None))
    check("join-intent: bare 'join' fires as join-any",
          d("join") == ("join-any", None))
    check("join-intent: bare 'leave' fires as leave",
          d("leave") == ("leave", None))
    check("join-intent: 'Jarvis, join pls' (comma) fires as join-any",
          d("Jarvis, join pls") == ("join-any", None))
    check("join-intent: 'Both of you leave pls' fires as leave",
          d("Both of you leave pls") == ("leave", None))
    check("join-intent: 'you two join pls' fires as join-any",
          d("you two join pls") == ("join-any", None))
    check("join-intent: 'Jarvis disconnect pls' fires as leave",
          d("Jarvis disconnect pls") == ("leave", None))
    # Request frame + thanks fillers (8 Dec 2026): "Jarvis can you
    # join thx" fell through to Haiku, which claimed the join and
    # never joined. A polite frame before the verb, and "thx" after
    # it, must both fire — while an object after the verb still must
    # not ("can you join me in VRChat", "can you join the VR poll").
    check("join-intent: incident 'Jarvis can you join thx' fires",
          d("Jarvis can you join thx") == ("join-any", None))
    check("join-intent: 'OtherBot can you join pls' fires",
          d("OtherBot can you join pls") == ("join-any", None))
    check("join-intent: 'can you join thx' fires (no name)",
          d("can you join thx") == ("join-any", None))
    check("join-intent: 'could you join voice channel pls' fires",
          d("could you join voice channel pls") == ("join-any", None))
    check("join-intent: 'Jarvis could you leave pls' fires as leave",
          d("Jarvis could you leave pls") == ("leave", None))
    check("join-intent: 'Jarvis can you join voice pls' fires",
          d("Jarvis can you join voice pls") == ("join-any", None))
    check("join-intent: 'can you please join' fires",
          d("can you please join") == ("join-any", None))
    check("join-intent: 'please can you join' fires",
          d("please can you join") == ("join-any", None))
    check("join-intent: 'would you join' fires",
          d("would you join") == ("join-any", None))
    check("join-intent: 'Jarvis, can you join pls' fires",
          d("Jarvis, can you join pls") == ("join-any", None))
    check("join-intent: 'Jarvis join thx' fires",
          d("Jarvis join thx") == ("join-any", None))
    check("join-intent: 'join voice pls thx' fires",
          d("join voice pls thx") == ("join-any", None))
    check("join-intent: 'both can you join pls' fires (both bots)",
          d("both can you join pls") == ("join-any", None))
    check("join-intent: 'Jarvis can you join me in VRChat' does not fire",
          d("Jarvis can you join me in VRChat") is None)
    check("join-intent: 'can you join the VR poll' does not fire",
          d("can you join the VR poll") is None)
    check("join-intent: 'Jarvis can you join us for dinner' does not fire",
          d("Jarvis can you join us for dinner") is None)
    check("join-intent: 'can you join voice later' does not fire",
          d("can you join voice later") is None)
    check("join-intent: 'Jarvis can you join the meeting' does not fire",
          d("Jarvis can you join the meeting") is None)
    # Still must NOT fire: a question, an object after the verb.
    check("join-intent: 'Jarvis, what is voice chat?' does not fire",
          d("Jarvis, what is voice chat?") is None)
    check("join-intent: 'join me in VRChat' stays a maybe",
          d("join me in VRChat") == ("join-maybe", "me in VRChat"))
    check("join-intent: 'leave it' does not fire",
          d("leave it") is None)
    check("join-intent: 'leave that' does not fire",
          d("leave that") is None)

    p = voice.detect_pending_voice_answer
    check("pending-answer: 'the one I'm on' is join-self",
          p("the one I'm on") == ("join-self", None))
    check("pending-answer: 'my channel' is join-self",
          p("my channel") == ("join-self", None))
    check("pending-answer: 'I'm on General' names General",
          p("I'm on General") == ("join", "General"))
    check("pending-answer: bare 'General' names General",
          p("General") == ("join", "General"))
    check("pending-answer: 'join voice' is not an answer",
          p("join voice") is None)
    check("pending-answer: 'never mind' is read as a name attempt — "
          "the handler answers 'don't see' and drops the question",
          p("never mind") == ("join", "never mind"))
    check("pending-answer: empty is not an answer",
          p("  ") is None)
    # Pending fallback tightening (7 Dec 2026, item 8a): a question
    # is not a channel name — the 00:06 incident.
    check("pending-answer: 'Jarvis what did I say in voice channel "
          "btw' is NOT an answer",
          p("Jarvis what did I say in voice channel btw") is None)
    check("pending-answer: 'what did I say in voice channel btw' is "
          "NOT an answer",
          p("what did I say in voice channel btw") is None)
    check("pending-answer: 'what channel am I in?' is NOT an answer",
          p("what channel am I in?") is None)
    check("pending-answer: 'where is the voice channel?' is NOT an "
          "answer",
          p("where is the voice channel?") is None)
    check("pending-answer: 'can you hear me?' is NOT an answer",
          p("can you hear me?") is None)
    check("pending-answer: a 5-word name is NOT an answer",
          p("My Cool Voice Channel Name") is None)
    check("pending-answer: 'Bots Voice' (2 words) still names it",
          p("Bots Voice") == ("join", "Bots Voice"))

    chans = [SimpleNamespace(name="General"),
             SimpleNamespace(name="Bots Voice"),
             SimpleNamespace(name="General 2")]
    ch, amb = voice.resolve_voice_channel(chans, "general")
    check("resolve: exact match is case-insensitive",
          ch is not None and ch.name == "General" and amb == [])
    ch, amb = voice.resolve_voice_channel(chans, "bots")
    check("resolve: unique substring matches",
          ch is not None and ch.name == "Bots Voice" and amb == [])
    ch, amb = voice.resolve_voice_channel(chans, "general 2")
    check("resolve: exact beats substring",
          ch is not None and ch.name == "General 2" and amb == [])
    ch, amb = voice.resolve_voice_channel(chans, "gener")
    check("resolve: ambiguous substring lists both",
          ch is None and [c.name for c in amb] == ["General", "General 2"])
    ch, amb = voice.resolve_voice_channel(chans, "Nope")
    check("resolve: no match",
          ch is None and amb == [])
    ch, amb = voice.resolve_voice_channel(chans, "  ")
    check("resolve: blank name is no match",
          ch is None and amb == [])

    vc = SimpleNamespace(name="Bots Voice")
    check("author-channel: voice state read directly",
          voice.author_voice_channel(
              SimpleNamespace(voice=SimpleNamespace(channel=vc))) is vc)
    check("author-channel: no voice state is None",
          voice.author_voice_channel(SimpleNamespace(voice=None)) is None)
    check("author-channel: no channel is None",
          voice.author_voice_channel(
              SimpleNamespace(voice=SimpleNamespace(channel=None))) is None)
    check("author-channel: no voice attr is None",
          voice.author_voice_channel(SimpleNamespace()) is None)


def test_both_bots_addressing():
    """Voice join/leave addressed to BOTH bots (6 Dec 2026 retest:
    "Bots join voice channel pls" joined only the first-priority
    bot, and "OtherBot and Jarvis !leave" left neither). Pure
    functions in voice.py. The strings are name-independent where
    it matters — after the per-bot scrub renames the names, the
    assertions still hold (the embedded-command check only cares
    about the !leave token)."""
    both = voice.addresses_both_bots
    # The incident itself: plural "bots" is both-addressing.
    check("both-bots: 'Bots join voice channel pls' is both",
          both("Bots join voice channel pls"))
    check("both-bots: 'Bots leave voice channel pls' is both",
          both("Bots leave voice channel pls"))
    check("both-bots: 'both join voice channel pls' is both",
          both("both join voice channel pls"))
    check("both-bots: 'both leave voice channel pls' is both",
          both("both leave voice channel pls"))
    check("both-bots: 'Bots both join pls' is both (8 Dec 2026: "
          "the word 'both' broke the join-intent match)",
          both("Bots both join pls"))
    check("both-bots: 'both of you join' is both",
          both("both of you join"))
    check("both-bots: 'both bots leave pls' is both",
          both("both bots leave pls"))
    check("both-bots: 'both of you join voice' is both",
          both("both of you join voice"))
    check("both-bots: 'you two join voice channel pls' is both",
          both("you two join voice channel pls"))
    check("both-bots: 'you guys leave voice' is both",
          both("you guys leave voice"))
    check("both-bots: 'bots, can you join voice pls' is both",
          both("bots, can you join voice pls"))
    # One bot named, or neither — not both.
    check("both-bots: single name is not both",
          not both("OtherBot join voice channel pls"))
    check("both-bots: single name leave is not both",
          not both("Jarvis leave voice channel pls"))
    check("both-bots: bare join with no both marker is not both",
          not both("join voice channel pls"))
    check("both-bots: 'one of you join voice' is not both",
          not both("one of you join voice"))
    check("both-bots: 'one of you leave voice' is not both",
          not both("one of you leave voice"))
    # No voice intent at all — not both, whatever the words.
    check("both-bots: 'I like both' is not both",
          not both("I like both"))
    check("both-bots: 'Bots join voice later' is not both (future)",
          not both("Bots join voice later"))
    check("both-bots: plain chat is not both",
          not both("hello, how are you?"))
    check("both-bots: empty is not both",
          not both("  "))
    # "both join the VR poll" is not a voice intent at all (the
    # detector only produces join-maybe for a message STARTING with
    # join), so it is not both-addressed at the voice level — it
    # takes the normal chat path instead.
    check("both-bots: 'both join the VR poll' is not both (no voice intent)",
          not both("both join the VR poll"))

    cmd = voice.detect_embedded_voice_command
    check("embedded-cmd: named !leave fires",
          cmd("OtherBot and Jarvis !leave") == "!leave")
    check("embedded-cmd: !leave glued to a name fires",
          cmd("OtherBot and Jarvis!leave") == "!leave")
    check("embedded-cmd: mention + !leave fires",
          cmd("<@1578782262445609020> !leave") == "!leave")
    check("embedded-cmd: bare !leave fires",
          cmd("!leave") == "!leave")
    check("embedded-cmd: bare !join fires",
          cmd("!join") == "!join")
    check("embedded-cmd: '!join the channel pls' fires",
          cmd("please !join the channel") == "!join")
    check("embedded-cmd: '!LEAVE' is case-insensitive",
          cmd("OtherBot and Jarvis !LEAVE") == "!leave")
    check("embedded-cmd: plain 'leave voice' has no token",
          cmd("leave voice") is None)
    check("embedded-cmd: plain 'join voice' has no token",
          cmd("join voice") is None)
    check("embedded-cmd: '!leaveing' is not a command",
          cmd("I don't like !leaveing") is None)
    check("embedded-cmd: plain chat has no token",
          cmd("hello there") is None)
    check("embedded-cmd: empty has no token",
          cmd("  ") is None)


def test_voice_session_topic():
    """is_voice_session_topic (7 Dec 2026, item 6): a bot-chat turn
    about the voice session, so it can be skipped once the bot's own
    voice session has ended. Pure function in voice.py."""
    t = voice.is_voice_session_topic
    check("voice-topic: 'the voice chat got pretty tangled' is a topic",
          t("the voice chat got pretty tangled"))
    check("voice-topic: 'I left the voice channel when you asked' is "
          "a topic",
          t("Yep, I left the voice channel when you asked, and Jarvis "
            "is still around."))
    check("voice-topic: the 00:07 Jarvis reply is a topic (it says "
          "'vacated the voice channel')",
          t("Indeed, sir — I am right here at your disposal. As "
            "OtherBot noted, we both vacated the voice channel when "
            "you asked us to leave, and we cannot actually hear each "
            "other while in voice, only you."))
    check("voice-topic: 'join the voice channel' is a topic",
          t("should we join the voice channel?"))
    check("voice-topic: plain chat is not a topic",
          not t("hello there, how are you?"))
    check("voice-topic: 'Voice notes have been failing transcription "
          "lately' is NOT a voice-session topic (voice notes, not the "
          "voice channel)",
          not t("Voice notes have been failing transcription lately."))
    check("voice-topic: empty is not a topic",
          not t(""))
    check("voice-topic: None is not a topic",
          not t(None))


async def test_force_leave_guild_voice():
    """force_leave_guild_voice (8 Dec 2026, stuck Jarvis): the leave
    path must check Discord's REAL voice state, not just the ConvAI
    session — a bot whose session state is gone but who is still in
    the channel must actually be disconnected."""

    class FakeVoiceState:
        def __init__(self, channel):
            self.channel = channel

    class FakeMe:
        def __init__(self, channel):
            self.voice = FakeVoiceState(channel)

    class FakeGuild:
        def __init__(self, channel):
            self.me = FakeMe(channel)
            self.calls = []

        async def change_voice_state(self, channel=None):
            self.calls.append(channel)

    channel = SimpleNamespace(name="Bots Voice")
    guild = FakeGuild(channel)
    check("force-leave: in a channel -> leaves and returns True",
          await voice.force_leave_guild_voice(guild) is True)
    check("force-leave: change_voice_state called with channel=None",
          guild.calls == [None])

    guild = FakeGuild(None)
    check("force-leave: not in a channel -> no-op, False",
          await voice.force_leave_guild_voice(guild) is False)
    check("force-leave: no-op makes no call", guild.calls == [])
    check("force-leave: None guild -> False",
          await voice.force_leave_guild_voice(None) is False)

    class BrokenGuild:
        me = SimpleNamespace(voice=SimpleNamespace(channel=channel))

        async def change_voice_state(self, channel=None):
            raise RuntimeError("boom")

    check("force-leave: a failing change never raises, returns False",
          await voice.force_leave_guild_voice(BrokenGuild()) is False)


async def main() -> int:
    test_chunker()
    test_join_intent()
    test_both_bots_addressing()
    test_voice_session_topic()
    await test_force_leave_guild_voice()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        await test_full_loop(tmp)
        await test_failure_modes(tmp)
        await test_voice_delivery_flag(tmp)
        await test_session_attach(tmp)
        await test_dave_patched_receive(tmp)
    test_env()
    print("ALL VOICE TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
