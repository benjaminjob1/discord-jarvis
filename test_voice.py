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


def test_env():
    ok, reason = voice.voice_available()
    check(f"voice_available on this VM ({reason})", ok)
    check("opus loads (libopus.so.0 fallback)", voice.ensure_opus_loaded())
    check("ffmpeg present", voice.load_media() is not None)  # media.py exists


async def main() -> int:
    test_chunker()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        await test_full_loop(tmp)
        await test_failure_modes(tmp)
        await test_voice_delivery_flag(tmp)
        await test_session_attach(tmp)
    test_env()
    print("ALL VOICE TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
