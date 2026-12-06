#!/usr/bin/env python3
"""Tests for the ElevenLabs ConvAI realtime voice bridge (convai_bridge.py).

Mocked throughout: no network, no ElevenLabs call, no live Discord
connection. Stdlib unittest only (same convention as the other suites).
Run: .venv/bin/python test_convai_bridge.py
"""
import asyncio
import json
import os
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import convai_bridge as cb  # noqa: E402


# ---------------------------------------------------------------- fakes

def make_fake_elevenlabs():
    """Install a fake `elevenlabs` package in sys.modules so
    ConvaiSession._create_conversation uses FakeConversation."""
    pkg = types.ModuleType("elevenlabs")
    convai = types.ModuleType("elevenlabs.conversational_ai")
    mod = types.ModuleType("elevenlabs.conversational_ai.conversation")

    class FakeClient:
        def __init__(self, api_key=None):
            self.api_key = api_key

    class FakeAudioInterface:
        def __init__(self, *a, **k):
            pass

    class FakeConversation:
        def __init__(self, client=None, agent_id=None, requires_auth=None,
                     audio_interface=None, **callbacks):
            self.client = client
            self.agent_id = agent_id
            self.audio_interface = audio_interface
            self.callbacks = callbacks
            self.started = False
            self.ended = False
            self.fail_start = False

        async def start_session(self):
            if self.fail_start:
                raise RuntimeError("fake WS failure")
            self.started = True
            await self.audio_interface.start(self._feed)
            await self.audio_interface.output(b"\x00" * 4800)  # silence

        async def _feed(self, audio):
            pass

        async def end_session(self):
            self.ended = True
            await self.audio_interface.stop()

        async def wait_for_session_end(self):
            return "conv_fake123"

    pkg.ElevenLabs = FakeClient
    mod.AsyncAudioInterface = FakeAudioInterface
    mod.AsyncConversation = FakeConversation
    sys.modules["elevenlabs"] = pkg
    sys.modules["elevenlabs.conversational_ai"] = convai
    sys.modules["elevenlabs.conversational_ai.conversation"] = mod
    return FakeConversation


def remove_fake_elevenlabs():
    for name in ("elevenlabs", "elevenlabs.conversational_ai",
                 "elevenlabs.conversational_ai.conversation"):
        sys.modules.pop(name, None)


class FakeUser:
    def __init__(self, user_id):
        self.id = user_id


class FakeData:
    def __init__(self, pcm):
        self.pcm = pcm


class FakeVoiceChannel:
    def __init__(self, members):
        self.name = "general-voice"
        self.members = members
        self.guild = types.SimpleNamespace(name="Test Server")
        self._vc = None

    async def connect(self, cls=None):
        self._vc = FakeVoiceRecvClient(self)
        return self._vc


class FakeVoiceRecvClient:
    def __init__(self, channel):
        self.channel = channel
        self.listening = False
        self.sink = None
        self.connected = True
        self.stopped = False
        # Playback (models discord.VoiceClient): play() raises if already
        # playing; stop() ends playback and clears the source.
        self.source = None
        self.playing = False
        self.played = []

    def listen(self, sink):
        self.listening = True
        self.sink = sink

    def is_listening(self):
        return self.listening

    def stop_listening(self):
        self.listening = False

    def play(self, source):
        if self.playing:
            raise RuntimeError("Already playing audio.")
        self.source = source
        self.playing = True
        self.played.append(source)

    def is_playing(self):
        return self.playing

    def stop(self):
        self.stopped = True
        self.playing = False
        self.source = None

    def is_connected(self):
        return self.connected

    async def disconnect(self):
        self.connected = False


class FakeTextChannel:
    def __init__(self):
        self.sent = []


class FakeBot:
    """Minimal stand-in for the DiscordBot's bits ConvaiSession uses."""

    def __init__(self, bot_name="otherbot"):
        self.bot_name = bot_name
        self.ben_id = 491638742327623689
        self._voice_client = None
        self.voice_client = None
        self.convai_session = None
        self.transcripts = []
        self.replies = []
        self.sent = []

    def append_voice_transcript(self, where, text):
        self.transcripts.append((where, text))

    def append_voice_reply(self, where, text):
        self.replies.append((where, text))

    async def _send_text(self, channel, text):
        self.sent.append(text)
        if hasattr(channel, "sent"):
            channel.sent.append(text)
        return None


# ---------------------------------------------------------------- resampling

def sine_48k(freq=440.0, seconds=1.0):
    t = np.arange(int(48000 * seconds)) / 48000.0
    sine = (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    stereo = np.empty(len(sine) * 2, dtype="<i2")
    stereo[0::2] = (sine * 32767).astype("<i2")
    stereo[1::2] = (sine * 32767).astype("<i2")
    return stereo.tobytes()


def dominant_freq(pcm_bytes, sample_rate):
    samples = np.frombuffer(pcm_bytes, dtype="<i2").astype(float)
    freqs = np.fft.rfftfreq(len(samples), 1 / sample_rate)
    mag = np.abs(np.fft.rfft(samples - samples.mean()))
    return freqs[np.argmax(mag)]


def sine_16k_mono(freq=440.0, seconds=1.0):
    """1 s of 16 kHz mono audio (what the SDK hands to output())."""
    t = np.arange(int(16000 * seconds)) / 16000.0
    sine = (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    return (sine * 32767).astype("<i2").tobytes()


class TestResampling(unittest.TestCase):
    def test_downsample_byte_counts(self):
        raw = sine_48k()
        r = cb.StreamingResampler()
        mono = b"".join(r.downsample(raw[i:i + 3840])
                        for i in range(0, len(raw), 3840))
        self.assertEqual(len(mono), 32000)  # 1 s @ 16 kHz mono s16

    def test_downsample_preserves_tone(self):
        raw = sine_48k()
        r = cb.StreamingResampler()
        mono = b"".join(r.downsample(raw[i:i + 3840])
                        for i in range(0, len(raw), 3840))
        self.assertAlmostEqual(dominant_freq(mono, 16000), 440.0, delta=1.0)

    def test_streaming_matches_one_shot(self):
        raw = sine_48k()
        one = cb.StreamingResampler().downsample(raw)
        r = cb.StreamingResampler()
        streamed = b"".join(r.downsample(raw[i:i + 3840])
                            for i in range(0, len(raw), 3840))
        # Edge transient of the first frame aside, the bulk must match.
        self.assertEqual(len(streamed), len(one))
        a = np.frombuffer(streamed[6400:], dtype="<i2").astype(int)
        b = np.frombuffer(one[6400:], dtype="<i2").astype(int)
        self.assertLess(np.abs(a - b).max(), 200)

    def test_upsample_byte_counts_and_tone(self):
        raw = sine_48k()
        r = cb.StreamingResampler()
        mono = r.downsample(raw)
        r2 = cb.StreamingResampler()
        back = r2.upsample(mono)
        self.assertEqual(len(back), 192000)  # 1 s @ 48 kHz stereo s16
        stereo = np.frombuffer(back, dtype="<i2").astype(float)
        left = stereo[0::2].astype("<i2").tobytes()
        self.assertAlmostEqual(dominant_freq(left, 48000), 440.0, delta=1.0)
        self.assertGreater(np.abs(stereo).max(), 10000)  # amplitude survives

    def test_empty_input(self):
        r = cb.StreamingResampler()
        self.assertEqual(r.downsample(b""), b"")
        self.assertEqual(r.upsample(b""), b"")

    def test_odd_length_is_padded_not_lost(self):
        r = cb.StreamingResampler()
        out = r.downsample(b"\x01\x02\x03")  # 1.5 frames -> padded
        self.assertIsInstance(out, bytes)
        self.assertIsInstance(r.upsample(b"\x01\x02\x03"), bytes)


# ---------------------------------------------------------------- PcmAudioSource

class TestPcmAudioSource(unittest.TestCase):
    def test_exact_frames(self):
        src = cb.PcmAudioSource()
        src.feed(b"\x11" * 3840 * 2 + b"\x22" * 100)
        self.assertEqual(src.read(), b"\x11" * 3840)
        self.assertEqual(src.read(), b"\x11" * 3840)
        self.assertEqual(len(src.read()), 3840)  # 100 real + silence pad

    def test_starved_read_is_silence(self):
        src = cb.PcmAudioSource()
        self.assertEqual(src.read(), b"\x00" * 3840)

    def test_clear_drops_buffered_audio(self):
        src = cb.PcmAudioSource()
        src.feed(b"\x11" * 3840)
        src.clear()
        self.assertEqual(src.read(), b"\x00" * 3840)

    def test_finish_returns_empty_after_drain(self):
        src = cb.PcmAudioSource()
        src.feed(b"\x11" * 3840)
        src.finish()
        self.assertEqual(src.read(), b"\x11" * 3840)
        self.assertEqual(src.read(), b"")


# ---------------------------------------------------------------- interface

class TestDiscordAudioInterface(unittest.IsolatedAsyncioTestCase):
    async def test_output_feeds_source_and_interrupt_clears(self):
        loop = asyncio.get_running_loop()
        iface = cb.DiscordAudioInterface(loop)
        # 0.1 s of 16 kHz mono silence -> 0.1 s of 48 kHz stereo
        await iface.output(b"\x00" * 3200)
        frame = iface.source.read()
        self.assertEqual(len(frame), 3840)
        await iface.interrupt()
        self.assertEqual(iface.source.read(), b"\x00" * 3840)  # cleared -> silence

    async def test_interrupt_keeps_playback_alive(self):
        # Regression (6 Dec 2026): interrupt() used to vc.stop(), and
        # nothing ever restarted playback, so queued agent audio was
        # never heard. Playback must keep running through an interrupt.
        loop = asyncio.get_running_loop()
        iface = cb.DiscordAudioInterface(loop)
        vc = FakeVoiceRecvClient(FakeVoiceChannel([]))
        vc.play(iface.source)
        await iface.output(sine_16k_mono(seconds=1.0))
        self.assertGreater(iface.source.buffered_ms(), 500)
        await iface.interrupt()
        self.assertTrue(vc.is_playing(), "interrupt must not stop playback")
        self.assertIs(vc.source, iface.source)
        self.assertEqual(iface.source.buffered_ms(), 0)  # queue flushed
        # Agent audio after the interrupt flows straight through.
        await iface.output(sine_16k_mono(seconds=1.0))
        self.assertGreater(iface.source.buffered_ms(), 500)
        self.assertTrue(vc.is_playing())
        self.assertIs(vc.source, iface.source)
        await iface.stop()

    async def test_output_realistic_chunks_produce_non_silent_frames(self):
        # Regression check (6 Dec 2026): the unit tests fed output()
        # one big 1 s chunk, but the real SDK delivers agent audio as
        # small WS events (tens of ms each). A greeting is short — if
        # the resampler buffered without emitting or dropped the first
        # chunks, the greeting would be lost. Feed 20 mixed small
        # chunks and check the frames Discord would play are audible
        # from the very first one.
        loop = asyncio.get_running_loop()
        iface = cb.DiscordAudioInterface(loop)
        chunk_sizes = [1000, 800, 1600, 1000, 800, 1600, 1000, 800, 1600,
                       1000, 800, 1600, 1000, 800, 1600, 1000, 800, 1600,
                       1000, 800]
        total_samples = 0
        with self.assertLogs("convai", level="INFO") as logs:
            for n in chunk_sizes:
                chunk = sine_16k_mono(
                    seconds=n / 16000.0,
                    freq=440.0)
                # Keep the tone continuous across chunks: regenerate
                # with phase carried by the sample offset.
                total_samples += n
                await iface.output(chunk)
        self.assertEqual(iface.output_calls, len(chunk_sizes))
        self.assertEqual(iface.output_bytes_in, total_samples * 2)
        self.assertGreater(iface.output_bytes_out, 0)
        # ~1.4 s of audio buffered (1388 ms for these chunk sizes).
        self.assertAlmostEqual(iface.source.buffered_ms(),
                               total_samples / 16.0, delta=25)
        # First-output log fires exactly once per interface lifetime.
        first_logs = [line for line in logs.output
                      if "ConvAI first agent audio" in line]
        self.assertEqual(len(first_logs), 1)
        self.assertIn("source buffered=", first_logs[0])
        # Drain like Discord's player thread: every 20 ms frame must be
        # audible from the first one — no priming loss, no dropped start.
        frames = []
        while iface.source.buffered_ms() > 0:
            frames.append(iface.source.read())
        self.assertTrue(frames, "no frames drained")
        audible = 0
        for frame in frames:
            amp = np.abs(np.frombuffer(frame, dtype="<i2").astype(float)).max()
            if amp > 1000:
                audible += 1
        first_amp = np.abs(
            np.frombuffer(frames[0], dtype="<i2").astype(float)).max()
        self.assertGreater(first_amp, 1000,
                           "first frame must be audible, not FIR silence")
        self.assertGreaterEqual(audible, len(frames) - 1,
                                "nearly every frame must be audible")
        await iface.stop()

    async def test_interrupt_counted_and_logged(self):
        loop = asyncio.get_running_loop()
        iface = cb.DiscordAudioInterface(loop)
        await iface.output(sine_16k_mono(seconds=1.0))
        self.assertEqual(iface.interrupt_calls, 0)
        with self.assertLogs("convai", level="INFO") as logs:
            await iface.interrupt()
        self.assertEqual(iface.interrupt_calls, 1)
        self.assertEqual(iface.source.buffered_ms(), 0)
        self.assertTrue(any("ConvAI interrupt: clearing" in line
                            for line in logs.output))
        await iface.stop()

    async def test_feeder_delivers_4000_sample_chunks(self):
        loop = asyncio.get_running_loop()
        iface = cb.DiscordAudioInterface(loop)
        got = []
        await iface.start(lambda audio: got.append(audio))
        # 1 s of Ben's audio (48 kHz stereo) -> 16000 mono samples
        iface.feed_pcm(sine_48k(seconds=1.0))
        await asyncio.sleep(0.3)
        await iface.stop()
        self.assertTrue(got, "feeder delivered nothing")
        for chunk in got:
            self.assertEqual(len(chunk), 8000, "chunks must be 4000 samples (8000 bytes)")
        self.assertGreaterEqual(len(got), 4)
        self.assertGreater(iface.frames_received, 0)


# ---------------------------------------------------------------- sink

class TestBridgeSink(unittest.IsolatedAsyncioTestCase):
    async def test_ben_audio_forwarded_others_dropped(self):
        bot = FakeBot()
        session = cb.ConvaiSession(bot, FakeVoiceChannel([]), FakeTextChannel(),
                                   "/tmp/nonexistent-state.json")
        iface = cb.DiscordAudioInterface(asyncio.get_running_loop())
        session.interface = iface
        await iface.start(lambda audio: None)
        sink = cb.make_bridge_sink(session)
        ben_pcm = b"\x01" * 3840
        sink.write(FakeUser(bot.ben_id), FakeData(ben_pcm))
        self.assertEqual(iface.frames_received, 1)
        sink.write(FakeUser(12345), FakeData(ben_pcm))  # someone else
        sink.write(None, FakeData(ben_pcm))             # no user
        sink.write(FakeUser(bot.ben_id), FakeData(b""))  # empty
        self.assertEqual(iface.frames_received, 1)  # nothing else got through
        await iface.stop()

    async def test_sink_follows_reconnected_interface(self):
        bot = FakeBot()
        session = cb.ConvaiSession(bot, FakeVoiceChannel([]), FakeTextChannel(),
                                   "/tmp/nonexistent-state.json")
        old = cb.DiscordAudioInterface(asyncio.get_running_loop())
        session.interface = old
        await old.start(lambda audio: None)
        sink = cb.make_bridge_sink(session)
        new = cb.DiscordAudioInterface(asyncio.get_running_loop())
        session.interface = new  # what _create_conversation does on reconnect
        await new.start(lambda audio: None)
        sink.write(FakeUser(bot.ben_id), FakeData(b"\x01" * 3840))
        self.assertEqual(old.frames_received, 0)
        self.assertEqual(new.frames_received, 1)
        await old.stop()
        await new.stop()


# ---------------------------------------------------------------- counters

class TestCounters(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.state = str(Path(self.tmpdir.name) / "state.json")

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_round_trip_and_other_keys_preserved(self):
        Path(self.state).write_text(json.dumps({"sent_replies": 7}))
        cb.add_minutes(self.state, 3)
        cb.add_minutes(self.state, 2)
        data = json.loads(Path(self.state).read_text())
        self.assertEqual(data["sent_replies"], 7)
        monthly, daily = cb.minutes_used(self.state)
        self.assertEqual((monthly, daily), (5, 5))

    def test_missing_file_starts_empty(self):
        self.assertEqual(cb.minutes_used(self.state), (0, 0))


# ---------------------------------------------------------------- session

class TestConvaiSession(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.state = str(Path(self.tmpdir.name) / "state.json")
        self._old_key = os.environ.get("ELEVENLABS_API_KEY")
        os.environ["ELEVENLABS_API_KEY"] = "test-key"
        make_fake_elevenlabs()

    def tearDown(self):
        remove_fake_elevenlabs()
        if self._old_key is None:
            os.environ.pop("ELEVENLABS_API_KEY", None)
        else:
            os.environ["ELEVENLABS_API_KEY"] = self._old_key
        self.tmpdir.cleanup()

    def _session(self, bot=None):
        bot = bot or FakeBot()
        channel = FakeVoiceChannel([FakeUser(bot.ben_id)])
        return cb.ConvaiSession(bot, channel, FakeTextChannel(), self.state), bot

    async def test_stop_summary_contains_counters(self):
        # The stop summary is the verdict for the next live test: it
        # must report output flow, input frames, and whether anyone
        # was heard, in one line.
        session, bot = self._session()
        with self.assertLogs("convai", level="INFO") as logs:
            status, _ = await session.start()
            self.assertEqual(status, "live")
            # Fake SDK already fed 0.15 s of silence (1 output call);
            # add a real tone chunk, then drive both callbacks.
            await session.interface.output(sine_16k_mono(seconds=0.5))
            await session._on_user_transcript("hello bot")
            await session._on_agent_response("hello Ben")
            await session.stop()
        summary = [line for line in logs.output
                   if "ConvAI session audio summary" in line]
        self.assertEqual(len(summary), 1)
        line = summary[0]
        self.assertIn("output calls=2", line)
        self.assertIn("user_transcript=True", line)
        self.assertIn("agent_responses=1", line)
        self.assertIn("frames_received=0", line)
        self.assertIn("interrupts=0", line)
        self.assertIn("errors=0", line)

    async def test_stop_summary_with_zero_output(self):
        # A session that never got agent audio must still log the
        # summary — output calls=0 is itself the diagnosis.
        session, bot = self._session()
        session._create_conversation()  # interface exists, never started
        with self.assertLogs("convai", level="INFO") as logs:
            await session.stop()
        summary = [line for line in logs.output
                   if "ConvAI session audio summary" in line]
        self.assertEqual(len(summary), 1)
        self.assertIn("output calls=0", summary[0])
        self.assertIn("user_transcript=False", summary[0])
        self.assertIn("agent_responses=0", summary[0])

    async def test_start_live_and_stop_records_minutes(self):
        session, bot = self._session()
        status, message = await session.start()
        self.assertEqual(status, "live", message)
        self.assertIs(bot.convai_session, session)
        self.assertTrue(session.live)
        # Drive the callbacks the SDK would fire.
        await session._on_user_transcript("hello bot")
        await session._on_agent_response("hello Ben")
        self.assertEqual(bot.transcripts, [(session.where, "hello bot")])
        self.assertEqual(bot.replies, [(session.where, "hello Ben")])
        result = await session.stop()
        self.assertEqual(result, "Left the voice channel.")
        self.assertIsNone(bot.convai_session)
        monthly, daily = cb.minutes_used(self.state)
        self.assertEqual((monthly, daily), (1, 1))  # min 1 minute once live
        self.assertTrue(any("session ended" in text for _, text in bot.replies))

    async def test_start_plays_live_source(self):
        # Regression (6 Dec 2026): start() never called vc.play(), so
        # the agent's audio queued in PcmAudioSource and was never
        # heard. The live source must be playing after start, and agent
        # audio fed via output() must be reachable from it.
        session, bot = self._session()
        status, message = await session.start()
        self.assertEqual(status, "live", message)
        vc = session.vc
        self.assertTrue(vc.is_playing(), "vc.play() must run on start")
        self.assertIs(vc.source, session.interface.source,
                      "the playing source must be the live interface source")
        self.assertIn(session.interface.source, vc.played)
        # The fake SDK already fed 0.15 s of silence; feed a real tone
        # and check it lands in the source Discord is playing.
        await session.interface.output(sine_16k_mono(seconds=1.0))
        self.assertGreater(session.interface.source.buffered_ms(), 500)
        self.assertIs(vc.source, session.interface.source)
        await session.stop()

    async def test_reconnect_restarts_playback_with_new_source(self):
        # A reconnect swaps the interface (and its source) — playback
        # must follow the NEW source, not keep playing the dead one.
        session, bot = self._session()
        status, _ = await session.start()
        self.assertEqual(status, "live")
        old_iface = session.interface
        old_source = old_iface.source
        self.assertIs(session.vc.source, old_source)
        await session._on_disconnect(types.SimpleNamespace(reason="error"))
        self.assertTrue(session.live)
        self.assertIsNot(session.interface, old_iface)
        self.assertIsNot(session.interface.source, old_source)
        self.assertTrue(session.vc.is_playing())
        self.assertIs(session.vc.source, session.interface.source,
                      "playback must follow the reconnected source")
        self.assertIn(session.interface.source, session.vc.played)
        await session.stop()

    async def test_daily_cap_refuses(self):
        cb.add_minutes(self.state, cb.DAILY_CAP_MINUTES)
        session, bot = self._session()
        status, message = await session.start()
        self.assertEqual(status, "error")
        self.assertIn("cap", message)
        self.assertIsNone(bot.convai_session)

    async def test_monthly_overage_needs_confirm_and_force_bypasses(self):
        # Monthly >= 75 but daily below the 60 cap (accrued over days).
        cb.save_convai_counters(self.state, {
            "monthly": {cb._month_key(): cb.MONTHLY_INCLUDED_MINUTES},
            "daily": {cb._day_key(): 10},
        })
        session, bot = self._session()
        status, message = await session.start()
        self.assertEqual(status, "needs_confirm")
        self.assertIn("75", message)
        session2, bot2 = self._session()
        session2.force = True
        status2, _ = await session2.start()
        self.assertEqual(status2, "live")
        await session2.stop()

    async def test_sdk_start_failure_falls_back(self):
        session, bot = self._session()
        orig = cb.ConvaiSession._create_conversation

        def failing_create(self):
            conv = orig(self)
            conv.fail_start = True
            return conv

        session._create_conversation = failing_create.__get__(session, cb.ConvaiSession)
        status, message = await session.start()
        self.assertEqual(status, "fallback")
        self.assertIsNone(bot.convai_session)
        # _disconnect_only() disconnects the voice client and clears it.
        self.assertIsNone(session.vc)
        self.assertIsNotNone(session.channel._vc)
        self.assertFalse(session.channel._vc.connected)

    async def test_watchdog_idle_leaves(self):
        with mock.patch.object(cb, "WATCHDOG_INTERVAL_SECONDS", 0.05), \
             mock.patch.object(cb, "IDLE_LEAVE_SECONDS", 0.05), \
             mock.patch.object(cb, "SESSION_CAP_SECONDS", 3600), \
             mock.patch.object(cb, "SESSION_WARN_SECONDS", 3600):
            session, bot = self._session()
            status, _ = await session.start()
            self.assertEqual(status, "live")
            await asyncio.sleep(0.4)
            self.assertFalse(session.live)
            self.assertIsNone(bot.convai_session)

    async def test_watchdog_ben_gone_leaves(self):
        with mock.patch.object(cb, "WATCHDOG_INTERVAL_SECONDS", 0.05), \
             mock.patch.object(cb, "IDLE_LEAVE_SECONDS", 3600), \
             mock.patch.object(cb, "SESSION_CAP_SECONDS", 3600), \
             mock.patch.object(cb, "SESSION_WARN_SECONDS", 3600), \
             mock.patch.object(cb, "BEN_GONE_GRACE_SECONDS", 0.05):
            session, bot = self._session()
            status, _ = await session.start()
            self.assertEqual(status, "live")
            session.last_user_at = time.monotonic()  # keep idle away
            session.vc.channel.members = []  # Ben left
            await asyncio.sleep(0.4)
            self.assertFalse(session.live)

    async def test_disconnect_reconnects_once_then_stops(self):
        session, bot = self._session()
        status, _ = await session.start()
        self.assertEqual(status, "live")
        first = session.conversation
        # First disconnect (error): reconnects with a NEW conversation.
        await session._on_disconnect(types.SimpleNamespace(reason="error"))
        self.assertTrue(session.live)
        self.assertIsNot(session.conversation, first)
        # Second disconnect (error): no more reconnects — session ends.
        await session._on_disconnect(types.SimpleNamespace(reason="error"))
        self.assertFalse(session.live)
        await session.stop()

    async def test_disconnect_user_reason_ends_session(self):
        session, bot = self._session()
        status, _ = await session.start()
        self.assertEqual(status, "live")
        await session._on_disconnect(types.SimpleNamespace(reason="user"))
        self.assertFalse(session.live)
        await session.stop()


class TestAvailability(unittest.TestCase):
    def test_convai_available_reports_sdk_missing(self):
        # Hermetic (6 Dec 2026): merely removing the fake is not
        # enough — the VM has the real elevenlabs installed, so the
        # import would succeed and report a missing API key instead.
        # Block the import outright so the SDK-missing path is what
        # is actually exercised.
        remove_fake_elevenlabs()
        marker = object()
        saved = sys.modules.get("elevenlabs", marker)
        sys.modules["elevenlabs"] = None  # None entry -> ImportError
        try:
            ok, reason = cb.convai_available()
        finally:
            if saved is marker:
                sys.modules.pop("elevenlabs", None)
            else:
                sys.modules["elevenlabs"] = saved
        self.assertFalse(ok)
        self.assertIn("SDK not installed", reason)


if __name__ == "__main__":
    unittest.main(verbosity=2)
