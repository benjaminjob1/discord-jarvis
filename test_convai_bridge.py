#!/usr/bin/env python3
"""Tests for the ElevenLabs ConvAI realtime voice bridge (convai_bridge.py).

Mocked throughout: no network, no ElevenLabs call, no live Discord
connection. Stdlib unittest only (same convention as the other suites).
Run: .venv/bin/python test_convai_bridge.py
"""
import asyncio
import json
import os
import struct
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import discord
import discord.opus as _discord_opus
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import botchat  # noqa: E402
import convai_bridge as cb  # noqa: E402
import voice_state  # noqa: E402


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
            self.context_updates = []
            self.user_messages = []
            # Raise RuntimeError (socket not up yet) this many times
            # from send_contextual_update, then succeed.
            self.fail_context_updates = 0

        async def start_session(self):
            if self.fail_start:
                raise RuntimeError("fake WS failure")
            self.started = True
            await self.audio_interface.start(self._feed)
            await self.audio_interface.output(b"\x00" * 4800)  # silence

        async def _feed(self, audio):
            pass

        async def send_contextual_update(self, text):
            if self.fail_context_updates > 0:
                self.fail_context_updates -= 1
                raise RuntimeError(
                    "Session not started or websocket not connected.")
            self.context_updates.append(text)

        async def send_user_message(self, text):
            self.user_messages.append(text)

        async def end_session(self):
            self.ended = True
            await self.audio_interface.stop()

        async def wait_for_session_end(self):
            return "conv_fake123"

    class FakeClientTools:
        """Mirrors the real SDK ClientTools surface convai_bridge uses:
        register(name, handler, is_async) + is_registered(name)."""

        def __init__(self, loop=None):
            self.loop = loop
            self.tools = {}

        def register(self, tool_name, handler, is_async=False):
            if tool_name in self.tools:
                raise ValueError(f"Tool '{tool_name}' is already registered")
            self.tools[tool_name] = (handler, is_async)

        def is_registered(self, tool_name):
            return tool_name in self.tools

        def start(self):
            pass

        def stop(self):
            pass

    pkg.ElevenLabs = FakeClient
    mod.AsyncAudioInterface = FakeAudioInterface
    mod.AsyncConversation = FakeConversation
    mod.ClientTools = FakeClientTools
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
        self.id = 808501366619504670  # BXR voice channel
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
        self.id = 820169450070343720
        self.sent = []

    async def send(self, content):
        self.sent.append(content)
        return None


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
        displays = {"otherbot": "OtherBot", "jarvis": "Jarvis"}
        self.bot_cfg = {"name": displays.get(bot_name, bot_name)}
        self.other_display = ("Jarvis" if bot_name == "otherbot"
                              else "OtherBot")
        # The peer's Discord user id (OTHER_BOT_IDS in bot.py — keyed
        # by THIS bot's name, value is the OTHER bot's id).
        peer_ids = {"otherbot": 1578790788773449888,  # JarvisBot#8151
                    "jarvis": 1578782262445609020}  # OtherBot#1470
        self.other_bot_id = peer_ids.get(bot_name)
        # This bot's own Discord user id (the login lines prove it:
        # OtherBot#1470 is 1578782262445609020, JarvisBot#8151 is
        # 1578790788773449888). The sink must drop its own id — a bot
        # never receives its own audio back from Discord.
        own_ids = {"otherbot": 1578782262445609020,
                   "jarvis": 1578790788773449888}
        self.discord_id = own_ids.get(bot_name)
        self.other_address_names = (("jarvis",) if bot_name == "otherbot"
                                    else ("otherbot", "neon otter"))
        self.address_names = (("otherbot", "neon otter")
                              if bot_name == "otherbot" else ("jarvis",))

    def append_voice_transcript(self, where, text, speaker=None,
                                speaker_id=None):
        self.transcripts.append((where, text, speaker))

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
        # The peer bot's audio reaches the session too (6 Dec 2026,
        # bot-to-bot voice) — matched by Discord user id, never a name.
        sink.write(FakeUser(bot.other_bot_id), FakeData(ben_pcm))
        self.assertEqual(iface.frames_received, 2)
        # The bot's OWN id is dropped (a bot never receives its own
        # audio back) — this also guards the peer-id mapping: if
        # other_bot_id were ever the bot's own id, this would fail.
        sink.write(FakeUser(bot.discord_id), FakeData(ben_pcm))
        self.assertEqual(iface.frames_received, 2)
        sink.write(FakeUser(12345), FakeData(ben_pcm))  # someone else
        sink.write(None, FakeData(ben_pcm))             # no user
        sink.write(FakeUser(bot.ben_id), FakeData(b""))  # empty
        self.assertEqual(iface.frames_received, 2)  # nothing else got through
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
        # Drive the callbacks the SDK would fire. The agent response
        # is recorded only once its audio is actually played (deferred
        # recording, 6 Dec 2026) — so drive output() after the
        # response before asserting the inbox entry.
        await session._on_user_transcript("hello bot")
        await session._on_agent_response("hello Ben")
        self.assertEqual(bot.replies, [])
        await session.interface.output(sine_16k_mono(seconds=0.5))
        self.assertEqual(bot.transcripts, [(session.where, "hello bot", None)])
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


class TestConvaiVoiceLeave(unittest.IsolatedAsyncioTestCase):
    """Named voice leave + confirmation gate + auto-leave when alone
    (8 Dec 2026): a leave naming one bot ends only that bot's
    session; a weak leave asks Ben to confirm first; no humans left
    in the channel ends the session after /alone-timeout."""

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

    @staticmethod
    def _bot_member(user_id):
        member = FakeUser(user_id)
        member.bot = True
        return member

    async def _live(self, bot=None):
        session, bot = self._session(bot)
        status, _ = await session.start()
        self.assertEqual(status, "live")
        return session, bot

    async def test_clear_named_leave_ends_only_named_bot(self):
        session, _ = await self._live(FakeBot("otherbot"))
        await session._on_user_transcript("OtherBot, leave please")
        self.assertFalse(session.live)

    async def test_named_other_leave_stays(self):
        session, _ = await self._live(FakeBot("jarvis"))
        await session._on_user_transcript("OtherBot, leave please")
        self.assertTrue(session.live)

    async def test_unnamed_and_both_leave_end_session(self):
        for text in ("leave please", "both leave please",
                     "both of you leave please"):
            session, _ = await self._live()
            await session._on_user_transcript(text)
            self.assertFalse(session.live, text)

    async def test_weak_leave_asks_instead_of_leaving(self):
        session, _ = await self._live(FakeBot("otherbot"))
        await session._on_user_transcript(
            "Ne-NeonOtherBot, uh, le-leave, please, please.")
        self.assertTrue(session.live)
        self.assertIsNotNone(session._pending_leave_confirm_at)
        injected = session.conversation.user_messages
        self.assertEqual(len(injected), 1)
        self.assertIn("leave", injected[0].lower())

    async def test_weak_leave_yes_leaves(self):
        session, _ = await self._live(FakeBot("otherbot"))
        await session._on_user_transcript(
            "Ne-NeonOtherBot, uh, le-leave, please, please.")
        self.assertTrue(session.live)
        await session._on_user_transcript("yes")
        self.assertFalse(session.live)

    async def test_weak_leave_no_stays(self):
        session, _ = await self._live(FakeBot("otherbot"))
        await session._on_user_transcript(
            "Ne-NeonOtherBot, uh, le-leave, please, please.")
        await session._on_user_transcript("no")
        self.assertTrue(session.live)
        self.assertIsNone(session._pending_leave_confirm_at)

    async def test_weak_leave_other_answer_drops_flag(self):
        session, _ = await self._live(FakeBot("otherbot"))
        await session._on_user_transcript(
            "Ne-NeonOtherBot, uh, le-leave, please, please.")
        await session._on_user_transcript("what do you mean")
        self.assertTrue(session.live)
        self.assertIsNone(session._pending_leave_confirm_at)

    async def test_expired_confirmation_ignored(self):
        session, _ = await self._live(FakeBot("otherbot"))
        session._pending_leave_confirm_at = time.monotonic() - 120
        await session._on_user_transcript("yes")
        self.assertTrue(session.live)
        self.assertIsNone(session._pending_leave_confirm_at)

    async def test_garbled_other_name_stays_and_does_not_ask(self):
        # The garbled name is the OTHER bot's: this bot stays silent
        # and asks nothing — the other bot's session asks.
        session, _ = await self._live(FakeBot("jarvis"))
        await session._on_user_transcript(
            "Ne-NeonOtherBot, uh, le-leave, please, please.")
        self.assertTrue(session.live)
        self.assertEqual(session.conversation.user_messages, [])

    async def test_leave_log_names_the_bot(self):
        session, _ = await self._live(FakeBot("otherbot"))
        with self.assertLogs("convai", level="INFO") as logs:
            await session._on_user_transcript("OtherBot, leave please")
        leave = [line for line in logs.output
                 if "Voice leave requested" in line]
        self.assertEqual(len(leave), 1)
        self.assertIn("[otherbot]", leave[0])

    async def test_watchdog_alone_leaves(self):
        with mock.patch.object(cb, "WATCHDOG_INTERVAL_SECONDS", 0.05), \
             mock.patch.object(cb, "IDLE_LEAVE_SECONDS", 3600), \
             mock.patch.object(cb, "SESSION_CAP_SECONDS", 3600), \
             mock.patch.object(cb, "SESSION_WARN_SECONDS", 3600), \
             mock.patch.object(cb, "BEN_GONE_GRACE_SECONDS", 3600), \
             mock.patch.object(botchat, "alone_timeout_setting",
                               return_value=0.05):
            session, bot = await self._live()
            session.last_user_at = time.monotonic()  # keep idle away
            session.vc.channel.members = [
                self._bot_member(1578782262445609020),
                self._bot_member(1578790788773449888)]
            await asyncio.sleep(0.4)
            self.assertFalse(session.live)

    async def test_watchdog_alone_timer_cancels_on_human_return(self):
        with mock.patch.object(cb, "WATCHDOG_INTERVAL_SECONDS", 0.05), \
             mock.patch.object(cb, "IDLE_LEAVE_SECONDS", 3600), \
             mock.patch.object(cb, "SESSION_CAP_SECONDS", 3600), \
             mock.patch.object(cb, "SESSION_WARN_SECONDS", 3600), \
             mock.patch.object(cb, "BEN_GONE_GRACE_SECONDS", 3600), \
             mock.patch.object(botchat, "alone_timeout_setting",
                               return_value=0.4):
            session, bot = await self._live()
            session.last_user_at = time.monotonic()
            bots_only = [self._bot_member(1578782262445609020),
                         self._bot_member(1578790788773449888)]
            session.vc.channel.members = list(bots_only)
            await asyncio.sleep(0.15)
            # The timer armed (two ticks saw no humans) but has not
            # fired yet; a human rejoining now cancels it.
            self.assertIsNotNone(session._alone_since)
            session.vc.channel.members = list(bots_only) + [FakeUser(bot.ben_id)]
            await asyncio.sleep(0.5)
            self.assertTrue(session.live)
            self.assertIsNone(session._alone_since)

    async def test_watchdog_alone_off_stays(self):
        with mock.patch.object(cb, "WATCHDOG_INTERVAL_SECONDS", 0.05), \
             mock.patch.object(cb, "IDLE_LEAVE_SECONDS", 3600), \
             mock.patch.object(cb, "SESSION_CAP_SECONDS", 3600), \
             mock.patch.object(cb, "SESSION_WARN_SECONDS", 3600), \
             mock.patch.object(cb, "BEN_GONE_GRACE_SECONDS", 3600), \
             mock.patch.object(botchat, "alone_timeout_setting",
                               return_value=None):
            session, bot = await self._live()
            session.last_user_at = time.monotonic()
            session.vc.channel.members = []
            await asyncio.sleep(0.4)
            self.assertTrue(session.live)


class TestLoopGuardFix(unittest.IsolatedAsyncioTestCase):
    """The 6 Dec 2026 loop-guard fix: the peer-exchange cap must be
    a recoverable backstop, not a one-way ratchet. Drives the real
    gate (voice_output_action) with a live peer session registered
    in the tmpdir state file."""

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.state = str(Path(self.tmpdir.name) / "state.json")
        self.base = Path(self.tmpdir.name)
        self.channel = 808501366619504670  # BXR voice channel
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
        return cb.ConvaiSession(bot, channel, FakeTextChannel(),
                                self.state), bot

    async def _live_with_peer(self, partner=None):
        """A live session with the peer registered (so the output
        gate runs). Returns (session, bot). The partner is set
        explicitly even when None: registering the peer now sets it
        to "both" (6 Dec 2026, repeat-cap fix — partner race), so a
        None here must overwrite that, or the test's "no partner
        yet" setup would silently become "both"."""
        session, bot = self._session()
        status, _ = await session.start()
        self.assertEqual(status, "live")
        voice_state.register_voice_session(self.base, self.channel,
                                           "jarvis")
        voice_state.set_active_partner(self.base, self.channel,
                                       partner)
        # The start-time output cached peer-live=False; force a
        # re-read now the peer is registered.
        session._peer_live_cache = (0.0, False)
        return session, bot

    async def _peer_turn(self, session, text, ben_frames=0,
                         peer_frames=10):
        """Drive one peer-attributed transcript (frame counts set by
        hand — the sink tags them in production)."""
        session.interface._turn_frames = {"ben": ben_frames,
                                          "peer": peer_frames}
        await session._on_user_transcript(text)

    async def test_silent_response_does_not_burn_cap(self):
        # Disposition is checked BEFORE the guard counts (fix 3): a
        # peer turn this bot was never going to play (partner None
        # -> "silent") must not consume one of the cap's exchanges.
        session, _bot = await self._live_with_peer(partner=None)
        await self._peer_turn(session, "some peer words here")
        self.assertEqual(session._turn_disposition, "silent")
        await session._on_agent_response("a reply Ben never hears")
        await session.interface.output(sine_16k_mono(seconds=0.5))
        self.assertEqual(session.interface.gated_dropped_chunks, 1)
        self.assertEqual(
            voice_state.peer_exchange_count(self.base, self.channel), 0)
        await session.stop()

    async def test_fragment_peer_turn_does_not_count(self):
        # Garbled peer audio ("...") never counts toward the cap
        # (fix 7); the next real peer turn counts once.
        session, _bot = await self._live_with_peer(partner="both")
        await self._peer_turn(session, "...")
        self.assertTrue(session._turn_is_fragment)
        await session._on_agent_response("yeah?")
        await session.interface.output(sine_16k_mono(seconds=0.5))
        self.assertEqual(
            voice_state.peer_exchange_count(self.base, self.channel), 0)
        await self._peer_turn(
            session, "what do you think of virtual reality")
        self.assertFalse(session._turn_is_fragment)
        await session._on_agent_response("VR is great")
        await session.interface.output(sine_16k_mono(seconds=0.5))
        self.assertEqual(
            voice_state.peer_exchange_count(self.base, self.channel), 1)
        await session.stop()

    async def test_ben_frames_over_peer_audio_reset_cap(self):
        # A Ben turn spoken over peer audio is attributed "peer" by
        # majority — but any Ben frames at all reset the cap (fix 4).
        session, _bot = await self._live_with_peer(partner=None)
        for _ in range(voice_state.MAX_PEER_EXCHANGES):
            self.assertTrue(
                voice_state.try_peer_exchange(self.base, self.channel))
        self.assertFalse(
            voice_state.try_peer_exchange(self.base, self.channel))
        await self._peer_turn(session, "some peer words here",
                              ben_frames=2, peer_frames=10)
        # Ben-frames steering (6 Dec 2026, repeat-cap fix): any Ben
        # frames make the turn a Ben turn for disposition, even when
        # the frame majority says "peer".
        self.assertEqual(session._turn_speaker, "ben")
        self.assertEqual(
            voice_state.peer_exchange_count(self.base, self.channel), 0)
        self.assertTrue(
            voice_state.try_peer_exchange(self.base, self.channel))
        await session.stop()

    async def test_guard_drop_sends_no_correction(self):
        # A guard-dropped response must not prompt the agent with a
        # correction — the correction itself sustained the 6 Dec echo
        # loop (fix 6).
        session, _bot = await self._live_with_peer(partner="both")
        for _ in range(voice_state.MAX_PEER_EXCHANGES):
            self.assertTrue(
                voice_state.try_peer_exchange(self.base, self.channel))
        await self._peer_turn(
            session, "what do you think of virtual reality")
        await session._on_agent_response("VR is great")
        await session.interface.output(sine_16k_mono(seconds=0.5))
        self.assertEqual(session.interface.gated_dropped_chunks, 1)
        self.assertFalse(any(
            "exchange cap" in update
            for update in session.conversation.context_updates))
        await session.stop()

    async def test_reset_peer_guard(self):
        # Ben typing in the session's text channel resets the cap
        # (fix 4) — the on_message hook calls this method.
        session, _bot = await self._live_with_peer(partner="both")
        for _ in range(voice_state.MAX_PEER_EXCHANGES):
            self.assertTrue(
                voice_state.try_peer_exchange(self.base, self.channel))
        self.assertFalse(
            voice_state.try_peer_exchange(self.base, self.channel))
        session.reset_peer_guard()
        self.assertEqual(
            voice_state.peer_exchange_count(self.base, self.channel), 0)
        self.assertTrue(
            voice_state.try_peer_exchange(self.base, self.channel))
        await session.stop()

    async def test_new_session_starts_at_zero(self):
        # Starting a session resets the cap (fix 1): a session that
        # ended capped never hands its cap to the next one.
        for _ in range(voice_state.MAX_PEER_EXCHANGES):
            self.assertTrue(
                voice_state.try_peer_exchange(self.base, self.channel))
        self.assertFalse(
            voice_state.try_peer_exchange(self.base, self.channel))
        session, _bot = self._session()
        status, _ = await session.start()
        self.assertEqual(status, "live")
        self.assertEqual(
            voice_state.peer_exchange_count(self.base, self.channel), 0)
        await session.stop()


class TestRepeatCapFix(unittest.IsolatedAsyncioTestCase):
    """The 6 Dec 2026 repeat-cap fix (Ben's rule: the back-and-forth
    should CONTINUE, but the same line must not repeat more than
    2-3 times): a tripped cap drops ALL chunks of the response, the
    same line is suppressed on its 3rd occurrence, Ben's
    mid-loop interjections are obeyed, and corrections stop feeding
    the loop. Drives the real gate with a live peer session, like
    TestLoopGuardFix."""

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.state = str(Path(self.tmpdir.name) / "state.json")
        self.base = Path(self.tmpdir.name)
        self.channel = 808501366619504670  # BXR voice channel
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
        return cb.ConvaiSession(bot, channel, FakeTextChannel(),
                                self.state), bot

    async def _live_with_peer(self, partner="both"):
        session, bot = self._session()
        status, _ = await session.start()
        self.assertEqual(status, "live")
        voice_state.register_voice_session(self.base, self.channel,
                                           "jarvis")
        voice_state.set_active_partner(self.base, self.channel,
                                       partner)
        session._peer_live_cache = (0.0, False)
        return session, bot

    async def _peer_turn(self, session, text, ben_frames=0,
                         peer_frames=10):
        session.interface._turn_frames = {"ben": ben_frames,
                                          "peer": peer_frames}
        await session._on_user_transcript(text)

    async def _ben_turn(self, session, text):
        session.interface._turn_frames = {"ben": 10, "peer": 0}
        await session._on_user_transcript(text)

    async def _respond(self, session, text, chunks=1):
        """Drive one agent response through the gate: `chunks`
        output() calls (one gate evaluation each)."""
        await session._on_agent_response(text)
        for _ in range(chunks):
            await session.interface.output(sine_16k_mono(seconds=0.5))

    async def test_cap_trip_drops_all_chunks(self):
        # The one-chunk hole (6 Dec 2026): a tripped cap used to
        # drop only the first ~20 ms chunk and play the rest of the
        # phrase. Now every chunk of the response is dropped and
        # nothing is played.
        session, _bot = await self._live_with_peer(partner="both")
        for _ in range(voice_state.MAX_PEER_EXCHANGES):
            self.assertTrue(
                voice_state.try_peer_exchange(self.base, self.channel))
        await self._peer_turn(
            session, "what do you think of virtual reality")
        # The fake SDK plays silence at start, so baseline the
        # played bytes here: the capped response must add none.
        played_before = session.interface.output_bytes_out
        await self._respond(session, "VR is great", chunks=3)
        self.assertEqual(session.interface.gated_dropped_chunks, 3)
        self.assertEqual(session.interface.output_bytes_out, played_before)
        await session.stop()

    async def test_repeat_suppressed_on_third_occurrence(self):
        # Same line twice: allowed (buffered for the floor, not
        # dropped). Third time: suppressed — all chunks dropped, the
        # agent nudged to vary, and the exchange cap NOT burned.
        session, _bot = await self._live_with_peer(partner="both")
        line = "We're ready when you are, Ben."
        for _ in range(2):
            await self._peer_turn(
                session, "what do you think of virtual reality")
            await self._respond(session, line)
            self.assertFalse(session._response_gated_drop)
            self.assertEqual(session.interface.gated_dropped_chunks, 0)
        await self._peer_turn(
            session, "what do you think of virtual reality")
        played_before = session.interface.output_bytes_out
        await self._respond(session, line, chunks=2)
        self.assertTrue(session._response_gated_drop)
        self.assertEqual(session.interface.gated_dropped_chunks, 2)
        self.assertEqual(session.interface.output_bytes_out, played_before)
        self.assertTrue(any(
            "said that same line twice" in update
            for update in session.conversation.context_updates))
        # The suppressed response did not burn an exchange: only
        # the two allowed ones counted.
        self.assertEqual(
            voice_state.peer_exchange_count(self.base, self.channel), 2)
        await session.stop()

    async def test_repeat_stutter_variant_counts_as_same(self):
        session, _bot = await self._live_with_peer(partner="both")
        clean = "We're ready when you are, Ben."
        stuttered = ("We're, we're ready, ready when you, when you "
                     "are, Ben, Ben.")
        await self._peer_turn(session, "hello there, bot")
        await self._respond(session, clean)
        self.assertFalse(session._response_gated_drop)
        await self._peer_turn(session, "hello there, bot")
        await self._respond(session, stuttered)
        self.assertFalse(session._response_gated_drop)
        await self._peer_turn(session, "hello there, bot")
        await self._respond(session, clean)
        self.assertTrue(session._response_gated_drop)
        await session.stop()

    async def test_different_lines_not_suppressed(self):
        session, _bot = await self._live_with_peer(partner="both")
        for line in ("We're ready when you are, Ben.",
                     "Indeed, sir. We are at your disposal.",
                     "Are you still there, Ben?"):
            await self._peer_turn(session, "hello there, bot")
            await self._respond(session, line)
            self.assertFalse(session._response_gated_drop)
        self.assertEqual(session.interface.gated_dropped_chunks, 0)
        await session.stop()

    async def test_ben_frames_steer_peer_majority_turn(self):
        # Ben's brief interjection over peer audio: the turn is
        # peer-majority by frames, but Ben is obeyed — the
        # disposition comes from the Ben path (naming this bot
        # answers; a peer turn would be "answer_both").
        session, _bot = await self._live_with_peer(partner="both")
        await self._peer_turn(session, "OtherBot what time is it",
                              ben_frames=2, peer_frames=10)
        self.assertEqual(session._turn_speaker, "ben")
        self.assertEqual(session._turn_disposition, "answer")
        await session.stop()

    async def test_peer_silent_drop_sends_no_correction(self):
        # A peer turn this bot stays silent for (partner is the
        # other bot alone) must not prompt the agent with a
        # correction — corrections feed the loop.
        session, _bot = await self._live_with_peer(partner="jarvis")
        await self._peer_turn(
            session, "what do you think of virtual reality")
        self.assertEqual(session._turn_disposition, "silent")
        await self._respond(session, "VR is great")
        self.assertEqual(session.interface.gated_dropped_chunks, 1)
        self.assertFalse(any(
            "addressing the other bot" in update
            for update in session.conversation.context_updates))
        await session.stop()

    async def test_ben_silent_drop_sends_correction(self):
        # The same drop for a BEN turn (Ben named the other bot)
        # still corrects the agent — that correction is true and
        # useful, and it cannot loop: Ben is the one talking.
        session, _bot = await self._live_with_peer(partner="jarvis")
        await self._ben_turn(session, "Jarvis, what time is it")
        self.assertEqual(session._turn_disposition, "silent")
        await self._respond(session, "The time is half past ten")
        self.assertEqual(session.interface.gated_dropped_chunks, 1)
        self.assertTrue(any(
            "addressing the other bot" in update
            for update in session.conversation.context_updates))
        await session.stop()

    async def test_peer_supersede_sends_no_correction(self):
        # A peer turn superseding a buffered peer response drops it
        # silently — no "a new turn arrived" correction.
        session, _bot = await self._live_with_peer(partner="both")
        await self._peer_turn(session, "hello there, bot")
        await self._respond(session, "Hello, I am here")
        self.assertGreater(session.interface.gated_bytes, 0)
        await self._peer_turn(session, "are you still there")
        self.assertEqual(session.interface.gated_bytes, 0)
        self.assertFalse(any(
            "new turn arrived" in update
            for update in session.conversation.context_updates))
        await session.stop()

    async def test_ben_supersede_sends_correction(self):
        # The same supersede for a BEN turn still corrects the
        # agent — Ben must know the response he never heard is gone.
        session, _bot = await self._live_with_peer(partner="both")
        await self._peer_turn(session, "hello there, bot")
        await self._respond(session, "Hello, I am here")
        self.assertGreater(session.interface.gated_bytes, 0)
        await self._ben_turn(session, "hello there")
        self.assertEqual(session.interface.gated_bytes, 0)
        self.assertTrue(any(
            "new turn arrived" in update
            for update in session.conversation.context_updates))
        await session.stop()


class TestVoicechatToggle(unittest.IsolatedAsyncioTestCase):
    """The /voicechat switch (6 Dec 2026, Ben: the bots would not
    stop talking to each other in voice). Off: a peer turn is never
    answered, only Ben — but the peer turn is still recorded into
    context, and no per-response correction is sent. On: peer turns
    are answered as before. Drives the real gate with a live peer
    session, like TestLoopGuardFix."""

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.state = str(Path(self.tmpdir.name) / "state.json")
        self.base = Path(self.tmpdir.name)
        self.channel = 808501366619504670  # BXR voice channel
        self.text_channel_id = 820169450070343720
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
        return cb.ConvaiSession(bot, channel, FakeTextChannel(),
                                self.state), bot

    async def _live_with_peer(self, partner="both"):
        session, bot = self._session()
        status, _ = await session.start()
        self.assertEqual(status, "live")
        voice_state.register_voice_session(self.base, self.channel,
                                           "jarvis")
        voice_state.set_active_partner(self.base, self.channel, partner)
        session._peer_live_cache = (0.0, False)
        return session, bot

    async def _peer_turn(self, session, text, ben_frames=0,
                         peer_frames=10):
        session.interface._turn_frames = {"ben": ben_frames,
                                          "peer": peer_frames}
        await session._on_user_transcript(text)

    async def _ben_turn(self, session, text):
        session.interface._turn_frames = {"ben": 10, "peer": 0}
        await session._on_user_transcript(text)

    async def test_peer_turn_silent_when_off(self):
        botchat.set_voicechat(self.base, self.text_channel_id, False)
        session, bot = await self._live_with_peer(partner="both")
        await self._peer_turn(
            session, "what do you think of virtual reality")
        self.assertEqual(session._turn_disposition, "silent")
        self.assertTrue(session._turn_voicechat_off)
        # The response is dropped by the gate...
        await session._on_agent_response("VR is great")
        await session.interface.output(sine_16k_mono(seconds=0.5))
        self.assertEqual(session.interface.gated_dropped_chunks, 1)
        # ...with no "Ben was addressing the other bot" correction
        # (the agent was already told at toggle time; the correction
        # itself would prompt another response).
        self.assertFalse(any(
            "addressing the other bot" in update
            for update in session.conversation.context_updates))
        # ...but the peer turn is still recorded into context, so
        # this bot knows what the other bot said if Ben asks.
        self.assertTrue(any(
            speaker == "Jarvis" and "virtual reality" in text
            for _where, text, speaker in bot.transcripts))
        await session.stop()

    async def test_ben_turn_still_answered_when_off(self):
        botchat.set_voicechat(self.base, self.text_channel_id, False)
        session, _bot = await self._live_with_peer(partner="both")
        await self._ben_turn(session, "hello, what is the time")
        self.assertIn(session._turn_disposition, ("answer", "answer_both"))
        self.assertFalse(session._turn_voicechat_off)
        await session.stop()

    async def test_peer_turn_answered_when_on(self):
        # Default (never set) is on: peer turns are answered as
        # before.
        session, _bot = await self._live_with_peer(partner="both")
        await self._peer_turn(
            session, "what do you think of virtual reality")
        self.assertEqual(session._turn_disposition, "answer_both")
        self.assertFalse(session._turn_voicechat_off)
        # Flipping off then on again restores peer replies.
        botchat.set_voicechat(self.base, self.text_channel_id, False)
        await self._peer_turn(session, "are you still there")
        self.assertEqual(session._turn_disposition, "silent")
        botchat.set_voicechat(self.base, self.text_channel_id, True)
        await self._peer_turn(session, "what do you think now")
        self.assertEqual(session._turn_disposition, "answer_both")
        await session.stop()

    async def test_peer_context_line_off_variant(self):
        session, _bot = await self._live_with_peer(partner="both")
        line = session._peer_context_line()
        self.assertIn("take turns", line)
        botchat.set_voicechat(self.base, self.text_channel_id, False)
        line = session._peer_context_line()
        self.assertIn("turned off bot-to-bot voice chat", line)
        self.assertIn("only respond to Ben", line)
        await session.stop()

    async def test_notify_voicechat(self):
        session, _bot = await self._live_with_peer(partner="both")
        await session.notify_voicechat(False)
        self.assertTrue(any(
            "turned bot-to-bot voice chat OFF" in update
            for update in session.conversation.context_updates))
        await session.notify_voicechat(True)
        self.assertTrue(any(
            "turned bot-to-bot voice chat back ON" in update
            for update in session.conversation.context_updates))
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


# ---------------------------------------------------------------- DAVE + sent-RTP stats

class FakeDaveSession:
    """Stand-in for davey.DaveSession: records prepare/execute calls and
    flips ready the way the real session does on prepare (once a group
    is established)."""

    def __init__(self, ready=False, epoch=0,
                 status="SessionStatus.pending", protocol_version=1):
        self.ready = ready
        self.epoch = epoch
        self.status = status
        self.protocol_version = protocol_version
        self.voice_privacy_code = "12345-67890" if ready else None
        self.prepares = []
        self.executes = []
        self.fail_prepare = False

    def prepare_transition(self, transition_id, protocol_version):
        self.prepares.append((transition_id, protocol_version))
        if self.fail_prepare:
            raise ValueError("fake prepare failure")
        if self.epoch not in (None, 0):
            self.ready = True
            self.voice_privacy_code = "12345-67890"

    def execute_transition(self, transition_id):
        self.executes.append(transition_id)
        return bool(self.prepares)


class FakeDaveConn:
    """Stand-in for VoiceConnectionState's DAVE bits + socket."""

    def __init__(self, session, protocol_version=1, ws=None):
        self.dave_session = session
        self.dave_protocol_version = protocol_version
        self.ws = ws
        self.sent = []
        self.fail_on = set()
        self._send_calls = 0

    @property
    def can_encrypt(self):
        return (self.dave_protocol_version != 0
                and self.dave_session is not None
                and self.dave_session.ready)

    def send_packet(self, packet):
        self._send_calls += 1
        if self._send_calls in self.fail_on:
            raise OSError("simulated socket failure")
        self.sent.append(packet)


class FakeVCWithSend:
    """Minimal voice client with discord.py's send shape (send_audio_packet
    swallows the socket OSError exactly like VoiceClient does)."""

    def __init__(self, conn):
        self._connection = conn

    def send_audio_packet(self, data, *, encode=True):
        try:
            self._connection.send_packet(data)
        except OSError:
            pass


class FakeWS:
    """Stand-in for DiscordVoiceWebSocket: the 'original' handlers model
    discord.py 2.7.1 (welcome/commit land the group; prepare/execute
    only do bookkeeping — the gap the hook closes)."""

    def __init__(self, session, on_binary=None, on_message=None):
        self._session = session
        self._on_binary = on_binary
        self._on_message = on_message
        self.calls = []

    async def received_message(self, msg):
        self.calls.append(("msg", msg))
        if self._on_message is not None:
            await self._on_message(msg)

    async def received_binary_message(self, msg):
        self.calls.append(("bin", msg))
        if self._on_binary is not None:
            await self._on_binary(msg)


def welcome_binary(transition_id=2):
    """MLS_WELCOME (op 30): seq + op + transition id + payload."""
    return struct.pack(">H", 1) + bytes([30]) + struct.pack(">H", transition_id) + b"\x00" * 10


def commit_binary(transition_id=3):
    """MLS_ANNOUNCE_COMMIT_TRANSITION (op 29)."""
    return struct.pack(">H", 1) + bytes([29]) + struct.pack(">H", transition_id) + b"\x00" * 10


class TestVoiceSendStats(unittest.TestCase):
    def test_counts_player_vs_socket_and_drops(self):
        session = FakeDaveSession()
        conn = FakeDaveConn(session)
        conn.fail_on = {3}
        vc = FakeVCWithSend(conn)
        stats = cb.attach_send_stats(vc)
        self.assertIsNotNone(stats)
        for i in range(5):
            vc.send_audio_packet(b"\x11" * 100)
        self.assertEqual(stats.player_packets, 5)
        self.assertEqual(stats.player_bytes, 500)
        self.assertEqual(stats.socket_packets, 4)  # one OSError drop
        self.assertEqual(stats.socket_bytes, 400)
        self.assertEqual(stats.socket_errors, 1)
        self.assertIsNotNone(stats.first_send_at)
        self.assertIsNotNone(stats.last_send_at)
        self.assertIn("socket=4pk/400B", stats.summary())
        self.assertIn("socket_drops=1", stats.summary())

    def test_attach_is_idempotent(self):
        vc = FakeVCWithSend(FakeDaveConn(FakeDaveSession()))
        first = cb.attach_send_stats(vc)
        second = cb.attach_send_stats(vc)
        self.assertIs(first, second)
        vc.send_audio_packet(b"\x11" * 10)
        self.assertEqual(first.player_packets, 1)  # counted once, not twice

    def test_attach_fails_soft_without_send_path(self):
        # The session-test fakes have no send_audio_packet: attach must
        # return None, not raise.
        self.assertIsNone(cb.attach_send_stats(FakeVoiceRecvClient(FakeVoiceChannel([]))))

    def test_maybe_log_due(self):
        stats = cb.VoiceSendStats()
        self.assertFalse(stats.maybe_log_due(now=100.0))  # no packets yet
        stats.socket_packets = 5
        self.assertTrue(stats.maybe_log_due(now=100.0))   # first log fires
        self.assertFalse(stats.maybe_log_due(now=110.0))  # nothing moved
        stats.socket_packets = 6
        self.assertFalse(stats.maybe_log_due(now=150.0))  # < 60 s since last
        self.assertTrue(stats.maybe_log_due(now=170.0))   # >= 60 s, moved


class TestDaveState(unittest.TestCase):
    def _vc(self, session, version=1):
        vc = FakeVCWithSend(FakeDaveConn(session, protocol_version=version))
        return vc

    def test_summary_not_ready(self):
        vc = self._vc(FakeDaveSession(ready=False, epoch=0))
        summary = cb.dave_state_summary(vc)
        self.assertEqual(summary, {
            "protocol_version": 1, "session": True, "ready": False,
            "can_encrypt": False, "status": "SessionStatus.pending",
            "epoch": 0, "privacy_code": False,
        })

    def test_summary_ready(self):
        vc = self._vc(FakeDaveSession(ready=True, epoch=1,
                                      status="SessionStatus.active"))
        summary = cb.dave_state_summary(vc)
        self.assertTrue(summary["ready"])
        self.assertTrue(summary["can_encrypt"])
        self.assertTrue(summary["privacy_code"])

    def test_summary_no_session(self):
        vc = self._vc(None)
        summary = cb.dave_state_summary(vc)
        self.assertFalse(summary["session"])
        self.assertFalse(summary["ready"])
        self.assertFalse(summary["can_encrypt"])

    def test_ready_check_names_plain_opus(self):
        vc = self._vc(FakeDaveSession(ready=False, epoch=1,
                                      status="SessionStatus.active"))
        ready, detail = cb.dave_ready_check(vc)
        self.assertFalse(ready)
        self.assertIn("ready=False", detail)
        self.assertIn("can_encrypt=False", detail)
        self.assertIn("WITHOUT DAVE encryption", detail)

    def test_ready_check_ok_when_ready(self):
        vc = self._vc(FakeDaveSession(ready=True, epoch=1,
                                      status="SessionStatus.active"))
        ready, detail = cb.dave_ready_check(vc)
        self.assertTrue(ready)
        self.assertIn("ready=True", detail)
        self.assertIn("can_encrypt=True", detail)

    def test_ready_check_protocol_zero_is_downgrade(self):
        vc = self._vc(FakeDaveSession(), version=0)
        ready, detail = cb.dave_ready_check(vc)
        self.assertFalse(ready)
        self.assertIn("protocol 0", detail)


class TestDaveTransitionHook(unittest.IsolatedAsyncioTestCase):
    def _install(self, session, on_binary=None, on_message=None):
        conn = FakeDaveConn(session)
        ws = FakeWS(session, on_binary=on_binary, on_message=on_message)
        conn.ws = ws
        vc = FakeVCWithSend(conn)
        hook = cb.install_dave_transition_hook(vc)
        self.assertIsNotNone(hook)
        return vc, ws, hook

    async def test_prepare_called_after_welcome(self):
        session = FakeDaveSession(epoch=0, status="SessionStatus.pending")

        async def land_welcome(msg):
            session.epoch = 1
            session.status = "SessionStatus.active"

        vc, ws, hook = self._install(session, on_binary=land_welcome)
        await ws.received_binary_message(welcome_binary(transition_id=2))
        self.assertEqual(session.prepares, [(2, 1)])
        self.assertEqual(hook.prepares_ok, 1)
        self.assertTrue(session.ready)
        self.assertEqual(hook.last_prepared_epoch, 1)

    async def test_prepare_called_after_commit(self):
        session = FakeDaveSession(epoch=1, status="SessionStatus.active")

        async def land_commit(msg):
            session.epoch = 2

        vc, ws, hook = self._install(session, on_binary=land_commit)
        await ws.received_binary_message(commit_binary(transition_id=3))
        self.assertEqual(session.prepares, [(3, 1)])

    async def test_no_prepare_when_welcome_fails_to_land(self):
        # Original handler raises (bad commit -> reinit path): the hook
        # must propagate the error and NOT call prepare.
        session = FakeDaveSession(epoch=0, status="SessionStatus.pending")

        async def failing(msg):
            raise RuntimeError("fake gateway failure")

        vc, ws, hook = self._install(session, on_binary=failing)
        with self.assertRaises(RuntimeError):
            await ws.received_binary_message(welcome_binary(2))
        self.assertEqual(session.prepares, [])

    async def test_no_prepare_when_group_still_pending(self):
        session = FakeDaveSession(epoch=0, status="SessionStatus.pending")

        async def noop(msg):
            pass  # original runs but lands nothing

        vc, ws, hook = self._install(session, on_binary=noop)
        await ws.received_binary_message(welcome_binary(2))
        self.assertEqual(session.prepares, [])

    async def test_execute_called_on_execute_transition(self):
        session = FakeDaveSession(epoch=1, status="SessionStatus.active")
        session.prepares.append((5, 1))  # prepared earlier
        vc, ws, hook = self._install(session)
        await ws.received_message({"op": 22, "d": {"transition_id": 5}})
        self.assertEqual(session.executes, [5])
        self.assertEqual(hook.executes_ok, 1)

    async def test_prepare_called_on_prepare_transition_message(self):
        session = FakeDaveSession(epoch=1, status="SessionStatus.active")
        vc, ws, hook = self._install(session)
        await ws.received_message(
            {"op": 21, "d": {"transition_id": 3, "protocol_version": 1}})
        self.assertEqual(session.prepares, [(3, 1)])

    async def test_prepare_failure_never_breaks_gateway_loop(self):
        session = FakeDaveSession(epoch=1, status="SessionStatus.active")
        session.fail_prepare = True
        vc, ws, hook = self._install(session)
        with self.assertLogs("convai", level="WARNING") as logs:
            await ws.received_message(
                {"op": 21, "d": {"transition_id": 3, "protocol_version": 1}})
        self.assertEqual(hook.prepares_ok, 0)
        self.assertIsNotNone(hook.last_error)
        self.assertTrue(any("prepare_transition" in line
                            for line in logs.output))

    async def test_hook_is_idempotent(self):
        session = FakeDaveSession(epoch=0, status="SessionStatus.pending")

        async def land_welcome(msg):
            session.epoch = 1
            session.status = "SessionStatus.active"

        vc, ws, hook = self._install(session, on_binary=land_welcome)
        again = cb.install_dave_transition_hook(vc)
        self.assertIs(again, hook)
        await ws.received_binary_message(welcome_binary(2))
        self.assertEqual(session.prepares, [(2, 1)])  # once, not twice

    async def test_install_fails_soft_without_websocket(self):
        vc = FakeVCWithSend(FakeDaveConn(FakeDaveSession(), ws=None))
        self.assertIsNone(cb.install_dave_transition_hook(vc))
        self.assertIsNone(cb.install_dave_transition_hook(object()))

    def test_catchup_drives_established_not_ready_session(self):
        session = FakeDaveSession(ready=False, epoch=1,
                                  status="SessionStatus.active")
        vc = FakeVCWithSend(FakeDaveConn(session))
        hook = cb.DaveHookState()
        self.assertTrue(cb.dave_catchup(vc, hook))
        self.assertEqual(session.prepares, [(0, 1)])
        self.assertTrue(session.ready)
        self.assertEqual(hook.catchups, 1)
        # Second call: already ready for this epoch — no repeat prepare.
        self.assertTrue(cb.dave_catchup(vc, hook))
        self.assertEqual(session.prepares, [(0, 1)])

    def test_catchup_refreshes_ratchet_when_epoch_advanced(self):
        # Ready, but the last prepare was for epoch 1 and the group is
        # now at epoch 2 (a missed mid-session prepare): the encryptor
        # still holds the epoch-1 ratchet, so catch-up must refresh it.
        session = FakeDaveSession(ready=True, epoch=2,
                                  status="SessionStatus.active")
        vc = FakeVCWithSend(FakeDaveConn(session))
        hook = cb.DaveHookState()
        hook.last_prepared_epoch = 1
        self.assertTrue(cb.dave_catchup(vc, hook))
        self.assertEqual(session.prepares, [(0, 1)])
        self.assertEqual(hook.last_prepared_epoch, 2)

    def test_catchup_skips_pending_group_and_downgrade(self):
        pending = FakeDaveSession(ready=False, epoch=0)
        vc = FakeVCWithSend(FakeDaveConn(pending))
        self.assertFalse(cb.dave_catchup(vc, cb.DaveHookState()))
        self.assertEqual(pending.prepares, [])
        downgraded = FakeDaveSession(ready=False, epoch=1,
                                     status="SessionStatus.active")
        vc2 = FakeVCWithSend(FakeDaveConn(downgraded, protocol_version=0))
        self.assertFalse(cb.dave_catchup(vc2, cb.DaveHookState()))
        self.assertEqual(downgraded.prepares, [])


class TestThirteenThirtySixRegression(unittest.IsolatedAsyncioTestCase):
    """The 13:36 UTC 6 Dec 2026 shape: SDK delivers the full greeting
    (10 output calls, 3.84 s), the source drains, is_playing is True —
    and Ben hears nothing because the DAVE session is not ready. The
    session must now surface that verdict instead of silently 'playing'."""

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

    async def test_greeting_delivered_but_dave_not_ready_is_surfaced(self):
        try:
            import davey  # noqa: F401
        except ImportError:
            self.skipTest("davey not installed")
        bot = FakeBot()
        channel = FakeVoiceChannel([FakeUser(bot.ben_id)])
        session = cb.ConvaiSession(bot, channel, FakeTextChannel(), self.state)
        # Give the fake voice client a REAL not-ready DAVE session, as
        # the live bot has after discord.py's (prepare-less) handshake.
        real_session = davey.DaveSession(1, bot.ben_id, 808501366619504670)
        vc = FakeVoiceRecvClient(channel)
        vc._connection = FakeDaveConn(real_session)
        channel.connect = _async_return(vc)
        with self.assertLogs("convai", level="INFO") as logs:
            status, _ = await session.start()
        self.assertEqual(status, "live")
        # The start warning must name the DAVE gap, not just "joined".
        self.assertTrue(any("DAVE not ready at session start" in line
                            for line in logs.output),
                        "start must warn that DAVE is not ready")
        # 13:36 shape: 10 greeting output calls, 3.84 s of agent audio
        # (the fake SDK already fed 1 silence call at start).
        for _ in range(10):
            await session.interface.output(
                sine_16k_mono(seconds=0.384, freq=220.0))
        self.assertEqual(session.interface.output_calls, 11)
        self.assertGreater(session.interface.source.buffered_ms(), 3000)
        # Drain the source the way Discord's player thread would: 192
        # greeting frames + the fake SDK's 0.15 s of start silence (7.5
        # frames) + one silence-padded tail frame = 200 reads.
        session.interface.source.finish()
        frames = 0
        while True:
            frame = session.interface.source.read()
            if not frame:
                break
            frames += 1
        self.assertEqual(frames, 200)
        self.assertEqual(session.interface.source.buffered_ms(), 0)
        # is_playing is True — the misleading signal from 13:36.
        self.assertTrue(session.vc.is_playing())
        # ...but the DAVE verdict says the audio could not be heard.
        ready, detail = cb.dave_ready_check(session.vc)
        self.assertFalse(ready)
        self.assertIn("WITHOUT DAVE encryption", detail)
        with self.assertLogs("convai", level="INFO") as stop_logs:
            await session.stop()
        summary = [line for line in stop_logs.output
                   if "ConvAI session audio summary" in line]
        self.assertEqual(len(summary), 1)
        line = summary[0]
        self.assertIn("output calls=11", line)
        self.assertIn("ready=False", line)
        self.assertIn("can_encrypt=False", line)
        self.assertIn("WITHOUT DAVE encryption", line)


def _async_return(value):
    async def _connect(cls=None):
        return value
    return _connect


def _load_opus_for_test():
    """Best-effort libopus load for the real-player test; None if absent."""
    if _discord_opus.is_loaded():
        return True
    for candidate in ("/usr/lib/x86_64-linux-gnu/libopus.so.0",
                      "/usr/lib/libopus.so.0"):
        try:
            _discord_opus.load_opus(candidate)
            return True
        except Exception:  # noqa: BLE001 - try the next candidate
            continue
    return False


class TestRealPlayerSendStats(unittest.IsolatedAsyncioTestCase):
    """Drive the REAL discord.py AudioPlayer + VoiceClient.send_audio_packet
    with a mock socket and the bridge's PcmAudioSource (0.5 s of agent
    audio): packets must reach the socket, carry valid plain Opus while
    the DAVE session is not ready, and set speaking state."""

    async def test_real_player_counts_and_sends_plain_opus(self):
        try:
            import davey  # noqa: F401
            import nacl.secret  # noqa: F401
        except ImportError:
            self.skipTest("davey/PyNaCl not installed")
        if not _load_opus_for_test():
            self.skipTest("libopus not available")
        loop = asyncio.get_running_loop()
        real_session = davey.DaveSession(1, 491638742327623689,
                                         808501366619504670)
        secret = list(bytes(range(32)))
        conn = _RealPlayerConn(real_session, secret)
        vc = object.__new__(discord.VoiceClient)
        vc.client = types.SimpleNamespace(loop=loop)
        vc.channel = None
        vc._connection = conn
        vc.sequence = 0
        vc.timestamp = 0
        vc._player = None
        vc.encoder = discord.utils.MISSING
        vc._incr_nonce = 0
        stats = cb.attach_send_stats(vc)
        self.assertIsNotNone(stats)
        # 0.5 s of realistic agent audio through the bridge resampler.
        resampler = cb.StreamingResampler()
        source = cb.PcmAudioSource()
        source.feed(resampler.upsample(sine_16k_mono(seconds=0.5, freq=220.0)))
        source.finish()
        vc.play(source)
        t0 = time.monotonic()
        while vc.is_playing() and time.monotonic() - t0 < 8:
            await asyncio.sleep(0.05)
        self.assertFalse(vc.is_playing(), "player did not finish in 8 s")
        # 25 audio frames + 5 trailing silence frames, none dropped.
        self.assertEqual(stats.player_packets, 30)
        self.assertEqual(stats.socket_packets, 30)
        self.assertEqual(stats.socket_errors, 0)
        self.assertEqual(len(conn.sent), 30)
        # Speaking state was set (voice at start, none at stop).
        states = [s for _, s in conn.ws.speaking_calls]
        self.assertIn("voice", states)
        self.assertEqual(states[-1], "none")
        # Every payload transport-decrypts to valid plain Opus (no DAVE
        # marker): the not-ready session sends unencrypted, as in 13:36.
        box = nacl.secret.Aead(bytes(secret))
        decoded_audio = 0
        for packet in conn.sent:
            packet = bytes(packet)
            header, ct, nonce4 = packet[:12], packet[12:-4], packet[-4:]
            payload = box.decrypt(ct, header, nonce4 + b"\x00" * 20)
            if payload == b"\xf8\xff\xfe":
                continue
            self.assertFalse(payload[:2] == b"\xfa\xfa",
                             "not-ready session must not DAVE-tag payloads")
            pcm = _discord_opus.Decoder().decode(payload, fec=False)
            self.assertEqual(len(pcm), 3840)
            decoded_audio += 1
        self.assertEqual(decoded_audio, 25)


class _RealPlayerConn:
    """Fake VoiceConnectionState for the real-player test (mirrors the
    /tmp/exp_b_send_harness.py mock)."""

    def __init__(self, dave_session, secret_key):
        self.dave_session = dave_session
        self.dave_protocol_version = 1
        self.ssrc = 123456789
        self.mode = "aead_xchacha20_poly1305_rtpsize"
        self.secret_key = secret_key
        self.ws = _FakePlayerWS()
        self.sent = []

    @property
    def can_encrypt(self):
        return (self.dave_protocol_version != 0
                and self.dave_session is not None
                and self.dave_session.ready)

    def send_packet(self, packet):
        self.sent.append(packet)

    def is_connected(self):
        return True

    def wait(self, timeout=None):
        return True


class _FakePlayerWS:
    def __init__(self):
        self.speaking_calls = []

    async def speak(self, state):
        self.speaking_calls.append((time.monotonic(), str(state)))


# ---------------------------------------------------------------- voice <-> text sharing (6 Dec 2026)

class TestVoiceTextSharing(unittest.IsolatedAsyncioTestCase):
    """Voice turns reach the shared group-context file, and the recent
    text thread reaches the voice agent as a contextual update."""

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.state = str(Path(self.tmpdir.name) / "state.json")
        self._old_key = os.environ.get("ELEVENLABS_API_KEY")
        os.environ["ELEVENLABS_API_KEY"] = "test-key"
        make_fake_elevenlabs()
        import botchat as _botchat
        self.botchat = _botchat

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

    def _context_file(self):
        return (Path(self.tmpdir.name)
                / "group-context-820169450070343720.jsonl")

    async def test_voice_turns_recorded_to_text_channel_file(self):
        session, bot = self._session()
        await session._on_user_transcript("say hello in the channel")
        await session._on_agent_response("Hello Ben, will do")
        # The agent response is recorded only once its audio is
        # actually played (deferred recording, 6 Dec 2026): attach an
        # interface and drive output() to simulate the playback.
        self.assertEqual(
            self._context_file().read_text().count("\n"), 1)
        session.interface = cb.DiscordAudioInterface(
            asyncio.get_running_loop(), session=session)
        await session.interface.output(sine_16k_mono(seconds=0.5))
        entries = [json.loads(line)
                   for line in self._context_file().read_text().splitlines()]
        self.assertEqual(len(entries), 2)
        self.assertEqual(entries[0]["source"], "voice")
        self.assertEqual(entries[0]["speaker"], "Ben")
        self.assertEqual(entries[0]["text"], "say hello in the channel")
        self.assertEqual(entries[1]["speaker"], "OtherBot")
        self.assertEqual(entries[1]["text"], "Hello Ben, will do")
        # The inbox still gets both turns, as before.
        self.assertEqual(len(bot.transcripts), 1)
        self.assertEqual(len(bot.replies), 1)

    async def test_agent_correction_recorded(self):
        session, bot = self._session()
        await session._on_agent_response_correction("trunc", "fixed line")
        entries = [json.loads(line)
                   for line in self._context_file().read_text().splitlines()]
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["text"], "(corrected) fixed line")
        self.assertEqual(entries[0]["speaker"], "OtherBot")

    async def test_session_start_context_sent(self):
        # Seed the thread the voice agent should be told about.
        base = Path(self.tmpdir.name)
        self.botchat.record_group_message(base, 820169450070343720, "Ben",
                                          "the poll closes at midday")
        self.botchat.record_group_message(base, 820169450070343720,
                                          "otherbot", "Yes, Sunday 12:00 UK")
        session, bot = self._session()
        try:
            status, _ = await session.start()
            self.assertEqual(status, "live")
            await asyncio.wait_for(session._context_task, timeout=5)
            updates = session.conversation.context_updates
            self.assertEqual(len(updates), 1)
            self.assertIn("the poll closes at midday", updates[0])
            self.assertIn("Sunday 12:00 UK", updates[0])
            self.assertIn("don't bring it up unprompted", updates[0])
        finally:
            await session.stop()

    async def test_no_context_no_update(self):
        session, bot = self._session()
        try:
            status, _ = await session.start()
            self.assertEqual(status, "live")
            await asyncio.wait_for(session._context_task, timeout=5)
            self.assertEqual(session.conversation.context_updates, [])
        finally:
            await session.stop()

    async def test_context_retries_until_socket_up(self):
        # The SDK raises RuntimeError from send_contextual_update
        # until the websocket connects; the sender retries on the
        # public method only.
        base = Path(self.tmpdir.name)
        self.botchat.record_group_message(base, 820169450070343720, "Ben",
                                          "remember the milk")
        session, bot = self._session()
        session.live = True
        session.conversation = session._create_conversation()
        session.conversation.fail_context_updates = 2
        old_retry = cb.CONTEXT_RETRY_SECONDS
        cb.CONTEXT_RETRY_SECONDS = 0.01
        try:
            session._maybe_send_session_context()
            await asyncio.wait_for(session._context_task, timeout=5)
        finally:
            cb.CONTEXT_RETRY_SECONDS = old_retry
        self.assertEqual(len(session.conversation.context_updates), 1)
        self.assertIn("remember the milk",
                      session.conversation.context_updates[0])

    async def test_context_not_sent_when_session_ends(self):
        base = Path(self.tmpdir.name)
        self.botchat.record_group_message(base, 820169450070343720, "Ben",
                                          "remember the milk")
        session, bot = self._session()
        session.live = False
        session.conversation = session._create_conversation()
        session._maybe_send_session_context()
        await asyncio.wait_for(session._context_task, timeout=5)
        self.assertEqual(session.conversation.context_updates, [])


# ---------------------------------------------------------------- two-bot voice (6 Dec 2026)

class TestTwoBotVoice(unittest.IsolatedAsyncioTestCase):
    """Two-bot voice: peer hearing, addressing parity, the shared
    floor, and the loop guard — two ConvaiSessions sharing one
    tmpdir, the way the two live bots share voice-state.json on the
    VM. The sessions are built directly (no start()) and registered
    by hand, the way start() leaves them live."""

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.base = Path(self.tmpdir.name)
        self.channel_id = 808501366619504670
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

    def _make_session(self, bot_name):
        bot = FakeBot(bot_name)
        channel = FakeVoiceChannel([FakeUser(bot.ben_id)])
        state = str(self.base / f"state-{bot_name}.json")
        return cb.ConvaiSession(bot, channel, FakeTextChannel(), state), bot

    async def _live_pair(self):
        """Two sessions with interfaces started, live, and registered
        (the way start() leaves them). Returns
        (neon, nbot, jarvis, jbot)."""
        neon, nbot = self._make_session("otherbot")
        jarvis, jbot = self._make_session("jarvis")
        for session in (neon, jarvis):
            session.interface = cb.DiscordAudioInterface(
                asyncio.get_running_loop(), session=session)
            await session.interface.start(lambda audio: None)
            session.live = True
            voice_state.register_voice_session(
                self.base, self.channel_id, session.bot.bot_name)
        return neon, nbot, jarvis, jbot

    async def _stop_pair(self, *sessions):
        for session in sessions:
            await session.stop()

    async def test_single_bot_plays_directly(self):
        # Single-bot regression: with no peer live the output gate is
        # skipped entirely — a response plays and is recorded exactly
        # as before, even when the (two-bot) disposition would be
        # "silent" (the only bot in the channel answers Ben).
        session, bot = self._make_session("otherbot")
        session.interface = cb.DiscordAudioInterface(
            asyncio.get_running_loop(), session=session)
        await session.interface.start(lambda audio: None)
        session.live = True
        self.assertFalse(session.voice_peer_live())
        await session._on_user_transcript("hello bot")
        await session._on_agent_response("hello Ben")
        self.assertEqual(bot.replies, [])  # deferred: not yet played
        await session.interface.output(sine_16k_mono(seconds=0.5))
        self.assertEqual(bot.replies, [(session.where, "hello Ben")])
        self.assertGreater(session.interface.source.buffered_ms(), 0)
        self.assertEqual(session.interface.gated_dropped_chunks, 0)
        await session.stop()

    async def test_peer_turn_attributed_and_recorded(self):
        # The peer bot's voice reaches this session's agent: feed
        # peer frames, then its transcript — attributed "peer" and
        # recorded under the peer's display name, never as Ben.
        neon, nbot, jarvis, jbot = await self._live_pair()
        for _ in range(10):
            neon.interface.feed_pcm(b"\x01" * 3840, "peer")
        await neon._on_user_transcript("hello from Jarvis")
        self.assertEqual(neon._turn_speaker, "peer")
        self.assertEqual(nbot.transcripts,
                         [(neon.where, "hello from Jarvis", "Jarvis")])
        entries = [json.loads(line) for line in
                   (self.base / "group-context-820169450070343720.jsonl")
                   .read_text().splitlines()]
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["speaker"], "Jarvis")
        self.assertEqual(entries[0]["source"], "voice")
        await self._stop_pair(neon, jarvis)

    async def test_name_one_only_silences_the_other(self):
        # Ben names Jarvis: only Jarvis answers. OtherBot's response
        # is dropped by the gate and never recorded anywhere.
        neon, nbot, jarvis, jbot = await self._live_pair()
        await neon._on_user_transcript("Jarvis, tell me a joke")
        await jarvis._on_user_transcript("Jarvis, tell me a joke")
        self.assertEqual(neon._turn_disposition, "silent")
        self.assertEqual(jarvis._turn_disposition, "answer")
        # The active partner is the bot Ben named (the answering
        # bot's own name — real in the shared tree, "otherbot" in a
        # per-bot repo copy, so assert it by attribute, not literal).
        self.assertEqual(
            voice_state.get_active_partner(self.base, self.channel_id),
            jarvis.bot.bot_name)
        await jarvis._on_agent_response("Why did the chicken cross?")
        await neon._on_agent_response("Why did the chicken cross?")
        await jarvis.interface.output(sine_16k_mono(seconds=0.5))
        await neon.interface.output(sine_16k_mono(seconds=0.5))
        self.assertEqual(len(jbot.replies), 1)
        self.assertEqual(nbot.replies, [])
        self.assertEqual(neon.interface.gated_dropped_chunks, 1)
        self.assertGreater(jarvis.interface.source.buffered_ms(), 0)
        self.assertEqual(neon.interface.source.buffered_ms(), 0)
        await self._stop_pair(neon, jarvis)

    async def test_both_addressed_priority_first(self):
        # Ben addresses both: both answer, taking turns — the priority
        # bot (Jarvis) speaks first, OtherBot's response is held
        # until the floor frees, then plays.
        neon, nbot, jarvis, jbot = await self._live_pair()
        await neon._on_user_transcript("you two, say hello")
        await jarvis._on_user_transcript("you two, say hello")
        self.assertEqual(neon._turn_disposition, "answer_both")
        self.assertEqual(jarvis._turn_disposition, "answer_both")
        await jarvis._on_agent_response("Hello Ben, Jarvis here.")
        await neon._on_agent_response("Hello Ben, OtherBot here.")
        await jarvis.interface.output(sine_16k_mono(seconds=0.5))
        self.assertGreater(jarvis.interface.source.buffered_ms(), 0)
        self.assertEqual(
            voice_state.voice_floor_holder(self.base, self.channel_id),
            "jarvis")
        # OtherBot (non-priority) buffers while the order delay runs.
        await neon.interface.output(sine_16k_mono(seconds=0.5))
        self.assertGreater(neon.interface.gated_bytes, 0)
        self.assertEqual(neon.interface.source.buffered_ms(), 0)
        # Jarvis finishes: the floor frees, the delay elapses, and
        # OtherBot's held response flushes and plays.
        jarvis._release_floor()
        neon._turn_decided_at = time.monotonic() - 3.0
        await neon._maybe_flush_gated()
        self.assertEqual(neon.interface.gated_bytes, 0)
        self.assertGreater(neon.interface.source.buffered_ms(), 0)
        # Both responses were recorded — both were heard.
        self.assertEqual(len(jbot.replies), 1)
        self.assertEqual(len(nbot.replies), 1)
        await self._stop_pair(neon, jarvis)

    async def test_continuity_and_invite_in(self):
        # Ben talks to Jarvis, keeps talking with no name (Jarvis
        # keeps answering, OtherBot stays silent), then invites
        # OtherBot in by name: it answers now. (The "Neon" alias is
        # covered at the pure-function level in test_voice_state.py —
        # the alias is keyed to the real name, so a renamed per-bot
        # copy cannot resolve it for its own bot; the full name
        # resolves in all three trees.)
        neon, nbot, jarvis, jbot = await self._live_pair()
        await neon._on_user_transcript("Jarvis, tell me about VR")
        await jarvis._on_user_transcript("Jarvis, tell me about VR")
        await neon._on_user_transcript("what else is new?")
        await jarvis._on_user_transcript("what else is new?")
        self.assertEqual(neon._turn_disposition, "silent")
        self.assertEqual(jarvis._turn_disposition, "answer")
        await neon._on_user_transcript("OtherBot, can you join in?")
        await jarvis._on_user_transcript("OtherBot, can you join in?")
        self.assertEqual(neon._turn_disposition, "answer")
        self.assertEqual(jarvis._turn_disposition, "silent")
        await self._stop_pair(neon, jarvis)

    async def test_loop_guard_stops_peer_exchange(self):
        # Both addressed, then the peer keeps talking: the priority
        # bot answers peer turns up to the cap, then stays silent
        # until Ben speaks again.
        neon, nbot, jarvis, jbot = await self._live_pair()
        await jarvis._on_user_transcript("you two, chat amongst yourselves")
        await neon._on_user_transcript("you two, chat amongst yourselves")
        for i in range(voice_state.MAX_PEER_EXCHANGES):
            for _ in range(10):
                jarvis.interface.feed_pcm(b"\x01" * 3840, "peer")
            await jarvis._on_user_transcript(f"peer turn {i}")
            self.assertEqual(jarvis._turn_speaker, "peer")
            await jarvis._on_agent_response(f"reply {i}")
            await jarvis.interface.output(sine_16k_mono(seconds=0.2))
            self.assertEqual(jarvis.interface.gated_dropped_chunks, 0,
                             f"exchange {i} must play")
        # One more peer turn: the cap is hit, the response is dropped.
        for _ in range(10):
            jarvis.interface.feed_pcm(b"\x01" * 3840, "peer")
        await jarvis._on_user_transcript("peer turn too many")
        await jarvis._on_agent_response("one too many")
        await jarvis.interface.output(sine_16k_mono(seconds=0.2))
        self.assertEqual(jarvis.interface.gated_dropped_chunks, 1)
        self.assertEqual(len(jbot.replies),
                         voice_state.MAX_PEER_EXCHANGES)
        # Ben speaks: the count resets and the bot answers again.
        await jarvis._on_user_transcript("Jarvis, I am back")
        self.assertEqual(
            voice_state.peer_exchange_count(self.base, self.channel_id), 0)
        await jarvis._on_agent_response("Welcome back, sir.")
        await jarvis.interface.output(sine_16k_mono(seconds=0.2))
        self.assertEqual(jarvis.interface.gated_dropped_chunks, 1)
        await self._stop_pair(neon, jarvis)

    async def test_ben_voice_leave_ends_session(self):
        # Deterministic voice leave (7 Dec 2026, item 3): Ben's
        # spoken "both of you leave please" ends the session through
        # the stop path — no waiting on the agent's end_call tool.
        neon, nbot, jarvis, jbot = await self._live_pair()
        # A hand-built session has no start_time, so stop() would
        # skip the inbox note — give it one minute of session time.
        jarvis.start_time = time.monotonic() - 61.0
        await jarvis._on_user_transcript("both of you leave please")
        self.assertFalse(jarvis.live)
        self.assertTrue(jarvis._ended)
        self.assertTrue(any("session ended" in text
                            for _, text in jbot.replies))
        # The other bot is untouched.
        self.assertTrue(neon.live)
        await self._stop_pair(neon, jarvis)

    async def test_peer_leave_line_does_not_end_session(self):
        # The agent's own "take my leave" line, arriving as a peer
        # turn, must never end the session (7 Dec 2026, item 3).
        neon, nbot, jarvis, jbot = await self._live_pair()
        for _ in range(10):
            neon.interface.feed_pcm(b"\x01" * 3840, "peer")
        await neon._on_user_transcript("I shall take my leave")
        self.assertEqual(neon._turn_speaker, "peer")
        self.assertTrue(neon.live)
        self.assertFalse(neon._ended)
        await self._stop_pair(neon, jarvis)

    async def test_ben_leave_negation_does_not_end_session(self):
        # "don't leave" is not a leave request (7 Dec 2026, item 3).
        neon, nbot, jarvis, jbot = await self._live_pair()
        await jarvis._on_user_transcript("don't leave")
        self.assertTrue(jarvis.live)
        self.assertFalse(jarvis._ended)
        await jarvis._on_user_transcript("leave it for now")
        self.assertTrue(jarvis.live)
        await self._stop_pair(neon, jarvis)

    async def test_ben_frames_steering_is_logged(self):
        # Ben-frames steering (7 Dec 2026, item 5b): a turn whose
        # frame majority says "peer" but which carries Ben frames is
        # steered to Ben — and the steering is logged, so the next
        # diagnosis can tell whether Ben's interjections reach the
        # Ben path.
        neon, nbot, jarvis, jbot = await self._live_pair()
        for _ in range(10):
            neon.interface.feed_pcm(b"\x01" * 3840, "peer")
        for _ in range(2):
            neon.interface.feed_pcm(b"\x01" * 3840, "ben")
        with self.assertLogs("convai", level="INFO") as logs:
            await neon._on_user_transcript("OtherBot, wait a moment")
        self.assertEqual(neon._turn_speaker, "ben")
        self.assertTrue(any("steered to Ben" in line
                            for line in logs.output),
                        logs.output)
        await self._stop_pair(neon, jarvis)

    async def test_ben_turn_bypasses_peer_caps(self):
        # Loop/repeat caps are peer-only (7 Dec 2026, item 5c): a
        # Ben-addressed response is never suppressed by either cap,
        # even with the peer-exchange cap exhausted and the same line
        # already spoken twice.
        neon, nbot, jarvis, jbot = await self._live_pair()
        for _ in range(voice_state.MAX_PEER_EXCHANGES):
            self.assertTrue(
                voice_state.try_peer_exchange(self.base, self.channel_id))
        self.assertFalse(
            voice_state.try_peer_exchange(self.base, self.channel_id))
        # The same line twice already, as peer responses.
        line = "As you wish, sir, I shall remain silent."
        for _ in range(2):
            self.assertTrue(
                voice_state.try_peer_response(self.base, self.channel_id,
                                              line))
        # A Ben turn answering with the same line: neither cap bites.
        jarvis._turn_speaker = "ben"
        jarvis._turn_is_fragment = False
        jarvis._turn_disposition = "answer"
        for _ in range(3):
            await jarvis._on_agent_response(line)
            self.assertFalse(jarvis._response_gated_drop)
        action = await jarvis.voice_output_action(b"\x01" * 3840)
        self.assertEqual(action, "play")
        await self._stop_pair(neon, jarvis)

    async def test_peer_turn_still_capped(self):
        # The same setup as above, but a PEER turn: the exhausted
        # exchange cap drops the response (the caps still work).
        neon, nbot, jarvis, jbot = await self._live_pair()
        for _ in range(voice_state.MAX_PEER_EXCHANGES):
            self.assertTrue(
                voice_state.try_peer_exchange(self.base, self.channel_id))
        jarvis._turn_speaker = "peer"
        jarvis._turn_is_fragment = False
        jarvis._turn_disposition = "answer_both"
        jarvis._peer_exchange_counted_for_response = False
        jarvis._response_gated_drop = False
        action = await jarvis.voice_output_action(b"\x01" * 3840)
        self.assertEqual(action, "drop")
        self.assertTrue(jarvis._response_gated_drop)
        await self._stop_pair(neon, jarvis)


class TestConvaiClientTools(unittest.IsolatedAsyncioTestCase):
    """Voice web_search client tool (8 Dec 2026): the agent declares
    web_search in its prompt.tools; this module executes it. The
    registry pattern is deliberate — a second tool is one entry in
    CLIENT_TOOL_HANDLERS plus its agent-side definition."""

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

    def test_registry_has_web_search(self):
        self.assertIn("web_search", cb.CLIENT_TOOL_HANDLERS)
        self.assertTrue(callable(cb.CLIENT_TOOL_HANDLERS["web_search"]))

    def test_handler_returns_results(self):
        import search
        fake = [
            {"title": "Green Hell VR co-op lands",
             "url": "https://store.steampowered.com/news/app/1782330",
             "snippet": "Four-player co-op arrives on Steam."},
            {"title": "VR Games Showcase",
             "url": "https://example.com/showcase",
             "snippet": "The show starts at 8pm."},
        ]
        with mock.patch.object(search, "web_search", return_value=fake) as ws:
            out = cb._handle_web_search_tool(
                {"query": "Green Hell VR co-op", "tool_call_id": "tc_1"})
        ws.assert_called_once_with("Green Hell VR co-op", max_results=3)
        self.assertIn("Green Hell VR co-op", out)
        self.assertIn("Four-player co-op arrives on Steam.", out)
        self.assertIn("store.steampowered.com", out)
        self.assertIn("VR Games Showcase", out)
        self.assertIn("Answer in your own words", out)

    def test_handler_truncates_long_snippets(self):
        import search
        fake = [{"title": "T", "url": "https://example.com/x",
                 "snippet": "x" * 500}]
        with mock.patch.object(search, "web_search", return_value=fake):
            out = cb._handle_web_search_tool({"query": "q"})
        self.assertIn("…", out)
        self.assertLess(len(out), 500)

    def test_handler_no_results_is_plain_language(self):
        import search
        with mock.patch.object(search, "web_search", return_value=[]):
            out = cb._handle_web_search_tool({"query": "obscure thing"})
        self.assertIn("No web results found", out)
        self.assertIn("say so plainly", out)

    def test_handler_empty_query(self):
        out = cb._handle_web_search_tool({"query": "   "})
        self.assertIn("No search query was given", out)
        out = cb._handle_web_search_tool({})
        self.assertIn("No search query was given", out)

    def test_handler_search_failure_never_raises(self):
        import search
        with mock.patch.object(search, "web_search",
                               side_effect=RuntimeError("boom")):
            out = cb._handle_web_search_tool({"query": "q"})
        self.assertIn("Web search failed", out)
        self.assertIn("say so plainly", out)

    def test_make_client_tools_registers_web_search(self):
        tools = cb.make_convai_client_tools()
        self.assertIsNotNone(tools)
        self.assertTrue(tools.is_registered("web_search"))

    async def test_create_conversation_passes_client_tools(self):
        bot = FakeBot()
        channel = FakeVoiceChannel([FakeUser(bot.ben_id)])
        session = cb.ConvaiSession(bot, channel, FakeTextChannel(),
                                   self.state)
        conv = session._create_conversation()
        tools = conv.callbacks.get("client_tools")
        self.assertIsNotNone(tools)
        self.assertTrue(tools.is_registered("web_search"))

class FakeDelegateSession:
    """Stand-in for ConvaiSession in handler tests: only the
    schedule_delegate_work surface the handler uses."""

    def __init__(self, outcome="started"):
        self.outcome = outcome
        self.scheduled = []

    def schedule_delegate_work(self, question, confirmed=False):
        self.scheduled.append((question, confirmed))
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


class TestDelegateToOrchestration(unittest.IsolatedAsyncioTestCase):
    """delegate_to_orchestration client tool (8 Dec 2026,
    orchestration-in-voice): fast ack + background fan-out + result
    injected back into the live voice session as a "[System note"
    user message (the one mechanism verified live to make the agent
    speak — a mid-session contextual update does NOT)."""

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.state = str(Path(self.tmpdir.name) / "state.json")
        self._old_key = os.environ.get("ELEVENLABS_API_KEY")
        os.environ["ELEVENLABS_API_KEY"] = "test-key"
        make_fake_elevenlabs()

    def tearDown(self):
        cb._DELEGATE_SESSION = None
        remove_fake_elevenlabs()
        if self._old_key is None:
            os.environ.pop("ELEVENLABS_API_KEY", None)
        else:
            os.environ["ELEVENLABS_API_KEY"] = self._old_key
        self.tmpdir.cleanup()

    def _session(self, bot=None):
        bot = bot or FakeBot()
        bot.opencode_key = "test-opencode-key"
        bot.opencode_session = "test-session"
        bot.system_prompt = "test system prompt"
        bot.subagents_setting = lambda chat_id: {
            "on": True, "max": 3, "depth": 2}
        bot.relayed = []
        bot.relay_ben = lambda a, i, w, t: bot.relayed.append((a, i, w, t))
        channel = FakeVoiceChannel([FakeUser(bot.ben_id)])
        return cb.ConvaiSession(bot, channel, FakeTextChannel(),
                                self.state), bot

    async def _live_session(self, bot=None):
        session, bot = self._session(bot)
        status, _ = await session.start()
        self.assertEqual(status, "live")
        return session, bot

    def test_registry_has_delegate_tool(self):
        self.assertIn("delegate_to_orchestration", cb.CLIENT_TOOL_HANDLERS)
        self.assertTrue(
            callable(cb.CLIENT_TOOL_HANDLERS["delegate_to_orchestration"]))

    def test_make_client_tools_registers_delegate(self):
        tools = cb.make_convai_client_tools()
        self.assertIsNotNone(tools)
        self.assertTrue(tools.is_registered("delegate_to_orchestration"))
        self.assertTrue(tools.is_registered("web_search"))

    def test_handler_no_session(self):
        cb._DELEGATE_SESSION = None
        out = cb._handle_delegate_tool({"question": "hard question"})
        self.assertIn("no live voice session", out)

    def test_handler_ack_is_immediate_and_schedules(self):
        fake = FakeDelegateSession("started")
        cb.register_delegate_session(fake)
        try:
            out = cb._handle_delegate_tool({"question": "hard question"})
        finally:
            cb.unregister_delegate_session(fake)
        self.assertIn("looking into it properly", out)
        self.assertEqual(fake.scheduled, [("hard question", False)])

    def test_handler_confirmed_flag_passed(self):
        fake = FakeDelegateSession("started")
        cb.register_delegate_session(fake)
        try:
            cb._handle_delegate_tool({"question": "q", "confirmed": True})
        finally:
            cb.unregister_delegate_session(fake)
        self.assertEqual(fake.scheduled, [("q", True)])

    def test_handler_busy_when_work_in_flight(self):
        fake = FakeDelegateSession("busy")
        cb.register_delegate_session(fake)
        try:
            out = cb._handle_delegate_tool({"question": "another one"})
        finally:
            cb.unregister_delegate_session(fake)
        self.assertIn("already running", out)
        self.assertEqual(fake.scheduled, [("another one", False)])

    def test_handler_empty_question(self):
        fake = FakeDelegateSession("started")
        cb.register_delegate_session(fake)
        try:
            out = cb._handle_delegate_tool({"question": "   "})
            self.assertIn("No question was given", out)
            out = cb._handle_delegate_tool({})
            self.assertIn("No question was given", out)
        finally:
            cb.unregister_delegate_session(fake)
        self.assertEqual(fake.scheduled, [])

    def test_handler_never_raises(self):
        fake = FakeDelegateSession(RuntimeError("boom"))
        cb.register_delegate_session(fake)
        try:
            out = cb._handle_delegate_tool({"question": "q"})
        finally:
            cb.unregister_delegate_session(fake)
        self.assertIn("hit a problem", out)

    async def test_background_fanout_delivers_via_user_message(self):
        import orchestrator
        import opencode  # noqa: F401  (imported for the patch target)
        session, bot = await self._live_session()
        try:
            decision = {"action": "fan_out", "route": "chat_hard",
                        "model": "strong", "via": "tier2",
                        "parts": [{"title": "A", "brief": "a"},
                                  {"title": "B", "brief": "b"}],
                        "reason": "independent parts"}
            fanout = mock.AsyncMock(return_value={
                "text": "combined answer", "nodes": [],
                "no_credits": False, "combiner": "argon",
                "workers_used": 2, "needs_confirmation": None})
            with mock.patch.object(
                    orchestrator, "orchestrate",
                    new=mock.AsyncMock(return_value=decision)), \
                    mock.patch.object(orchestrator, "run_fan_out",
                                      new=fanout):
                await session._run_delegate_work("hard question", False)
            fanout.assert_awaited_once()
            self.assertEqual(fanout.call_args.kwargs.get("max_parts"), 3)
            self.assertEqual(fanout.call_args.kwargs.get("max_depth"), 2)
            conv = session.conversation
            self.assertEqual(len(conv.user_messages), 1)
            note = conv.user_messages[0]
            self.assertTrue(note.startswith("[System note"))
            self.assertIn("combined answer", note)
            # Live session: nothing falls back to the text channel.
            self.assertEqual(session.text_channel.sent, [])
        finally:
            await session.stop()

    async def test_background_confirm_asks_ben(self):
        import orchestrator
        session, bot = await self._live_session()
        try:
            decision = {"action": "confirm_fan_out", "route": "chat_hard",
                        "model": "strong", "via": "tier2",
                        "parts": [{"title": "A", "brief": "a"}],
                        "reason": "independent parts",
                        "confirm_question": "Shall I split this?"}
            fanout = mock.AsyncMock(return_value={"text": "x"})
            with mock.patch.object(
                    orchestrator, "orchestrate",
                    new=mock.AsyncMock(return_value=decision)), \
                    mock.patch.object(orchestrator, "run_fan_out",
                                      new=fanout):
                await session._run_delegate_work("maybe split?", False)
            fanout.assert_not_called()
            note = session.conversation.user_messages[0]
            self.assertTrue(note.startswith("[System note"))
            self.assertIn("Shall I split this?", note)
            self.assertIn("confirmed set to true", note)
        finally:
            await session.stop()

    async def test_background_confirmed_runs_fanout(self):
        import orchestrator
        session, bot = await self._live_session()
        try:
            parts = [{"title": "A", "brief": "a"}]
            decision = {"action": "confirm_fan_out", "route": "chat_hard",
                        "model": "strong", "via": "tier2",
                        "parts": parts, "reason": "independent parts",
                        "confirm_question": "Shall I split this?"}
            fanout = mock.AsyncMock(return_value={
                "text": "combined answer", "nodes": [],
                "no_credits": False, "combiner": "argon",
                "workers_used": 1, "needs_confirmation": None})
            with mock.patch.object(
                    orchestrator, "orchestrate",
                    new=mock.AsyncMock(return_value=decision)), \
                    mock.patch.object(orchestrator, "run_fan_out",
                                      new=fanout):
                await session._run_delegate_work("maybe split?", True)
            fanout.assert_awaited_once()
            self.assertEqual(
                fanout.call_args.args[2], parts)
            self.assertIn("combined answer",
                          session.conversation.user_messages[0])
        finally:
            await session.stop()

    async def test_background_direct_answer(self):
        import orchestrator
        import opencode
        session, bot = await self._live_session()
        try:
            decision = {"action": "answer", "route": "chat_hard",
                        "model": "strong-model", "via": "tier2"}
            with mock.patch.object(
                    orchestrator, "orchestrate",
                    new=mock.AsyncMock(return_value=decision)), \
                    mock.patch.object(
                        opencode, "opencode_chat",
                        new=mock.AsyncMock(
                            return_value=("direct answer", None, "argon"))):
                await session._run_delegate_work("plain hard q", False)
            note = session.conversation.user_messages[0]
            self.assertIn("direct answer", note)
        finally:
            await session.stop()

    async def test_background_failure_is_honest(self):
        import orchestrator
        session, bot = await self._live_session()
        try:
            with mock.patch.object(
                    orchestrator, "orchestrate",
                    new=mock.AsyncMock(
                        side_effect=RuntimeError("boom"))):
                await session._run_delegate_work("hard question", False)
            note = session.conversation.user_messages[0]
            self.assertIn("did not work out", note)
            self.assertIn("Do not guess", note)
            # No invented content: the note carries the failure, not
            # an answer.
            self.assertNotIn("combined answer", note)
        finally:
            await session.stop()

    async def test_background_media_route_passed_to_text(self):
        import orchestrator
        session, bot = await self._live_session()
        try:
            decision = {"action": "answer", "route": "image",
                        "model": None, "via": "tier1"}
            with mock.patch.object(
                    orchestrator, "orchestrate",
                    new=mock.AsyncMock(return_value=decision)):
                await session._run_delegate_work("paint me an otter",
                                                 False)
            note = session.conversation.user_messages[0]
            self.assertIn("text side", note)
        finally:
            await session.stop()

    async def test_session_ended_writes_to_text_context(self):
        import orchestrator
        session, bot = await self._live_session()
        await session.stop()
        self.assertFalse(session.live)
        self.assertIsNone(session.conversation)
        decision = {"action": "fan_out", "route": "chat_hard",
                    "model": "strong", "via": "tier2",
                    "parts": [{"title": "A", "brief": "a"}],
                    "reason": "independent parts"}
        fanout = mock.AsyncMock(return_value={
            "text": "combined answer", "nodes": [],
            "no_credits": False, "combiner": "argon",
            "workers_used": 1, "needs_confirmation": None})
        with mock.patch.object(
                orchestrator, "orchestrate",
                new=mock.AsyncMock(return_value=decision)), \
                mock.patch.object(orchestrator, "run_fan_out",
                                  new=fanout), \
                mock.patch.object(cb.botchat, "record_voice_turn") as rec:
            await session._run_delegate_work("hard question", False)
        # Full result into the shared group context…
        self.assertTrue(rec.called)
        self.assertIn("combined answer", rec.call_args.args[-1])
        # …and a short version to the text channel so Ben sees it.
        self.assertEqual(len(session.text_channel.sent), 1)
        self.assertIn("combined answer", session.text_channel.sent[0])

    async def test_schedule_one_at_a_time(self):
        import orchestrator
        import opencode
        session, bot = await self._live_session()
        try:
            decision = {"action": "answer", "route": "chat_hard",
                        "model": "strong-model", "via": "tier2"}
            calls = []

            async def slow_orchestrate(*args, **kwargs):
                calls.append(1)
                await asyncio.sleep(0.2)
                return decision

            with mock.patch.object(orchestrator, "orchestrate",
                                   new=slow_orchestrate), \
                    mock.patch.object(
                        opencode, "opencode_chat",
                        new=mock.AsyncMock(
                            return_value=("direct answer", None, "argon"))):
                self.assertEqual(
                    session.schedule_delegate_work("q1"), "started")
                self.assertEqual(
                    session.schedule_delegate_work("q2"), "busy")
                await asyncio.sleep(0.05)  # let the spawn run
                task = session._delegate_task
                self.assertIsNotNone(task)
                await asyncio.wait_for(task, timeout=5)
                self.assertEqual(len(calls), 1)
                # Flag cleared: a new delegation can start.
                self.assertEqual(
                    session.schedule_delegate_work("q3"), "started")
                await asyncio.sleep(0.05)
                await asyncio.wait_for(session._delegate_task, timeout=5)
                self.assertEqual(len(calls), 2)
                self.assertEqual(
                    len(session.conversation.user_messages), 2)
        finally:
            await session.stop()


if __name__ == "__main__":
    unittest.main(verbosity=2)
