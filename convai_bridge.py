#!/usr/bin/env python3
"""Realtime voice in Discord voice channels — ElevenLabs Conversational AI
bridge (Route B, spec `realtime-voice-spec.md` §3).

While the bot is in a voice channel, Ben's speech is streamed to an
ElevenLabs agent (OtherBot / Jarvis) over a WebSocket and the agent's
voice is streamed back into the channel, in real time, with interruptions.
This is the LIVE path. The turn-based pipeline in `voice.py` (silence
chunk -> STT -> LLM -> TTS) is kept as the fallback when a ConvAI session
cannot start, and as the only path when this module is unavailable.

Architecture (see spec §3.2):
  Discord voice (Opus 48 kHz stereo, DAVE-encrypted on the wire)
    -> VoiceRecvClient (DAVE-patched receive lib, see requirements.txt)
    -> BridgeSink (Ben + the peer bot; every other speaker's audio is dropped)
    -> DiscordAudioInterface: resample 48 kHz stereo -> 16 kHz mono,
       feed the SDK's input callback in 4000-sample (250 ms) chunks
    -> ElevenLabs AsyncConversation (official Python SDK)
    -> agent audio (PCM16 16 kHz mono) -> resample -> 48 kHz stereo
    -> PcmAudioSource -> Discord voice send
    -> user_transcript / agent_response events -> inbox
    -> interruption event -> flush the playback queue immediately

DAVE (spec §2): Discord enforced end-to-end encryption for voice on
2 Mar 2026. The stock `discord-ext-voice-recv==0.5.2a179` intercepts
packets BEFORE decryption, so it is deaf on the current stack. The
requirements pin is the reviewed PR #54 fork (commit e0cc062...), which
decrypts via the voice client's DAVE session before Opus decode. One gap
in that fork, noted in the Phase 0 review: its opus-decode path still
has one bare `except:` (opus.py:184, FEC fallback) — the jstewart fork
tightened it to `except Exception`, but that fork (0.5.3a) is older and
lacks this pin's stale-key resync and dave_session-None guard, so the
pin stays. A payload-120 screenshare guard was also expected on the
jstewart fork, but a 6 Dec grep of both trees found no such guard in
either — screenshare packets hit the decrypt path, fail, and inflate the
`dave_failures` counter; dropped silently, functionally harmless but
noisy. The sink below never lets a bad frame kill the reader thread, so
the worst case is a noisy counter, not a dead session.

Playback, 6 Dec 2026 (13:36 UTC retest): the SDK delivered the full
greeting, the source drained, is_playing was True — and Ben heard
nothing. Cause: discord.py 2.7.1 never calls dave_session
.prepare_transition() / execute_transition(), so the session never
becomes ready, can_encrypt stays False, and _get_voice_packet sends
PLAIN Opus into an E2EE call, which receiving DAVE clients drop
(whitepaper Protocol Frame Check; passthrough is never enabled on a
fresh E2EE join). The fix lives here, not in discord.py: the bridge
hooks the voice websocket's DAVE handlers (install_dave_transition_hook)
and drives the transitions at the points the davey reference flow does,
plus a catch-up for a handshake that finished before the hook was
installed. Sent-RTP counters (VoiceSendStats) and a DAVE ready check
run at session start, in the watchdog, and in the stop() summary, so a
silent greeting can never again look like a working session.

Costs (spec §1.4 — secondary sources, dashboard is the source of truth):
Starter includes 75 conversational minutes/month; overage $0.08/min +
LLM (~$0.083/min total with Gemini Flash). Guardrails (spec §5), all
enforced here with local counters in the bot's state file:
  * 60-minute session cap (text warning at 55 min, then the session ends).
  * 60 agent-minutes per bot per day (hard refusal, no confirm flow).
  * Monthly: warning at 60 of the 75 included minutes; past 75 the bot
    asks Ben to confirm before starting ("yes" starts it anyway).
  * Auto-leave: Ben leaves the channel (60 s grace), or nobody speaks
    for 10 minutes.
  * One live bot per channel when only one bot is joined; when BOTH
    bots are joined, both sessions run and the voice-state file
    (voice_state.py) coordinates them: peer hearing, named addressing,
    the priority bot first on a both-address, continuity, a shared
    voice floor, and a cap on consecutive peer-only exchanges.
  * Hearing: Ben's audio plus the peer bot's audio is forwarded to
    ElevenLabs; everyone else is dropped.

The voice agent is a second brain (spec §4): it runs on ElevenLabs, not
the OpenCode orchestrator — no /model, no inbox/outbox relay of its own.
Since 8 Dec 2026 it CAN fan out: the delegate_to_orchestration client
tool hands a hard question to the text orchestrator (Haiku triage ->
strong model -> sub-agents) in the background and injects the result
back into the live session, so the agent speaks it. It does hear the
other bot when both are live in a channel (voice_state.py), and the
floor gate keeps the two from overlapping.
Transcripts flow back to the inbox so Muse sees the conversation
afterwards. Voice<->text
sharing (6 Dec 2026): each turn is also written to the shared
group-context file for the session's text channel (marked
source="voice"), so the text bot can answer about the voice session;
and when a session starts, the recent text thread is handed to the
agent as a contextual update, so it knows what Ben was just
discussing in text. The agent prompts live in `agent-prompts.md`
(canonical source of truth, applied 6 Dec 2026) and must never claim
OpenCode / Argon / Haiku / Fable.

Never tested against a live voice channel yet. The live voice test
(a spoken sentence transcribed end to end in a private channel) is the
build gate — join + playback passing proves nothing about receive.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import shutil
import struct
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import discord

import botchat
import voice_state

log = logging.getLogger("convai")

# ElevenLabs Conversational AI agents (verified live 6 Dec 2026).
AGENT_IDS = {
    "otherbot": "agent_5401m918jqfnez2bs6mdrrhgppvf",
    "jarvis": "agent_1301m91dth8dfkx8nt82jwgrj0nh",
}

# Audio formats.
DISCORD_RATE = 48000          # Discord voice: 48 kHz stereo s16le
AGENT_RATE = 16000            # ElevenLabs ConvAI: 16 kHz mono s16le PCM
FRAME_BYTES = 3840            # one 20 ms Discord frame (48 kHz stereo)
SDK_CHUNK_SAMPLES = 4000      # 250 ms at 16 kHz (SDK recommendation)

# Guardrails (spec §5). Prices are the spec's secondary-source numbers;
# the ElevenLabs dashboard is the source of truth for the bill.
SESSION_CAP_SECONDS = 3600        # 60 min per !join session
SESSION_WARN_SECONDS = 3300       # warn at 55 min
DAILY_CAP_MINUTES = 60            # per bot per day
MONTHLY_INCLUDED_MINUTES = 75     # Starter plan
MONTHLY_WARN_MINUTES = 60         # warn when the total crosses this
COST_PER_MINUTE = 0.083           # ~$0.08 platform + LLM (Gemini Flash)
IDLE_LEAVE_SECONDS = 600          # nobody speaks for 10 min -> leave
BEN_GONE_GRACE_SECONDS = 60       # Ben leaves the channel -> leave after this
# Weak/ambiguous voice leave: how long Ben's yes/no answer to the
# confirmation question stays valid (8 Dec 2026, Ben).
LEAVE_CONFIRM_TTL_SECONDS = 60.0
WATCHDOG_INTERVAL_SECONDS = 30
# Session-start context (6 Dec 2026, voice<->text sharing): how long
# the background send retries while the SDK websocket is still
# connecting, and how often it retries. The SDK's
# send_contextual_update raises RuntimeError until the socket is up,
# so the retry is on the public method only — no private attributes.
CONTEXT_RETRY_SECONDS = 0.5
CONTEXT_TIMEOUT_SECONDS = 15.0
# Two-bot voice (6 Dec 2026): the floor holder releases the floor
# once its output has drained and it has been quiet this long; the
# floor task ticks this often; the peer-live check is cached this
# long (the voice state file is tiny, but output() runs per chunk).
FLOOR_RELEASE_QUIET_SECONDS = 0.7
FLOOR_TASK_INTERVAL_SECONDS = 0.2
VOICE_PEER_CHECK_TTL_SECONDS = 2.0
# Same-content repeat cap (6 Dec 2026, repeat-cap fix): when a
# peer-triggered response is suppressed as a repeat, the agent is
# nudged to vary — at most this often per session, so the nudge
# itself cannot become a loop.
REPEAT_PROMPT_MIN_INTERVAL_SECONDS = 20.0

try:
    from elevenlabs.conversational_ai.conversation import AsyncAudioInterface
except ImportError:  # SDK not installed: module still imports; start() refuses.
    class AsyncAudioInterface:  # type: ignore[no-redef]
        """Stub so convai_bridge imports without the ElevenLabs SDK."""

        async def start(self, input_callback):
            raise NotImplementedError("ElevenLabs SDK not installed")

        async def stop(self):
            raise NotImplementedError("ElevenLabs SDK not installed")

        async def output(self, audio: bytes):
            raise NotImplementedError("ElevenLabs SDK not installed")

        async def interrupt(self):
            raise NotImplementedError("ElevenLabs SDK not installed")


def elevenlabs_api_key() -> str:
    """ElevenLabs API key for the SDK client: env var first, then the
    shared media module's resolver (same dual-source rule as media.py —
    the VM has no surrogate mechanism, so the env var is the live path)."""
    import os
    key = os.environ.get("ELEVENLABS_API_KEY", "").strip()
    if key:
        return key
    try:
        import media
        resolver = getattr(media, "_env_elevenlabs_key", None)
        if callable(resolver):
            return resolver()
    except Exception:  # noqa: BLE001 - media absent is fine
        pass
    return ""


def convai_available() -> tuple[bool, str]:
    """(available, reason). Cheap pre-flight for --check and !join."""
    try:
        import elevenlabs  # noqa: F401
    except ImportError:
        return False, "ElevenLabs Python SDK not installed (see requirements.txt)"
    if not elevenlabs_api_key():
        return False, "ELEVENLABS_API_KEY is not set"
    try:
        import discord.ext.voice_recv  # noqa: F401
    except ImportError as exc:
        return False, f"discord-ext-voice-recv not installed ({exc})"
    try:
        import nacl  # noqa: F401
    except ImportError:
        return False, "PyNaCl not installed"
    if not shutil.which("ffmpeg"):
        return False, "ffmpeg not found in PATH"
    try:
        import scipy  # noqa: F401
    except ImportError:
        return False, "scipy not installed (resampling needs it)"
    return True, "ok"


# ---------------------------------------------------------------- resampling

class StreamingResampler:
    """Stateful 48 kHz stereo <-> 16 kHz mono resampling (scipy FIR).

    Chunk boundaries must not click: the FIR state (lfilter zi) is carried
    across chunks, so a continuous stream resamples cleanly. `audioop` is
    not used (removed in Python 3.13).
    """

    def __init__(self) -> None:
        from scipy.signal import firwin
        # 101-tap lowpass at 7.5 kHz (just under the 8 kHz Nyquist of the
        # 16 kHz side). Group delay ~1 ms at 48 kHz — inaudible here.
        self._dec_taps = firwin(101, 7500, fs=DISCORD_RATE)
        self._up_taps = firwin(101, 7500, fs=DISCORD_RATE) * 3.0
        self._dec_zi = None
        self._up_zi = None

    def downsample(self, stereo_pcm: bytes) -> bytes:
        """48 kHz stereo s16le -> 16 kHz mono s16le."""
        import numpy as np
        from scipy.signal import lfilter, lfilter_zi
        if not stereo_pcm:
            return b""
        if len(stereo_pcm) % 2:
            stereo_pcm = stereo_pcm + b"\x00"  # pad a stray trailing byte
        x = np.frombuffer(stereo_pcm, dtype="<i2").astype(np.float32) / 32768.0
        if len(x) % 2:  # odd sample count cannot form stereo pairs
            x = x[:-1]
        x = x.reshape(-1, 2).mean(axis=1)  # downmix stereo -> mono
        if self._dec_zi is None:
            self._dec_zi = lfilter_zi(self._dec_taps, 1.0) * x[0]
        y, self._dec_zi = lfilter(self._dec_taps, 1.0, x, zi=self._dec_zi)
        y = y[::3]
        return (np.clip(y, -1.0, 1.0) * 32767).astype("<i2").tobytes()

    def upsample(self, mono_pcm: bytes) -> bytes:
        """16 kHz mono s16le -> 48 kHz stereo s16le."""
        import numpy as np
        from scipy.signal import lfilter, lfilter_zi
        if not mono_pcm:
            return b""
        if len(mono_pcm) % 2:
            mono_pcm = mono_pcm + b"\x00"  # pad a stray trailing byte
        x = np.frombuffer(mono_pcm, dtype="<i2").astype(np.float32) / 32768.0
        x_up = np.zeros(len(x) * 3, dtype=np.float32)
        x_up[::3] = x
        if self._up_zi is None:
            self._up_zi = lfilter_zi(self._up_taps, 1.0) * x_up[0]
        y, self._up_zi = lfilter(self._up_taps, 1.0, x_up, zi=self._up_zi)
        y = (np.clip(y, -1.0, 1.0) * 32767).astype("<i2")
        stereo = np.empty(len(y) * 2, dtype="<i2")
        stereo[0::2] = y
        stereo[1::2] = y
        return stereo.tobytes()


# ---------------------------------------------------------------- playback

class PcmAudioSource(discord.AudioSource):
    """Queue-backed PCM source for Discord voice send.

    read() returns exactly one 20 ms frame; when starved it pads with
    silence so playback stays smooth. Only finish() ends the stream
    (read() returns b"" once finished and drained). Thread-safe: read()
    runs on discord.py's playback thread, feed()/clear() on the loop.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._buf = bytearray()
        self._done = False

    def feed(self, pcm: bytes) -> None:
        if not pcm:
            return
        with self._lock:
            self._buf.extend(pcm)

    def clear(self) -> None:
        """Drop all buffered (unplayed) audio — interruption handling."""
        with self._lock:
            self._buf.clear()

    def buffered_ms(self) -> float:
        with self._lock:
            return len(self._buf) / 192.0  # 192000 bytes/s at 48 kHz stereo

    def finish(self) -> None:
        self._done = True

    def read(self) -> bytes:
        with self._lock:
            if self._done and not self._buf:
                return b""
            if len(self._buf) >= FRAME_BYTES:
                out = bytes(self._buf[:FRAME_BYTES])
                del self._buf[:FRAME_BYTES]
                return out
            out = bytes(self._buf) + b"\x00" * (FRAME_BYTES - len(self._buf))
            self._buf.clear()
            return out

    def is_opus(self) -> bool:
        return False


# ---------------------------------------------------------------- audio iface

class DiscordAudioInterface(AsyncAudioInterface):
    """Feeds Discord voice audio into the ElevenLabs SDK and plays the
    agent's audio back into the channel.

    Input: the voice-recv sink calls feed_pcm() from the reader thread
    (Ben + the peer bot — the sink drops everyone else first). A feeder
    task on the event loop resamples to 16 kHz mono and calls the SDK's
    input callback in 4000-sample chunks. Output: the SDK calls
    output() with agent PCM (16 kHz mono); it is resampled to 48 kHz
    stereo and queued into the PcmAudioSource. interrupt() flushes the
    queue so the agent never talks over Ben with stale audio — it does
    NOT stop Discord playback: the source pads silence while starved,
    so the stream stays live and the next agent audio flows
    immediately. (Stopping playback on interrupt was the 6 Dec
    silent-audio bug: nothing ever restarted it, so queued agent
    audio was never heard.)

    Two-bot voice (6 Dec 2026): when a peer session is live in the
    same channel, output() is gated by the session (voice_output_action)
    — "play" (feed the source), "buffer" (hold the response until the
    floor frees), or "drop" (this bot was not addressed). The gate is
    the only thing stopping two agents from speaking over each other:
    the SDK has no listen-only mode, so the bridge enforces it at the
    last mile. In single-bot mode the gate is skipped entirely and
    output() behaves exactly as before.
    """

    def __init__(self, loop: asyncio.AbstractEventLoop,
                 session=None) -> None:
        self._loop = loop
        self.session = session
        self._resampler = StreamingResampler()
        self._in_queue: asyncio.Queue = asyncio.Queue()
        self._in_buf = bytearray()
        self._source = PcmAudioSource()
        self._input_callback = None
        self._feeder_task: asyncio.Task | None = None
        self._running = False
        self.frames_received = 0
        self.frames_dropped_not_running = 0
        self.last_frame_at: float | None = None
        # Output-side counters (6 Dec 2026): is_playing=True proves
        # nothing — the source pads silence when starved — so the only
        # proof agent audio flowed is these counters + the first-output
        # log. Read at session stop for the one-line audio summary.
        self.output_calls = 0
        self.output_bytes_in = 0
        self.output_bytes_out = 0
        self.output_errors = 0
        self.interrupt_calls = 0
        self._first_output_logged = False
        # Turn speaker attribution (6 Dec 2026, bot-to-bot voice):
        # frames fed per speaker since the last user transcript, so
        # the session can tell a Ben turn from a peer turn.
        self._turn_frames = {"ben": 0, "peer": 0}
        # Gated output (6 Dec 2026, two-bot voice): agent audio held
        # back by the floor gate, in raw 16 kHz mono (resampled on
        # flush, same as _play).
        self._gated_buf = bytearray()
        self.gated_dropped_chunks = 0
        self.gated_buffered_chunks = 0
        self.gated_flushed_chunks = 0

    @property
    def source(self) -> PcmAudioSource:
        return self._source

    @property
    def gated_bytes(self) -> int:
        return len(self._gated_buf)

    def take_gated(self) -> bytes:
        """Take the buffered gated audio (and clear the buffer)."""
        out = bytes(self._gated_buf)
        self._gated_buf.clear()
        return out

    def drop_gated(self) -> int:
        """Discard the buffered gated audio (superseded by a new
        turn). Returns the bytes dropped."""
        dropped = len(self._gated_buf)
        self._gated_buf.clear()
        return dropped

    def attribute_turn(self) -> str:
        """The speaker of the turn that just ended, by frame majority
        since the last transcript: "ben" or "peer". Resets the counts.
        Ties go to Ben (a mixed turn is usually Ben interrupting)."""
        speaker, _ben, _peer = self.attribute_turn_detailed()
        return speaker

    def attribute_turn_detailed(self) -> tuple[str, int, int]:
        """(speaker, ben_frames, peer_frames) for the turn that just
        ended — same majority rule as attribute_turn, plus the raw
        counts. The session needs the Ben count, not just the winner:
        a Ben turn spoken over peer audio is attributed "peer" by
        majority, but any Ben frames at all mean Ben is participating
        and the loop-guard cap must reset (6 Dec 2026, loop-guard
        fix). Resets the counts."""
        ben = self._turn_frames.get("ben", 0)
        peer = self._turn_frames.get("peer", 0)
        self._turn_frames = {"ben": 0, "peer": 0}
        return ("peer" if peer > ben else "ben"), ben, peer

    def feed_pcm(self, pcm: bytes, speaker: str = "ben") -> None:
        """Hand one 20 ms Discord frame to the feeder (reader thread).
        `speaker` is "ben" or "peer" (the sink tags it)."""
        if not self._running:
            self.frames_dropped_not_running += 1
            return
        self.frames_received += 1
        self.last_frame_at = time.monotonic()
        if speaker in self._turn_frames:
            self._turn_frames[speaker] += 1
        self._loop.call_soon_threadsafe(self._in_queue.put_nowait, pcm)

    async def start(self, input_callback) -> None:
        # Re-entry (reconnect): the SDK stopped the interface on
        # disconnect; start fresh with a new source and feeder, and drop
        # any partial input buffered from the dead session.
        if self._source._done:
            self._source = PcmAudioSource()
        self._in_buf.clear()
        self._input_callback = input_callback
        self._running = True
        if self._feeder_task is None or self._feeder_task.done():
            self._feeder_task = asyncio.create_task(self._feeder_loop())

    async def stop(self) -> None:
        self._running = False
        self._gated_buf.clear()
        if self._feeder_task is not None:
            self._feeder_task.cancel()
            try:
                await self._feeder_task
            except asyncio.CancelledError:
                pass
            self._feeder_task = None
        self._source.finish()

    async def output(self, audio: bytes) -> None:
        """Agent audio (16 kHz mono) -> 48 kHz stereo -> playback queue.

        In two-bot mode the session gates every chunk (voice_output_action):
        "play" feeds the source, "buffer" holds it for the floor, "drop"
        discards it (this bot was not addressed). In single-bot mode —
        or with no session attached (tests, legacy callers) — the audio
        plays immediately, exactly as before.

        Counts every call: the first call of a session is logged (bytes
        in/out + source buffered) so a live test proves the SDK actually
        delivered agent audio — is_playing=True alone proves nothing,
        the source pads silence when starved.
        """
        self.output_calls += 1
        self.output_bytes_in += len(audio)
        session = self.session
        if session is not None:
            try:
                peer_live = session.voice_peer_live()
            except Exception:  # noqa: BLE001 - a failed check is single-bot
                peer_live = False
            if peer_live:
                try:
                    action = await session.voice_output_action(audio)
                except Exception as exc:  # noqa: BLE001 - never break the SDK loop
                    log.warning("Voice output gate failed: %s", exc)
                    action = "play"
                if action == "play":
                    await self._play(audio)
                elif action == "buffer":
                    self._gated_buf.extend(audio)
                    self.gated_buffered_chunks += 1
                    if len(self._gated_buf) > voice_state.GATED_BUFFER_MAX_BYTES:
                        log.warning("ConvAI gated buffer over cap (%d bytes) — "
                                    "dropping the held response",
                                    len(self._gated_buf))
                        self._gated_buf.clear()
                        self.gated_dropped_chunks += 1
                else:  # "drop"
                    self.gated_dropped_chunks += 1
                return
        await self._play(audio)

    async def _play(self, audio: bytes) -> None:
        """Resample agent audio (16 kHz mono) to 48 kHz stereo and feed
        the playback source. The first call of a session is logged, so
        a live test proves the SDK delivered agent audio. Also tells
        the session the audio reached the channel, so it can record
        the pending response (a response is only recorded once heard)."""
        try:
            upsampled = self._resampler.upsample(audio)
        except Exception as exc:  # noqa: BLE001 - never break the SDK loop
            self.output_errors += 1
            log.warning("Agent audio resample failed: %s", exc)
            return
        self.output_bytes_out += len(upsampled)
        self._source.feed(upsampled)
        if not self._first_output_logged:
            self._first_output_logged = True
            log.info("ConvAI first agent audio: in=%d bytes, out=%d bytes, "
                     "source buffered=%.0f ms (calls=%d)",
                     len(audio), len(upsampled),
                     self._source.buffered_ms(), self.output_calls)
        session = self.session
        if session is not None:
            try:
                session.note_audio_played()
            except Exception:  # noqa: BLE001 - recording must never break audio
                pass

    async def interrupt(self) -> None:
        """Server interruption: drop queued agent audio.

        Playback itself is NOT stopped: PcmAudioSource pads silence
        while starved, so the stream stays live and the agent's next
        audio flows straight through. Stopping playback here used to
        leave the session silently deaf (nothing restarted it).
        An interrupt clears the queue, so it is logged with how much
        audio it dropped — an interrupt landing on the greeting is a
        prime suspect when Ben hears nothing.
        """
        self.interrupt_calls += 1
        log.info("ConvAI interrupt: clearing %.0f ms of queued agent "
                 "audio (output calls=%d)",
                 self._source.buffered_ms(), self.output_calls)
        self._source.clear()

    async def _feeder_loop(self) -> None:
        while self._running:
            try:
                frame = await asyncio.wait_for(self._in_queue.get(), timeout=1.0)
            except asyncio.TimeoutError:
                continue
            try:
                mono = self._resampler.downsample(frame)
            except Exception as exc:  # noqa: BLE001 - one bad frame is not fatal
                log.warning("Input resample failed: %s", exc)
                continue
            self._in_buf.extend(mono)
            while len(self._in_buf) >= SDK_CHUNK_SAMPLES * 2:
                chunk = bytes(self._in_buf[:SDK_CHUNK_SAMPLES * 2])
                del self._in_buf[:SDK_CHUNK_SAMPLES * 2]
                try:
                    await self._input_callback(chunk)
                except Exception as exc:  # noqa: BLE001 - WS may be down
                    log.warning("SDK input callback failed: %s", exc)


                try:
                    await self._input_callback(chunk)
                except Exception as exc:  # noqa: BLE001 - WS may be down
                    log.warning("SDK input callback failed: %s", exc)


# ---------------------------------------------------------------- DAVE + sent-RTP stats

# 6 Dec 2026, playback failure (13:36 UTC retest): the SDK delivered the
# full greeting, the source drained, is_playing was True — and Ben heard
# nothing. Root cause, proven by local experiments (see /tmp/exp_a/b/c):
# discord.py 2.7.1 never calls dave_session.prepare_transition() or
# execute_transition() anywhere, so the DAVE session never becomes ready,
# VoiceConnectionState.can_encrypt stays False, and _get_voice_packet
# sends PLAIN Opus into an E2EE call. A receiving DAVE client drops plain
# frames (whitepaper: Protocol Frame Check — no 0xFAFA marker, no
# supplemental data — and passthrough is never enabled on a fresh E2EE
# join), so the audio never reaches the listener's Opus decoder. The
# helpers below do two things: (1) drive the session to ready by calling
# the transition methods discord.py omits, at exactly the points the
# davey reference flow calls them; (2) count the RTP packets that
# actually leave, so the next live test can tell a send failure from a
# receive failure instead of guessing from is_playing.

class VoiceSendStats:
    """Counts RTP packets the voice client actually hands to the socket.

    Two levels: player-level (send_audio_packet calls — what discord.py's
    AudioPlayer produced) and socket-level (send_packet calls that did
    not raise — what really left). A gap between them is the OSError
    silent-drop in VoiceClient.send_audio_packet. Cheap: counters +
    first/last timestamps only, no per-packet logging."""

    def __init__(self) -> None:
        self.player_packets = 0
        self.player_bytes = 0
        self.socket_packets = 0
        self.socket_bytes = 0
        self.socket_errors = 0
        self.first_send_at: float | None = None
        self.last_send_at: float | None = None
        self._last_logged_packets = 0
        self._last_logged_at: float | None = None

    def summary(self) -> str:
        span = ""
        if self.first_send_at is not None and self.last_send_at is not None:
            span = f", span={self.last_send_at - self.first_send_at:.1f}s"
        return (f"player={self.player_packets}pk/{self.player_bytes}B "
                f"socket={self.socket_packets}pk/{self.socket_bytes}B "
                f"socket_drops={self.socket_errors}{span}")

    def maybe_log_due(self, now: float | None = None) -> bool:
        """True when a periodic send-stats log is worth emitting: packets
        have moved since the last one and >= 60 s have passed (the first
        one fires as soon as packets exist). Records the log point."""
        if self.socket_packets == self._last_logged_packets:
            return False
        now = time.monotonic() if now is None else now
        if (self._last_logged_at is not None
                and now - self._last_logged_at < 60.0):
            return False
        self._last_logged_packets = self.socket_packets
        self._last_logged_at = now
        return True


def attach_send_stats(vc):
    """Wrap vc.send_audio_packet + vc._connection.send_packet with
    counters (see VoiceSendStats). Idempotent; returns the stats object,
    or None when the vc has no send path (test fakes). Never raises."""
    try:
        existing = getattr(vc, "_convai_send_stats", None)
        if existing is not None:
            return existing
        stats = VoiceSendStats()
        orig_send = vc.send_audio_packet  # raises on fakes: caught below

        def send_audio_packet(data, *, encode=True):
            stats.player_packets += 1
            stats.player_bytes += len(data)
            return orig_send(data, encode=encode)

        vc.send_audio_packet = send_audio_packet
        conn = getattr(vc, "_connection", None)
        if conn is not None and hasattr(conn, "send_packet"):
            orig_socket = conn.send_packet

            def send_packet(packet):
                now = time.monotonic()
                if stats.first_send_at is None:
                    stats.first_send_at = now
                stats.last_send_at = now
                try:
                    orig_socket(packet)
                except OSError:
                    stats.socket_errors += 1
                    raise
                stats.socket_packets += 1
                stats.socket_bytes += len(packet)

            conn.send_packet = send_packet
        vc._convai_send_stats = stats
        return stats
    except Exception as exc:  # noqa: BLE001 - diagnostics must never break voice
        log.debug("ConvAI send-stats attach failed: %s", exc)
        return None


def _dave_session_of(vc):
    conn = getattr(vc, "_connection", None)
    return getattr(conn, "dave_session", None) if conn is not None else None


def _dave_status_is_active(session) -> bool:
    """True when the davey session reports an ACTIVE (established-group)
    status. davey.SessionStatus has no .value; str() is stable in the
    pinned davey 0.2.0 ("SessionStatus.active")."""
    status = getattr(session, "status", None)
    if status is None:
        return False
    if str(status) in ("SessionStatus.active", "active"):
        return True
    return getattr(status, "name", None) == "active"


def _dave_established(session) -> bool:
    """True when the MLS group is past epoch 0 (a welcome/commit merged).
    Only then does the session have key ratchets to prepare with."""
    if session is None:
        return False
    epoch = getattr(session, "epoch", None)
    return epoch not in (None, 0) and _dave_status_is_active(session)


def dave_state_summary(vc) -> dict:
    """Snapshot of the voice client's DAVE/E2EE state for logs and the
    stop() verdict. Never raises; missing pieces report as None/False."""
    conn = getattr(vc, "_connection", None)
    session = getattr(conn, "dave_session", None) if conn is not None else None
    return {
        "protocol_version": (getattr(conn, "dave_protocol_version", None)
                             if conn is not None else None),
        "session": session is not None,
        "ready": bool(getattr(session, "ready", False)),
        "can_encrypt": bool(getattr(conn, "can_encrypt", False))
                       if conn is not None else False,
        "status": str(getattr(session, "status", None)),
        "epoch": getattr(session, "epoch", None),
        "privacy_code": bool(getattr(session, "voice_privacy_code", None)),
    }


def dave_ready_check(vc) -> tuple[bool, str]:
    """(ready, detail): can this voice client actually send DAVE-encrypted
    audio? "Ready" means the session is ready AND can_encrypt is True —
    anything else and outbound Opus goes out WITHOUT E2EE encryption,
    which E2EE receivers drop (the 13:36 silent-greeting failure)."""
    summary = dave_state_summary(vc)
    detail = (f"protocol v{summary['protocol_version']}, "
              f"status={summary['status']}, epoch={summary['epoch']}, "
              f"ready={summary['ready']}, "
              f"can_encrypt={summary['can_encrypt']}")
    if not summary["session"]:
        return False, detail + " (no DAVE session — transport-only call?)"
    if not summary["protocol_version"]:
        return False, detail + " (downgraded to transport-only, protocol 0)"
    if summary["ready"] and summary["can_encrypt"]:
        return True, detail
    if summary["ready"]:
        return False, detail + " (ready but no encrypt key — no ratchet?)"
    return False, detail + " — outbound Opus is sent WITHOUT DAVE encryption"


class DaveHookState:
    """Counters for the DAVE transition hook (see
    install_dave_transition_hook)."""

    def __init__(self) -> None:
        self.installed = False
        self.prepares = 0
        self.prepares_ok = 0
        self.executes = 0
        self.executes_ok = 0
        self.catchups = 0
        self.last_prepared_epoch = None
        self.last_error: str | None = None

    def summary(self) -> str:
        return (f"prepares={self.prepares_ok}/{self.prepares} "
                f"executes={self.executes_ok}/{self.executes} "
                f"catchups={self.catchups}"
                + (f" last_error={self.last_error}"
                   if self.last_error else ""))


def _dave_prepare(vc, transition_id: int, protocol_version: int,
                  hook: DaveHookState | None = None) -> bool:
    """Call dave_session.prepare_transition — the call discord.py omits.
    Safe to call for any transition id: id 0 executes immediately in
    davey, any other id is stored pending until execute_transition.
    Returns True when the session accepted the prepare."""
    session = _dave_session_of(vc)
    if session is None:
        return False
    if hook is not None:
        hook.prepares += 1
    try:
        session.prepare_transition(transition_id, protocol_version)
    except Exception as exc:  # noqa: BLE001 - a failed prepare must not kill voice
        if hook is not None:
            hook.last_error = f"prepare({transition_id}): {exc}"
        log.warning("ConvAI DAVE prepare_transition(%s, %s) failed: %s",
                    transition_id, protocol_version, exc)
        return False
    if hook is not None:
        hook.prepares_ok += 1
        hook.last_prepared_epoch = getattr(session, "epoch", None)
    log.info("ConvAI DAVE transition prepared id=%s v=%s (ready=%s, "
             "can_encrypt=%s)", transition_id, protocol_version,
             getattr(session, "ready", None),
             dave_state_summary(vc)["can_encrypt"])
    return True


def _dave_execute(vc, transition_id: int,
                  hook: DaveHookState | None = None) -> bool:
    """Call dave_session.execute_transition — the call discord.py omits.
    Returns True only when a prepared transition was actually executed
    (False is normal for id 0, which prepare already executed)."""
    session = _dave_session_of(vc)
    if session is None:
        return False
    if hook is not None:
        hook.executes += 1
    try:
        done = session.execute_transition(transition_id)
    except Exception as exc:  # noqa: BLE001 - never break the gateway loop
        if hook is not None:
            hook.last_error = f"execute({transition_id}): {exc}"
        log.warning("ConvAI DAVE execute_transition(%s) failed: %s",
                    transition_id, exc)
        return False
    if done:
        if hook is not None:
            hook.executes_ok += 1
        log.info("ConvAI DAVE transition executed id=%s (ready=%s, "
                 "can_encrypt=%s)", transition_id,
                 getattr(session, "ready", None),
                 dave_state_summary(vc)["can_encrypt"])
    else:
        log.debug("ConvAI DAVE execute_transition(%s): nothing prepared "
                  "(already applied by prepare?)", transition_id)
    return bool(done)


def dave_catchup(vc, hook: DaveHookState | None = None) -> bool:
    """Safety net for a missed prepare: if the MLS group is established
    but the session is not ready for the current epoch (e.g. the
    handshake finished before the hook was installed, or a prepare was
    missed), drive it to ready with the (re)initialisation transition
    id 0. prepare(0, v) installs the CURRENT epoch's key ratchet, so it
    is correct for the initial join and for a missed mid-session
    transition alike; on a merely-pending group it is a no-op for ready
    (verified: still False, no exception). Returns True when the session
    is ready for the current epoch afterwards."""
    try:
        conn = getattr(vc, "_connection", None)
        if conn is None:
            return False
        version = getattr(conn, "dave_protocol_version", 0) or 0
        if version == 0:
            return False
        session = getattr(conn, "dave_session", None)
        if session is None or not _dave_established(session):
            return False
        last_epoch = (getattr(hook, "last_prepared_epoch", None)
                      if hook is not None else None)
        if (getattr(session, "ready", False)
                and getattr(session, "epoch", None) == last_epoch):
            return True
        if hook is not None:
            hook.catchups += 1
        log.info("ConvAI DAVE catch-up: group established (epoch %s) but "
                 "session not ready for it — preparing transition 0",
                 getattr(session, "epoch", None))
        return _dave_prepare(vc, 0, version, hook)
    except Exception as exc:  # noqa: BLE001 - diagnostics must never break voice
        log.debug("ConvAI DAVE catch-up failed: %s", exc)
        return False


def install_dave_transition_hook(vc):
    """Wrap the voice websocket's DAVE handlers so the davey session is
    driven through its transitions — the calls discord.py 2.7.1 omits
    (verified: gateway.py calls process_proposals/process_commit/
    process_welcome but never dave_session.prepare_transition or
    execute_transition, so the session can never become ready).

    The wrappers do exactly what the davey reference flow does, at the
    same points, with the gateway's own transition ids:
      * after a processed MLS commit/welcome (binary op 29/30) that
        lands a new epoch -> prepare_transition(transition_id, version)
      * on DAVE_PREPARE_TRANSITION (op 21) -> prepare_transition(id, v)
      * on DAVE_EXECUTE_TRANSITION (op 22) -> execute_transition(id)
    The original handlers run first and their behaviour (including
    exceptions) is preserved exactly; the davey calls are best-effort
    and never raise out of the wrapper. Idempotent; returns the
    DaveHookState, or None when the vc has no websocket (test fakes).
    Re-install after a voice reconnect: the ws object may be replaced.
    """
    try:
        conn = getattr(vc, "_connection", None)
        ws = getattr(conn, "ws", None) if conn is not None else None
        if ws is None or not hasattr(ws, "received_message") \
                or not hasattr(ws, "received_binary_message"):
            return None
        existing = getattr(ws, "_convai_dave_hook", None)
        if existing is not None:
            return existing
        orig_msg = ws.received_message
        orig_bin = ws.received_binary_message
        hook = DaveHookState()
        try:
            from discord.gateway import DiscordVoiceWebSocket as _WS
            op_prepare = _WS.DAVE_PREPARE_TRANSITION
            op_execute = _WS.DAVE_EXECUTE_TRANSITION
            op_commit = _WS.MLS_ANNOUNCE_COMMIT_TRANSITION
            op_welcome = _WS.MLS_WELCOME
        except Exception:  # noqa: BLE001 - pinned 2.7.1 numbers as fallback
            op_prepare, op_execute, op_commit, op_welcome = 21, 22, 29, 30

        async def received_message(msg):
            await orig_msg(msg)
            try:
                if not isinstance(msg, dict):
                    return
                op = msg.get("op")
                data = msg.get("d") or {}
                if op == op_prepare:
                    _dave_prepare(vc, int(data.get("transition_id", 0)),
                                  int(data.get("protocol_version", 0)), hook)
                elif op == op_execute:
                    _dave_execute(vc, int(data.get("transition_id", 0)), hook)
            except Exception as exc:  # noqa: BLE001 - never break the gateway loop
                log.warning("ConvAI DAVE hook (op %s) failed: %s", op, exc)

        async def received_binary_message(msg):
            session = _dave_session_of(vc)
            before_epoch = getattr(session, "epoch", None)
            before_status = str(getattr(session, "status", ""))
            await orig_bin(msg)
            try:
                if len(msg) < 5:
                    return
                op = msg[2]
                if op not in (op_commit, op_welcome):
                    return
                tid = struct.unpack_from(">H", msg, 3)[0]
                session = _dave_session_of(vc)
                if session is None:
                    return
                # Only drive the transition if the commit/welcome
                # actually landed (established group, epoch/status
                # moved). The original handler recovers from a bad
                # commit by reiniting, which leaves epoch 0 / pending
                # — skip then, the next good commit will drive it.
                if not _dave_established(session):
                    return
                if (getattr(session, "epoch", None) == before_epoch
                        and str(getattr(session, "status", "")) == before_status):
                    return
                version = getattr(session, "protocol_version", None)
                if not version:
                    version = getattr(conn, "dave_protocol_version", 0) or 0
                _dave_prepare(vc, tid, int(version), hook)
            except Exception as exc:  # noqa: BLE001 - never break the gateway loop
                log.warning("ConvAI DAVE hook (binary op) failed: %s", exc)

        ws.received_message = received_message
        ws.received_binary_message = received_binary_message
        ws._convai_dave_hook = hook
        hook.installed = True
        return hook
    except Exception as exc:  # noqa: BLE001 - diagnostics must never break voice
        log.debug("ConvAI DAVE hook install failed: %s", exc)
        return None


def make_bridge_sink(session) -> object:
    """voice-recv sink that feeds the bridge. Two speakers are
    forwarded (6 Dec 2026, bot-to-bot voice): Ben and the other bot
    (matched by `bot.other_bot_id` — never a name search). Everyone
    else is dropped before any audio reaches ElevenLabs. A bot never
    receives its own audio back from Discord, so no self-echo
    handling is needed. Each frame is tagged with its speaker so the
    session can attribute a turn (Ben turn vs peer turn) for
    addressing and the loop guard. The sink holds the SESSION, not
    the audio interface: on a reconnect the session swaps in a fresh
    interface and the sink follows it automatically. Import is lazy
    so this module loads when voice-recv is absent; callers check
    convai_available()."""
    from discord.ext import voice_recv

    class BridgeSink(voice_recv.AudioSink):
        def wants_opus(self) -> bool:
            return False  # decoded PCM, 48 kHz stereo s16le

        def write(self, user, data) -> None:
            try:
                if user is None or not getattr(data, "pcm", None):
                    return
                uid = str(getattr(user, "id", ""))
                if uid == str(session.bot.ben_id):
                    speaker = "ben"
                elif uid == str(getattr(
                        session.bot, "other_bot_id", "") or ""):
                    speaker = "peer"
                else:
                    return
                iface = session.interface
                if iface is not None:
                    iface.feed_pcm(data.pcm, speaker)
            except Exception as exc:  # noqa: BLE001 - never kill the reader
                log.warning("Bridge sink write failed: %s", exc)

        def cleanup(self) -> None:
            pass

    return BridgeSink()


# ---------------------------------------------------------------- counters

def _month_key(now: datetime | None = None) -> str:
    return (now or datetime.now(timezone.utc)).strftime("%Y-%m")


def _day_key(now: datetime | None = None) -> str:
    return (now or datetime.now(timezone.utc)).strftime("%Y-%m-%d")


def load_convai_counters(state_path) -> dict:
    """{"monthly": {YYYY-MM: minutes}, "daily": {YYYY-MM-DD: minutes}}."""
    try:
        data = json.loads(Path(state_path).read_text())
        counters = data.get("convai", {})
        if isinstance(counters, dict):
            return {
                "monthly": dict(counters.get("monthly", {})),
                "daily": dict(counters.get("daily", {})),
            }
    except Exception:  # noqa: BLE001 - missing/corrupt state starts empty
        pass
    return {"monthly": {}, "daily": {}}


def save_convai_counters(state_path, counters: dict) -> None:
    """Merge the counters back into the bot's state file, preserving the
    other keys (sent_replies etc.). Read-modify-write, like bot.py."""
    try:
        path = Path(state_path)
        try:
            data = json.loads(path.read_text())
            if not isinstance(data, dict):
                data = {}
        except Exception:  # noqa: BLE001 - missing/corrupt state
            data = {}
        data["convai"] = counters
        path.write_text(json.dumps(data, indent=2))
    except Exception as exc:  # noqa: BLE001 - counters must never kill the bot
        log.warning("Could not save ConvAI counters: %s", exc)


def minutes_used(state_path) -> tuple[int, int]:
    """(monthly minutes, daily minutes) from the local counters."""
    counters = load_convai_counters(state_path)
    return (int(counters["monthly"].get(_month_key(), 0)),
            int(counters["daily"].get(_day_key(), 0)))


def add_minutes(state_path, minutes: int) -> None:
    counters = load_convai_counters(state_path)
    counters["monthly"][_month_key()] = (
        int(counters["monthly"].get(_month_key(), 0)) + minutes)
    counters["daily"][_day_key()] = (
        int(counters["daily"].get(_day_key(), 0)) + minutes)
    save_convai_counters(state_path, counters)


# ---------------------------------------------------------------- client tools
# (8 Dec 2026, voice web search — Ben: the voice agents could not
# search the internet at all, while text search exists in search.py.
# The ElevenLabs agent declares each tool in its prompt.tools
# (name + parameter schema, applied via the API); this module is the
# client side — the SDK calls the handler by name when the agent
# invokes the tool, and the handler's returned string is what the
# agent speaks from. Official SDK mechanism: AsyncConversation takes
# a ClientTools instance (elevenlabs 2.81.0, verified against the
# installed SDK); sync handlers run in the SDK's thread pool, so the
# blocking web_search never stalls the conversation loop.
#
# Registry pattern (deliberate, for the follow-up): a new tool is ONE
# entry in CLIENT_TOOL_HANDLERS plus its definition on the agent —
# no changes to _create_conversation or the session. The delegate
# tool plugs in exactly this way: its handler takes the agent's
# parameters dict, schedules the question with the text orchestrator
# (Haiku triage -> strong model -> fan-out), and returns an
# acknowledgement AT ONCE. The two trigger modes Ben chose (automatic
# when a voice question is hard enough, and on-request when he asks
# for it) both flow through the same handler: the agent's prompt
# decides WHEN to call it (hard questions automatically, or when Ben
# says "look into this properly" / "ask the team"), and the handler
# decides HOW (triage + fan-out) — the plumbing does not care which
# mode fired.
#
# Delivery (verified live on the VM, 8 Dec 2026 — do NOT "fix" this
# back to a contextual update): a mid-session send_contextual_update
# does NOT make the agent speak. The SDK docstring says contextual
# updates are "non-interrupting content ... without directly
# prompting the agent", and a live test session proved it: 0 agent
# responses in 30 s after an update that directly instructed the
# agent to speak the result out loud. send_user_message DOES trigger
# a response (1 agent response ~0.9 s after the message, with audio)
# and does NOT echo a user_transcript event, so the bridge's turn
# attribution is not confused by it. The finished result is
# therefore injected with send_user_message, framed as a
# "[System note" message the agent's prompt defines as tooling, not
# Ben speaking. The handler must return quickly enough for the
# agent's response_timeout_secs (30 s): the delegate handler returns
# its acknowledgement immediately and the work runs in the
# background, so the timeout is never in play.

DELEGATE_TOOL_NAME = "delegate_to_orchestration"
# How much of a finished result is injected into the voice session
# at once: the agent summarises it in its own words, but the note
# itself must stay a sane size for a user message.
DELEGATE_RESULT_MAX_CHARS = 4000
# How much of a finished result goes to the text channel when the
# voice session has already ended (the full text also lands in the
# shared group context, see _deliver_delegate_result).
DELEGATE_TEXT_FALLBACK_MAX_CHARS = 1500
# Marker every injected system note starts with. The agent prompts
# define it: a "[System note" message is tooling, not Ben speaking.
DELEGATE_NOTE_MARKER = "[System note"

def _handle_web_search_tool(params: dict) -> str:
    """Client-tool handler for `web_search`: run search.web_search and
    return a short spoken-friendly result string for the agent.
    `params` is the tool's parameters dict (plus tool_call_id, which
    the SDK strips for the response — ignore it here). Never raises:
    any failure is a plain-language string, so the agent can say so
    instead of the tool erroring (is_error=True) mid-conversation."""
    try:
        import search as _search
    except Exception:  # noqa: BLE001 - search module absent is "no results"
        return ("Web search is not available right now — say so plainly "
                "instead of guessing, and offer to pass the question to "
                "the text side.")
    try:
        query = str((params or {}).get("query") or "").strip()
        if not query:
            return "No search query was given — ask Ben what to search for."
        results = _search.web_search(query, max_results=3)
    except Exception as exc:  # noqa: BLE001 - never raise out of a tool
        log.warning("ConvAI web_search tool failed for %r: %s",
                    str((params or {}).get("query"))[:60], exc)
        return ("Web search failed just now — say so plainly instead of "
                "guessing, and offer to pass the question to the text side.")
    if not results:
        return (f"No web results found for '{query}'. The live search is "
                "unavailable right now — say so plainly instead of "
                "guessing, and offer to pass the question to the text side.")
    import urllib.parse
    lines = [f"Web results for '{query}':"]
    for i, item in enumerate(results, 1):
        title = str(item.get("title") or "").strip()
        snippet = str(item.get("snippet") or "").strip()
        if len(snippet) > 200:
            snippet = snippet[:197].rstrip() + "…"
        url = str(item.get("url") or "")
        domain = urllib.parse.urlparse(url).netloc or url
        part = f"{i}. {title}"
        if snippet:
            part += f" — {snippet}"
        if domain:
            part += f" ({domain})"
        lines.append(part)
    lines.append("Answer in your own words, briefly, and name the source.")
    return "\n".join(lines)


# Active voice session for delegation (8 Dec 2026,
# orchestration-in-voice): one process = one bot = at most one live
# ConvaiSession, so a single slot is enough. The delegate tool
# handler is sync and runs in the SDK thread pool, so it cannot await
# anything — it resolves the session through here and asks it to
# schedule the work on its own event loop. The session registers on
# start and unregisters on stop; a handler call with no live session
# is a plain-language answer, never an exception.
_DELEGATE_SESSION = None


# Sentinel for _delegate_task while the spawn is queued on the
# loop (see ConvaiSession.schedule_delegate_work).
_DELEGATE_PENDING = object()


def register_delegate_session(session) -> None:
    global _DELEGATE_SESSION
    _DELEGATE_SESSION = session


def unregister_delegate_session(session) -> None:
    global _DELEGATE_SESSION
    if _DELEGATE_SESSION is session:
        _DELEGATE_SESSION = None


def _delegate_session():
    return _DELEGATE_SESSION


def _handle_delegate_tool(params: dict) -> str:
    """Client-tool handler for `delegate_to_orchestration`: schedule
    the question with the text orchestrator and return an
    acknowledgement IMMEDIATELY — the work runs in the background and
    the result is injected back into the live voice session when it
    finishes, so the tool call itself never waits on a fan-out (the
    30 s response timeout is never in play). Never raises: any
    failure is a plain-language string, so the agent can say so
    instead of the tool erroring mid-conversation."""
    try:
        question = str((params or {}).get("question") or "").strip()
    except Exception:  # noqa: BLE001 - params are agent-controlled
        question = ""
    if not question:
        return "No question was given — ask Ben what to look into."
    confirmed = bool((params or {}).get("confirmed", False))
    session = _delegate_session()
    if session is None:
        return ("There is no live voice session right now — say so "
                "plainly instead of guessing, and offer to pass the "
                "question to the text side.")
    try:
        outcome = session.schedule_delegate_work(question, confirmed)
    except Exception as exc:  # noqa: BLE001 - never raise out of a tool
        log.warning("ConvAI delegate scheduling failed: %s", exc)
        return ("Looking into that hit a problem just now — say so "
                "plainly instead of guessing, and offer to pass the "
                "question to the text side.")
    if outcome == "busy":
        return ("A research task is already running — tell Ben, "
                "briefly, that you are still working on the first one "
                "and will come back to it, and that you will take this "
                "new question after that.")
    return ("The deeper research is running in the background now — "
            "tell Ben, briefly, that you are looking into it properly "
            "and will come back with the answer in voice. Do not "
            "answer the question yourself yet.")


# Tool name -> handler. The SDK calls handler(parameters_dict) and
# speaks from the returned string. Keep handlers sync (the SDK runs
# them in its thread pool) and side-effect free apart from the work
# itself — a handler must never start a session, send a message, or
# touch the voice client. The one exception is the delegate handler,
# which schedules background work through the session registry
# (register_delegate_session) instead of doing the work itself; it
# still sends nothing and touches no voice client.
CLIENT_TOOL_HANDLERS = {
    "web_search": _handle_web_search_tool,
    "delegate_to_orchestration": _handle_delegate_tool,
}


def make_convai_client_tools(loop=None):
    """Build the ClientTools for one conversation, with every handler
    in CLIENT_TOOL_HANDLERS registered. Returns None when the
    ElevenLabs SDK is unavailable (AsyncConversation then falls back
    to its own empty ClientTools, and the agent simply cannot call
    any tool). A fresh instance per conversation: AsyncConversation
    is single-use, and ClientTools.stop() is called when it ends.
    `loop` is the conversation's running loop, so tool execution
    shares it instead of spawning a second event-loop thread."""
    try:
        from elevenlabs.conversational_ai.conversation import ClientTools
    except ImportError:
        return None
    try:
        tools = ClientTools(loop=loop)
        for name, handler in CLIENT_TOOL_HANDLERS.items():
            tools.register(name, handler, is_async=False)
        return tools
    except Exception as exc:  # noqa: BLE001 - tools must never kill voice
        log.warning("ConvAI client tools unavailable: %s", exc)
        return None


# ---------------------------------------------------------------- session

class ConvaiSession:
    """One live realtime voice session: Discord voice + ElevenLabs agent.

    Owned by the bot (bot.convai_session) while live. The turn-based
    VoiceSession (voice.py) is NOT attached at the same time — one sink
    per voice client — so starting this session replaces it, and the
    turn-based path is the fallback when this session cannot start.
    """

    def __init__(self, bot, channel, text_channel, state_path,
                 force: bool = False) -> None:
        self.bot = bot
        self.channel = channel
        self.text_channel = text_channel
        self.state_path = state_path
        self.agent_id = AGENT_IDS[bot.bot_name]
        self.force = force
        self.vc = None
        self.interface: DiscordAudioInterface | None = None
        self.conversation = None
        self.conversation_id: str | None = None
        self.live = False
        self.start_time: float | None = None
        self.last_user_at: float | None = None
        self.last_agent_at: float | None = None
        self._watchdog_task: asyncio.Task | None = None
        self._warned_55 = False
        self._no_frames_warned = False
        self._dave_not_ready_warned = False
        self.send_stats: VoiceSendStats | None = None
        self.dave_hook: DaveHookState | None = None
        self._ben_gone_since: float | None = None
        self._reconnect_tried = False
        self._ended = False
        # Pending leave confirmation (8 Dec 2026, Ben): a weak /
        # ambiguous leave trigger asks Ben to confirm out loud instead
        # of leaving at once; the monotonic timestamp of the question,
        # None when nothing is pending. Consumed by Ben's next turn
        # (yes -> leave, no / anything else -> stay).
        self._pending_leave_confirm_at: float | None = None
        # Auto-leave when alone (8 Dec 2026): the monotonic timestamp
        # of the first watchdog tick with no humans in the channel,
        # None when a human is present or the feature is off.
        self._alone_since: float | None = None
        # Session-start context task (6 Dec 2026, voice<->text
        # sharing): hands the recent text thread to the agent once
        # the SDK socket is up; None when nothing is in flight.
        self._context_task: asyncio.Task | None = None
        # Audio verdict (6 Dec 2026): whether the agent/user were heard
        # at all — read at stop() for the one-line audio summary.
        self._user_transcript_seen = False
        self._agent_response_count = 0
        # Two-bot voice (6 Dec 2026): the turn the session is currently
        # answering, and whether it should answer it. _turn_speaker is
        # "ben", "peer" or None (greeting — no transcript yet);
        # _turn_disposition is "answer", "answer_both", "silent" or
        # "undecided". _turn_decided_at timestamps the decision (the
        # both-order delay is measured from it). _turn_is_fragment is
        # True when the turn just transcribed is too short to be a
        # real turn (a garbled peer fragment) — it never counts
        # toward the loop-guard cap.
        self._turn_speaker: str | None = None
        self._turn_disposition = "undecided"
        self._turn_decided_at = 0.0
        # Whether the turn just transcribed is a fragment (6 Dec 2026,
        # loop-guard fix): garbled peer audio transcribes as "..." or
        # a word or two, and noise must not burn the loop-guard cap.
        self._turn_is_fragment = False
        # Voicechat off (6 Dec 2026, /voicechat): True when the turn
        # just transcribed was a peer turn and bot-to-bot voice chat
        # is OFF for this chat — the agent was told at toggle time,
        # and voice_output_action must drop its response silently
        # (no "Ben was addressing the other bot" correction, which
        # would itself prompt another response).
        self._turn_voicechat_off = False
        # The voice floor (voice_state.py): True while this session
        # holds it. Released by the floor task when output drains +
        # the session has been quiet; also released on stop().
        self._floor_held = False
        # Last time agent audio reached the channel (fed to the
        # source): the floor task's quiet measurement.
        self._last_output_at = 0.0
        # Deferred agent-response recording (6 Dec 2026): a response
        # is recorded in the inbox / group context only once its audio
        # is actually played — a response the gate drops (not
        # addressed to this bot) must never appear as if Ben heard it.
        self._pending_spoken: str | None = None
        self._pending_spoken_recorded = False
        # Loop-guard bookkeeping: whether the current response already
        # counted toward the peer-exchange cap, and whether a
        # correction was already sent for it (one correction per
        # response, never one per audio chunk).
        self._peer_exchange_counted_for_response = False
        self._correction_sent_for_response = False
        # Sticky gated drop (6 Dec 2026, repeat-cap fix): True once
        # this response has been gated (exchange cap or repeat cap
        # tripped) — voice_output_action returns "drop" for EVERY
        # chunk of the response, not just the first. The old
        # one-chunk hole let the rest of a capped phrase play, so
        # the cap never actually silenced anything.
        self._response_gated_drop = False
        # Last time the repeat-variation nudge was sent to the agent
        # (monotonic clock): throttles the nudge, see
        # _send_repeat_variation_prompt.
        self._last_repeat_prompt_at = 0.0
        # Floor task (6 Dec 2026): heartbeat, floor release, gated
        # flush, peer-appearance context. None when not running.
        self._floor_task: asyncio.Task | None = None
        # Peer-live cache (voice_peer_live): (timestamp, value). The
        # voice state file is read at most once per TTL.
        self._peer_live_cache: tuple[float, bool] = (0.0, False)
        # Peer-awareness context: which peer's name the agent was
        # already told about (None until told), so it is sent once
        # per peer, not on every floor-task tick.
        self._peer_context_sent_for: str | None = None
        self._last_peer_check_at = 0.0
        # Delegation (8 Dec 2026, orchestration-in-voice): the
        # background orchestration task for the current delegate tool
        # call (None when idle; a sentinel object while the spawn is
        # queued on the loop — see schedule_delegate_work). One
        # delegation at a time per session; a second tool call while
        # one is in flight gets the "busy" acknowledgement instead.
        # _delegate_loop is the bot's event loop, captured at start()
        # so the sync tool handler (SDK thread pool) can schedule the
        # work thread-safely. _delegate_lock guards the check-and-set
        # in schedule_delegate_work.
        self._delegate_task = None
        self._delegate_loop = None
        self._delegate_lock = threading.Lock()

    # -- two-bot voice helpers (6 Dec 2026) -----------------------------

    def voice_peer_live(self) -> bool:
        """True when the other bot has a live voice session in this
        channel (cached VOICE_PEER_CHECK_TTL_SECONDS). The output gate
        calls this per chunk; the cache keeps the voice state file
        read at most once per TTL."""
        now = time.monotonic()
        cached_at, value = self._peer_live_cache
        if now - cached_at < VOICE_PEER_CHECK_TTL_SECONDS:
            return value
        try:
            value = voice_state.peer_voice_live(
                self._bridge_dir(), self.channel.id,
                getattr(self.bot, "bot_name", ""))
        except Exception:  # noqa: BLE001 - a failed check is single-bot
            value = False
        self._peer_live_cache = (now, value)
        return value

    def reset_peer_guard(self) -> None:
        """Ben typed in the session's text channel: reset the
        loop-guard cap (6 Dec 2026, loop-guard fix). In the last
        session he typed the join/leave without ever speaking, so
        the voice-only reset never fired and the cap stayed tripped
        — a text message is Ben participating too. Best effort."""
        try:
            voice_state.reset_peer_exchanges(
                self._bridge_dir(), self.channel.id)
        except Exception:  # noqa: BLE001 - guard reset is best effort
            pass

    def _is_priority_bot(self) -> bool:
        """True when this bot is the channel's priority bot for a
        both-addressed turn (priority "both" counts for everyone)."""
        try:
            priority = botchat.priority_setting(
                self._bridge_dir(), self.text_channel.id)
        except Exception:  # noqa: BLE001 - fall back to the default
            priority = botchat.PRIORITY_DEFAULT
        return priority in ("both", getattr(self.bot, "bot_name", ""))

    def _peer_context_line(self) -> str:
        """The peer-awareness line for a contextual update, or "" when
        no peer session is live. Sent once per peer (at session start
        and again when a peer appears mid-session)."""
        try:
            peers = voice_state.live_voice_sessions(
                self._bridge_dir(), self.channel.id)
        except Exception:  # noqa: BLE001 - no peer line without a read
            return ""
        mine = getattr(self.bot, "bot_name", "")
        others = [p for p in peers if p != mine]
        if not others:
            return ""
        other = getattr(self.bot, "other_display", "the other bot")
        # Voicechat off (6 Dec 2026, /voicechat): Ben turned bot-to-bot
        # voice chat off — the agent must not respond to the other
        # bot at all. A read failure fails OPEN to today's behaviour.
        try:
            voicechat = botchat.voicechat_on(
                self._bridge_dir(), self.text_channel.id)
        except Exception:  # noqa: BLE001 - fail open to current behaviour
            voicechat = True
        if not voicechat:
            return (
                f"You are in a Discord voice channel with Ben and {other}. "
                f"Ben turned off bot-to-bot voice chat: do not respond to "
                f"{other}'s voice — only respond to Ben. If you hear a "
                f"second voice, that is {other}, not Ben; stay silent and "
                f"wait for Ben."
            )
        return (
            f"You are in a Discord voice channel with Ben and {other}. "
            f"{other} is the other bot here — when you hear a second voice, "
            f"that is {other}, not Ben. Ben may address one of you by name; "
            f"when he names the other bot, stay silent and let the other "
            f"bot answer. When Ben addresses you both, take turns — the "
            f"priority bot speaks first — and never talk over each other."
        )

    async def _send_voice_correction(self, reason: str) -> None:
        """Tell the agent a response it generated was never heard
        (dropped by the gate, superseded by a new turn, or cut off by
        the loop guard), so its next reply is grounded in what Ben
        actually heard. Best effort — a failed send is ignored."""
        if self.conversation is None or not self.live:
            return
        text = (
            "A note about the voice call: a response you just generated "
            f"was not played out loud ({reason}), so Ben did not hear it. "
            "Do not refer to it, and do not repeat it — carry on from "
            "what Ben actually heard."
        )
        try:
            await self.conversation.send_contextual_update(text)
        except Exception as exc:  # noqa: BLE001 - correction is best effort
            log.debug("ConvAI voice correction failed: %s", exc)

    async def notify_voicechat(self, on: bool) -> None:
        """Tell the live agent Ben flipped the bot-to-bot voice-chat
        switch, so it stops (or resumes) answering the other bot
        without a rejoin. Best effort — a failed send is ignored."""
        if self.conversation is None or not self.live:
            return
        if on:
            text = ("Ben turned bot-to-bot voice chat back ON: you may "
                    "answer the other bot's voice again, taking turns "
                    "as before.")
        else:
            text = ("Ben turned bot-to-bot voice chat OFF: from now on, "
                    "only respond to Ben's voice. If you hear the other "
                    "bot speaking, do not reply to it — just stay silent "
                    "and wait for Ben.")
        try:
            await self.conversation.send_contextual_update(text)
            log.info("ConvAI voicechat %s notice sent",
                     "on" if on else "off")
        except Exception as exc:  # noqa: BLE001 - notice is best effort
            log.debug("ConvAI voicechat notice failed: %s", exc)

    # -- delegation (8 Dec 2026, orchestration-in-voice) --------------

    def schedule_delegate_work(self, question: str,
                               confirmed: bool = False) -> str:
        """Schedule a delegate tool call's background work. Sync and
        thread-safe: the tool handler runs in the SDK thread pool, so
        this only checks the in-flight flag and queues the spawn on
        the bot's event loop. Returns "started", "busy" (one already
        in flight) or "no_session" (no live session / no loop)."""
        if not self.live or self._delegate_loop is None:
            return "no_session"
        with self._delegate_lock:
            current = self._delegate_task
            if current is not None:
                if current is _DELEGATE_PENDING:
                    return "busy"
                try:
                    if not current.done():
                        return "busy"
                except Exception:  # noqa: BLE001 - a dead task is idle
                    pass
            self._delegate_task = _DELEGATE_PENDING
        try:
            self._delegate_loop.call_soon_threadsafe(
                self._spawn_delegate_task, question, confirmed)
        except Exception as exc:  # noqa: BLE001 - scheduling must not raise
            log.warning("ConvAI delegate spawn failed: %s", exc)
            with self._delegate_lock:
                if self._delegate_task is _DELEGATE_PENDING:
                    self._delegate_task = None
            return "no_session"
        return "started"

    def _spawn_delegate_task(self, question: str, confirmed: bool) -> None:
        """Create the background task (runs on the bot's loop)."""
        self._delegate_task = asyncio.ensure_future(
            self._run_delegate_work(question, confirmed))

    async def _run_delegate_work(self, question: str,
                                 confirmed: bool) -> None:
        """Background half of a delegate tool call: run the text
        orchestration, then deliver the result into the live voice
        session (or the shared text context if the session ended).
        Never raises — a failure is delivered as an honest note, so
        Ben is never left waiting on a silent acknowledgement."""
        task = asyncio.current_task()
        try:
            kind, text = await self._delegate_orchestrate(question,
                                                           confirmed)
        except Exception as exc:  # noqa: BLE001 - failure is a delivery
            log.warning("ConvAI delegate work failed for %r: %s",
                        question[:60], exc)
            kind, text = "failed", str(exc)
        try:
            await self._deliver_delegate_result(kind, text)
        except Exception as exc:  # noqa: BLE001 - delivery must not raise
            log.warning("ConvAI delegate delivery failed: %s", exc)
        finally:
            with self._delegate_lock:
                if self._delegate_task is task:
                    self._delegate_task = None

    async def _delegate_orchestrate(self, question: str,
                                    confirmed: bool
                                    ) -> tuple[str, str]:
        """Run the text orchestration for one voice question. Returns
        (kind, text): kind "answer" (a spoken result), "confirm" (the
        fan-out is uncertain — Ben must be asked first), or "failed"
        (an honest failure reason, never a guessed answer). Same caps
        as text: at most 3 sub-agents per message, depth 2, 9 workers
        total (the orchestrator enforces them)."""
        import orchestrator as _orchestrator
        import opencode as _opencode

        context = {"is_reply": False, "reply_parent": None,
                   "has_voice": True, "has_photo": False, "command": None}
        try:
            subagents = None
            channel = getattr(self, "text_channel", None)
            if channel is not None and hasattr(self.bot,
                                               "subagents_setting"):
                subagents = self.bot.subagents_setting(channel.id)
        except Exception:  # noqa: BLE001 - setting is best effort
            subagents = None
        try:
            decision = await _orchestrator.orchestrate(
                self.bot, question, context, subagents=subagents)
        except Exception as exc:  # noqa: BLE001 - orchestration failure
            log.warning("ConvAI delegate orchestrate failed: %s", exc)
            return "failed", ("the research hit a problem "
                              f"({exc}) — ask the text side instead.")
        action = (decision or {}).get("action")
        if action == "fan_out" or (action == "confirm_fan_out"
                                   and confirmed):
            parts = list((decision or {}).get("parts") or [])
            if not parts:
                return await self._delegate_direct_answer(
                    _orchestrator, _opencode, question, decision or {})
            result = await _orchestrator.run_fan_out(
                self.bot, question, parts,
                max_parts=_orchestrator.MAX_FANOUT_PARTS,
                max_depth=_orchestrator.MAX_FANOUT_DEPTH)
            if result.get("needs_confirmation") is not None:
                # A nested split is unsure — do not gate in voice;
                # fall back to a single direct answer instead.
                log.info("ConvAI delegate nested split unsure — "
                         "direct answer")
                return await self._delegate_direct_answer(
                    _orchestrator, _opencode, question, decision or {})
            if result.get("text"):
                return "answer", result["text"]
            log.warning("ConvAI delegate fan-out produced no text")
            return await self._delegate_direct_answer(
                _orchestrator, _opencode, question, decision or {})
        if action == "confirm_fan_out":
            question_text = _orchestrator.format_fanout_confirmation(
                self.bot, (decision or {}).get("reason", ""),
                list((decision or {}).get("parts") or []),
                (decision or {}).get("confirm_question", ""))
            return "confirm", question_text
        return await self._delegate_direct_answer(
            _orchestrator, _opencode, question, decision or {})

    async def _delegate_direct_answer(self, orchestrator, opencode,
                                      question: str, decision: dict
                                      ) -> tuple[str, str]:
        """Single-model answer for a delegate question: the decision
        was "answer", or a fan-out fell through. Media and tell-Muse
        routes are not answered in voice — they are passed on, with
        a spoken note saying so."""
        route = decision.get("route")
        if route in ("image", "video"):
            # Voice cannot generate media; the question is already in
            # the shared voice context for the text side to see.
            return ("answer", "That is an image or video request — "
                    "image and video generation happen on the text "
                    "side. Ask me there and I will make it.")
        if route == "forward_to_muse":
            try:
                self.bot.relay_ben("Ben (voice call)", self.bot.ben_id,
                                   self.where, question)
            except Exception as exc:  # noqa: BLE001 - relay is best effort
                log.warning("ConvAI delegate relay failed: %s", exc)
            return ("answer", "I have passed that on to Muse — he will "
                    "pick it up from the inbox.")
        model = decision.get("model") or orchestrator.strong_model()
        try:
            reply, _flag, _actual = await opencode.opencode_chat(
                self.bot.opencode_key, model, self.bot.system_prompt,
                question, self.bot.opencode_session)
        except Exception as exc:  # noqa: BLE001 - chat failure is a note
            log.warning("ConvAI delegate direct answer failed: %s", exc)
            reply = None
        if not reply:
            return ("failed", "the text side did not answer — ask the "
                    "text side instead.")
        return "answer", reply

    async def _deliver_delegate_result(self, kind: str, text: str) -> None:
        """Deliver a finished delegation. Live session: inject it as
        a "[System note" user message — the one mechanism verified to
        make the agent speak (see the delivery note above
        CLIENT_TOOL_HANDLERS). Ended session: write the full result
        into the shared text context and send a short version to the
        text channel, so it is not lost. Never raises."""
        text = (text or "").strip()
        if not text:
            text = "The research came back empty."
        if len(text) > DELEGATE_RESULT_MAX_CHARS:
            text = (text[:DELEGATE_RESULT_MAX_CHARS - 30].rstrip()
                    + "… (answer truncated for voice)")
        if kind == "confirm":
            note = (
                f"{DELEGATE_NOTE_MARKER} — this is not Ben speaking; "
                "this is a note from your own tooling. The research "
                "could be split into parallel parts, but it is not "
                "certain it is worth it. Ask Ben now, out loud, "
                "whether he wants you to go ahead with the split. If "
                "he says yes, call delegate_to_orchestration again "
                "with the same question and confirmed set to true. If "
                "he says no, answer the question yourself directly. "
                "Do not read this note itself aloud.\n\n"
                f"The split: {text}]")
        elif kind == "failed":
            note = (
                f"{DELEGATE_NOTE_MARKER} — this is not Ben speaking; "
                "this is a note from your own tooling. The research "
                f"failed: {text} Tell Ben briefly and honestly that "
                "it did not work out, and offer to pass the question "
                "to the text side. Do not guess an answer, and do not "
                "read this note itself aloud.]")
        else:
            note = (
                f"{DELEGATE_NOTE_MARKER} — this is not Ben speaking; "
                "this is a note from your own tooling. The research "
                "you delegated is finished. Tell Ben the result now, "
                "out loud, briefly, in your own words. Do not read "
                "this note itself aloud, and do not treat it as "
                "something Ben said.\n\n"
                f"Result: {text}]")
        if self.live and self.conversation is not None:
            try:
                await self.conversation.send_user_message(note)
                log.info("ConvAI delegate result injected into live "
                         "session (%d chars)", len(note))
            except Exception as exc:  # noqa: BLE001 - fall back to text
                log.warning("ConvAI delegate voice injection failed: %s",
                            exc)
                await self._deliver_delegate_to_text(kind, text)
                return
            # The spoken answer is recorded by the normal
            # _on_agent_response path when the agent says it; the
            # result itself is also written to the shared context so
            # the text side sees it even if the agent paraphrases.
            self._record_voice_turn(
                f"{self._display_name()} (research)", text)
            return
        await self._deliver_delegate_to_text(kind, text)

    async def _deliver_delegate_to_text(self, kind: str, text: str) -> None:
        """Session-ended fallback: the full result into the shared
        group context, plus a short version to the text channel so
        Ben sees it. Never raises."""
        self._record_voice_turn(
            f"{self._display_name()} (research)", text)
        channel = getattr(self, "text_channel", None)
        if channel is None:
            return
        short = text
        if len(short) > DELEGATE_TEXT_FALLBACK_MAX_CHARS:
            short = (short[:DELEGATE_TEXT_FALLBACK_MAX_CHARS - 30].rstrip()
                     + "… (truncated — full text is in the voice context)")
        if kind == "confirm":
            head = ("Research from the voice session (it had ended by "
                    "the time the work finished) — the split needs "
                    "your go-ahead:")
        elif kind == "failed":
            head = ("Research from the voice session (it had ended by "
                    "the time the work finished) — it did not work out:")
        else:
            head = ("Research result from the voice session (it had "
                    "ended by the time the work finished):")
        try:
            await channel.send(f"{head}\n\n{short}")
        except Exception as exc:  # noqa: BLE001 - channel send is best effort
            log.warning("ConvAI delegate text fallback failed: %s", exc)

    def _release_floor(self) -> None:
        """Give the voice floor back (idempotent)."""
        if not self._floor_held:
            return
        self._floor_held = False
        try:
            voice_state.release_voice_floor(
                self._bridge_dir(), self.channel.id,
                getattr(self.bot, "bot_name", ""))
        except Exception:  # noqa: BLE001 - floor state is best effort
            pass

    def _record_pending_spoken(self) -> None:
        """Record the pending agent response in the inbox and the
        group context — the moment its audio is first played. A
        response is recorded at most once; nothing is recorded when
        nothing is pending."""
        text = self._pending_spoken
        if not text or self._pending_spoken_recorded:
            return
        self._pending_spoken_recorded = True
        try:
            self.bot.append_voice_reply(self.where, text)
        except Exception as exc:  # noqa: BLE001 - inbox is best effort
            log.warning("Inbox append (agent response) failed: %s", exc)
        self._record_voice_turn(self._display_name(), text)

    def note_audio_played(self) -> None:
        """Agent audio reached the channel: update the floor quiet
        clock and record the pending response (once per response).
        Called by the audio interface on every played chunk."""
        self._last_output_at = time.monotonic()
        self._record_pending_spoken()

    async def voice_output_action(self, audio: bytes) -> str:
        """Gate one agent-audio chunk in two-bot mode: "play" (feed the
        source), "buffer" (hold it until the floor frees) or "drop"
        (this bot was not addressed). Called by the audio interface
        only when a peer session is live; single-bot mode never reaches
        here. The gate is the enforcement point for addressing,
        continuity and turn-taking: the SDK has no listen-only mode,
        so the bridge drops or buffers at the last mile instead."""
        # Loop guard: a response triggered by the peer's voice counts
        # toward the peer-exchange cap (once per response, not per
        # chunk). When the cap is hit, both agents stay silent until
        # Ben speaks again or the rolling window moves on — the cap
        # is the backstop against an endless bot-to-bot exchange.
        # The disposition is checked FIRST (6 Dec 2026, loop-guard
        # fix): a response this bot was never going to play ("silent")
        # must not burn one of the cap's exchanges. A fragment turn
        # (garbled peer audio) never counts either — noise must not
        # burn the cap.
        # Sticky gated drop (6 Dec 2026, repeat-cap fix): this
        # response was already gated (exchange cap or repeat cap) —
        # drop EVERY chunk of it, not just the first. Checking here
        # first also keeps a gated response from burning a
        # peer-exchange or sending a correction.
        if self._response_gated_drop:
            return "drop"
        disposition = self._turn_disposition
        if disposition == "silent":
            # Voicechat off: the agent was already told at toggle
            # time — drop silently, no per-response correction (the
            # "Ben was addressing the other bot" line would be wrong
            # here, and the correction itself prompts another
            # response).
            if getattr(self, "_turn_voicechat_off", False):
                return "drop"
            # Corrections feed the loop (6 Dec 2026, repeat-cap
            # fix): only send one when THIS bot was answering a Ben
            # turn — a peer-turn-driven drop gets no correction at
            # all, so the agent is never prompted by its own echo.
            if (self._turn_speaker == "ben"
                    and not self._correction_sent_for_response):
                self._correction_sent_for_response = True
                await self._send_voice_correction(
                    "Ben was addressing the other bot")
            return "drop"
        if self._turn_speaker == "peer" \
                and not self._turn_is_fragment \
                and not self._peer_exchange_counted_for_response:
            self._peer_exchange_counted_for_response = True
            if not voice_state.try_peer_exchange(
                    self._bridge_dir(), self.channel.id):
                log.info("ConvAI voice loop guard: peer-exchange cap "
                         "(%d) reached — staying silent",
                         voice_state.MAX_PEER_EXCHANGES)
                # No correction for a guard-dropped response: the
                # agent cannot act on it, and the correction itself
                # prompts another response — which sustained the
                # 6 Dec echo loop. Sticky-drop the whole response:
                # without this, only the first ~20 ms chunk is
                # dropped and the rest of the phrase still plays.
                self._response_gated_drop = True
                return "drop"
        if disposition == "answer_both" and not self._is_priority_bot():
            # Both addressed: the non-priority bot waits out the order
            # delay so the priority bot speaks first.
            if time.monotonic() - self._turn_decided_at \
                    < voice_state.BOTH_ORDER_DELAY_SECONDS:
                return "buffer"
        if self._floor_held:
            return "play"
        if voice_state.claim_voice_floor(
                self._bridge_dir(), self.channel.id,
                getattr(self.bot, "bot_name", "")):
            self._floor_held = True
            return "play"
        if disposition == "undecided":
            # The greeting, and the peer already holds the floor (both
            # bots joined at once): drop it rather than buffer it —
            # Ben already heard the other bot's greeting.
            if not self._correction_sent_for_response:
                self._correction_sent_for_response = True
                await self._send_voice_correction(
                    "your greeting was not played because the other "
                    "bot greeted first")
            return "drop"
        return "buffer"

    async def _maybe_flush_gated(self) -> None:
        """Play buffered gated audio once the floor is free (and, for
        the non-priority bot on a both-address, once the order delay
        has elapsed). Called from the floor task."""
        iface = self.interface
        if iface is None or iface.gated_bytes <= 0:
            return
        holder = voice_state.voice_floor_holder(
            self._bridge_dir(), self.channel.id)
        mine = getattr(self.bot, "bot_name", "")
        if holder is not None and holder != mine:
            return
        if self._turn_disposition == "answer_both" \
                and not self._is_priority_bot() \
                and time.monotonic() - self._turn_decided_at \
                < voice_state.BOTH_ORDER_DELAY_SECONDS:
            return
        if not self._floor_held:
            if not voice_state.claim_voice_floor(
                    self._bridge_dir(), self.channel.id, mine):
                return
            self._floor_held = True
        audio = iface.take_gated()
        if audio:
            self.interface.gated_flushed_chunks += 1
            await iface._play(audio)

    async def _maybe_send_peer_context(self) -> None:
        """Tell the agent about the peer bot when one appears
        mid-session (checked at most every 5 s, sent once per peer).
        The session-start context already covers a peer that was live
        at start."""
        if self.conversation is None or not self.live:
            return
        now = time.monotonic()
        if now - self._last_peer_check_at < 5.0:
            return
        self._last_peer_check_at = now
        try:
            peers = voice_state.live_voice_sessions(
                self._bridge_dir(), self.channel.id)
        except Exception:  # noqa: BLE001 - peer check is best effort
            return
        mine = getattr(self.bot, "bot_name", "")
        others = [p for p in peers if p != mine]
        if not others:
            return
        peer = others[0]
        if self._peer_context_sent_for == peer:
            return
        self._peer_context_sent_for = peer
        line = self._peer_context_line()
        if not line:
            return
        try:
            await self.conversation.send_contextual_update(line)
            log.info("ConvAI peer-awareness context sent (%s)",
                     getattr(self.bot, "other_display", "the other bot"))
        except Exception as exc:  # noqa: BLE001 - context is best effort
            log.debug("ConvAI peer context failed: %s", exc)

    async def _floor_loop(self) -> None:
        """Two-bot voice housekeeping, every FLOOR_TASK_INTERVAL_SECONDS
        while live: heartbeat the session registry (so the peer sees
        this session), release the floor once output has drained and
        the session has been quiet, flush gated audio, and tell the
        agent about a peer that appeared mid-session. Stops when the
        session ends (cancelled by stop())."""
        last_heartbeat = 0.0
        while self.live:
            try:
                await asyncio.sleep(FLOOR_TASK_INTERVAL_SECONDS)
                if not self.live:
                    return
                now = time.monotonic()
                if now - last_heartbeat >= voice_state.PEER_HEARTBEAT_SECONDS:
                    last_heartbeat = now
                    try:
                        voice_state.heartbeat_voice_session(
                            self._bridge_dir(), self.channel.id,
                            getattr(self.bot, "bot_name", ""))
                    except Exception:  # noqa: BLE001 - heartbeat is best effort
                        pass
                if self._floor_held and self.interface is not None:
                    if self.interface.source.buffered_ms() <= 0 \
                            and now - self._last_output_at \
                            >= FLOOR_RELEASE_QUIET_SECONDS:
                        self._release_floor()
                await self._maybe_flush_gated()
                await self._maybe_send_peer_context()
            except asyncio.CancelledError:
                return
            except Exception as exc:  # noqa: BLE001 - the loop must keep ticking
                log.warning("ConvAI floor task error: %s", exc)

    @property
    def where(self) -> str:
        guild = getattr(self.channel, "guild", None)
        name = getattr(self.channel, "name", "?")
        return f"voice #{name} in {guild.name if guild else '?'}"

    def session_minutes(self) -> int:
        """Whole minutes billed so far (rounded up, min 1 once live)."""
        if self.start_time is None:
            return 0
        return max(1, math.ceil((time.monotonic() - self.start_time) / 60.0))

    # -- events from the SDK -------------------------------------------

    def _display_name(self) -> str:
        cfg = getattr(self.bot, "bot_cfg", None) or {}
        return cfg.get("name") or getattr(self.bot, "bot_name", "bot")

    def _bridge_dir(self) -> Path:
        """Directory holding the shared botchat files — the same
        directory as this bot's state file."""
        return Path(self.state_path).parent

    def _record_voice_turn(self, speaker: str, text: str) -> None:
        """One live-voice turn into the shared group-context file for
        the session's text channel (6 Dec 2026, voice->text): the
        text side reads it back as voice context, so it can answer
        about the voice session. Best effort — a failed write must
        never break voice."""
        try:
            channel = getattr(self, "text_channel", None)
            chat_id = getattr(channel, "id", None)
            if chat_id is None:
                return
            botchat.record_voice_turn(
                self._bridge_dir(), chat_id,
                getattr(self.bot, "bot_name", "bot"), speaker, text)
        except Exception as exc:  # noqa: BLE001 - context is best effort
            log.warning("Voice-turn record failed: %s", exc)

    async def _on_user_transcript(self, text: str) -> None:
        """A speaker's turn was transcribed. Attribute it (Ben or the
        peer bot — any Ben frames at all make it a Ben turn, even
        when the frame majority says "peer": a brief interjection
        spoken over peer audio must be obeyed, not answered as a
        peer turn) and decide whether this bot should answer it — the
        voice parity of the text addressing rules
        (voice_state.decide_voice_turn): named addressing, both-address,
        and continuity with the active partner. Ben turns reset the
        peer-exchange cap; peer turns are answered only when the active
        partner is "both" (a peer turn is never a fresh address). A new
        turn supersedes any gated (buffered, unplayed) response to the
        previous turn: it is dropped and the agent is corrected, so it
        never refers to a response Ben did not hear."""
        if not text or not text.strip():
            return
        text = text.strip()
        self._user_transcript_seen = True
        self.last_user_at = time.monotonic()
        speaker = "ben"
        ben_frames = 0
        if self.interface is not None:
            try:
                (speaker, ben_frames,
                 _peer_frames) = self.interface.attribute_turn_detailed()
            except Exception:  # noqa: BLE001 - a failed read is a Ben turn
                speaker = "ben"
                ben_frames = 1
        # Ben-frames steering (6 Dec 2026, repeat-cap fix): ANY Ben
        # frames at all make this a Ben turn for disposition — a brief
        # interjection spoken over peer audio is attributed "peer" by
        # majority, but Ben is participating and his words must be
        # obeyed (decide_voice_turn), not answered as a peer turn.
        # Log when the steering fires (7 Dec 2026, item 5b): the
        # next diagnosis needs to tell whether Ben's interjections
        # reach the Ben path at all.
        if ben_frames > 0:
            if speaker == "peer":
                log.info("Voice turn steered to Ben: majority said "
                         "peer (ben=%d peer=%d) but Ben frames present",
                         ben_frames, _peer_frames)
            speaker = "ben"
        self._turn_speaker = speaker
        # A fragment turn (garbled peer audio: "...", a word or two)
        # never counts toward the loop-guard cap.
        self._turn_is_fragment = (
            speaker == "peer"
            and voice_state.is_fragment_transcript(text))
        # Voicechat off (6 Dec 2026, /voicechat): a peer turn while
        # bot-to-bot voice chat is off for this chat is never
        # answered — reset per turn, set below in the peer branch.
        self._turn_voicechat_off = False
        # The cap resets on ANY Ben frames in the turn (6 Dec 2026,
        # loop-guard fix), not just a Ben-majority turn: a Ben turn
        # spoken over peer audio is attributed "peer" by majority,
        # but Ben is participating and the exchange is not peer-only.
        # A turn attributed "ben" also resets — including the
        # no-frames tie, which the majority rule calls Ben.
        if ben_frames > 0 or speaker == "ben":
            voice_state.reset_peer_exchanges(
                self._bridge_dir(), self.channel.id)
        # A new turn supersedes a gated response to the previous turn.
        if self.interface is not None and self.interface.gated_bytes > 0:
            dropped = self.interface.drop_gated()
            if dropped > 0:
                log.info("ConvAI gated response superseded by a new "
                         "turn — dropping %d bytes", dropped)
                self._pending_spoken = None
                self._pending_spoken_recorded = False
                self._correction_sent_for_response = False
                # Corrections feed the loop (6 Dec 2026, repeat-cap
                # fix): only tell the agent when the new turn is
                # Ben's — a peer turn superseding a buffered peer
                # response gets no correction at all.
                if speaker == "ben":
                    await self._send_voice_correction(
                        "a new turn arrived before your previous response "
                        "was played")
        if speaker == "ben":
            try:
                priority = botchat.priority_setting(
                    self._bridge_dir(), self.text_channel.id)
            except Exception:  # noqa: BLE001 - fall back to the default
                priority = botchat.PRIORITY_DEFAULT
            my_bot = getattr(self.bot, "bot_name", "")
            other_bot = voice_state.other_bot_name(my_bot)
            # Both sides get the voice aliases (voice_state.py): the
            # other bot's names need them too — when Ben says "Neon",
            # this bot must recognise it as the OTHER bot, or
            # continuity would make it answer as well.
            my_names = voice_state.voice_names(
                my_bot, getattr(self.bot, "address_names", ()))
            other_names = voice_state.voice_names(
                other_bot, getattr(self.bot, "other_address_names", ()))
            disposition, new_partner = voice_state.decide_voice_turn(
                text, my_names, other_names,
                voice_state.get_active_partner(
                    self._bridge_dir(), self.channel.id),
                priority, my_bot, other_bot)
            self._turn_disposition = disposition
            self._turn_decided_at = time.monotonic()
            if new_partner:
                voice_state.set_active_partner(
                    self._bridge_dir(), self.channel.id, new_partner)
            try:
                from addressing import detect_tell_muse
                if detect_tell_muse(text):
                    log.info("Tell-Muse request via voice call — relayed in inbox")
            except Exception:  # noqa: BLE001 - addressing import is best-effort
                pass
            try:
                self.bot.append_voice_transcript(self.where, text)
            except Exception as exc:  # noqa: BLE001 - inbox failure is not fatal
                log.warning("Inbox append (user transcript) failed: %s", exc)
            self._record_voice_turn("Ben", text)
            # Pending leave confirmation (8 Dec 2026, Ben): a weak /
            # ambiguous leave trigger asked Ben to confirm out loud
            # instead of leaving at once. His next turn answers it:
            # yes -> leave, no -> stay, anything else -> drop the
            # flag and process the turn normally. An expired
            # confirmation (older than LEAVE_CONFIRM_TTL_SECONDS) is
            # dropped the same way. A "yes" skips the leave check
            # below (it already left); a "no" falls through to it,
            # but "no" / "don't leave" carry no leave intent anyway.
            _confirmed_leave = False
            if self._pending_leave_confirm_at is not None:
                age = time.monotonic() - self._pending_leave_confirm_at
                if age > LEAVE_CONFIRM_TTL_SECONDS:
                    self._pending_leave_confirm_at = None
                    log.info("[%s] Voice leave confirmation expired "
                             "unanswered — dropped", my_bot)
                else:
                    from orchestrator import parse_confirmation
                    answer = parse_confirmation(text)
                    if answer == "yes":
                        self._pending_leave_confirm_at = None
                        log.info("[%s] Voice leave confirmed by Ben in "
                                 "%s: %r — ending session",
                                 my_bot, self.where, text[:80])
                        await self.stop("Ben confirmed the voice leave")
                        _confirmed_leave = True
                    elif answer == "no":
                        self._pending_leave_confirm_at = None
                        log.info("[%s] Voice leave declined by Ben — "
                                 "staying in session", my_bot)
                    else:
                        self._pending_leave_confirm_at = None
                        log.info("[%s] Voice leave confirmation dropped "
                                 "(not a yes/no) — staying in session",
                                 my_bot)
            # Deterministic voice leave (7 Dec 2026, item 3): a Ben
            # turn asking to leave ends the session through the stop
            # path. The agent's end_call tool is discretionary — it
            # ended a session unprompted on its own garbled "take my
            # leave" line while ignoring Ben's spoken leave requests.
            # Ben turns only: this branch never runs for a peer turn,
            # and the detector excludes negations ("don't leave") and
            # other objects ("leave it"). The turn is recorded above
            # first, so the leave request stays in the context.
            # Named leave (8 Dec 2026): a leave naming ONLY the other
            # bot ends only the other bot's session — both bots hear
            # every voice turn, and without the target check both
            # ended theirs. Name matching tolerates stuttered
            # transcripts ("Ne-NeonOtherBot"); a garbled name
            # matching neither bot counts as unnamed, so both leave.
            # Weak leaves (8 Dec 2026, Ben) ask first in voice
            # ("did you want me to leave?") instead of leaving at
            # once; clear leaves still leave straight away.
            if not _confirmed_leave and \
                    voice_state.detect_voice_leave_intent(text):
                target = voice_state.classify_voice_leave_target(
                    text, my_names, other_names)
                if target == "other":
                    log.info("[%s] Voice leave names the other bot in "
                             "%s: %r — staying in session",
                             my_bot, self.where, text[:80])
                elif voice_state.classify_voice_leave_strength(text) \
                        == "weak":
                    self._pending_leave_confirm_at = time.monotonic()
                    log.info("[%s] Weak/ambiguous voice leave in %s: "
                             "%r — asking Ben to confirm",
                             my_bot, self.where, text[:80])
                    await self._ask_leave_confirmation()
                else:
                    log.info("[%s] Voice leave requested by Ben in %s: "
                             "%r — ending session",
                             my_bot, self.where, text[:80])
                    await self.stop("Ben asked to leave in voice")
        else:
            # A peer turn: answered only when the active partner is
            # "both" (both bots addressed). Anything else, this bot
            # stays silent — the peer is talking to the other bot, or
            # to Ben while this bot is not the active partner.
            # Voicechat off (6 Dec 2026, /voicechat): Ben turned
            # bot-to-bot voice chat off for this chat — never answer
            # a peer turn, only Ben. The peer turn is still recorded
            # into context below, so this bot knows what the other
            # bot said if Ben asks. A read failure fails OPEN to
            # today's behaviour (voicechat on).
            partner = voice_state.get_active_partner(
                self._bridge_dir(), self.channel.id)
            try:
                voicechat = botchat.voicechat_on(
                    self._bridge_dir(), self.text_channel.id)
            except Exception:  # noqa: BLE001 - fail open to current behaviour
                voicechat = True
            self._turn_voicechat_off = not voicechat
            self._turn_disposition = (
                "answer_both" if (partner == "both" and voicechat) else "silent")
            self._turn_decided_at = time.monotonic()
            other = getattr(self.bot, "other_display", "the other bot")
            try:
                self.bot.append_voice_transcript(
                    self.where, text, speaker=other,
                    speaker_id=str(getattr(
                        self.bot, "other_bot_id", "") or ""))
            except Exception as exc:  # noqa: BLE001 - inbox failure is not fatal
                log.warning("Inbox append (peer transcript) failed: %s", exc)
            self._record_voice_turn(other, text)

    async def _send_repeat_variation_prompt(self) -> None:
        """Nudge the agent to vary after a repeat-suppressed
        response: it has already said the same line twice, so saying
        it a third time is not a conversation. Throttled (at most
        once per REPEAT_PROMPT_MIN_INTERVAL_SECONDS) so the nudge
        itself cannot become a loop. Best effort."""
        if self.conversation is None or not self.live:
            return
        now = time.monotonic()
        if now - self._last_repeat_prompt_at \
                < REPEAT_PROMPT_MIN_INTERVAL_SECONDS:
            return
        self._last_repeat_prompt_at = now
        text = (
            "A note about the voice call: you have already said that "
            "same line twice in this conversation, so it was not played "
            "out loud again. Say something different, ask Ben a "
            "question, or wait quietly for Ben — do not repeat the "
            "same line again."
        )
        try:
            await self.conversation.send_contextual_update(text)
        except Exception as exc:  # noqa: BLE001 - nudge is best effort
            log.debug("ConvAI repeat-variation nudge failed: %s", exc)

    async def _ask_leave_confirmation(self) -> None:
        """Ask Ben out loud whether he wants this bot to leave (weak /
        ambiguous leave trigger, 8 Dec 2026, Ben). send_user_message
        makes the agent speak (~0.9 s, verified 8 Dec 2026); a
        contextual update does not. Framed as a tooling note, like
        the delegate results — the agent asks the question in its own
        words. Never raises: a failed injection drops the pending
        flag so a later turn is processed normally."""
        if self.live and self.conversation is not None:
            note = (
                f"{DELEGATE_NOTE_MARKER} — this is not Ben speaking; "
                "this is a note from your own tooling. You heard "
                "something that might have been Ben asking you to "
                "leave the voice channel, but it was garbled or "
                "ambiguous. Ask Ben out loud, briefly, whether he "
                "wants you to leave. Only leave if he says yes — if "
                "he says no, stay and carry on. Do not read this "
                "note itself aloud.]")
            try:
                await self.conversation.send_user_message(note)
                log.info("[%s] Voice leave confirmation asked in %s",
                         getattr(self.bot, "bot_name", "?"), self.where)
                return
            except Exception as exc:  # noqa: BLE001 - injection is best effort
                log.warning("ConvAI leave-confirmation injection failed: %s",
                            exc)
        self._pending_leave_confirm_at = None

    async def _on_agent_response(self, text: str) -> None:
        """The agent generated a response. It is NOT recorded yet:
        recording is deferred until its audio is actually played
        (note_audio_played, via the audio interface). A response the
        output gate drops — this bot was not addressed — must never
        appear in the inbox or the group context as if Ben heard it.
        Single-bot mode plays every response, so nothing changes
        there: the recording still happens, at play time."""
        if not text or not text.strip():
            return
        self._agent_response_count += 1
        self.last_agent_at = time.monotonic()
        self._pending_spoken = text.strip()
        self._pending_spoken_recorded = False
        self._peer_exchange_counted_for_response = False
        self._correction_sent_for_response = False
        self._response_gated_drop = False
        # Same-content repeat cap (6 Dec 2026, repeat-cap fix): a
        # peer-triggered response saying the same line a third time
        # is suppressed (all chunks, via the sticky drop) and the
        # agent is nudged to vary. Ben-addressed responses and
        # fragments are never capped.
        if self._turn_speaker == "peer" and not self._turn_is_fragment:
            try:
                allowed = voice_state.try_peer_response(
                    self._bridge_dir(), self.channel.id, text)
            except Exception:  # noqa: BLE001 - a failed check fails open
                allowed = True
            if not allowed:
                log.info("ConvAI voice repeat cap: same line a third "
                         "time — suppressing response")
                self._response_gated_drop = True
                await self._send_repeat_variation_prompt()

    async def _on_agent_response_correction(self, original: str,
                                            corrected: str) -> None:
        # The corrected line REPLACES the garbled one in the record
        # (6 Dec 2026, repeat-cap fix) — the old code appended a
        # second near-duplicate line, so the peer saw both versions
        # and the loop kept feeding on them. When no recorded line
        # matches (nothing was played yet), the corrected line is
        # appended as before: it is the only record of what the
        # agent said.
        self.last_agent_at = time.monotonic()
        try:
            self.bot.append_voice_reply(self.where, f"(corrected) {corrected}")
        except Exception as exc:  # noqa: BLE001 - inbox failure is not fatal
            log.warning("Inbox append (correction) failed: %s", exc)
        try:
            channel = getattr(self, "text_channel", None)
            chat_id = getattr(channel, "id", None)
            if chat_id is None:
                return
            replaced = botchat.correct_voice_turn(
                self._bridge_dir(), chat_id, self._display_name(),
                original, f"(corrected) {corrected}")
            if not replaced:
                log.debug("ConvAI voice correction: no recorded line "
                          "matched %r — appending the corrected line",
                          original[:60])
                self._record_voice_turn(self._display_name(),
                                        f"(corrected) {corrected}")
        except Exception as exc:  # noqa: BLE001 - context is best effort
            log.warning("Voice-turn correction failed: %s", exc)

    async def _on_disconnect(self, details) -> None:
        reason = getattr(details, "reason", "?")
        log.info("ConvAI disconnected: %s", details)
        if reason == "error" and self.live and not self._reconnect_tried:
            # One automatic reconnect (a new conversation = a new
            # billing session; Ben is told in text if it happens).
            self._reconnect_tried = True
            log.warning("ConvAI session dropped — one reconnect attempt")
            try:
                await self.bot._send_text(
                    self.text_channel,
                    "The live voice session dropped — reconnecting…")
            except Exception:  # noqa: BLE001 - text note is best-effort
                pass
            # Stop the dead interface first: the SDK may or may not have
            # stopped it on the drop, and a leaked feeder task would keep
            # feeding the old (dead) conversation's callback.
            if self.interface is not None:
                try:
                    await self.interface.stop()
                except Exception as exc:  # noqa: BLE001 - best-effort
                    log.warning("Old interface stop failed: %s", exc)
            try:
                self.conversation = self._create_conversation()
                await self.conversation.start_session()
                # Reconnect swaps the interface (and its source) — restart
                # playback with the new live source or the agent is silent.
                # The voice websocket may also have been replaced: refresh
                # the DAVE hook + send-stats with it.
                self._refresh_dave_hook()
                if not self._ensure_playing():
                    log.warning("ConvAI playback did NOT restart after "
                                "reconnect — Ben will hear nothing in %s",
                                self.where)
                log.info("ConvAI reconnected")
                # Fresh conversation, fresh agent state: re-send the
                # text thread so the agent keeps the context.
                self._maybe_send_session_context()
                return
            except Exception as exc:  # noqa: BLE001 - reconnect failed
                log.warning("ConvAI reconnect failed: %s", exc)
        if self.live:
            await self.stop("The live voice session ended.")

    # -- lifecycle ------------------------------------------------------

    def _create_conversation(self):
        """Build a fresh AsyncConversation (single-use: a reconnect needs
        a new one). The SDK fetches the signed URL itself at start.
        Client tools (see make_convai_client_tools) ride on the same
        conversation: the agent's prompt.tools declares them, the
        registry here executes them."""
        from elevenlabs import ElevenLabs
        from elevenlabs.conversational_ai.conversation import AsyncConversation
        client = ElevenLabs(api_key=elevenlabs_api_key())
        loop = asyncio.get_running_loop()
        self.interface = DiscordAudioInterface(loop, session=self)
        return AsyncConversation(
            client=client,
            agent_id=self.agent_id,
            requires_auth=True,
            audio_interface=self.interface,
            client_tools=make_convai_client_tools(loop),
            callback_user_transcript=self._on_user_transcript,
            callback_agent_response=self._on_agent_response,
            callback_agent_response_correction=(
                self._on_agent_response_correction),
            callback_disconnect=self._on_disconnect,
        )

    # -- session-start context (6 Dec 2026, text->voice) ---------------

    def _maybe_send_session_context(self) -> None:
        """Hand the voice agent the recent text thread (see
        _send_session_context). Non-blocking: a background task
        retries until the SDK socket is up, and gives up quietly if
        the session ends first. No-op when one is already in flight.
        Never raises."""
        if self._context_task is not None and not self._context_task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._context_task = loop.create_task(self._send_session_context())

    async def _send_session_context(self) -> None:
        """Build the recent-thread block for the session's text channel
        and send it to the agent as one contextual update — the SDK's
        non-interrupting route for session-start context (it updates
        the conversation state without prompting a reply). Retries
        while the websocket is still connecting: start_session only
        spawns the run task, so send_contextual_update raises
        RuntimeError until the socket is up. Gives up quietly when
        there is no recent thread, when the session ends, or when the
        socket is still not up after CONTEXT_TIMEOUT_SECONDS — voice
        still works then, just without the text context."""
        try:
            channel = getattr(self, "text_channel", None)
            chat_id = getattr(channel, "id", None)
            if chat_id is None:
                return
            names = {getattr(self.bot, "bot_name", "bot"):
                     self._display_name()}
            other_keys = [k for k in AGENT_IDS
                          if k != getattr(self.bot, "bot_name", None)]
            if other_keys:
                names[other_keys[0]] = getattr(
                    self.bot, "other_display", other_keys[0])
            block = botchat.thread_context_text(
                self._bridge_dir(), chat_id, display_names=names)
            # Two-bot voice (6 Dec 2026): when a peer session is
            # already live, the agent is told about it up front, so it
            # knows the second voice is the other bot, not Ben.
            peer_line = self._peer_context_line()
            if peer_line:
                self._peer_context_sent_for = voice_state.other_bot_name(
                    getattr(self.bot, "bot_name", ""))
                block = (block + "\n\n" + peer_line) if block else peer_line
            if not block:
                return
            deadline = time.monotonic() + CONTEXT_TIMEOUT_SECONDS
            while time.monotonic() < deadline:
                if not self.live or self.conversation is None:
                    return
                try:
                    await self.conversation.send_contextual_update(block)
                    log.info("ConvAI session-start context sent (%d chars)",
                             len(block))
                    return
                except RuntimeError:
                    await asyncio.sleep(CONTEXT_RETRY_SECONDS)
                except Exception as exc:  # noqa: BLE001 - context is best effort
                    log.warning("ConvAI session-start context failed: %s", exc)
                    return
            log.warning("ConvAI session-start context not sent: socket "
                        "not up in %.0fs", CONTEXT_TIMEOUT_SECONDS)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - context is best effort
            log.warning("ConvAI session-start context failed: %s", exc)

    def _refresh_dave_hook(self) -> None:
        """(Re)install the DAVE transition hook + send-stats on the live
        voice client, and run the catch-up. Idempotent; fails soft (the
        vc may be a test fake with no websocket or send path). Called
        after connect, after a reconnect, and by the watchdog (the ws
        object can be replaced on a voice reconnect)."""
        if self.vc is None:
            return
        try:
            hook = install_dave_transition_hook(self.vc)
            if hook is not None:
                self.dave_hook = hook
            dave_catchup(self.vc, self.dave_hook)
        except Exception as exc:  # noqa: BLE001 - diagnostics never kill voice
            log.debug("ConvAI DAVE hook refresh failed: %s", exc)
        try:
            stats = attach_send_stats(self.vc)
            if stats is not None:
                self.send_stats = stats
        except Exception as exc:  # noqa: BLE001
            log.debug("ConvAI send-stats attach failed: %s", exc)

    def _ensure_playing(self) -> bool:
        """Start Discord playback of the interface's live source.

        discord.py only sends audio while something is playing, so the
        agent's queued PCM is never heard unless vc.play(source) runs
        (the 6 Dec silent-audio bug: start() never called it). Uses the
        CURRENT interface source — the SDK recreates the source on
        start/reconnect, so a stale source object would drain an
        empty/dead queue. No-op when the live source is already
        playing; if a stale source is playing (pre-reconnect), stop it
        and start the live one. Returns True when the live source is
        playing afterwards.
        """
        vc = self.vc
        iface = self.interface
        if vc is None or iface is None:
            return False
        # Count the RTP that actually leaves (cheap, idempotent) — the
        # player may be "playing" while nothing reaches the socket.
        try:
            stats = attach_send_stats(vc)
            if stats is not None:
                self.send_stats = stats
        except Exception as exc:  # noqa: BLE001
            log.debug("ConvAI send-stats attach failed: %s", exc)
        source = iface.source
        try:
            playing = vc.is_playing()
        except Exception:  # noqa: BLE001 - treat as not playing
            playing = False
        if playing and getattr(vc, "source", None) is source:
            return True
        if playing:
            try:
                vc.stop()
            except Exception as exc:  # noqa: BLE001 - best-effort
                log.warning("ConvAI playback swap stop failed: %s", exc)
        try:
            vc.play(source)
        except Exception as exc:  # noqa: BLE001 - play failure is logged
            log.warning("ConvAI vc.play() failed: %s", exc)
            return False
        try:
            playing_now = vc.is_playing()
        except Exception:  # noqa: BLE001
            playing_now = True
        log.info("ConvAI playback started (source id=%s, is_playing=%s)",
                 id(source), playing_now)
        return True

    async def start(self) -> tuple[str, str]:
        """Start the session. Returns (status, message):
        "live" — talking; "needs_confirm" — monthly minutes past 75, Ben
        must confirm; "fallback" — ConvAI unavailable, caller should use
        the turn-based path; "error" — could not start at all."""
        ok, reason = convai_available()
        if not ok:
            return "fallback", f"Live voice unavailable ({reason}) — falling back to turn-based listening."
        monthly, daily = minutes_used(self.state_path)
        if daily >= DAILY_CAP_MINUTES:
            return ("error",
                    f"I've used {daily} live voice minutes today (cap "
                    f"{DAILY_CAP_MINUTES}) — no more live sessions until "
                    f"tomorrow. Text still works.")
        if monthly >= MONTHLY_INCLUDED_MINUTES and not self.force:
            return ("needs_confirm",
                    f"I've used about {monthly} of your {MONTHLY_INCLUDED_MINUTES} "
                    f"included live voice minutes this month — past that "
                    f"it's about ${COST_PER_MINUTE:.3f}/min. Start anyway? "
                    f"(yes / no)")
        if monthly >= MONTHLY_WARN_MINUTES and not self.force:
            log.info("Monthly ConvAI minutes at %d of %d — Ben will be warned",
                     monthly, MONTHLY_INCLUDED_MINUTES)
        # Connect first: without a voice client there is no session.
        try:
            from discord.ext import voice_recv
            from voice import voice_available
            ok, vreason = voice_available()
            if not ok:
                return "fallback", f"Voice receive unavailable ({vreason}) — falling back to turn-based listening."
            self.vc = await self.channel.connect(cls=voice_recv.VoiceRecvClient)
        except Exception as exc:  # noqa: BLE001 - join failure is a plain reply
            log.warning("ConvAI voice connect failed: %s", exc)
            self.vc = None
            return ("error",
                    "I couldn't join the voice channel — check I have "
                    "permission to connect and speak there.")
        self.bot._voice_client = self.vc
        self.bot.voice_client = self.vc
        # DAVE (6 Dec 2026, 13:36 failure): discord.py never drives the
        # davey session to ready, so outbound Opus goes out unencrypted
        # and E2EE receivers drop it. Install the transition hook now
        # (catch-up covers a handshake that already finished) and check
        # the state loudly instead of trusting is_playing.
        self._refresh_dave_hook()
        ready, detail = dave_ready_check(self.vc)
        if not ready:
            log.warning("ConvAI DAVE not ready at session start: %s", detail)
        else:
            log.info("ConvAI DAVE ready at session start: %s", detail)
        try:
            self.conversation = self._create_conversation()
            sink = make_bridge_sink(self)
            try:
                self.vc.listen(sink)
            except Exception as exc:  # noqa: BLE001 - listen failure -> fallback
                log.warning("ConvAI listen() failed: %s", exc)
                await self._disconnect_only()
                return ("fallback",
                        "Joined, but listening failed — falling back to "
                        "turn-based listening.")
            await self.conversation.start_session()
            # The SDK called interface.start() during session start, so
            # the source above is the live one — start Discord playback
            # of it now, or the agent's audio queues and is never heard.
            if not self._ensure_playing():
                log.warning("ConvAI playback did NOT start — Ben will "
                            "hear nothing in %s", self.where)
        except Exception as exc:  # noqa: BLE001 - ConvAI start failure -> fallback
            log.warning("ConvAI session start failed: %s", exc)
            await self._disconnect_only()
            return ("fallback",
                    "The live voice session couldn't start — falling back "
                    "to turn-based listening.")
        self.live = True
        self.start_time = time.monotonic()
        self.last_user_at = self.start_time
        self.bot.convai_session = self
        # Delegation (8 Dec 2026): capture the loop and register this
        # session so the delegate tool handler can schedule work on it.
        self._delegate_loop = asyncio.get_running_loop()
        register_delegate_session(self)
        self._watchdog_task = asyncio.create_task(self._watchdog_loop())
        # Two-bot voice (6 Dec 2026): register this session so the
        # peer bot can see it, and start the floor task (heartbeat,
        # floor release, gated flush, peer context).
        try:
            voice_state.register_voice_session(
                self._bridge_dir(), self.channel.id,
                getattr(self.bot, "bot_name", ""))
        except Exception:  # noqa: BLE001 - registry is best effort
            pass
        self._floor_task = asyncio.create_task(self._floor_loop())
        # Hand the agent the recent text thread (non-blocking).
        self._maybe_send_session_context()
        log.info("ConvAI session live in %s (agent %s)", self.where, self.agent_id)
        warn = ""
        if monthly >= MONTHLY_WARN_MINUTES:
            warn = (f" (about {monthly} of your {MONTHLY_INCLUDED_MINUTES} "
                    f"included minutes used this month)")
        return ("live",
                f"Joined {self.channel.name} — talking live. Type !leave "
                f"when you're done.{warn}")

    async def _disconnect_only(self) -> None:
        """Tear down the voice client without touching counters/inbox."""
        # Two-bot voice (6 Dec 2026): unregister the session and give
        # the floor back (idempotent — a start failure calls this
        # before the session was ever registered).
        self._release_floor()
        try:
            voice_state.unregister_voice_session(
                self._bridge_dir(), self.channel.id,
                getattr(self.bot, "bot_name", ""))
        except Exception:  # noqa: BLE001 - registry is best effort
            pass
        vc, self.vc = self.vc, None
        if vc is not None:
            try:
                if vc.is_listening():
                    vc.stop_listening()
            except Exception:  # noqa: BLE001
                pass
            try:
                await vc.disconnect()
            except Exception as exc:  # noqa: BLE001
                log.warning("Voice disconnect failed: %s", exc)
        if getattr(self.bot, "_voice_client", None) is vc:
            self.bot._voice_client = None
        self.bot.voice_client = None

    async def stop(self, note: str | None = None) -> str:
        """End the session, record minutes, leave the channel."""
        if self._ended:
            return "Left the voice channel."
        self._ended = True
        self.live = False
        # Delegation: unregister so a late tool call gets the
        # no-session answer. A delegation already in flight is NOT
        # cancelled — it finishes and falls back to the text context
        # (see _deliver_delegate_result).
        unregister_delegate_session(self)
        # Audio verdict (6 Dec 2026): one line that settles the next
        # live test. Captured before teardown — interface.stop() and
        # end_session() would destroy the counters. How to read it:
        # output calls=0 despite greeting text in the inbox -> the SDK
        # never delivered agent audio (server sent none, or the
        # interrupt guard dropped it); output calls>0 with bytes out
        # but Ben heard nothing -> the fault is downstream of the
        # source (VoiceRecvClient send path / Discord / Ben's client);
        # interrupts>0 -> an interruption cleared the queued greeting;
        # frames_received=0 despite Ben speaking -> the receive path
        # never got packets (DAVE, see spec §2).
        iface = self.interface
        if iface is not None:
            last_frame_age = ("none" if iface.last_frame_at is None
                              else f"{time.monotonic() - iface.last_frame_at:.1f}s")
            duration = (0.0 if self.start_time is None
                        else time.monotonic() - self.start_time)
            # Send + DAVE verdict (6 Dec 2026, 13:36 failure): output
            # calls>0 with is_playing=True still meant Ben heard nothing,
            # because the DAVE session was never ready and the packets
            # went out as plain Opus. These two fields are the verdict
            # now: socket packets prove audio left this process, and
            # can_encrypt=False proves it left UNENCRYPTED (dropped by
            # E2EE receivers). Read them before the DAVE verdict, not
            # instead of it.
            send_summary = (self.send_stats.summary()
                            if self.send_stats is not None else "n/a")
            _ready, dave_detail = (dave_ready_check(self.vc)
                                   if self.vc is not None
                                   else (False, "no voice client"))
            hook_summary = (self.dave_hook.summary()
                            if self.dave_hook is not None else "n/a")
            log.info(
                "ConvAI session audio summary: duration=%.0fs, output "
                "calls=%d, bytes in=%d/out=%d, errors=%d, interrupts=%d, "
                "source buffered at stop=%.0f ms, input "
                "frames_received=%d, dropped_not_running=%d, "
                "last_frame_age=%s, user_transcript=%s, "
                "agent_responses=%d, gated dropped=%d, "
                "gated buffered=%d chunks, gated flushed=%d chunks, "
                "floor_held=%s, sent %s, dave [%s], "
                "dave_hook %s",
                duration, iface.output_calls, iface.output_bytes_in,
                iface.output_bytes_out, iface.output_errors,
                iface.interrupt_calls, iface.source.buffered_ms(),
                iface.frames_received, iface.frames_dropped_not_running,
                last_frame_age, self._user_transcript_seen,
                self._agent_response_count, iface.gated_dropped_chunks,
                iface.gated_buffered_chunks, iface.gated_flushed_chunks,
                self._floor_held, send_summary, dave_detail,
                hook_summary)
        if self._floor_task is not None:
            self._floor_task.cancel()
            try:
                await self._floor_task
            except asyncio.CancelledError:
                pass
            self._floor_task = None
        if self._watchdog_task is not None:
            self._watchdog_task.cancel()
            try:
                await self._watchdog_task
            except asyncio.CancelledError:
                pass
            self._watchdog_task = None
        if self._context_task is not None:
            self._context_task.cancel()
            self._context_task = None
        minutes = self.session_minutes()
        if self.conversation is not None:
            try:
                await asyncio.wait_for(self.conversation.end_session(),
                                       timeout=5.0)
            except Exception as exc:  # noqa: BLE001 - end is best-effort
                log.warning("ConvAI end_session failed: %s", exc)
            try:
                self.conversation_id = await asyncio.wait_for(
                    self.conversation.wait_for_session_end(), timeout=5.0)
            except Exception:  # noqa: BLE001 - id is nice-to-have
                pass
            self.conversation = None
        if self.interface is not None:
            try:
                await self.interface.stop()
            except Exception as exc:  # noqa: BLE001
                log.warning("Audio interface stop failed: %s", exc)
        await self._disconnect_only()
        if getattr(self.bot, "convai_session", None) is self:
            self.bot.convai_session = None
        # The session is over but Discord may still show the bot in
        # the channel (8 Dec 2026, stuck Jarvis: a dead voice
        # websocket leaves the guild voice state behind, and the next
        # !leave then says "not in a voice channel"). Force-leave via
        # the guild voice state so no session end can dangle. The
        # voice module is imported lazily: it is the turn-based
        # pipeline, and this bridge must not depend on it at load.
        try:
            from voice import force_leave_guild_voice
            await force_leave_guild_voice(
                getattr(self.channel, "guild", None))
        except Exception:  # noqa: BLE001 - force-leave is best effort
            pass
        if self.start_time is not None and minutes > 0:
            add_minutes(self.state_path, minutes)
            cost = minutes * COST_PER_MINUTE
            try:
                self.bot.append_voice_reply(
                    self.where,
                    f"session ended — {minutes} min, ~${cost:.2f}")
            except Exception as exc:  # noqa: BLE001 - inbox failure is not fatal
                log.warning("Inbox append (session end) failed: %s", exc)
        log.info("ConvAI session stopped (%s)", note or "leave")
        return "Left the voice channel."

    # -- watchdog --------------------------------------------------------

    async def _watchdog_loop(self) -> None:
        """Session cap, idle auto-leave, Ben-gone auto-leave, receive
        health. Runs every 30 s while live; never raises."""
        while self.live:
            try:
                await asyncio.sleep(WATCHDOG_INTERVAL_SECONDS)
                if not self.live or self.vc is None:
                    return
                now = time.monotonic()
                age = now - (self.start_time or now)
                if age >= SESSION_CAP_SECONDS:
                    await self.bot._send_text(
                        self.text_channel,
                        "The 60-minute live voice session is up — leaving "
                        "the channel. Type !join to start a new one.")
                    await self.stop("60-minute session cap reached")
                    return
                if age >= SESSION_WARN_SECONDS and not self._warned_55:
                    self._warned_55 = True
                    try:
                        await self.bot._send_text(
                            self.text_channel,
                            "Five minutes left in this live voice session "
                            "(60-minute cap).")
                    except Exception:  # noqa: BLE001 - warning is best-effort
                        pass
                last_activity = self.last_user_at or self.start_time or now
                if now - last_activity >= IDLE_LEAVE_SECONDS:
                    try:
                        await self.bot._send_text(
                            self.text_channel,
                            "Nobody spoke for 10 minutes — leaving the "
                            "voice channel.")
                    except Exception:  # noqa: BLE001
                        pass
                    await self.stop("idle for 10 minutes")
                    return
                ben_here = any(
                    str(getattr(m, "id", "")) == str(self.bot.ben_id)
                    for m in getattr(self.vc.channel, "members", []))
                if not ben_here:
                    if self._ben_gone_since is None:
                        self._ben_gone_since = now
                    elif now - self._ben_gone_since >= BEN_GONE_GRACE_SECONDS:
                        await self.stop("Ben left the channel")
                        return
                else:
                    self._ben_gone_since = None
                # Auto-leave when alone (8 Dec 2026, Ben — default
                # 30 s, /alone-timeout to change, off to disable):
                # no human left in the voice channel, only one or
                # both bots. The timer arms on the first tick with no
                # humans and cancels the moment a human is back, so a
                # reconnect or quick channel hop never triggers it,
                # and a single bad members tick cannot fire it (it
                # takes two consecutive ticks to reach the delay).
                # The Ben-gone check above stays: Ben leaving while
                # another human stays still ends the session after
                # its own 60 s grace.
                try:
                    alone_timeout = botchat.alone_timeout_setting(
                        self._bridge_dir(), self.text_channel.id)
                except Exception:  # noqa: BLE001 - fall back to the default
                    alone_timeout = botchat.ALONE_TIMEOUT_DEFAULT_SECONDS
                if alone_timeout is None:
                    self._alone_since = None
                elif voice_state.count_humans_in_channel(
                        getattr(self.vc.channel, "members", [])) == 0:
                    if self._alone_since is None:
                        self._alone_since = now
                    elif now - self._alone_since >= alone_timeout:
                        try:
                            await self.bot._send_text(
                                self.text_channel,
                                "No humans left in the voice channel — "
                                "leaving.")
                        except Exception:  # noqa: BLE001
                            pass
                        log.info("[%s] Auto-leave: no humans in %s for "
                                 "%ds — ending session",
                                 getattr(self.bot, "bot_name", "?"),
                                 self.where, alone_timeout)
                        await self.stop(
                            "No humans left in the voice channel")
                        return
                else:
                    self._alone_since = None
                # Receive health: frames should arrive while Ben is in the
                # channel. Zero frames after a minute is the DAVE-deafness
                # symptom — log it (the live voice test is the real gate).
                if (self.interface is not None
                        and self.interface.frames_received == 0
                        and age > 60 and not self._no_frames_warned):
                    self._no_frames_warned = True
                    log.warning(
                        "No audio frames received after 60 s in %s — "
                        "possible DAVE deafness (see spec §2); the live "
                        "voice test is the gate", self.where)
                # DAVE health: the transition hook should have driven
                # the session ready shortly after join. Still not ready
                # after a minute is the 13:36 silent-greeting failure —
                # say so loudly (once) instead of trusting is_playing.
                # The ws object can be replaced on a voice reconnect, so
                # refresh the hook here too (idempotent).
                self._refresh_dave_hook()
                ready, detail = dave_ready_check(self.vc)
                if not ready and age > 60 and not self._dave_not_ready_warned:
                    self._dave_not_ready_warned = True
                    log.warning(
                        "ConvAI DAVE still not ready after 60 s in %s: "
                        "%s — Ben will hear nothing (plain Opus is "
                        "dropped by E2EE receivers)", self.where, detail)
                # Periodic send-stats line: only when packets moved and
                # >= 60 s since the last one (cheap counters, no
                # per-packet logging).
                if (self.send_stats is not None
                        and self.send_stats.maybe_log_due()):
                    log.info("ConvAI send stats in %s: %s",
                             self.where, self.send_stats.summary())
            except asyncio.CancelledError:
                return
            except Exception as exc:  # noqa: BLE001 - watchdog must never die
                log.warning("ConvAI watchdog error: %s", exc)


# ---------------------------------------------------------------- entry

async def start_convai_session(bot, channel, text_channel,
                               state_path, force: bool = False):
    """Create + start a ConvAI session. Returns (session, status, message)
    with status in {"live", "needs_confirm", "fallback", "error"} (see
    ConvaiSession.start). On "live" the session is registered on the bot
    (bot.convai_session); on anything else it is not."""
    session = ConvaiSession(bot, channel, text_channel, state_path,
                            force=force)
    status, message = await session.start()
    return session, status, message
