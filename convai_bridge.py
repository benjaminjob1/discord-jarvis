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
    -> BridgeSink (Ben-only: every other speaker's audio is dropped)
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
  * One live bot per channel (the bot Ben !joins is the live one).
  * Ben-only hearing: only Ben's audio is forwarded to ElevenLabs.

The voice agent is a second brain (spec §4): it runs on ElevenLabs, not
the OpenCode orchestrator — no /model, no fan-out, no bot-to-bot
awareness, no inbox/outbox relay of its own. Transcripts flow back to
the inbox so Muse sees the conversation afterwards. Voice<->text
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
WATCHDOG_INTERVAL_SECONDS = 30
# Session-start context (6 Dec 2026, voice<->text sharing): how long
# the background send retries while the SDK websocket is still
# connecting, and how often it retries. The SDK's
# send_contextual_update raises RuntimeError until the socket is up,
# so the retry is on the public method only — no private attributes.
CONTEXT_RETRY_SECONDS = 0.5
CONTEXT_TIMEOUT_SECONDS = 15.0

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
    (Ben-only — the sink drops everyone else first). A feeder task on the
    event loop resamples to 16 kHz mono and calls the SDK's input
    callback in 4000-sample chunks. Output: the SDK calls output() with
    agent PCM (16 kHz mono); it is resampled to 48 kHz stereo and queued
    into the PcmAudioSource. interrupt() flushes the queue so the agent
    never talks over Ben with stale audio — it does NOT stop Discord
    playback: the source pads silence while starved, so the stream
    stays live and the next agent audio flows immediately. (Stopping
    playback on interrupt was the 6 Dec silent-audio bug: nothing ever
    restarted it, so queued agent audio was never heard.)
    """

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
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

    @property
    def source(self) -> PcmAudioSource:
        return self._source

    def feed_pcm(self, pcm: bytes) -> None:
        """Hand one 20 ms Discord frame to the feeder (reader thread)."""
        if not self._running:
            self.frames_dropped_not_running += 1
            return
        self.frames_received += 1
        self.last_frame_at = time.monotonic()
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

        Counts every call: the first call of a session is logged (bytes
        in/out + source buffered) so a live test proves the SDK actually
        delivered agent audio — is_playing=True alone proves nothing,
        the source pads silence when starved.
        """
        self.output_calls += 1
        self.output_bytes_in += len(audio)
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
    """voice-recv sink that feeds the bridge. Ben-only: every other
    speaker (including the other bot and this bot itself) is dropped
    before any audio reaches ElevenLabs. The sink holds the SESSION, not
    the audio interface: on a reconnect the session swaps in a fresh
    interface and the sink follows it automatically. Import is lazy so
    this module loads when voice-recv is absent; callers check
    convai_available()."""
    from discord.ext import voice_recv

    class BridgeSink(voice_recv.AudioSink):
        def wants_opus(self) -> bool:
            return False  # decoded PCM, 48 kHz stereo s16le

        def write(self, user, data) -> None:
            try:
                if user is None or not getattr(data, "pcm", None):
                    return
                if str(getattr(user, "id", "")) != str(session.bot.ben_id):
                    return
                iface = session.interface
                if iface is not None:
                    iface.feed_pcm(data.pcm)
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
        # Session-start context task (6 Dec 2026, voice<->text
        # sharing): hands the recent text thread to the agent once
        # the SDK socket is up; None when nothing is in flight.
        self._context_task: asyncio.Task | None = None
        # Audio verdict (6 Dec 2026): whether the agent/user were heard
        # at all — read at stop() for the one-line audio summary.
        self._user_transcript_seen = False
        self._agent_response_count = 0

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
        if not text or not text.strip():
            return
        self._user_transcript_seen = True
        self.last_user_at = time.monotonic()
        try:
            from addressing import detect_tell_muse
            if detect_tell_muse(text):
                log.info("Tell-Muse request via voice call — relayed in inbox")
        except Exception:  # noqa: BLE001 - addressing import is best-effort
            pass
        try:
            self.bot.append_voice_transcript(self.where, text.strip())
        except Exception as exc:  # noqa: BLE001 - inbox failure is not fatal
            log.warning("Inbox append (user transcript) failed: %s", exc)
        self._record_voice_turn("Ben", text.strip())

    async def _on_agent_response(self, text: str) -> None:
        if not text or not text.strip():
            return
        self._agent_response_count += 1
        self.last_agent_at = time.monotonic()
        try:
            self.bot.append_voice_reply(self.where, text.strip())
        except Exception as exc:  # noqa: BLE001 - inbox failure is not fatal
            log.warning("Inbox append (agent response) failed: %s", exc)
        self._record_voice_turn(self._display_name(), text.strip())

    async def _on_agent_response_correction(self, original: str,
                                            corrected: str) -> None:
        # The corrected line replaces the truncated one in the record.
        self.last_agent_at = time.monotonic()
        try:
            self.bot.append_voice_reply(self.where, f"(corrected) {corrected}")
        except Exception as exc:  # noqa: BLE001 - inbox failure is not fatal
            log.warning("Inbox append (correction) failed: %s", exc)
        self._record_voice_turn(self._display_name(),
                                f"(corrected) {corrected}")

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
        a new one). The SDK fetches the signed URL itself at start."""
        from elevenlabs import ElevenLabs
        from elevenlabs.conversational_ai.conversation import AsyncConversation
        client = ElevenLabs(api_key=elevenlabs_api_key())
        loop = asyncio.get_running_loop()
        self.interface = DiscordAudioInterface(loop)
        return AsyncConversation(
            client=client,
            agent_id=self.agent_id,
            requires_auth=True,
            audio_interface=self.interface,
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
        self._watchdog_task = asyncio.create_task(self._watchdog_loop())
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
                "agent_responses=%d, sent %s, dave [%s], "
                "dave_hook %s",
                duration, iface.output_calls, iface.output_bytes_in,
                iface.output_bytes_out, iface.output_errors,
                iface.interrupt_calls, iface.source.buffered_ms(),
                iface.frames_received, iface.frames_dropped_not_running,
                last_frame_age, self._user_transcript_seen,
                self._agent_response_count, send_summary, dave_detail,
                hook_summary)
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
