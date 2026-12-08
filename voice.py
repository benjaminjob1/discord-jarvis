#!/usr/bin/env python3
"""Experimental live voice calling for the Discord bridge bots (phase 2.3).

While the bot is in a voice channel, a discord-ext-voice-recv sink captures
Ben's speech, chunks it on silence, transcribes each chunk with the shared
media module (ElevenLabs Scribe), appends "[voice call] <transcript>" to the
inbox, gets a reply from Gemini (direct-LLM), appends the reply to the
inbox too, and speaks it back into the channel with ElevenLabs TTS.

Ben-only on every path: chunks from anyone else are dropped before STT.

FRAGILE — read before trusting this:
  * discord-ext-voice-recv is experimental upstream ("no guarantees are
    given for stability"); it decodes Opus via PyNaCl + the system libopus.
    This VM has libopus.so.0 but no libopus.so dev symlink, so discord.py's
    default opus load fails; ensure_opus_loaded() works around it by
    loading the .so.0 path explicitly. If that ever stops working, voice
    receive AND voice send both break.
  * The sink's write() runs on the voice-recv reader thread, not the event
    loop, so the chunker is lock-guarded and finished chunks are handed to
    the loop via a flusher task. Any exception in write() must never
    propagate — it would kill the reader.
  * Echo/feedback: the bot hears its own TTS if Ben's mic picks up the
    channel audio. Chunks are dropped while the bot is speaking/responding.
  * Never tested against a live voice channel (no live call was made).
    Everything below the sink is verified only with mocked audio/clients.

The shared media module (media.py, built in parallel) is imported lazily:
media.tts_bytes(text, voice_id, model_id="eleven_turbo_v2_5") -> bytes|None
media.stt_text(audio_bytes, mime="audio/ogg") -> str|None
media.VOICE_IDS = {"otherbot": ..., "jarvis": ...}
If media.py is absent, voice receive still runs but STT/TTS return None and
transcripts stay in the inbox for Muse to answer via the outbox (relay).
"""

from __future__ import annotations

import array
import asyncio
import ctypes.util
import io
import logging
import math
import re
import shutil
import threading
import time
import wave
from pathlib import Path

import discord

from addressing import contains_both_phrase, contains_one_of_you_phrase

log = logging.getLogger("voice")

# Discord voice is 48 kHz, 2-channel, 16-bit PCM (discord.opus.Decoder).
SAMPLE_RATE = 48000
CHANNELS = 2
BYTES_PER_SAMPLE = 2
BYTES_PER_SECOND = SAMPLE_RATE * CHANNELS * BYTES_PER_SAMPLE  # 192000

SILENCE_FLUSH_SECONDS = 1.2   # no audio for this long -> chunk is done
MIN_CHUNK_SECONDS = 0.5       # shorter chunks are noise, drop them
MAX_CHUNK_SECONDS = 15.0      # force-flush long monologues
MAX_CONCURRENT_REPLIES = 1    # never overlap two voice replies

# ---------------------------------------------------------------- TEMPORARY
# DIAGNOSTIC (6 Dec 2026) — capture raw decoded PCM per user so we can hear
# exactly what the bot hears. Active ONLY when a directory named
# diag-voice-capture/ exists next to this file (created by hand on the VM,
# never in git). A short "hello" is kept: capture happens in the sink
# BEFORE chunking, so the 0.5 s min-chunk drop cannot lose it. Remove this
# block and the _diag_* calls when the diagnosis is done.
DIAG_DIR_NAME = "diag-voice-capture"
DIAG_MAX_SECONDS = 180  # cap per user per session (~35 MB PCM)
DIAG_LOG_EVERY_SECONDS = 1.0  # INFO summary cadence per user

# TEMPORARY DIAGNOSTIC (6 Dec 2026) — log the fork's DAVE-decrypt gate
# live. The 04:40 capture proved the sink PCM is noise, and the prime
# suspect is PacketDecoder._process_packet skipping the DAVE decrypt
# (dave_session.ready False) so Opus decodes still-DAVE-encrypted bytes
# as loud noise, with no error and no dave_failures. Installed once per
# process from VoiceSession._attach when the diag dir is active. Remove
# with the rest of the diagnostic block.
_DAVE_GATE_LOG = {"installed": False, "n": 0, "skipped": 0, "attempted": 0}
_DAVE_GATE_LOG_MAX = 12


def _install_dave_gate_logging() -> None:
    """Wrap the fork's PacketDecoder._process_packet to log the DAVE gate.

    Logs the first _DAVE_GATE_LOG_MAX evaluations (every gate input) at
    INFO so we can see live whether the decrypt runs or is skipped, and
    why. Never raises; the wrapper always calls through to the original.
    Runs on the voice-recv reader thread: logging only, no blocking.
    """
    if _DAVE_GATE_LOG["installed"]:
        return
    try:
        from discord.ext.voice_recv import opus as _recv_opus
        _orig = _recv_opus.PacketDecoder._process_packet
    except Exception as exc:  # noqa: BLE001 - diagnostic must never break voice
        log.warning("dave gate logging unavailable: %s", exc)
        return

    def _logged_process(self, packet):
        st = _DAVE_GATE_LOG
        try:
            if st["n"] < _DAVE_GATE_LOG_MAX:
                conn = getattr(getattr(self, "vc", None), "_connection", None)
                ds = getattr(conn, "dave_session", None) if conn is not None else None
                gate = bool(
                    getattr(_recv_opus, "has_dave", False)
                    and not packet.is_silence()
                    and getattr(packet, "decrypted_data", None) is not None
                    and ds is not None
                    and getattr(ds, "ready", False)
                )
                if gate:
                    st["attempted"] += 1
                else:
                    st["skipped"] += 1
                log.info(
                    "dave gate #%d ssrc=%s silence=%s data=%s session=%s ready=%s "
                    "proto=%s status=%s epoch=%s -> %s",
                    st["n"], self.ssrc, packet.is_silence(),
                    getattr(packet, "decrypted_data", None) is not None,
                    ds is not None, getattr(ds, "ready", None) if ds is not None else None,
                    getattr(conn, "dave_protocol_version", None) if conn is not None else None,
                    getattr(ds, "status", None) if ds is not None else None,
                    getattr(ds, "epoch", None) if ds is not None else None,
                    "decrypt" if gate else "SKIP")
                st["n"] += 1
        except Exception:  # noqa: BLE001 - logging must never break decoding
            pass
        return _orig(self, packet)

    _recv_opus.PacketDecoder._process_packet = _logged_process
    _DAVE_GATE_LOG["installed"] = True
    log.info("dave gate logging installed (first %d packets)", _DAVE_GATE_LOG_MAX)


# ---------------------------------------------------------------- opus / env

def ensure_opus_loaded() -> bool:
    """Load libopus for discord.py. Returns True if voice is usable.

    discord.py 2.7.1's load_opus() needs an explicit name and the plain
    'opus' name does not resolve on this VM (no libopus.so symlink, only
    libopus.so.0). Try find_library first, then the known .so.0 path.
    """
    if discord.opus.is_loaded():
        return True
    candidates = []
    found = ctypes.util.find_library("opus")
    if found:
        candidates.append(found)
    candidates.append("/lib/x86_64-linux-gnu/libopus.so.0")
    candidates.append("libopus.so.0")
    for name in candidates:
        try:
            discord.opus.load_opus(name)
            if discord.opus.is_loaded():
                log.info("Loaded libopus via %s", name)
                return True
        except Exception as exc:  # noqa: BLE001 - try the next candidate
            log.debug("opus load via %s failed: %s", name, exc)
    log.warning("Could not load libopus — voice send/receive will fail")
    return False


def voice_available() -> tuple[bool, str]:
    """(available, reason). Cheap pre-flight for --check and !join."""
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
    if not ensure_opus_loaded():
        return False, "libopus could not be loaded"
    return True, "ok"


def load_media():
    """Import the shared media module (media.py) if present, else None.

    media.py is built in parallel; never crash the bot because it is absent.
    """
    try:
        import media  # type: ignore
        return media
    except ImportError:
        log.warning("media.py not present — STT/TTS unavailable (relay-only voice)")
        return None


# ---------------------------------------------------------------- audio utils

def pcm_to_wav(pcm: bytes, sample_rate: int = SAMPLE_RATE,
               channels: int = CHANNELS) -> bytes:
    """Wrap raw s16le PCM in a WAV container (what media.stt_text takes)."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(BYTES_PER_SAMPLE)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


class PcmChunker:
    """Accumulate per-user PCM; flush on silence gap or max length.

    Thread-safe: write() is called from the voice-recv reader thread while
    flush_stale() runs on the event loop. All state changes hold the lock.
    """

    def __init__(self, silence_s: float = SILENCE_FLUSH_SECONDS,
                 min_s: float = MIN_CHUNK_SECONDS,
                 max_s: float = MAX_CHUNK_SECONDS) -> None:
        self.silence_s = silence_s
        self.min_bytes = int(min_s * BYTES_PER_SECOND)
        self.max_bytes = int(max_s * BYTES_PER_SECOND)
        self._lock = threading.Lock()
        self._bufs: dict[int, bytearray] = {}
        self._last_write: dict[int, float] = {}

    def add(self, user_id: int, pcm: bytes, now: float | None = None) -> list[tuple[int, bytes]]:
        """Append PCM for a user. Returns any chunks flushed by max length."""
        if not pcm:
            return []
        now = time.monotonic() if now is None else now
        flushed: list[tuple[int, bytes]] = []
        with self._lock:
            buf = self._bufs.setdefault(user_id, bytearray())
            buf.extend(pcm)
            self._last_write[user_id] = now
            if len(buf) >= self.max_bytes:
                flushed.append((user_id, pcm_to_wav(bytes(buf))))
                del self._bufs[user_id]
                self._last_write.pop(user_id, None)
        return flushed

    def flush_stale(self, now: float | None = None) -> list[tuple[int, bytes]]:
        """Flush buffers silent for >= silence_s (dropping sub-min chunks)."""
        now = time.monotonic() if now is None else now
        flushed: list[tuple[int, bytes]] = []
        with self._lock:
            for user_id in list(self._bufs):
                last = self._last_write.get(user_id, now)
                if now - last >= self.silence_s:
                    buf = self._bufs.pop(user_id)
                    self._last_write.pop(user_id, None)
                    if len(buf) >= self.min_bytes:
                        flushed.append((user_id, pcm_to_wav(bytes(buf))))
                    else:
                        log.debug("Dropped short voice chunk (%d bytes) from %s",
                                  len(buf), user_id)
        return flushed

    def pending_users(self) -> list[int]:
        with self._lock:
            return list(self._bufs)


# ---------------------------------------------------------------- TTS playback

def play_tts_bytes(vc, mp3_bytes: bytes) -> bool:
    """Play MP3 bytes into a voice client via FFmpeg (piped stdin).

    Returns False (never raises) if there is nothing to play into or the
    client is already playing. Callers must catch nothing; this is the
    last line of defence so a playback error never kills the bot.
    """
    try:
        if vc is None or not getattr(vc, "is_connected", lambda: False)():
            log.warning("Cannot play TTS: not connected to voice")
            return False
        if not mp3_bytes:
            return False
        if vc.is_playing():
            log.info("Skipping TTS playback: already playing")
            return False
        source = discord.FFmpegPCMAudio(io.BytesIO(mp3_bytes), pipe=True)
        vc.play(source, after=lambda err: log.info("TTS playback ended%s",
                                                   f" (error: {err})" if err else ""))
        return True
    except Exception as exc:  # noqa: BLE001 - playback must never kill the bot
        log.warning("TTS playback failed: %s", exc)
        return False


# ---------------------------------------------------------------- transcript loop

async def handle_voice_transcript(bot, user_id: int, user_name: str,
                                  wav_bytes: bytes, where: str,
                                  media_mod=None, gemini_fn=None) -> str | None:
    """One transcribed chunk -> inbox -> Gemini -> inbox -> TTS -> channel.

    Returns the bot's reply text, or None if there was nothing to say
    (non-Ben speaker, STT empty/failed, Gemini failed, or TTS failed after
    the reply was already logged). Never raises: every failure is logged
    and the transcript stays in the inbox for Muse to answer via outbox.
    """
    try:
        if str(user_id) != str(getattr(bot, "ben_id", "")):
            log.info("Ignoring voice chunk from non-Ben user %s", user_id)
            return None
        media_mod = media_mod if media_mod is not None else load_media()
        if media_mod is None:
            log.warning("No media module: voice transcript logged, no STT possible")
            return None
        try:
            text = media_mod.stt_text(wav_bytes, mime="audio/wav")
        except Exception as exc:  # noqa: BLE001
            log.warning("STT failed: %s", exc)
            return None
        if not text or not text.strip():
            log.debug("STT returned empty transcript; ignoring chunk")
            return None
        text = text.strip()
        bot.append_voice_transcript(where, text)
        log.info("Voice transcript from Ben (%s): %s", where, text)

        reply = None
        try:
            if gemini_fn is not None:
                reply = await gemini_fn(bot, text)
            else:
                from gemini import try_direct_reply
                # The reply is spoken into the voice channel below, so
                # the model is told (6 Dec 2026): never ask whether to
                # send a voice note, never offer to speak.
                reply = await try_direct_reply(bot, text,
                                               voice_delivery=True)
        except Exception as exc:  # noqa: BLE001
            log.warning("Gemini voice reply failed: %s", exc)
        if not reply:
            # Transcript is in the inbox; Muse answers via the outbox relay.
            log.info("No direct voice reply; leaving transcript for Muse (outbox)")
            return None

        bot.append_voice_reply(where, reply)
        try:
            voice_ids = getattr(media_mod, "VOICE_IDS", {})
            mp3 = media_mod.tts_bytes(reply, voice_ids.get(bot.bot_name, ""))
        except Exception as exc:  # noqa: BLE001
            log.warning("TTS failed: %s", exc)
            return reply
        if not mp3:
            log.warning("TTS returned no audio; reply is text-only in inbox")
            return reply
        vc = getattr(bot, "_voice_client", None) or getattr(bot, "voice_client", None)
        play_tts_bytes(vc, mp3)
        return reply
    except Exception as exc:  # noqa: BLE001 - voice must never kill the bot
        log.warning("handle_voice_transcript failed: %s", exc)
        return None


# ---------------------------------------------------------------- sink + session

def _make_sink(session: "VoiceSession"):
    """Build the voice-recv sink. Import is lazy so bot.py loads even if
    voice-recv is missing; callers check voice_available() first."""
    from discord.ext import voice_recv

    class TranscribingSink(voice_recv.AudioSink):
        def __init__(self) -> None:
            super().__init__()

        def wants_opus(self) -> bool:
            return False  # decoded PCM, 48 kHz stereo s16le

        def write(self, user, data) -> None:
            try:
                # TEMPORARY DIAGNOSTIC (6 Dec 2026): capture raw PCM before
                # chunking. user=None packets (SSRC not yet mapped) are
                # captured under user id 0 so a mapping mix-up is visible.
                # VoiceData has no .ssrc; the SSRC lives on data.packet.
                if getattr(data, "pcm", None):
                    session._diag_record(
                        int(user.id) if user is not None else 0,
                        data.pcm,
                        getattr(getattr(data, "packet", None), "ssrc", None))
                if user is None or not getattr(data, "pcm", None):
                    return
                for uid, wav in session.chunker.add(int(user.id), data.pcm):
                    session.queue_chunk(uid, wav)
            except Exception as exc:  # noqa: BLE001 - never kill the reader
                log.warning("Voice sink write failed: %s", exc)

        def cleanup(self) -> None:
            pass

    return TranscribingSink()


class VoiceSession:
    """One live voice-channel session: sink + flusher + reply serialiser."""

    def __init__(self, bot, channel) -> None:
        self.bot = bot
        self.channel = channel
        self.vc = None
        self.chunker = PcmChunker()
        self._flusher_task: asyncio.Task | None = None
        self._reply_lock = asyncio.Lock()
        self._running = False
        # TEMPORARY DIAGNOSTIC (6 Dec 2026): per-user raw PCM capture.
        # Inactive unless diag-voice-capture/ exists next to voice.py.
        self._diag_dir = Path(__file__).resolve().parent / DIAG_DIR_NAME
        self._diag_active = self._diag_dir.is_dir()
        self._diag_started = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        self._diag_files: dict[int, object] = {}
        self._diag_stats: dict[int, dict] = {}

    def _diag_dave_state(self, tag: str) -> None:
        """TEMPORARY DIAGNOSTIC (6 Dec 2026): log the live DAVE session state.

        Session present/ready/status/epoch/protocol version, the connection's
        protocol version + downgrade flag, can_encrypt, Ben's passthrough
        flag, and Ben's decryption stats (attempts/ok/fail/missing-key/
        bad-nonce/passthrough). Never raises; never breaks voice.
        """
        if not self._diag_active:
            return
        try:
            vc = self.vc
            if vc is None:
                log.info("dave state [%s]: no voice client", tag)
                return
            conn = getattr(vc, "_connection", None)
            ds = getattr(conn, "dave_session", None) if conn is not None else None
            ben_id = getattr(self.bot, "ben_id", None)
            stats_txt = "n/a"
            passthrough_txt = "n/a"
            if ds is not None and ben_id:
                try:
                    st = ds.get_decryption_stats(int(ben_id))
                    if st is not None:
                        stats_txt = ("attempts=%s ok=%s fail=%s missing_keys=%s "
                                     "bad_nonce=%s passthrough=%s" % (
                                         st.attempts, st.successes, st.failures,
                                         st.missing_keys, st.invalid_nonces,
                                         st.passthroughs))
                    else:
                        stats_txt = "None"
                except Exception as exc:  # noqa: BLE001
                    stats_txt = "err %s" % exc
                try:
                    passthrough_txt = str(ds.can_passthrough(int(ben_id)))
                except Exception as exc:  # noqa: BLE001
                    passthrough_txt = "err %s" % exc
            log.info(
                "dave state [%s]: session=%s ready=%s status=%s epoch=%s "
                "proto=%s conn_proto=%s downgraded=%s can_encrypt=%s "
                "passthrough(ben)=%s decrypt_stats(ben)=%s",
                tag, ds is not None,
                getattr(ds, "ready", None) if ds is not None else None,
                getattr(ds, "status", None) if ds is not None else None,
                getattr(ds, "epoch", None) if ds is not None else None,
                getattr(ds, "protocol_version", None) if ds is not None else None,
                getattr(conn, "dave_protocol_version", None) if conn is not None else None,
                getattr(conn, "dave_downgraded", None) if conn is not None else None,
                getattr(conn, "can_encrypt", None) if conn is not None else None,
                passthrough_txt, stats_txt)
        except Exception as exc:  # noqa: BLE001 - diagnostic must never break voice
            log.warning("dave state log failed [%s]: %s", tag, exc)

    # TEMPORARY DIAGNOSTIC (6 Dec 2026) — see DIAG_DIR_NAME above.
    def _diag_record(self, user_id: int, pcm: bytes, ssrc) -> None:
        """Append one sink write's raw PCM to the per-user capture file.

        Runs on the voice-recv reader thread: never raise, never block the
        chunker. Per-write detail goes to DEBUG (bot logs at INFO); a
        one-per-second INFO summary per user keeps the live picture.
        """
        if not self._diag_active:
            return
        try:
            st = self._diag_stats.setdefault(user_id, {
                "writes": 0, "bytes": 0, "rms_max": 0, "rms_last": 0,
                "last_log": 0.0, "capped": False, "ssrc": ssrc})
            if st["capped"]:
                return
            st["writes"] += 1
            if st["writes"] == 1:
                # TEMPORARY DIAGNOSTIC (6 Dec 2026): first audio from this
                # user — dump the live DAVE session state with it.
                self._diag_dave_state("first-write")
            st["bytes"] += len(pcm)
            st["ssrc"] = ssrc
            samples = array.array("h")
            samples.frombytes(pcm[:len(pcm) // 2 * 2])
            rms = int(math.sqrt(sum(s * s for s in samples) / len(samples))) if samples else 0
            st["rms_last"] = rms
            st["rms_max"] = max(st["rms_max"], rms)
            log.debug("diag voice write user=%s ssrc=%s bytes=%d dur=%.3fs rms=%d",
                      user_id, ssrc, len(pcm), len(pcm) / BYTES_PER_SECOND, rms)
            fh = self._diag_files.get(user_id)
            if fh is None:
                path = self._diag_dir / f"{self._diag_started}-{user_id}.pcm"
                fh = open(path, "ab")
                self._diag_files[user_id] = fh
            fh.write(pcm)
            fh.flush()
            if st["bytes"] >= DIAG_MAX_SECONDS * BYTES_PER_SECOND:
                st["capped"] = True
                log.warning("diag voice capture capped at %ds for user %s",
                            DIAG_MAX_SECONDS, user_id)
            now = time.monotonic()
            if now - st["last_log"] >= DIAG_LOG_EVERY_SECONDS:
                st["last_log"] = now
                log.info("diag voice user=%s ssrc=%s writes=%d bytes=%d dur=%.1fs rms_last=%d rms_max=%d",
                         user_id, ssrc, st["writes"], st["bytes"],
                         st["bytes"] / BYTES_PER_SECOND, st["rms_last"], st["rms_max"])
        except Exception as exc:  # noqa: BLE001 - diagnostic must never break the sink
            log.warning("diag voice record failed: %s", exc)

    def _diag_finalize(self) -> None:
        """Close capture files and write a WAV copy of each (same basename)."""
        if not self._diag_active:
            return
        try:
            for user_id, fh in list(self._diag_files.items()):
                try:
                    fh.close()
                except Exception:  # noqa: BLE001 - best effort
                    pass
                pcm_path = self._diag_dir / f"{self._diag_started}-{user_id}.pcm"
                try:
                    pcm_bytes = pcm_path.read_bytes()
                except Exception as exc:  # noqa: BLE001
                    log.warning("diag voice read-back failed for %s: %s", pcm_path, exc)
                    continue
                if not pcm_bytes:
                    continue
                wav_path = self._diag_dir / f"{self._diag_started}-{user_id}.wav"
                try:
                    wav_path.write_bytes(pcm_to_wav(pcm_bytes))
                except Exception as exc:  # noqa: BLE001
                    log.warning("diag voice wav write failed for %s: %s", wav_path, exc)
                    continue
                st = self._diag_stats.get(user_id, {})
                log.info("diag voice capture saved user=%s ssrc=%s dur=%.1fs bytes=%d rms_max=%d -> %s",
                         user_id, st.get("ssrc"), len(pcm_bytes) / BYTES_PER_SECOND,
                         len(pcm_bytes), st.get("rms_max", 0), wav_path)
            self._diag_files.clear()
        except Exception as exc:  # noqa: BLE001 - diagnostic must never break stop()
            log.warning("diag voice finalize failed: %s", exc)

    @property
    def where(self) -> str:
        guild = getattr(self.channel, "guild", None)
        name = getattr(self.channel, "name", "?")
        return f"voice #{name} in {guild.name if guild else '?'}"

    def queue_chunk(self, user_id: int, wav_bytes: bytes) -> None:
        """Hand a finished chunk to the event loop (called from reader thread)."""
        loop = self.bot.loop
        if loop is None or loop.is_closed():
            return
        loop.call_soon_threadsafe(
            lambda: asyncio.ensure_future(self._process_chunk(user_id, wav_bytes)))

    async def _process_chunk(self, user_id: int, wav_bytes: bytes) -> None:
        if not self._running:
            return
        if self._reply_lock.locked():
            log.info("Dropping voice chunk: already answering (avoids echo overlap)")
            return
        async with self._reply_lock:
            await handle_voice_transcript(self.bot, user_id, "Ben", wav_bytes,
                                          self.where)

    async def _flusher_loop(self) -> None:
        while self._running:
            try:
                for uid, wav in self.chunker.flush_stale():
                    await self._process_chunk(uid, wav)
            except Exception as exc:  # noqa: BLE001 - flusher must never die
                log.warning("Voice flusher error: %s", exc)
            await asyncio.sleep(0.4)

    async def _attach(self, vc) -> str:
        """Attach sink + flusher to an already-connected voice client.

        The client must be a VoiceRecvClient (plain VoiceClient has no
        listen()). Returns a human-readable status line.
        """
        self.vc = vc
        self.bot.voice_client = vc
        self.bot._voice_client = vc
        self._running = True
        if not hasattr(vc, "listen"):
            self._running = False
            return ("I'm in the channel but can't listen to you — "
                    "voice receive isn't available in this client "
                    "(speak-only mode).")
        try:
            vc.listen(_make_sink(self),
                      after=lambda err: log.warning("Voice listen ended: %s", err) if err else None)
        except Exception as exc:  # noqa: BLE001
            log.warning("Voice listen() failed: %s", exc)
            self._running = False
            return f"Joined, but listening failed ({exc}) — speak-only mode."
        # TEMPORARY DIAGNOSTIC (6 Dec 2026): dump the live DAVE session
        # state and start per-packet gate logging.
        _install_dave_gate_logging()
        self._diag_dave_state("attach")
        self._flusher_task = asyncio.create_task(self._flusher_loop())
        log.info("Voice session started in %s", self.where)
        return "Listening — say something and I'll answer out loud."

    async def start(self) -> str:
        ok, reason = voice_available()
        if not ok:
            return f"Voice receive unavailable: {reason}"
        from discord.ext import voice_recv
        try:
            vc = await self.channel.connect(cls=voice_recv.VoiceRecvClient)
        except Exception as exc:  # noqa: BLE001
            log.warning("Voice connect failed: %s", exc)
            return f"Could not join voice: {exc}"
        return await self._attach(vc)

    async def stop(self) -> str:
        self._running = False
        # TEMPORARY DIAGNOSTIC (6 Dec 2026): final DAVE state + gate totals.
        self._diag_dave_state("stop")
        try:
            log.info("dave gate totals: logged=%d attempted=%d skipped=%d",
                     _DAVE_GATE_LOG["n"], _DAVE_GATE_LOG["attempted"],
                     _DAVE_GATE_LOG["skipped"])
        except Exception:  # noqa: BLE001 - diagnostic only
            pass
        self._diag_finalize()  # TEMPORARY DIAGNOSTIC (6 Dec 2026)
        if self._flusher_task is not None:
            self._flusher_task.cancel()
            try:
                await self._flusher_task
            except asyncio.CancelledError:
                pass
            self._flusher_task = None
        vc, self.vc = self.vc, None
        self.bot.voice_client = None
        if getattr(self.bot, "_voice_client", None) is vc:
            self.bot._voice_client = None
        if vc is not None:
            try:
                if vc.is_listening():
                    vc.stop_listening()
            except Exception as exc:  # noqa: BLE001
                log.warning("stop_listening failed: %s", exc)
            try:
                await vc.disconnect()
            except Exception as exc:  # noqa: BLE001
                log.warning("Voice disconnect failed: %s", exc)
        # The session is over but Discord may still show the bot in
        # the channel (8 Dec 2026, stuck Jarvis: a dead voice
        # websocket leaves the guild voice state behind) — force-leave
        # via the guild voice state so no session end can dangle.
        try:
            await force_leave_guild_voice(getattr(self.channel, "guild", None))
        except Exception:  # noqa: BLE001 - force-leave is best effort
            pass
        log.info("Voice session stopped")
        return "Left the voice channel."


async def attach_listening(bot, vc, channel) -> str:
    """Start (or restart) live receive on an already-joined voice client.

    Used by bot.py's !join handler, which owns the connect() call. If a
    session already exists for this channel, it is left alone.
    """
    if getattr(bot, "voice_session", None) is not None:
        return "Already listening."
    session = VoiceSession(bot, channel)
    bot.voice_session = session
    try:
        return await session._attach(vc)
    except Exception as exc:  # noqa: BLE001
        log.warning("attach_listening failed: %s", exc)
        bot.voice_session = None
        return f"Joined, but listening failed ({exc}) — speak-only mode."


# ---------------------------------------------------------------------------
# Natural-language voice join/leave (6 Dec 2026, #bots-chat incident)
#
# Ben asked "OtherBot can you join voice channel pls" and the text bot
# answered "Which channel should I hop into?" — then fumbled the
# follow-up ("The one I am on pls") into a member-name search. Joining
# only worked via the literal `!join` command, so the text handler had
# no action path at all. These pure helpers give it one: detect a
# join/leave request in plain words and resolve the target channel, so
# bot.py can hand it to the same join routine `!join` uses.
# Discord-only: Telegram has no live voice channels.
#
# Deliberately strict: a join only fires on an explicit voice marker
# (voice / vc / voice channel) or a self-referential channel phrase,
# so "join me in VRChat" (a game, not a voice channel) and "join the
# VR poll" never trigger a join. A future plan ("join voice later")
# does not fire either. And a bare "can you join voice?" is treated
# as a request, not a capability question: joining is instantly
# reversible (!leave), while answering with a claim and then stalling
# is exactly the bug being fixed.

# A join request that is a future plan, not a request right now.
_FUTURE_MARKERS = ("later", "tomorrow", "in a bit", "in a while",
                   "afterwards", "afterward", "next time", "sometime")

# "voice" as a noun — but not "voice note" / "voice reply" / "voice
# message" (a voice note is not a voice channel).
_VOICE_NOUN = (r"(?:voice channel|voice chat|"
               r"voice(?!\s+(?:note|reply|message|memo))|vc)")

_LEAVE_RE = re.compile(
    r"\b(?:leave|drop out of|drop from|disconnect from|disconnect)\b"
    r"[^.?!]{0,30}?\b" + _VOICE_NOUN + r"\b", re.IGNORECASE)
_JOIN_VOICE_RE = re.compile(
    r"\bjoin\b([^.?!]{0,40}?)\b" + _VOICE_NOUN + r"\b", re.IGNORECASE)
_HOP_VOICE_RE = re.compile(
    r"\b(?:hop|jump|get|come|pop|drop)\s+(?:in|into|on|to)\b"
    r"([^.?!]{0,20}?)\b" + _VOICE_NOUN + r"\b", re.IGNORECASE)
_JOIN_ME_RE = re.compile(
    r"\bjoin\b\s+(?:me|us)\b(?:\s+in\s+(?:the\s+)?(?:" + _VOICE_NOUN + r")\b)?"
    r"(?:\s+(?:pls|please))?\s*[.?!]*$", re.IGNORECASE)
_BARE_JOIN_RE = re.compile(r"^join\s+(.+?)[.?!]*$", re.IGNORECASE)

# Bare join/leave (7 Dec 2026): "Jarvis join pls" and "Both leave
# pls" both returned None — every rule above needs a voice noun, a
# self-reference, or a bare "join" at the very start of the text, so
# a name in front ("Jarvis join pls") or a bare leave ("leave pls")
# fell through to the LLM, which claimed the action and stalled (or
# claimed it happened when it had not). After stripping one leading
# bot name / both-word ("Jarvis", "OtherBot", "Neon", "bots",
# "both", "both of you", "you two", "you both", "you guys", "you
# all") and optional pls/please, the remainder must be essentially
# just a join/leave verb plus optional "the (voice) channel" and
# optional pls/please/punctuation — anything else after the verb
# ("join me in VRChat", "join the VR poll", "join voice later") is
# NOT a bare request and falls through to the rules below as before.
# "leave the channel" is included: in #bots-chat "the channel" is
# unambiguous (there is only one voice channel under discussion).
# Request frame + thanks fillers (8 Dec 2026): "Jarvis can you join
# thx" also fell through — the verb was preceded by "can you" and
# followed by "thx", neither of which the bare rule allowed. The
# rule now accepts an optional polite request frame ("can/could/
# will/would you", with an optional "please" on either side of it)
# between the name and the verb, and trailing thanks fillers
# ("thx", "thanks", "thank you", "ty") alongside pls/please. The
# strictness is unchanged: the text must still END after the verb,
# the optional channel and the fillers, so "can you join me in
# VRChat", "can you join the VR poll" and "can you join us for
# dinner" still fall through (the first two as join-maybe via the
# bare-join rule below, the last as nothing at all).
# Multi-word leading address + greeting (8 Dec 2026): "Bots both
# join pls" and "both bots join pls" fell through — the rule allowed
# only ONE leading name/both-word, so "Bots both" broke the match
# and the request fell through to a Haiku text claim while the
# priority claim silenced the second bot. The leading address is now
# an optional greeting ("hey", "hi") plus up to TWO address words
# ("Bots both", "both bots", "Jarvis", "you guys"), so those forms
# match as join-any/leave. "both join the VR poll" still falls
# through: after the verb the text must still end, so a non-voice
# object never matches.
_BARE_VOICE_VERB_RE = re.compile(
    r"^(?:(?:hi|hey|hello|yo)[,:\s]+)?"
    r"(?:(?:jarvis|otherbot|neon|bots|both of you|both|you two|"
    r"you both|you guys|you all)[,:\s]+){0,2}"
    r"(?:(?:pls|please)\s+)?"
    r"(?:(?:can|could|will|would)\s+(?:you|u)\s+)?"
    r"(?:(?:pls|please)\s+)?"
    r"(join|leave|disconnect|exit|drop\s+out|step\s+out|hop\s+in|get\s+in)\b"
    r"(?:\s+(?:the\s+)?(?:voice\s+channel|voice|vc|channel))?"
    r"(?:\s+(?:pls|please|thx|thanks|thank\s+you|ty)){0,2}"
    r"\s*[.?!]*$",
    re.IGNORECASE)

# A bot-chat turn about the voice session (7 Dec 2026, item 6): the
# peer's message, or a generated reply, that talks about the voice
# channel/chat/session or about leaving/joining voice. Such a turn
# must not be sent once this bot's own voice session has ended —
# after a session ends the bots kept chattering about the voice chat
# they were no longer in, from garbled transcripts.
_VOICE_SESSION_TOPIC_RE = re.compile(
    r"voice\s+(?:channel|chat|transcript|session|call)"
    r"|\bvoice\b[^.?!]{0,40}?\b(?:leave|left|join|step\s+out|disconnect)\b"
    r"|\b(?:leave|left|join|step\s+out|disconnect)\b[^.?!]{0,40}?\bvoice\b",
    re.IGNORECASE)

# Self-referential channel phrases: "the one I am on", "my channel",
# "the channel I'm in", "where I am". These only count as a join
# request with a join verb, a pls/please, or as the answer to the
# bot's own "which channel?" question — on their own they are just as
# likely a presence question ("the one I am on" also reads as "am I
# online?").
_SELF_REF_RES = (
    re.compile(r"\bthe one\s+(?:i'?m|i am)\s+(?:on|in)\b", re.IGNORECASE),
    re.compile(r"\bmy\s+(?:voice\s+)?channel\b", re.IGNORECASE),
    re.compile(r"\bthe channel\s+(?:i'?m|i am)\s+(?:on|in)\b", re.IGNORECASE),
    re.compile(r"\bwhere\s+(?:i'?m|i am)\b", re.IGNORECASE),
)
_ON_NAME_RE = re.compile(
    r"\b(?:i'?m|i am)\s+(?:on|in)\s+(.+?)[.?!]*$", re.IGNORECASE)

# Question words for the pending-answer fallback (7 Dec 2026, item
# 8a): a reply containing one of these is a question, not a channel
# name — see detect_pending_voice_answer.
_PENDING_QUESTION_WORD_RE = re.compile(
    r"\b(?:what|why|how|when|where|who|whom|whose|which|did|do|does|"
    r"can|could|would|should|is|are|was|were|am|have|has|had)\b",
    re.IGNORECASE)


def _clean_channel_name(raw: str) -> str:
    """Strip filler words from a captured channel-name fragment:
    "the Bots" -> "Bots", "me in the" -> "me", "  General  " ->
    "General", "into the Bots" -> "Bots", "General pls" -> "General".
    Trailing thanks fillers ("thx", "thanks", "thank you", "ty") are
    stripped too (8 Dec 2026): "join voice pls thx" must resolve as a
    bare join-any, not as a channel literally named "pls thx"."""
    words = (raw or "").strip().split()
    while words and words[0].lower() in ("the", "into", "in", "to", "on"):
        words.pop(0)
    while words and words[-1].lower() in (
            "in", "on", "the", "pls", "please",
            "thx", "thanks", "thank", "ty", "you"):
        words.pop()
    return " ".join(words)


def _has_self_ref(text: str) -> bool:
    return any(rx.search(text) for rx in _SELF_REF_RES)


# Voice join/leave addressed to BOTH bots (6 Dec 2026): "Bots join
# voice channel pls" joined only the first-priority bot — "bots"
# names neither bot, so the message fell into the "neither named"
# case and only one bot acted. A voice join/leave request is
# both-addressed when it carries a both-phrase ("you two", "both of
# you") or the plural word "bots" / "both" ("Bots join voice",
# "both leave voice channel pls"). Scoped to voice intents on
# purpose: bare "both" in ordinary chat is not both-addressing.
# A "one of you" request is never both-addressing.
_BOTH_BOTS_WORD_RE = re.compile(r"(?<!\w)(?:bots|both)(?!\w)", re.IGNORECASE)


def addresses_both_bots(text) -> bool:
    """True when `text` is a voice join/leave request addressed to
    BOTH bots (see _BOTH_BOTS_WORD_RE). Never raises."""
    try:
        low = (text or "").strip()
        if not low:
            return False
        if detect_voice_join_intent(low) is None:
            return False
        if contains_one_of_you_phrase(low):
            return False
        if contains_both_phrase(low):
            return True
        return bool(_BOTH_BOTS_WORD_RE.search(low))
    except Exception:  # noqa: BLE001 - a detection failure is "not both"
        return False


# A !join/!leave command embedded in a longer message (6 Dec 2026):
# "OtherBot and Jarvis !leave" fell through to the LLM instead of
# leaving — the exact-match check in bot.py only catches a bare
# command. A standalone !join/!leave token anywhere in the text is
# the command. No lookbehind on the "!": the command is often glued
# to a name ("Jarvis!leave"), and "!leaveing" is still excluded by
# the trailing word boundary.
_EMBEDDED_VOICE_CMD_RE = re.compile(r"!(join|leave)\b", re.IGNORECASE)


def detect_embedded_voice_command(text):
    """("!join" / "!leave") when `text` contains a standalone
    !join/!leave command anywhere ("OtherBot and Jarvis !leave",
    "<@id> !join"), else None. Never raises."""
    try:
        low = (text or "").strip()
        if not low:
            return None
        m = _EMBEDDED_VOICE_CMD_RE.search(low)
        if m is None:
            return None
        return "!" + m.group(1).lower()
    except Exception:  # noqa: BLE001 - a detection failure is "no command"
        return None


def detect_voice_join_intent(text):
    """Detect a natural-language voice join/leave request.

    Returns ("join", name) for a named channel ("join the Bots voice
    channel", "join General"), ("join-self", None) for the author's
    own channel ("join me", "the one I'm on pls"), ("join-any", None)
    for a bare request ("join voice", "hop into voice"), ("leave",
    None), ("join-maybe", name) for a bare "join X" (the caller must
    resolve X against the guild's voice channels — when it matches
    nothing, the text is not a voice request at all), or None. Never
    raises."""
    try:
        low = (text or "").strip()
        if not low:
            return None
        lowered = low.lower()
        if any(m in lowered for m in _FUTURE_MARKERS):
            return None
        if _LEAVE_RE.search(low):
            return ("leave", None)
        m = _JOIN_VOICE_RE.search(low)
        if m:
            name = _clean_channel_name(m.group(1))
            if not name:
                # A name may follow the voice noun: "join the voice
                # channel General", "join voice Bots". The text after
                # the matched noun is the name.
                tail = _clean_channel_name(low[m.end():])
                if tail:
                    return ("join", tail)
                return ("join-any", None)
            if name.lower() in ("me", "us"):
                return ("join-self", None)
            return ("join", name)
        m = _HOP_VOICE_RE.search(low)
        if m:
            name = _clean_channel_name(m.group(1))
            if name and name.lower() not in ("me", "us"):
                return ("join", name)
            tail = _clean_channel_name(low[m.end():])
            if tail:
                return ("join", tail)
            return ("join-any", None)
        m = _BARE_VOICE_VERB_RE.match(low)
        if m:
            verb = m.group(1).lower().replace(" ", "")
            if verb in ("join", "hopin", "getin"):
                return ("join-any", None)
            return ("leave", None)
        if _JOIN_ME_RE.search(low):
            return ("join-self", None)
        if _has_self_ref(low) and (
                re.search(r"\b(?:join|hop|come|jump)\b", lowered)
                or re.search(r"\b(?:pls|please)\b", lowered)):
            return ("join-self", None)
        m = _BARE_JOIN_RE.match(low)
        if m:
            name = _clean_channel_name(m.group(1))
            if name and name.lower() not in ("voice", "vc"):
                return ("join-maybe", name)
        return None
    except Exception:  # noqa: BLE001 - a detection failure is "no intent"
        return None


def is_voice_session_topic(text) -> bool:
    """True when `text` is about the voice session (see
    _VOICE_SESSION_TOPIC_RE): a bot-chat turn on that topic must not
    be generated or sent once this bot's voice session has ended
    (7 Dec 2026, item 6). Never raises."""
    try:
        return bool(text) and bool(_VOICE_SESSION_TOPIC_RE.search(text))
    except Exception:  # noqa: BLE001 - a detection failure is "not a topic"
        return False


def detect_pending_voice_answer(text):
    """Interpret a reply to the bot's own "which channel?" question.

    Returns ("join-self", None) for "the one I'm on" / "my channel",
    ("join", name) for a channel name ("General", "I'm on General"),
    or None when the text is not a channel answer (the caller then
    drops the pending question and lets the message take its normal
    path — a fresh request like "join voice" falls through to the
    fresh-intent check instead). Never raises."""
    try:
        low = (text or "").strip()
        if not low:
            return None
        # A fresh join/leave request is not a channel answer: let the
        # caller handle it as a new intent. A bare "join X" is still
        # a name, so it passes through as one.
        intent = detect_voice_join_intent(low)
        if intent is not None and intent[0] != "join-maybe":
            return None
        if intent is not None:
            return ("join", intent[1])
        if _has_self_ref(low):
            return ("join-self", None)
        m = _ON_NAME_RE.search(low)
        if m:
            name = _clean_channel_name(m.group(1))
            if name:
                return ("join", name)
        # The bare-name fallback (7 Dec 2026, item 8a): it used to
        # accept ANY 1–60 char string as a channel name, so Ben's
        # question "Jarvis what did I say in voice channel btw" was
        # answered with "I don't see a voice channel called 'Jarvis
        # what did I say in voice channel btw' here." A genuine
        # channel answer is a short name, not a question: reject
        # anything with a "?" in it, anything containing a question
        # word, and anything over 4 words. ("never mind" still
        # passes — it is read as a name attempt, as before.)
        if ("?" in low or _PENDING_QUESTION_WORD_RE.search(low)
                or len(low.split()) > 4):
            return None
        if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 _\-'&]{0,60}", low):
            return ("join", low.strip())
        return None
    except Exception:  # noqa: BLE001 - a detection failure is "no answer"
        return None


def resolve_voice_channel(channels, name):
    """Resolve a voice channel by name from a guild's voice channels.
    Exact (case-insensitive) match wins; otherwise a case-insensitive
    substring match. Returns (channel, []) on a single match,
    (None, matches) when several substring-match (ask which one),
    (None, []) when nothing matches. `channels` is any iterable of
    objects with a `.name`. Never raises."""
    try:
        q = (name or "").strip().lower()
        if not q:
            return None, []
        chans = list(channels or [])
        for c in chans:
            if (getattr(c, "name", "") or "").lower() == q:
                return c, []
        subs = [c for c in chans
                if q in (getattr(c, "name", "") or "").lower()]
        if len(subs) == 1:
            return subs[0], []
        return None, subs
    except Exception:  # noqa: BLE001 - a lookup failure is "no match"
        return None, []


def author_voice_channel(author):
    """The voice channel the author is currently in, or None. Reads
    message.author.voice.channel directly from the Discord API — never
    a name search for the author (6 Dec 2026: "the one I am on" was
    fuzzy-matched across server members instead). Never raises."""
    try:
        voice = getattr(author, "voice", None)
        return getattr(voice, "channel", None) if voice else None
    except Exception:  # noqa: BLE001 - no voice state is "not in a channel"
        return None


async def join_voice(bot, channel) -> str:
    """Join a voice channel (Ben only; caller checks). Replaces any session."""
    if getattr(bot, "voice_session", None) is not None:
        await bot.voice_session.stop()
    session = VoiceSession(bot, channel)
    bot.voice_session = session
    try:
        return await session.start()
    except Exception as exc:  # noqa: BLE001
        log.warning("join_voice failed: %s", exc)
        bot.voice_session = None
        return f"Could not join voice: {exc}"


async def force_leave_guild_voice(guild) -> bool:
    """Force this bot out of a voice channel using Discord's own
    voice state — no VoiceClient object needed (8 Dec 2026, stuck
    Jarvis: the session and the voice-client reference were gone,
    but Discord still showed the bot in the channel, so every
    !leave was a no-op "not in a voice channel" and the bot stayed
    stuck). Returns True when the bot was in a channel and a leave
    was sent. Never raises; a guild without the bot's voice state
    is a no-op."""
    if guild is None:
        return False
    try:
        me = getattr(guild, "me", None)
        state = getattr(me, "voice", None) if me is not None else None
        channel = getattr(state, "channel", None) if state is not None else None
        if channel is None:
            return False
        change = getattr(guild, "change_voice_state", None)
        if change is None:
            return False
        await change(channel=None)
        log.info("Force-left voice channel %s", getattr(channel, "name", channel))
        return True
    except Exception as exc:  # noqa: BLE001 - force-leave is best effort
        log.warning("Force-leave from voice failed: %s", exc)
        return False


async def leave_voice(bot) -> str:
    session = getattr(bot, "voice_session", None)
    if session is None:
        return "I'm not in a voice channel."
    bot.voice_session = None
    try:
        return await session.stop()
    except Exception as exc:  # noqa: BLE001
        log.warning("leave_voice failed: %s", exc)
        return "Left the voice channel (with errors — see bot.log)."
