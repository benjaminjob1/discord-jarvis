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

import asyncio
import ctypes.util
import io
import logging
import shutil
import threading
import time
import wave
from pathlib import Path

import discord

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
