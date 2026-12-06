#!/usr/bin/env python3
"""Media helpers for the OtherBot / Jarvis Discord bots (phase 2).

Voice notes and photos in DMs / @mentions, image generation, and speaking
direct-LLM replies into a voice channel.

  - TTS and STT go through ElevenLabs. Key source, in order: the
    ELEVENLABS_API_KEY environment variable (the GCP path — the VM
    has no surrogate mechanism), else the registered custom.elevenlabs
    credential via the surrogate mechanism — see
    ~/workspace/custom-connectors/custom.elevenlabs/bin/elevenlabs.py.
    No new account, no new key. The env-key path was added 6 Dec 2026:
    the surrogate-only version failed on the VM with "No module named
    'dynamic_credentials'" (a sandbox path that does not exist there),
    breaking Discord STT and TTS entirely.
  - Image description and image generation go through the Gemini API
    (GEMINI_API_KEY, same as gemini.py). Flash models are multimodal, so
    vision works on the free tier. Image *generation* does NOT have a
    free tier: it needs billing enabled on the Google Cloud project
    (~$0.034/image at 1K, verified 4 Dec 2026). On a billing error the
    generate function returns None and sets ``last_error`` so the caller
    can tell Ben plainly that billing needs switching on.
  - Video generation tries Agnes AI's free tier first
    (agnes-video-2.5-flash, $0, no card — key from AGNES_API_KEY),
    then Pollinations as the paid fallback. Pollinations video is
    paid-only: every video model needs paid Pollen (verified 5 Dec 2026).

STT choice: ElevenLabs Scribe v2. A local faster-whisper setup was
rejected — it needs a ~1GB model download and runs on CPU on this VM,
while Scribe uses the ElevenLabs key Ben already has.

No new dependency: stdlib only (urllib), same pattern as gemini.py.
The ElevenLabs key comes from ELEVENLABS_API_KEY when set, else the
Secure Vault surrogate flow — never hardcode it, never write it into
a file. The Gemini key comes from the environment only.

Every function never raises; it returns None on any failure and logs.
``last_error`` holds a short description of the most recent failure
(e.g. "billing: ...") for the caller to explain to Ben.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

log = logging.getLogger("media")

# ElevenLabs TTS voices, one per bot (Ben, 6 Dec 2026): OtherBot
# speaks as Chris ("Chris - Charming, Down-to-Earth"); Jarvis keeps
# the voice both bots used before.
VOICE_IDS = {
    "otherbot": "iP95p4xoKVk53GoZ742B",  # Chris
    "jarvis": "wDsJlOXPqcvIUKdLXjDs",
}

ELEVENLABS_HOST = "api.elevenlabs.io"
TTS_MODEL = "eleven_turbo_v2_5"
STT_MODEL = "scribe_v2"
IMAGE_GEN_MODEL = "gemini-nano-banana-2.1"
TIMEOUT_SECONDS = 60

# Pollinations free tier (no key, no signup). Classic image endpoint is
# documented free (https://image.pollinations.ai/prompt/{prompt}).
# Video (gen.pollinations.ai/video/{prompt}) USED to answer anonymously
# but requires an API key as of 4 Dec 2026 — one anonymous video worked
# that evening, then every new prompt answered 401 "A valid API key is
# required". Key: free signup at enter.pollinations.ai (free Quest
# Pollen credits on signup); cheapest model wan-fast ~$0.01/sec for a
# fixed 5 s clip, ~$0.05/video after free credits (1 Pollen ≈ $1).
# Limits: images are one at a time, ~45 s apart per IP; beyond the
# limit the API answers 402 with a Retry-After header, and when the
# Classic API itself is at capacity it answers 503 with "Retry after
# Ns" in the error body. Video takes
# ~30 s to render. Free images carry a small Pollinations logo.
POLLINATIONS_IMAGE_BASE = "https://image.pollinations.ai/prompt"
POLLINATIONS_VIDEO_BASE = "https://gen.pollinations.ai/video"
POLLINATIONS_VIDEO_TIMEOUT = 240

# --- Agnes AI free video (primary) + Pollinations paid fallback ---------
# Agnes AI (agnes-ai.com) offers a free API tier with no card: sign up at
# platform.agnes-ai.com, create an API key, set AGNES_API_KEY. The free
# video model agnes-video-2.5-flash costs $0 (limited-time promotion,
# verified 28 Nov 2026; ~1 video request per minute, no SLA, peak-hour
# errors possible). Endpoint shape verified against Agnes' official
# examples (AgnesAI-Labs/AgnesAI-Models, examples/python/video_generation.py):
# POST /v1/videos -> {"video_id": ...}; poll GET /agnesapi?video_id=...
# until status is succeeded/completed. NOTE: not yet end-to-end tested —
# no key exists yet, so the live call is unverified past the 401 auth
# check (5 Dec 2026: bogus key -> 401 "Invalid token", endpoint live).
# Pollinations video is NOT a free fallback: every video model is
# paid-only (verified 5 Dec 2026), so it stays only as the paid path.
AGNES_VIDEO_BASE = "https://apihub.agnes-ai.com"
AGNES_VIDEO_MODEL = "agnes-video-2.5-flash"
AGNES_VIDEO_TIMEOUT = 600  # seconds to wait for a render (create + poll)

# Which provider served the last successful generate_video call:
# "agnes", "pollinations", or None. Callers read it for inbox logging.
last_video_provider: str | None = None

# Short description of the most recent failure, or None. Callers read this
# after a None return to explain the failure to Ben (notably billing).
last_error: str | None = None

# Retry-After seconds from the last Pollinations 402 rate limit or 503
# service-unavailable (None when the last failure was neither).
# pollinations_generate_image waits this out and retries once instead
# of falling through to Gemini.
last_retry_after: int | None = None


def _rate_limit_sleep(seconds: int) -> None:
    """Wait out a Pollinations rate limit. A module function (not a
    bare time.sleep call) so tests can stub it out."""
    time.sleep(seconds)

# --- ElevenLabs key --------------------------------------------------------
# Two sources, in order (6 Dec 2026 — the Discord media.py used to have
# only the surrogate, which does not exist on the GCP VM, so every
# ElevenLabs call failed with "No module named 'dynamic_credentials'"):
#   1. ELEVENLABS_API_KEY env var (real key; the GCP path — the VM has
#      no surrogate mechanism, so the service env must carry this key).
#   2. The registered custom.elevenlabs credential via the surrogate
#      mechanism (this sandbox; keeps the local bots working unchanged).
# The env var is read per call, not at import, so tests can set it and
# so a key added after import still works.

def _env_elevenlabs_key() -> str:
    """Real ElevenLabs key from the environment, or '' when unset."""
    return os.environ.get("ELEVENLABS_API_KEY", "").strip()


# --- ElevenLabs surrogate -------------------------------------------------

try:
    sys.path.insert(0, "/opt/muse/skills/custom-connector-setup/bin")
    from dynamic_credentials import add_surrogate_to_request  # noqa: E402
    _SURROGATE_OK = True
except Exception as exc:  # noqa: BLE001 - surrogate missing means no ElevenLabs
    add_surrogate_to_request = None  # type: ignore[assignment]
    _SURROGATE_OK = False
    log.warning("ElevenLabs surrogate unavailable (%s); env-key path still available", exc)


def elevenlabs_available() -> bool:
    """True if an env key is set or the surrogate import worked (no network call)."""
    return bool(_env_elevenlabs_key()) or (
        _SURROGATE_OK and add_surrogate_to_request is not None)


def _set_error(msg: str | None) -> None:
    global last_error
    last_error = msg


def _elevenlabs_request(url: str, data: bytes, content_type: str) -> urllib.request.Request:
    """Build an ElevenLabs request: ELEVENLABS_API_KEY as an xi-api-key
    header when set, else the surrogate credential.

    Raises when neither key source is available — callers catch and
    return None. The key value is never logged.
    """
    api_key = _env_elevenlabs_key()
    req = urllib.request.Request(url, data=data, method="POST")
    req.add_header("Content-Type", content_type)
    if api_key:
        req.add_header("xi-api-key", api_key)
    elif _SURROGATE_OK and add_surrogate_to_request is not None:
        add_surrogate_to_request(req, "custom.elevenlabs",
                                 allowed_hosts=[ELEVENLABS_HOST])
    else:
        raise ValueError(
            "ElevenLabs unavailable (no ELEVENLABS_API_KEY and no surrogate)")
    return req


def tts_bytes(text: str, voice_id: str,
              model_id: str = TTS_MODEL) -> bytes | None:
    """Text-to-speech via ElevenLabs. Returns MP3 bytes, or None on failure."""
    if not text.strip() or not voice_id:
        return None
    try:
        url = f"https://{ELEVENLABS_HOST}/v1/text-to-speech/{urllib.parse.quote(voice_id, safe='')}"
        body = json.dumps({
            "text": text,
            "model_id": model_id,
            "output_format": "mp3_44100_128",
        }).encode("utf-8")
        req = _elevenlabs_request(url, body, "application/json")
        with urllib.request.urlopen(req, timeout=TIMEOUT_SECONDS) as resp:
            audio = resp.read()
        if not audio:
            raise ValueError("empty TTS response")
        _set_error(None)
        return audio
    except Exception as exc:  # noqa: BLE001 - never raise; caller falls back
        _set_error(f"tts: {exc}")
        log.warning("ElevenLabs TTS failed: %s", exc)
        return None


def _multipart_body(fields: dict[str, str], file_field: str, file_name: str,
                    file_mime: str, file_bytes: bytes) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    parts: list[bytes] = []
    for name, value in fields.items():
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
            f"{value}\r\n".encode("utf-8")
        )
    parts.append(
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{file_field}"; filename="{file_name}"\r\n'
        f"Content-Type: {file_mime}\r\n\r\n".encode("utf-8")
        + file_bytes
        + f"\r\n--{boundary}--\r\n".encode("utf-8")
    )
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def stt_text(audio_bytes: bytes, mime: str = "audio/ogg") -> str | None:
    """Speech-to-text via ElevenLabs Scribe v2. Returns the transcript, or
    None on failure."""
    if not audio_bytes:
        return None
    try:
        body, content_type = _multipart_body(
            {"model_id": STT_MODEL}, "file", "audio.ogg", mime, audio_bytes)
        req = _elevenlabs_request(
            f"https://{ELEVENLABS_HOST}/v1/speech-to-text", body, content_type)
        with urllib.request.urlopen(req, timeout=TIMEOUT_SECONDS) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        text = str(payload.get("text", "")).strip()
        if not text:
            raise ValueError("empty STT transcript")
        _set_error(None)
        return text
    except Exception as exc:  # noqa: BLE001 - never raise; caller falls back
        _set_error(f"stt: {exc}")
        log.warning("ElevenLabs STT failed: %s", exc)
        return None


# ---------------------------------------------------------------- Gemini

def _gemini_post(api_key: str, model: str, body: dict) -> dict | None:
    """POST to generateContent. Returns the parsed JSON, or None on failure.
    Sets last_error; a billing problem is flagged as 'billing: ...'."""
    # Key in the URL (?key=), not the x-goog-api-key header: this key's
    # credential is registered with query_param placement, so only the
    # query form is swapped for the real key on egress. Verified 4 Dec 2026.
    query = urllib.parse.urlencode({"key": api_key})
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{urllib.parse.quote(model, safe='')}:generateContent?{query}"
    )
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_SECONDS) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")
        except Exception:  # noqa: BLE001 - best effort only
            pass
        if "billing" in detail.lower():
            _set_error(f"billing: Gemini image generation needs billing enabled "
                       f"on the Google Cloud project (HTTP {exc.code})")
            log.warning("Gemini call failed — billing not enabled (HTTP %s)", exc.code)
        else:
            _set_error(f"gemini http {exc.code}: {detail[:200]}")
            log.warning("Gemini call failed (HTTP %s): %s", exc.code, detail[:200])
        return None
    except Exception as exc:  # noqa: BLE001 - never raise
        _set_error(f"gemini: {exc}")
        log.warning("Gemini call failed: %s", exc)
        return None


def _parse_text(payload: dict | None) -> str | None:
    if not payload:
        return None
    try:
        parts = payload["candidates"][0]["content"]["parts"]
        text = "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
        return text or None
    except (KeyError, IndexError, TypeError):
        return None


def _parse_image(payload: dict | None) -> bytes | None:
    if not payload:
        return None
    try:
        parts = payload["candidates"][0]["content"]["parts"]
        for part in parts:
            data = part.get("inlineData", {}).get("data") if isinstance(part, dict) else None
            if data:
                return base64.b64decode(data)
        return None
    except (KeyError, IndexError, TypeError, ValueError):
        return None


def gemini_describe_image(api_key: str, model: str, image_bytes: bytes,
                          mime: str, prompt: str) -> str | None:
    """Describe an image via Gemini vision. Returns the description, or
    None on failure (including no key)."""
    if not api_key or not image_bytes:
        return None
    body = {
        "contents": [{"role": "user", "parts": [
            {"inline_data": {"mime_type": mime, "data": base64.b64encode(image_bytes).decode()}},
            {"text": prompt},
        ]}],
        "generationConfig": {"maxOutputTokens": 512, "temperature": 0.3},
    }
    payload = _gemini_post(api_key, model, body)
    text = _parse_text(payload)
    if text is None:
        log.warning("Gemini image description returned no text")
    else:
        _set_error(None)
    return text


def gemini_generate_image(api_key: str, prompt: str,
                          model: str = IMAGE_GEN_MODEL) -> bytes | None:
    """Generate an image via Gemini. Returns PNG bytes, or None on failure.

    Image generation has NO free tier — it needs billing enabled on the
    Google Cloud project. On a billing error this returns None and sets
    ``last_error`` to a 'billing: ...' message. The caller must NOT
    surface that as a billing problem: Pollinations is the free path
    and is tried first, so an image failure is reported as the service
    being busy.
    """
    if not api_key or not prompt.strip():
        return None
    body = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"responseModalities": ["TEXT", "IMAGE"]},
    }
    payload = _gemini_post(api_key, model, body)
    image = _parse_image(payload)
    if image is None:
        if last_error is None:
            _set_error("gemini: no image in response")
            log.warning("Gemini image generation returned no image")
    else:
        _set_error(None)
    return image


# --- Pollinations free tier (no key) ----------------------------------------

def _pollinations_get(url: str, timeout: int, magic: bytes, kind: str) -> bytes | None:
    """One Pollinations GET; validates the response magic bytes so a
    rate-limit card or error page is never mistaken for media."""
    global last_retry_after
    # Fresh call, fresh error: a stale last_error from an earlier
    # request must never decide this one's branch.
    _set_error(None)
    last_retry_after = None
    req = urllib.request.Request(url, method="GET",
                                 headers={"User-Agent": "OtherBot-bot/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                _set_error(f"Pollinations HTTP {resp.status}")
                log.warning("Pollinations %s -> HTTP %s", kind, resp.status)
                return None
            data = resp.read()
    except urllib.error.HTTPError as exc:
        if exc.code == 401:
            _set_error("Pollinations needs an API key for this (free signup at "
                       "enter.pollinations.ai — free Quest credits, then ~$0.05/video)")
            log.warning("Pollinations %s needs an API key (401)", kind)
        elif exc.code in (402, 503):
            # 402: free-tier per-IP rate limit (Retry-After header).
            # 503: the Classic API itself is at capacity — the error
            # body says "Retry after Ns". Both are transient, so record
            # the wait and let the image caller sleep it out and retry
            # once instead of falling through to Gemini, whose depleted
            # prepayment would surface as a billing error (live 6 Dec
            # 15:42: a 503 fell straight through and no image came back).
            try:
                detail = exc.read().decode("utf-8", "replace")
            except Exception:  # noqa: BLE001
                detail = ""
            retry = exc.headers.get("Retry-After")
            if retry is None:
                m = re.search(r"retry after (\d+)\s*s", detail, re.IGNORECASE)
                retry = m.group(1) if m else "about a minute"
            # Record the numeric wait so the image caller can sleep it
            # out and retry instead of falling through to Gemini.
            try:
                last_retry_after = max(1, min(60, int(str(retry).strip())))
            except (TypeError, ValueError):
                last_retry_after = 45
            if exc.code == 402:
                _set_error(f"Pollinations rate limit (free tier, one request "
                           f"at a time) — try again in {retry}")
            else:
                _set_error(f"Pollinations rate limit (503 service unavailable, "
                           f"Classic API at its limit) — try again in {retry}")
            log.warning("Pollinations %s rate-limited (%s), retry after %s", kind, exc.code, retry)
        else:
            try:
                detail = exc.read().decode("utf-8", "replace")[:200]
            except Exception:  # noqa: BLE001
                detail = ""
            _set_error(f"Pollinations HTTP {exc.code}: {detail}")
            log.warning("Pollinations %s -> HTTP %s: %s", kind, exc.code, detail)
        return None
    except Exception as exc:  # noqa: BLE001 - never raise
        _set_error(f"Pollinations call failed: {exc}")
        log.warning("Pollinations %s failed: %s", kind, exc)
        return None
    if magic not in data[:32]:
        _set_error("Pollinations returned something that is not media")
        log.warning("Pollinations %s: bad magic bytes (%d bytes)", kind, len(data))
        return None
    log.info("Pollinations %s ok: %d bytes", kind, len(data))
    return data


def pollinations_generate_image(prompt: str, width: int = 768,
                                height: int = 768) -> bytes | None:
    """Free image generation via Pollinations (no key, no signup).

    Returns JPEG bytes or None. The Classic API caps images at 768x768
    and one request at a time (~45 s apart per IP); a random seed makes
    each call a fresh image instead of the cached one for the prompt.
    Free images carry a small Pollinations logo in the corner. On a
    402 rate limit — or a 503 service-unavailable when the Classic API
    is at capacity — this waits out the Retry-After delay (header, else
    the "Retry after Ns" in the error body; capped at 60 s) and retries
    once — a transient limit must never fall through
    to Gemini and surface as a billing error. Never raises.
    """
    if not prompt or not prompt.strip():
        return None
    seed = uuid.uuid4().int % 1_000_000_000
    query = urllib.parse.urlencode(
        {"width": width, "height": height, "seed": seed, "nologo": "true"})
    url = (f"{POLLINATIONS_IMAGE_BASE}/"
           f"{urllib.parse.quote(prompt.strip(), safe='')}?{query}")
    data = _pollinations_get(url, TIMEOUT_SECONDS, b"\xff\xd8\xff", "image")
    if data is None and (last_error or "").lower().startswith("pollinations rate limit"):
        wait = last_retry_after or 45
        log.info("Pollinations image rate-limited — waiting %ss and retrying once", wait)
        _rate_limit_sleep(wait)
        data = _pollinations_get(url, TIMEOUT_SECONDS, b"\xff\xd8\xff", "image")
    return data


def pollinations_generate_video(prompt: str, api_key: str | None = None) -> bytes | None:
    """Video generation via Pollinations (needs a free API key).

    Returns MP4 bytes (720p, ~4-5 s) or None. Rendering takes ~30 s.
    The video endpoint used to answer anonymously, but as of 4 Dec 2026
    it requires a key: one anonymous video worked that evening, then
    every new prompt answered 401 "A valid API key is required".
    Key: free signup at enter.pollinations.ai (free Quest Pollen
    credits on signup); cheapest model wan-fast is ~$0.01/sec for a
    fixed 5 s clip, so ~$0.05 per video after the free credits
    (1 Pollen ≈ $1, pay as you go). Pass the key as POLLINATIONS_API_KEY
    in the environment, or as api_key. Never raises.
    """
    if not prompt or not prompt.strip():
        return None
    key = (api_key or os.environ.get("POLLINATIONS_API_KEY", "")).strip()
    query = urllib.parse.urlencode({"key": key}) if key else ""
    url = (f"{POLLINATIONS_VIDEO_BASE}/"
           f"{urllib.parse.quote(prompt.strip(), safe='')}")
    if query:
        url += "?" + query
    return _pollinations_get(url, POLLINATIONS_VIDEO_TIMEOUT, b"ftyp", "video")


def _agnes_json(method: str, url: str, api_key: str,
                payload: dict | None = None) -> dict | None:
    """One Agnes JSON request with Bearer auth; parsed dict or None."""
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url, data=data, method=method,
        headers={"Authorization": f"Bearer {api_key}",
                 "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            detail = exc.read().decode("utf-8", "replace")[:300]
        except Exception:  # noqa: BLE001
            detail = ""
        _set_error(f"Agnes HTTP {exc.code}: {detail}")
        log.warning("Agnes %s %s -> HTTP %s: %s", method, url, exc.code, detail)
        return None
    except Exception as exc:  # noqa: BLE001 - never raise
        _set_error(f"Agnes call failed: {exc}")
        log.warning("Agnes %s %s failed: %s", method, url, exc)
        return None


def _agnes_extract_video_url(payload) -> str | None:
    """Find the download URL in an Agnes poll response (shape varies)."""
    if isinstance(payload, dict):
        for key in ("video_url", "url", "video", "download_url", "result_url"):
            value = payload.get(key)
            if isinstance(value, str) and value.startswith("http"):
                return value
        for value in payload.values():
            found = _agnes_extract_video_url(value)
            if found:
                return found
    elif isinstance(payload, list):
        for item in payload:
            found = _agnes_extract_video_url(item)
            if found:
                return found
    return None


def _download_mp4(url: str, timeout: int = 120) -> bytes | None:
    """Download a video URL; MP4 bytes (ftyp magic) or None."""
    global last_error
    req = urllib.request.Request(url, method="GET",
                                 headers={"User-Agent": "OtherBot-bot/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                _set_error(f"Video download HTTP {resp.status}")
                log.warning("Video download -> HTTP %s", resp.status)
                return None
            data = resp.read()
    except Exception as exc:  # noqa: BLE001 - never raise
        _set_error(f"Video download failed: {exc}")
        log.warning("Video download failed: %s", exc)
        return None
    if b"ftyp" not in data[:32]:
        _set_error("Video download returned something that is not MP4")
        log.warning("Video download: bad magic bytes (%d bytes)", len(data))
        return None
    log.info("Video download ok: %d bytes", len(data))
    return data


def agnes_generate_video(prompt: str, api_key: str | None = None) -> bytes | None:
    """Video via Agnes AI's free tier (agnes-video-2.5-flash, $0).

    Returns MP4 bytes (~5 s) or None. Async: create the task, then poll
    every 10 s for up to 10 minutes (free tier is ~1 video request per
    minute and queues at peak times). Key from AGNES_API_KEY in the
    environment, or as api_key; model overridable with AGNES_VIDEO_MODEL.
    Free signup (no card): platform.agnes-ai.com. Never raises.
    """
    if not prompt or not prompt.strip():
        return None
    key = (api_key or os.environ.get("AGNES_API_KEY", "")).strip()
    if not key:
        _set_error("Agnes video needs a free API key — sign up free (no card) "
                      "at platform.agnes-ai.com, create an API key, and set AGNES_API_KEY")
        log.warning("Agnes video skipped: no API key")
        return None
    model = os.environ.get("AGNES_VIDEO_MODEL", AGNES_VIDEO_MODEL).strip() or AGNES_VIDEO_MODEL
    created = _agnes_json("POST", f"{AGNES_VIDEO_BASE}/v1/videos", key, {
        "model": model,
        "prompt": prompt.strip(),
        "height": 512,
        "width": 704,
        "num_frames": 121,
        "frame_rate": 24,
    })
    if created is None:
        return None
    video_id = created.get("video_id") or created.get("id")
    if not video_id:
        _set_error(f"Agnes video: no video_id in response ({str(created)[:200]})")
        log.warning("Agnes video: no video_id in %r", str(created)[:200])
        return None
    log.info("Agnes video task created: %s", video_id)
    deadline = time.time() + AGNES_VIDEO_TIMEOUT
    while time.time() < deadline:
        result = _agnes_json(
            "GET",
            f"{AGNES_VIDEO_BASE}/agnesapi?video_id={urllib.parse.quote(str(video_id), safe='')}",
            key)
        if result is None:
            return None
        status = str(result.get("status", "")).lower()
        if status in {"succeeded", "success", "completed", "done"}:
            url = _agnes_extract_video_url(result)
            if not url:
                _set_error("Agnes video finished but no download URL in "
                              f"response ({str(result)[:200]})")
                log.warning("Agnes video: finished, no URL in %r", str(result)[:200])
                return None
            return _download_mp4(url)
        if status in {"failed", "error", "cancelled"}:
            _set_error(f"Agnes video generation failed ({str(result)[:200]})")
            log.warning("Agnes video failed: %r", str(result)[:200])
            return None
        time.sleep(10)
    _set_error("Agnes video timed out waiting for the render")
    log.warning("Agnes video timed out (video_id=%s)", video_id)
    return None


def generate_video(prompt: str) -> bytes | None:
    """Generate a short video, free first: Agnes AI free tier, then
    Pollinations as the paid fallback (~$0.05/video once paid Pollen
    exists; today Pollinations video 402s on the Quest-only key).

    Returns MP4 bytes or None; sets last_video_provider ("agnes" or
    "pollinations") on success and last_error on failure. Never raises.
    """
    global last_video_provider
    last_video_provider = None
    if not prompt or not prompt.strip():
        return None
    agnes_key = os.environ.get("AGNES_API_KEY", "").strip()
    poll_key = os.environ.get("POLLINATIONS_API_KEY", "").strip()
    if not agnes_key and not poll_key:
        _set_error("Video needs a free API key — easiest is Agnes AI: sign up "
                      "free (no card) at platform.agnes-ai.com, create an API key, "
                      "and hand it to Muse to set AGNES_API_KEY. Pollinations is "
                      "the paid fallback (~$0.05/video).")
        log.warning("generate_video skipped: no video API key")
        return None
    if agnes_key:
        video = agnes_generate_video(prompt)
        if video:
            last_video_provider = "agnes"
            log.info("generate_video ok via Agnes: %d bytes", len(video))
            return video
        log.warning("Agnes video failed, falling back to Pollinations: %s", last_error)
    if poll_key:
        video = pollinations_generate_video(prompt)
        if video:
            last_video_provider = "pollinations"
            log.info("generate_video ok via Pollinations: %d bytes", len(video))
            return video
    return None
