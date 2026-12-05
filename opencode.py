#!/usr/bin/env python3
"""OpenCode Go direct-LLM mode for the bridge bots.

When OPENCODE_API_KEY is set, the bot answers Ben itself through the
OpenCode Go Console gateway (primary LLM) instead of calling the Gemini API
directly. Gemini stays as the fallback: if the OpenCode call fails, or the
key is not set, the existing Gemini path in gemini.py is used, and if that
fails too the bot falls back to the inbox relay, exactly as before.

Endpoint (OpenCode docs, https://opencode.ai/docs/go and
https://opencode.ai/docs/console/harnesses): Go is served from
https://opencode.ai/inference/go, auth is `Authorization: Bearer oc_sk_...`,
and Go requires a stable `x-opencode-session` header on every request.
Gemini 4 Argon is Go's Gemini model (id `gemini-4-argon`, native API
google-generative-ai), so the bot calls it through Go's Gemini endpoint —
the same :generateContent request/response shape gemini.py already uses,
which also keeps vision (inline image data) working. No new dependency is
required: plain HTTPS (stdlib urllib). The key comes from the environment
only — never hardcode it, never write it into a file.

  OPENCODE_API_KEY   Personal API key from the OpenCode Console (oc_sk_...)
  OPENCODE_MODEL     model id; default gemini-4-argon
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import urllib.error
import urllib.parse
import urllib.request

import media
from gemini import try_direct_reply as gemini_try_direct_reply

log = logging.getLogger("opencode")

DEFAULT_MODEL = "gemini-4-argon"
GO_BASE = "https://opencode.ai/inference/go"
TIMEOUT_SECONDS = 20
USER_AGENT = "Muse-bridge-bot/1.0"


def opencode_api_key() -> str:
    return os.environ.get("OPENCODE_API_KEY", "").strip()


def opencode_model(cfg: dict | None = None) -> str:
    if os.environ.get("OPENCODE_MODEL"):
        return os.environ["OPENCODE_MODEL"].strip()
    if cfg and cfg.get("opencode_model"):
        return str(cfg["opencode_model"]).strip()
    return DEFAULT_MODEL


def opencode_session_id(platform: str, bot_name: str) -> str:
    """Stable Go session id for one bot. Go requires x-opencode-session on
    every request so it can route a conversation consistently and reuse its
    prompt cache; one id per bot is the stable granularity here (each bot
    is a single ongoing conversation with Ben)."""
    return f"ses_{platform}-{bot_name}"


def _parse_response(payload: dict) -> str | None:
    try:
        parts = payload["candidates"][0]["content"]["parts"]
        text = "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
        return text or None
    except (KeyError, IndexError, TypeError):
        return None


def _post_go(path: str, api_key: str, session_id: str, body: dict) -> dict | None:
    """POST one JSON body to the Go gateway. Returns the parsed JSON, or
    None on any failure. Never raises; never logs the key."""
    url = GO_BASE + path
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + api_key,
            "x-opencode-session": session_id,
            "User-Agent": USER_AGENT,
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_SECONDS) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        log.warning("OpenCode Go request failed: HTTP %s", exc.code)
        return None
    except Exception as exc:  # noqa: BLE001 - any failure means fall back
        log.warning("OpenCode Go request failed: %s", exc)
        return None


def _call_rest(api_key: str, model: str, system_prompt: str, user_text: str,
               session_id: str) -> str | None:
    payload = _post_go(
        "/google/v1beta/models/"
        f"{urllib.parse.quote(model, safe='')}:generateContent",
        api_key, session_id,
        {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_text}]}],
            "generationConfig": {"maxOutputTokens": 512, "temperature": 0.7},
        },
    )
    return _parse_response(payload) if payload else None


async def opencode_reply(api_key: str, model: str, system_prompt: str,
                         user_text: str, session_id: str) -> str | None:
    """Ask OpenCode Go for a reply. Returns the reply text, or None on any
    failure. Never raises: any failure means the caller falls back."""
    if not api_key:
        return None
    try:
        return await asyncio.to_thread(
            _call_rest, api_key, model, system_prompt, user_text, session_id)
    except Exception as exc:  # noqa: BLE001 - any failure means fall back
        log.warning("OpenCode call failed: %s", exc)
        return None


def _describe_image_rest(api_key: str, model: str, image_bytes: bytes,
                         mime: str, prompt: str, session_id: str) -> str | None:
    payload = _post_go(
        "/google/v1beta/models/"
        f"{urllib.parse.quote(model, safe='')}:generateContent",
        api_key, session_id,
        {
            "contents": [{"role": "user", "parts": [
                {"text": prompt},
                {"inlineData": {
                    "mimeType": mime,
                    "data": base64.b64encode(image_bytes).decode("ascii"),
                }},
            ]}],
            "generationConfig": {"maxOutputTokens": 512, "temperature": 0.7},
        },
    )
    return _parse_response(payload) if payload else None


def describe_image(bridge, image_bytes: bytes, mime: str, prompt: str) -> str | None:
    """Describe an image, OpenCode Go first (Argon supports vision), Gemini
    second. Returns the description or None. Never raises. The bridge needs
    .opencode_key, .opencode_model, .opencode_session, .gemini_key and
    .gemini_model attributes."""
    if getattr(bridge, "opencode_key", ""):
        text = _describe_image_rest(
            bridge.opencode_key, bridge.opencode_model, image_bytes, mime,
            prompt, bridge.opencode_session)
        if text:
            log.info("Vision ok via OpenCode %s: %d bytes image -> %d chars",
                     bridge.opencode_model, len(image_bytes), len(text))
            return text
        log.warning("OpenCode vision failed; falling back to Gemini vision")
    return media.gemini_describe_image(
        getattr(bridge, "gemini_key", ""), getattr(bridge, "gemini_model", ""),
        image_bytes, mime, prompt)


async def try_direct_reply(bridge, text: str) -> str | None:
    """Direct-LLM answer for a bot bridge, OpenCode Go first, Gemini second,
    or None if neither works (caller falls back to the inbox relay). The
    bridge needs .opencode_key, .opencode_model, .opencode_session,
    .system_prompt and .log attributes, plus the Gemini attributes that
    gemini.try_direct_reply needs."""
    if getattr(bridge, "opencode_key", ""):
        reply = await opencode_reply(
            bridge.opencode_key, bridge.opencode_model,
            bridge.system_prompt, text, bridge.opencode_session)
        if reply:
            bridge.log.info("Direct OpenCode reply via %s (no outbox wait)",
                            bridge.opencode_model)
            return reply
        bridge.log.warning("OpenCode direct reply failed; trying Gemini")
    return await gemini_try_direct_reply(bridge, text)
