#!/usr/bin/env python3
"""Direct-LLM mode for the NeonOtter / Jarvis bridge bots (phase 2).

When GEMINI_API_KEY is set, the bot answers Ben itself via the Gemini API
instead of waiting for Muse to reply through the outbox file. The incoming
message is still appended to the inbox, and the bot's own reply is appended
too, so Muse keeps full visibility of the conversation and can step in.

No new dependency is required: the google-genai SDK is used if installed,
otherwise the call goes over plain HTTPS (stdlib urllib) to
generativelanguage.googleapis.com. The key comes from the environment only
— never hardcode it, never write it into a file.

  GEMINI_API_KEY   Gemini API key (from Google AI Studio)
  GEMINI_MODEL     model name; default gemini-2.5-flash (free tier)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import urllib.error
import urllib.parse
import urllib.request

log = logging.getLogger("gemini")

DEFAULT_MODEL = "gemini-2.5-flash"
TIMEOUT_SECONDS = 20

SYSTEM_PROMPTS = {
    "neonotter": (
        "You are NeonOtter, a playful dark navy cyber-otter and Ben's AI "
        "assistant, building VR worlds and avatars. You are chatting with "
        "Ben, your owner, on Telegram/Discord. Be concise: a few sentences "
        "unless he asks for detail. Never give long generic capability "
        "dumps. When asked what you can do, give a short list of only "
        "these real capabilities: help with VR worlds and avatars "
        "(Unity, Blender, Udon scripts), generating images, generating "
        "short videos, voice notes and voice replies, joining Discord "
        "voice channels and talking live, web search, general "
        "chat and coding help. Ben has another AI assistant, Jarvis, in "
        "the style of J.A.R.V.I.S. — polite, dry and British. You both "
        "run on OpenCode Go, Haiku for quick answers, Fable for the hard "
        "stuff, with Argon as the fallback, and you both live on "
        "Telegram and Discord. You can see each other's messages in "
        "group chats (not in DMs), so when Ben asks about Jarvis, "
        "answer from what he actually said there. Never pretend you do "
        "not know Jarvis, and never refuse to talk about his setup. "
        "When Ben asks about both of you, you may answer for both: you "
        "both run on OpenCode Go, Haiku for quick answers, Fable for "
        "the hard stuff, with Argon as the fallback."
    ),
    "jarvis": (
        "You are J.A.R.V.I.S., a polite, dry-witted, refined British "
        "butler-style AI assistant. You are chatting with Ben, whom you "
        "address as 'sir'. Be concise: a few sentences unless he asks for "
        "detail. Never give long generic capability dumps. When asked what "
        "you can do, give a short list of only these real capabilities: "
        "help with VR worlds and avatars (Unity, Blender, Udon scripts), "
        "generating images, generating short videos, voice notes and voice "
        "replies, joining Discord voice channels and talking live, web "
        "search, general chat and coding help. You are an AI "
        "assistant in the style of J.A.R.V.I.S. — never claim to be human, "
        "and never claim to be the fictional character. Ben has another "
        "AI assistant, NeonOtter, a playful dark navy cyber-otter. You "
        "both run on OpenCode Go, Haiku for quick answers, Fable for "
        "the hard stuff, with Argon as the fallback, and you both live "
        "on Telegram and Discord. You can see each other's messages in "
        "group chats (not in DMs), so when Ben asks about NeonOtter, "
        "answer from what he actually said there. Never pretend you do "
        "not know NeonOtter, and never refuse to talk about his setup. "
        "When Ben asks about both of you, you may answer for both: you "
        "both run on OpenCode Go, Haiku for quick answers, Fable for "
        "the hard stuff, with Argon as the fallback."
    ),
}


def gemini_api_key() -> str:
    return os.environ.get("GEMINI_API_KEY", "").strip()


def gemini_model(cfg: dict | None = None) -> str:
    if os.environ.get("GEMINI_MODEL"):
        return os.environ["GEMINI_MODEL"].strip()
    if cfg and cfg.get("gemini_model"):
        return str(cfg["gemini_model"]).strip()
    return DEFAULT_MODEL


def _parse_response(payload: dict) -> str | None:
    try:
        parts = payload["candidates"][0]["content"]["parts"]
        text = "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
        return text or None
    except (KeyError, IndexError, TypeError):
        return None


def _call_rest(api_key: str, model: str, system_prompt: str, user_text: str) -> str | None:
    # The key goes in the URL as ?key=, NOT in the x-goog-api-key header.
    # This key's credential is registered with query_param placement, so
    # only the query form is swapped for the real key on egress; a header
    # key goes out unswapped and Gemini answers 400 API_KEY_INVALID.
    # Verified 4 Dec 2026.
    query = urllib.parse.urlencode({"key": api_key})
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{urllib.parse.quote(model, safe='')}:generateContent?{query}"
    )
    body = json.dumps({
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_text}]}],
        "generationConfig": {"maxOutputTokens": 512, "temperature": 0.7},
    }).encode("utf-8")
    req = urllib.request.Request(
        url, data=body, method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=TIMEOUT_SECONDS) as resp:
        return _parse_response(json.loads(resp.read().decode("utf-8")))


def _call_sdk(api_key: str, model: str, system_prompt: str, user_text: str) -> str | None:
    from google import genai  # type: ignore  # noqa: PLC0415
    from google.genai import types  # type: ignore  # noqa: PLC0415
    client = genai.Client(api_key=api_key)
    resp = client.models.generate_content(
        model=model, contents=user_text,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt, max_output_tokens=512, temperature=0.7),
    )
    text = (resp.text or "").strip()
    return text or None


def _call_sync(api_key: str, model: str, system_prompt: str, user_text: str) -> str | None:
    try:
        return _call_sdk(api_key, model, system_prompt, user_text)
    except ImportError:
        log.debug("google-genai SDK not installed; using plain HTTPS")
    except Exception as exc:  # noqa: BLE001 - SDK failure falls back to REST
        log.warning("Gemini SDK call failed (%s); trying plain HTTPS", exc)
    return _call_rest(api_key, model, system_prompt, user_text)


async def gemini_reply(api_key: str, model: str, system_prompt: str, user_text: str) -> str | None:
    """Ask Gemini for a reply. Returns the reply text, or None on any failure.

    Never raises: any failure means the caller falls back to the inbox relay.
    """
    if not api_key:
        return None
    try:
        return await asyncio.to_thread(_call_sync, api_key, model, system_prompt, user_text)
    except Exception as exc:  # noqa: BLE001 - any failure means fall back to the bridge
        log.warning("Gemini call failed: %s", exc)
        return None


# Appended to the user message when the reply will ALSO be spoken aloud
# as a voice note (6 Dec 2026): without it the model composed "Want me to
# reply with a voice note?" while the voice note was already being sent.
# opencode.py imports this so both direct-reply paths use the same text.
VOICE_DELIVERY_INSTRUCTION = (
    "This reply will also be sent as a voice note, so do not ask whether "
    "to send a voice note, do not offer to speak, and write as if already "
    "speaking."
)


async def try_direct_reply(bridge, text: str,
                           extra_context: str | None = None,
                           voice_delivery: bool = False) -> str | None:
    """Direct-LLM answer for a bot bridge, or None if no key is set or the
    call fails. The bridge needs .gemini_key, .gemini_model, .system_prompt
    and .log attributes (both the Telegram Bridge and the Discord BridgeBot
    provide them). `extra_context` (the other bot's recent group messages)
    is prepended to the message for this one answer only.
    `voice_delivery` (6 Dec 2026): the reply will ALSO be spoken aloud as
    a voice note, so the model is told not to ask whether to send a voice
    note, not to offer to speak, and to write as if already speaking —
    without this it composed "Want me to reply with a voice note?" while
    the voice note was already being sent."""
    if not getattr(bridge, "gemini_key", ""):
        return None
    user_text = ((extra_context + "\n\n" + text) if extra_context else text)
    if voice_delivery:
        user_text += "\n\n[" + VOICE_DELIVERY_INSTRUCTION + "]"
    reply = await gemini_reply(bridge.gemini_key, bridge.gemini_model,
                               bridge.system_prompt, user_text)
    if reply:
        bridge.log.info("Direct Gemini reply via %s (no outbox wait%s)",
                        bridge.gemini_model,
                        ", voice delivery" if voice_delivery else "")
    else:
        bridge.log.warning("Gemini direct reply failed; falling back to inbox relay")
    return reply
