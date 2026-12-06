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
Pay-as-you-go is served from a DIFFERENT base URL,
https://opencode.ai/inference, with the same key (billing is
workspace-level Console credits) — "Pay-as-you-go and Go are served
from different base URLs. Use the one that matches your plan." The
Harnesses doc lists the API paths: Anthropic Messages
/anthropic/v1/messages, Gemini /google/v1beta/models/<model>:generateContent.
Gemini 4 Argon is Go's Gemini model (id `gemini-4-argon`, native API
google-generative-ai), so the bot calls it through Go's Gemini endpoint —
the same :generateContent request/response shape gemini.py already uses,
which also keeps vision (inline image data) working. Claude models use
their native Anthropic endpoint instead: Go's models endpoint lists
claude-haiku-5-5 with api.messages.base_url
https://opencode.ai/inference/go/anthropic/v1 and recommended_api
"messages", so Haiku goes to /anthropic/v1/messages on Go with the
Anthropic Messages shape (no temperature: the models endpoint lists
temperature:false for Haiku). Fable 5.2 (claude-fable-5-2) is NOT on Go,
so it goes to the pay-as-you-go Anthropic endpoint,
https://opencode.ai/inference/anthropic/v1/messages, with the same
shape and key. No new dependency is required: plain HTTPS (stdlib
urllib). The key comes from the environment only — never hardcode it,
never write it into a file.

  OPENCODE_API_KEY     Personal API key from the OpenCode Console (oc_sk_...)
  OPENCODE_MODEL       model id; default gemini-4-argon
  OPENCODE_STRONG_MODEL  strong-tier model id; default claude-fable-5-2
                       (OPENCODE_MODEL is honoured as a fallback for it)

Model routing (see routing.py, orchestrator.py): the direct reply
picks a model per message — Claude Haiku 5.5 for short plain chat,
Fable 5.2 (or OPENCODE_STRONG_MODEL) for long, code-heavy or complex
messages — unless the caller forces one with /model. When a Fable call
fails because there are no Console credits (402/403/entitlement), the
reply falls back to Argon via Go for that message (once, never a
loop), then to Gemini, then to the inbox relay; a brief one-line note
is appended to the reply in that case (throttled to once per hour per
bot, see routing.should_send_fable_note). An explicit /model fable
uses strict mode: no fallback — if Fable is unavailable the caller
says so instead of answering with another model.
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
from gemini import VOICE_DELIVERY_INSTRUCTION
from gemini import try_direct_reply as gemini_try_direct_reply
from routing import (ARGON_MODEL, PAYGO_ONLY_MODELS, fable_note_for,
                     model_tag, route_model, should_send_fable_note)

log = logging.getLogger("opencode")

DEFAULT_MODEL = "gemini-4-argon"
GO_BASE = "https://opencode.ai/inference/go"
PAYGO_BASE = "https://opencode.ai/inference"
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


def _post_go(path: str, api_key: str, session_id: str, body: dict,
             extra_headers: dict | None = None,
             base: str = GO_BASE) -> tuple[dict | None, dict | None]:
    """POST one JSON body to an OpenCode base URL (Go by default, the
    pay-as-you-go base for pay-as-you-go-only models). Returns
    (parsed JSON, None) on success or (None, error) on failure, where
    error is {"status": HTTP status or None, "body": response body}.
    Never raises; never logs the key."""
    url = base + path
    data = json.dumps(body).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": "Bearer " + api_key,
        "x-opencode-session": session_id,
        "User-Agent": USER_AGENT,
    }
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(
        url, data=data, method="POST",
        headers=headers,
    )
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_SECONDS) as resp:
            return json.loads(resp.read().decode("utf-8")), None
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read().decode("utf-8", "replace")
        except Exception:  # noqa: BLE001 - best effort only
            body = ""
        log.warning("OpenCode request failed: HTTP %s", exc.code)
        return None, {"status": exc.code, "body": body}
    except Exception as exc:  # noqa: BLE001 - any failure means fall back
        log.warning("OpenCode request failed: %s", exc)
        return None, {"status": None, "body": str(exc)}


def _classify_error(error: dict | None) -> str:
    """Classify a failed OpenCode call: "no_credits" when the failure
    is a 402 (payment required) or a 403 (not entitled — no Console
    credits on the pay-as-you-go path, no Go subscription on the Go
    path); anything else (timeout, 5xx, network) is "transient"."""
    if not error:
        return "transient"
    status = error.get("status")
    if status in (402, 403):
        return "no_credits"
    return "transient"


def _parse_anthropic_response(payload: dict) -> str | None:
    try:
        parts = payload["content"]
        text = "".join(p.get("text", "") for p in parts
                       if isinstance(p, dict) and p.get("type") == "text").strip()
        return text or None
    except (KeyError, TypeError):
        return None


def _call_anthropic_rest(api_key: str, model: str, system_prompt: str,
                         user_text: str, session_id: str,
                         base: str = GO_BASE) -> tuple[str | None, dict | None]:
    """Claude models use the Anthropic Messages API
    (/anthropic/v1/messages) — on Go for Haiku, on the pay-as-you-go
    base for Fable. No temperature: Go's models endpoint lists
    temperature:false for claude-haiku-5-5. Returns (reply, error)."""
    payload, error = _post_go(
        "/anthropic/v1/messages",
        api_key, session_id,
        {
            "model": model,
            "max_tokens": 512,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_text}],
        },
        extra_headers={"anthropic-version": "2023-06-01"},
        base=base,
    )
    if payload is None:
        return None, error
    return _parse_anthropic_response(payload), None


def _call_rest(api_key: str, model: str, system_prompt: str, user_text: str,
               session_id: str) -> tuple[str | None, dict | None]:
    """Gemini models on Go use the Google :generateContent endpoint.
    Returns (reply, error)."""
    payload, error = _post_go(
        "/google/v1beta/models/"
        f"{urllib.parse.quote(model, safe='')}:generateContent",
        api_key, session_id,
        {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_text}]}],
            "generationConfig": {"maxOutputTokens": 512, "temperature": 0.7},
        },
    )
    if payload is None:
        return None, error
    return _parse_response(payload), None


async def _attempt_model(api_key: str, model: str, system_prompt: str,
                         user_text: str, session_id: str
                         ) -> tuple[str | None, str, str | None]:
    """One attempt at one model. Returns (reply, err_kind,
    actual_model): err_kind is "no_credits" or "transient" when the
    call failed (reply None), "" on success; actual_model is the model
    that produced the reply (None on failure). Dispatch: pay-as-you-go
    only models (Fable) go to the pay-as-you-go Anthropic endpoint;
    other Claude models go to Go's Anthropic endpoint; everything else
    (Gemini and friends) goes to Go's Google endpoint."""
    if model in PAYGO_ONLY_MODELS:
        reply, error = await asyncio.to_thread(
            _call_anthropic_rest, api_key, model, system_prompt,
            user_text, session_id, PAYGO_BASE)
    elif model.startswith("claude-"):
        reply, error = await asyncio.to_thread(
            _call_anthropic_rest, api_key, model, system_prompt,
            user_text, session_id)
    else:
        reply, error = await asyncio.to_thread(
            _call_rest, api_key, model, system_prompt, user_text,
            session_id)
    if reply:
        return reply, "", model
    return None, _classify_error(error), None


async def opencode_chat(api_key: str, model: str, system_prompt: str,
                        user_text: str, session_id: str,
                        strict: bool = False
                        ) -> tuple[str | None, str | None, str | None]:
    """Ask OpenCode for a reply, with the Fable fallback. Returns
    (reply, fallback_flag, actual_model). When the chosen model is a
    pay-as-you-go-only model (Fable) and its call fails, the same
    message is retried ONCE with Argon via Go (never a loop); if that
    succeeds, fallback_flag is "no_credits" when the Fable failure was
    a credits/entitlement error, else None. `strict` disables the
    fallback entirely (explicit /model fable: if Fable is unavailable
    the caller says so instead of answering with another model).
    actual_model is the model that produced the reply (Argon after a
    fallback). Never raises."""
    if not api_key:
        return None, None, None
    try:
        reply, err, actual = await _attempt_model(
            api_key, model, system_prompt, user_text, session_id)
        if reply:
            return reply, None, actual
        if model in PAYGO_ONLY_MODELS and not strict:
            log.warning("Fable call failed (%s); falling back to Argon "
                        "via Go once", err)
            reply, _err2, actual = await _attempt_model(
                api_key, ARGON_MODEL, system_prompt, user_text,
                session_id)
            if reply:
                return reply, ("no_credits" if err == "no_credits"
                               else None), actual
        return None, None, None
    except Exception as exc:  # noqa: BLE001 - any failure means fall back
        log.warning("OpenCode call failed: %s", exc)
        return None, None, None


async def opencode_reply(api_key: str, model: str, system_prompt: str,
                         user_text: str, session_id: str) -> str | None:
    """Ask OpenCode for a reply (single attempt, no Fable fallback —
    for the triage call, which defaults to the strong model on failure
    instead). Returns the reply text, or None on any failure. Never
    raises. Claude models go through the Anthropic endpoint (Go for
    Haiku, pay-as-you-go for Fable); everything else (Gemini and
    friends) through Go's Google endpoint."""
    if not api_key:
        return None
    reply, _flag, _actual = await opencode_chat(
        api_key, model, system_prompt, user_text, session_id)
    return reply


def _describe_image_rest(api_key: str, model: str, image_bytes: bytes,
                         mime: str, prompt: str, session_id: str) -> str | None:
    payload, _error = _post_go(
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


async def try_direct_reply(bridge, text: str, model: str | None = None,
                           strict: bool = False,
                           annotate: bool = True,
                           suffix: str | None = None,
                           extra_context: str | None = None,
                           voice_delivery: bool = False) -> str | None:
    """Direct-LLM answer for a bot bridge, OpenCode first (Haiku/Fable/
    Argon per the orchestrator or a /model override), Gemini second, or
    None if neither works (caller falls back to the inbox relay). The
    bridge needs .opencode_key, .opencode_model, .opencode_session,
    .system_prompt and .log attributes, plus the Gemini attributes that
    gemini.try_direct_reply needs. `model` forces one model for this
    message (the /model command); without it the router picks per
    message (routing.route_model): Haiku for short plain chat, the
    strong model (OPENCODE_STRONG_MODEL, default claude-fable-5-2) for
    long, code-heavy or complex messages. `strict` disables the Fable
    -> Argon fallback (explicit /model fable). `suffix` is appended to
    the reply before the annotations (search results go here, so the
    model tag stays the last line). `extra_context` (the other bot's
    recent group messages, from botchat.peer_context_text) is prepended
    to the user's message for this one answer only — it never changes
    routing (route_model still sees the raw text) and it never reaches
    a DM answer. When `annotate` is True (text replies only — voice
    replies pass False so nothing is spoken or shown in the /voice
    output), two one-line annotations may be appended: the Fable
    no-credits note when the reply fell back from Fable to Argon for
    missing Console credits (throttled to once per hour per bot), and
    the model tag naming the model that actually produced the answer
    (Haiku/Fable; Argon carries no tag). `voice_delivery` (6 Dec 2026):
    the reply will ALSO be spoken aloud as a voice note — the instruction
    is appended to the user message (and passed to the Gemini fallback)
    so the model does not ask whether to send a voice note, does not
    offer to speak, and writes as if already speaking."""
    if getattr(bridge, "opencode_key", ""):
        chosen = model or route_model(text)
        user_text = ((extra_context + "\n\n" + text) if extra_context
                     else text)
        if voice_delivery:
            user_text += "\n\n[" + VOICE_DELIVERY_INSTRUCTION + "]"
        reply, flag, actual = await opencode_chat(
            bridge.opencode_key, chosen,
            bridge.system_prompt, user_text, bridge.opencode_session,
            strict=strict)
        if reply:
            bridge.log.info("Direct OpenCode reply via %s (no outbox wait%s)",
                            actual or chosen,
                            ", voice delivery" if voice_delivery else "")
            if suffix:
                reply += suffix
            if annotate:
                if flag == "no_credits" and should_send_fable_note(bridge):
                    reply += "\n" + fable_note_for(bridge)
                tag = model_tag(actual)
                if tag:
                    reply += "\n" + tag
            return reply
        bridge.log.warning("OpenCode direct reply failed; trying Gemini")
    reply = await gemini_try_direct_reply(
        bridge, ((extra_context + "\n\n" + text) if extra_context else text),
        voice_delivery=voice_delivery)
    if reply is not None and suffix:
        reply += suffix
    return reply
