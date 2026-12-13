#!/usr/bin/env python3
"""Client-tool backend for the Jarvis page voice widget (9 Dec 2026).

The ElevenLabs ConvAI widget on the Jarvis status page talks browser ->
ElevenLabs directly and never touches the VM, but the Jarvis agent
defines three client-type tools (`web_search`,
`delegate_to_orchestration`, `chat`)
whose only implementation lived in the Discord bridge on the VM
(`convai_bridge.py` CLIENT_TOOL_HANDLERS). The page's `voice.js`
registers client-tool handlers that call THIS service, so the same
tools work in the browser widget.

  POST /api/convai-tool  {"tool", "token", "params"} -> tool result
  GET  /api/convai-tool?job=<id>  (token in Authorization: Bearer or
                                   X-Voice-Token header) -> job status

Tools (anything else is rejected):
  web_search {query} — live search via discord-bot/search.py (Tavily
    key from tokens.env), formatted exactly like the bridge's
    _handle_web_search_tool so the agent hears the same wording.
  delegate_to_orchestration {question, confirmed} — starts a background
    job running the same orchestration as the bridge's
    _delegate_orchestrate (orchestrator.orchestrate -> fan-out or direct
    answer via opencode_chat, Jarvis OpenCode key + Jarvis system
    prompt, stable web session id) and returns {job_id, ack} at once.
    The job is polled with GET; jobs expire after 10 minutes.
  chat {message, confirmed, force_direct} — text chat with Jarvis
    on the page, same orchestration as the Discord text bot:
    orchestrate -> fan-out / confirm / direct answer, with live
    web search for questions that need it and image/video
    generation for media routes (image -> Pollinations, video ->
    Agnes then Pollinations). A media result is returned as data
    URIs in the job's "media" array ([{kind, data}]); a failed
    video returns a plain-language no-key message when no video
    key exists. One running job per token, same limits as the
    delegate path; chat jobs may run up to 600 s.

Auth (required — this must not become an open proxy for Tavily credits
or the OpenCode allowance): the caller's voice unlock token is verified
server-side against the Vercel voice-auth `check` action before any
work runs. Per-user login tokens from the preview site
(base64url("<userId>:<expiryMs>.<hmacHex>")) are validated instead
against the Vercel user-auth `check` action — the VM never sees the
HMAC secret and never verifies the HMAC itself — and are then
role-checked per tool (textAI for `chat`, voiceAI for the voice
tools). Two separate permissions gate delegation/orchestration:
`orchestration` (may this account orchestrate at all) and
`museIntegration` (may orchestration use Muse). Matrix:
delegate_to_orchestration needs voiceAI AND orchestration (403
`orchestration-not-allowed` without it, whatever museIntegration
says); orchestration on + Muse on allows the Muse relay route,
orchestration on + Muse off runs Gemini/OpenCode orchestration
only and never relays; chat with orchestration off answers
direct from a cloud model. Voice unlock tokens and admin users
keep full access; a missing permission is false for non-admin
user tokens (fail closed). The client's `muse_integration` /
`orchestration` params are hints only and are never trusted —
enforcement reads permissions from the user-auth check. Per-token rate limiting: max 30 tool calls/hour, max 300
job polls/hour. Tokens are never logged (only a sha256 prefix) and
never appear in a URL query string.

Stdlib only, same pattern as the neighbouring status_api.py: small
ThreadingHTTPServer on 127.0.0.1, behind the nginx
`location /api/convai-tool` proxy in whatsapp.benjob.me. Failures are
plain-language strings, never tracebacks and never guessed answers.

Voice/Text limits: a role may cap Voice AI (minutes per day and
per call, expiry date) and Text AI (chat messages per day, expiry
date); null means unlimited (the default, and always for admin /
the shared voice unlock). Limits arrive in the user-auth check
(`user.limits`); usage is counted per user per Europe/Paris day
in a small JSON store beside this file and enforced here: chat
messages count when a new chat job starts (confirmation
continuations do not), voice minutes are metered by the page's
voice_session_start / heartbeat / end calls (the ElevenLabs
session itself is browser-direct, so the page ends the call when
this service says the cap is hit). Refusals name the limit and
when it resets.

Env overrides (tests only; production uses the defaults):
  CONVAI_TOOL_BOT_DIR, CONVAI_TOOL_TOKENS_ENV, CONVAI_TOOL_INBOX,
  CONVAI_TOOL_VOICE_AUTH_URL, CONVAI_TOOL_USER_AUTH_URL,
  CONVAI_TOOL_PORT, CONVAI_TOOL_USAGE_PATH
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import os
import secrets
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timezone
try:
    from zoneinfo import ZoneInfo
except Exception:  # pragma: no cover
    ZoneInfo = None
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

log = logging.getLogger("convai_tool")

HOST = "127.0.0.1"
PORT = int(os.environ.get("CONVAI_TOOL_PORT", "8082"))
BOT_DIR = Path(os.environ.get(
    "CONVAI_TOOL_BOT_DIR", "/home/hatch/workspace/discord-bot"))
TOKENS_ENV = Path(os.environ.get(
    "CONVAI_TOOL_TOKENS_ENV", "/home/hatch/.config/bot-env/tokens.env"))
INBOX_PATH = Path(os.environ.get(
    "CONVAI_TOOL_INBOX", str(BOT_DIR / "inbox-jarvis.md")))
VOICE_AUTH_URL = os.environ.get(
    "CONVAI_TOOL_VOICE_AUTH_URL",
    "https://jarvis-status-dusky.vercel.app/api/voice-auth")
# Per-user login tokens are validated here, never by HMAC on the VM
# (the secret lives in the Vercel Blob users.json). The check must go
# to the PREVIEW deployment: user accounts exist only there, and the
# main site has no /api/user-auth at all (404), which made every
# preview chat/voice call fail as "unlock expired".
USER_AUTH_URL = os.environ.get(
    "CONVAI_TOOL_USER_AUTH_URL",
    "https://preview.jarvis.benjob.me/api/user-auth")
# The pages that may call this service from a browser (CORS
# allowlist): the Vercel URL and the custom domain. Any other origin
# gets no CORS headers, so the browser blocks the response.
ALLOWED_ORIGINS = frozenset({
    "https://jarvis-status-dusky.vercel.app",
    "https://jarvis.benjob.me",
    # Preview (per-user login) talks to the same tool endpoint;
    # without this the browser blocks chat/voice fetches (CORS)
    # before they ever reach this service.
    "https://preview.jarvis.benjob.me",
})

TOOLS = ("web_search", "delegate_to_orchestration", "chat",
         "voice_session_start", "voice_session_heartbeat",
         "voice_session_end")
RATE_LIMIT_MAX_CALLS = 30          # tool calls per token per hour
RATE_LIMIT_MAX_POLLS = 300         # job polls per token per hour
RATE_WINDOW_SECONDS = 3600
JOB_TTL_SECONDS = 600              # jobs expire after 10 minutes
DELEGATE_TIMEOUT_SECONDS = 300     # a delegate job never runs longer
TOKEN_CHECK_CACHE_SECONDS = 300    # verified tokens re-checked at most
                                   # every 5 minutes
USER_TOKEN_CHECK_CACHE_SECONDS = 300  # verified user tokens, same
USER_TOKEN_FAIL_CACHE_SECONDS = 30    # failed user checks, at most
USAGE_PATH = Path(os.environ.get(
    "CONVAI_TOOL_USAGE_PATH",
    str(Path(__file__).resolve().parent / "usage.json")))
PARIS_TZ = ZoneInfo("Europe/Paris") if ZoneInfo else timezone.utc
VOICE_SESSION_STALE_SECONDS = 90  # no heartbeat -> call assumed over

# --- web_search wording: kept identical to the bridge's
# _handle_web_search_tool (convai_bridge.py) so the agent hears the
# same thing in the browser widget as in Discord voice.
SEARCH_UNAVAILABLE = (
    "Web search is not available right now — say so plainly "
    "instead of guessing, and offer to pass the question to "
    "the text side.")
SEARCH_FAILED = (
    "Web search failed just now — say so plainly instead of "
    "guessing, and offer to pass the question to the text side.")

# --- delegate_to_orchestration wording: the bridge's ack, adapted
# for the page. The widget cannot be sent a message later, so a slow
# result lands as page text, not speech — the ack says so.
def _delegate_ack(address_name: str | None) -> str:
    who = address_name or "the user"
    return ("The deeper research is running in the background now — "
            f"tell {who}, briefly, that you are looking into it "
            "properly and that the answer will appear on this page "
            "shortly. Do not answer the question yourself yet.")


def _delegate_busy(address_name: str | None) -> str:
    who = address_name or "the user"
    return ("A research task is already running — tell "
            f"{who}, briefly, that you are still working on the "
            "first one and will come back to it, and that you will "
            "take this new question after that.")
DELEGATE_WEB_FALLBACK = (
    "I'm looking into that properly — the answer will appear "
    "on this page shortly.")

# --- chat tool wording (text chat on the page; the ack is shown in
# the chat UI as the "thinking" state, not spoken).
CHAT_ACK = "On it — the reply will appear here shortly."
CHAT_BUSY = ("A reply is already being worked on — wait for it to "
             "land, then send the next message.")
CHAT_TIMEOUT_SECONDS = 600  # a chat job never runs longer (Agnes video)


def _load_tokens_env() -> None:
    """Load TAVILY_API_KEY / OPENCODE_API_KEY from tokens.env into
    os.environ (only when not already set). Logs key names only,
    never values."""
    try:
        lines = TOKENS_ENV.read_text(encoding="utf-8").splitlines()
    except Exception as exc:  # noqa: BLE001 - missing file = no keys
        log.warning("tokens.env unreadable (%s): %s", TOKENS_ENV, exc)
        return
    loaded = []
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("\"'")
        if key in ("TAVILY_API_KEY", "OPENCODE_API_KEY") and value:
            os.environ.setdefault(key, value)
            loaded.append(key)
    log.info("tokens.env: %s",
             ", ".join(f"{k}={'set' if os.environ.get(k) else 'MISSING'}"
                       for k in ("TAVILY_API_KEY", "OPENCODE_API_KEY")))


sys.path.insert(0, str(BOT_DIR))
try:
    import search as _search
except Exception as exc:  # noqa: BLE001 - web_search degrades honestly
    _search = None
    log.warning("search module unavailable: %s", exc)


# --- token verification -------------------------------------------------

_token_check_cache: dict[str, float] = {}
_token_check_lock = threading.Lock()


def _token_fingerprint(token: str) -> str:
    """sha256 of the token: the only form of it ever logged or used
    as a rate-limit / job key. The token itself is never stored."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _verify_token_remote(token: str) -> bool:
    """Ask the Vercel voice-auth `check` action whether this unlock
    token is still valid. Any failure (network, non-200, unparsable)
    is False — fail closed. Never raises."""
    body = json.dumps({"action": "check", "token": token}).encode("utf-8")
    req = urllib.request.Request(
        VOICE_AUTH_URL, data=body, method="POST",
        headers={"Content-Type": "application/json",
                 "User-Agent": "convai-tool-api/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            if resp.status != 200:
                log.warning("voice-auth check -> HTTP %s", resp.status)
                return False
            data = json.loads(resp.read().decode("utf-8", "replace"))
            return bool(isinstance(data, dict) and data.get("ok"))
    except Exception as exc:  # noqa: BLE001 - any failure is "invalid"
        log.warning("voice-auth check failed: %s", exc)
        return False


def verify_token(token: str) -> bool:
    """Cached wrapper around _verify_token_remote: a token verified
    within the last 5 minutes is not re-checked."""
    if not token or not isinstance(token, str):
        return False
    fp = _token_fingerprint(token)
    now = time.monotonic()
    with _token_check_lock:
        if _token_check_cache.get(fp, 0) > now:
            return True
    ok = _verify_token_remote(token)
    if ok:
        with _token_check_lock:
            _token_check_cache[fp] = now + TOKEN_CHECK_CACHE_SECONDS
    return ok


# --- per-user tokens (preview site login, 10 Dec 2026) ------------------
# A user token is base64url("<userId>:<expiryMs>.<hmacHex>"). The HMAC
# secret lives in the Vercel Blob users.json and the VM never sees it,
# so the VM does NOT verify the HMAC itself: a token whose decoded
# form contains a colon before the dot is a user token and is
# validated by asking the Vercel user-auth `check` action. Voice
# tokens (base64url("<expiryMs>.<hmacHex>"), no colon) keep the
# exact verify_token() path above, untouched. A successful user
# check is cached up to 5 minutes (keyed by token fingerprint); a
# failed one is cached at most 30 seconds. Any failure of the check
# endpoint fails closed (unauthorised).

_user_token_cache: dict[str, tuple[float, dict | None]] = {}
_user_token_cache_lock = threading.Lock()


def _looks_like_user_token(token: str) -> bool:
    """True when the token decodes (base64url) to the user-token form
    "<userId>:<expiryMs>.<hmacHex>" — i.e. a colon before the dot.
    Anything else (including the voice-token form
    "<expiryMs>.<hmacHex>") is not a user token. Never raises."""
    try:
        padded = token + "=" * (-len(token) % 4)
        decoded = base64.b64decode(padded, altchars=b"-_",
                                   validate=True).decode("utf-8", "strict")
    except Exception:
        return False
    if decoded.count(":") != 1 or decoded.count(".") != 1:
        return False
    user_id, _, rest = decoded.partition(":")
    expiry, _, hmac = rest.partition(".")
    return (bool(user_id) and expiry.isdigit() and len(hmac) >= 8
            and all(c in "0123456789abcdefABCDEF" for c in hmac))


def _check_user_token_remote(token: str) -> dict | None:
    """Ask the Vercel user-auth `check` action whether this user
    token is still valid. Returns the user dict ({id, email, role,
    permissions: {...}}) on success, None otherwise. Any failure
    (network, non-200, unparsable, ok:false) is None — fail closed.
    Never raises."""
    body = json.dumps({"action": "check", "token": token}).encode("utf-8")
    req = urllib.request.Request(
        USER_AUTH_URL, data=body, method="POST",
        headers={"Content-Type": "application/json",
                 "User-Agent": "convai-tool-api/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            if resp.status != 200:
                log.warning("user-auth check -> HTTP %s", resp.status)
                return None
            data = json.loads(resp.read().decode("utf-8", "replace"))
    except Exception as exc:  # noqa: BLE001 - any failure is "invalid"
        log.warning("user-auth check failed: %s", exc)
        return None
    if not isinstance(data, dict) or not data.get("ok"):
        return None
    user = data.get("user")
    return user if isinstance(user, dict) else None


def verify_user_token(token: str) -> dict | None:
    """Cached wrapper around _check_user_token_remote: a token whose
    user check succeeded within the last 5 minutes is not
    re-checked; a failed check is re-tried after at most 30
    seconds. Returns the user dict, or None when invalid."""
    fp = _token_fingerprint(token)
    now = time.monotonic()
    with _user_token_cache_lock:
        hit = _user_token_cache.get(fp)
        if hit is not None and hit[0] > now:
            return hit[1]
    user = _check_user_token_remote(token)
    ttl = (USER_TOKEN_CHECK_CACHE_SECONDS if user is not None
           else USER_TOKEN_FAIL_CACHE_SECONDS)
    with _user_token_cache_lock:
        _user_token_cache[fp] = (now + ttl, user)
    return user


def authenticate_token(token: str) -> tuple[str | None, dict | None]:
    """Validate a token of either kind. Returns ("voice", None) for a
    valid voice unlock token, ("user", user-dict) for a valid user
    token, and (None, None) when the token is missing or invalid.
    Voice tokens keep the exact verify_token() path; user tokens
    are validated only via the Vercel user-auth check."""
    if not token or not isinstance(token, str):
        return None, None
    if _looks_like_user_token(token):
        user = verify_user_token(token)
        if user is None:
            return None, None
        return "user", user
    if verify_token(token):
        return "voice", None
    return None, None


def _permission_allowed(kind: str | None, user: dict | None,
                        key: str) -> bool:
    """Whether this caller holds one role permission. Voice unlock
    tokens are Ben's shared page unlock and keep full access. A
    user token needs permissions.<key> from the user-auth check;
    admin users are full access even if the key is absent (older
    user-auth responses). Missing is False — fail closed."""
    if kind == "voice":
        return True
    if kind != "user" or not isinstance(user, dict):
        return False
    if str(user.get("role") or "").lower() == "admin":
        return True
    perms = user.get("permissions")
    if not isinstance(perms, dict):
        return False
    return perms.get(key) is True


def _muse_allowed(kind: str | None, user: dict | None) -> bool:
    """Muse integration: may orchestration relay to Muse?"""
    return _permission_allowed(kind, user, "museIntegration")


def _orchestration_allowed(kind: str | None,
                           user: dict | None) -> bool:
    """Orchestration: may this account delegate / fan out at all?"""
    return _permission_allowed(kind, user, "orchestration")


def _address_name(kind: str | None, user: dict | None) -> str | None:
    """How Jarvis should address this caller. A username/email is a
    sign-in identifier, not a name: prefer the display name from the
    user-auth check (addressName/displayName), "Ben" for the shared
    voice unlock and the admin/benjamin.job account, then username.
    Email-only users get None — addressed neutrally, never by email
    local part. Derived server-side from the authenticated user,
    never from client-supplied params."""
    if kind == "voice":
        return "Ben"
    if kind != "user" or not isinstance(user, dict):
        return None
    for key in ("addressName", "displayName"):
        name = str(user.get(key) or "").strip()
        if name:
            return name[:64]
    if str(user.get("role") or "").lower() == "admin" or \
            str(user.get("username") or "").lower() == "benjamin.job":
        return "Ben"
    username = str(user.get("username") or "").strip()
    return username or None


def _is_owner(kind: str | None, user: dict | None) -> bool:
    if kind == "voice":
        return True
    return bool(isinstance(user, dict) and (
        str(user.get("role") or "").lower() == "admin" or
        str(user.get("username") or "").lower() == "benjamin.job"))


def _identity_note(address_name: str | None, is_owner: bool) -> str:
    """System-prompt suffix distinguishing owner Ben from the
    current user, overriding the base prompt's "chatting with Ben"."""
    if is_owner:
        return ("\n\nCurrent user: Ben, your owner. Address him as "
                "Ben or 'sir', as usual.")
    if address_name:
        return (f"\n\nCurrent user: {address_name}, a preview user. "
                "Ben is your owner but is NOT the person you are "
                f"talking to. Address this person as {address_name}; "
                "never call them Ben or 'sir'.")
    return ("\n\nCurrent user: a preview user whose name is not "
            "set. Ben is your owner but is NOT the person you are "
            "talking to. Address them neutrally — no name, and no "
            "'sir' assumption. Never call them Ben.")


def _tool_allowed(kind: str | None, user: dict | None,
                  tool: str) -> tuple[bool, str, str]:
    """Role enforcement for one tool call. Voice tokens may use
    every tool. A user token needs permissions.textAI for "chat"
    and permissions.voiceAI for the voice tools ("web_search",
    "delegate_to_orchestration"); delegate additionally needs
    orchestration, refused with error code
    "orchestration-not-allowed" (the page renders that code),
    whatever museIntegration says — Muse only chooses Muse vs
    cloud orchestration once delegation is allowed. Chat is
    allowed with textAI; without orchestration it answers direct
    (see _delegate_orchestrate).
    Returns (allowed, message, error_code)."""
    if kind == "voice":
        return True, "", ""
    perms = (user or {}).get("permissions") or {}
    if not isinstance(perms, dict):
        perms = {}
    if tool == "chat":
        if not _permission_allowed(kind, user, "textAI"):
            return False, ("Text AI is not enabled for your role — "
                           "ask an admin to turn on Text AI for it."), \
                "text-ai-not-allowed"
        expiry = _permission_expired(kind, user, "textAI")
        if expiry:
            return False, (f"Text AI for your role expired on "
                           f"{expiry} — ask an admin to extend it."), \
                "text-ai-expired"
        return True, "", ""
    if tool in ("web_search", "voice_session_start",
                "voice_session_heartbeat", "voice_session_end"):
        if not _permission_allowed(kind, user, "voiceAI"):
            return False, ("Voice AI is not enabled for your role — "
                           "ask an admin to turn on Voice AI for it."), \
                "voice-ai-not-allowed"
        expiry = _permission_expired(kind, user, "voiceAI")
        if expiry:
            return False, (f"Voice AI for your role expired on "
                           f"{expiry} — ask an admin to extend it."), \
                "voice-ai-expired"
        return True, "", ""
    if tool == "delegate_to_orchestration":
        if not _permission_allowed(kind, user, "voiceAI"):
            return False, ("Voice AI is not enabled for your role — "
                           "ask an admin to turn on Voice AI for it."), \
                "voice-ai-not-allowed"
        expiry = _permission_expired(kind, user, "voiceAI")
        if expiry:
            return False, (f"Voice AI for your role expired on "
                           f"{expiry} — ask an admin to extend it."), \
                "voice-ai-expired"
        if not _orchestration_allowed(kind, user):
            return False, ("Orchestration is not enabled for "
                           "this account."), \
                "orchestration-not-allowed"
        return True, "", ""
    return False, "This tool is not available for this account.", "forbidden"



# --- voice / text limits (per role, counted per user per day) -----------
# Role limits arrive in the user-auth check as user.limits:
#   {"voiceAI": {"maxMinutesPerDay", "maxMinutesPerSession",
#                "expiresOn"},
#    "textAI": {"maxMessagesPerDay", "expiresOn"}}
# null = no limit. Admin and the shared voice unlock are always
# unlimited. Usage lives in USAGE_PATH (JSON, atomic replace):
#   {"days": {"YYYY-MM-DD": {user_id: {"voice_seconds": n,
#                                      "text_messages": n}}},
#    "sessions": {session_id: {"user_id", "day", "started_ts",
#                              "last_seen_ts", "max_seconds"}}}
# Days are Europe/Paris calendar days; a call crossing midnight
# counts towards the day it started. Sessions with no heartbeat
# for VOICE_SESSION_STALE_SECONDS are finalised at their last
# heartbeat, so a closed tab cannot accrue minutes forever.

_usage_lock = threading.Lock()


def _paris_today(now: datetime | None = None) -> str:
    return (now or datetime.now(PARIS_TZ)).astimezone(PARIS_TZ).strftime("%Y-%m-%d")


def _role_limits(kind: str | None, user: dict | None,
                 key: str) -> dict:
    """The limits dict for one permission, {} when unlimited.
    Voice unlock and admin are always unlimited; a missing or
    malformed limits object is unlimited (older user-auth)."""
    if kind != "user" or not isinstance(user, dict):
        return {}
    if str(user.get("role") or "").lower() == "admin":
        return {}
    limits = user.get("limits")
    if not isinstance(limits, dict):
        return {}
    section = limits.get(key)
    return section if isinstance(section, dict) else {}


def _limit_number(value) -> float | None:
    return float(value) if isinstance(value, (int, float)) \
        and not isinstance(value, bool) and value > 0 else None


def _permission_expired(kind: str | None, user: dict | None,
                        key: str) -> str | None:
    """The expiry date when this permission has expired (it works
    through that Europe/Paris date), else None."""
    expiry = _role_limits(kind, user, key).get("expiresOn")
    if isinstance(expiry, str) and expiry and _paris_today() > expiry:
        return expiry
    return None


def _load_usage() -> dict:
    try:
        data = json.loads(USAGE_PATH.read_text(encoding="utf-8"))
    except Exception:
        data = {}
    if not isinstance(data, dict):
        data = {}
    if not isinstance(data.get("days"), dict):
        data["days"] = {}
    if not isinstance(data.get("sessions"), dict):
        data["sessions"] = {}
    return data


def _save_usage(store: dict) -> None:
    # Prune days older than ~5 weeks; sessions are pruned by
    # finalisation, never kept long.
    days = store.get("days") or {}
    if len(days) > 40:
        for day in sorted(days)[:-40]:
            del days[day]
    tmp = USAGE_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(store), encoding="utf-8")
    tmp.replace(USAGE_PATH)


def _day_usage(store: dict, day: str, user_id: str) -> dict:
    return store["days"].setdefault(day, {}).setdefault(
        user_id, {"voice_seconds": 0, "text_messages": 0})


def _finalise_session(store: dict, session_id: str,
                      end_ts: float) -> None:
    session = store["sessions"].pop(session_id, None)
    if not session:
        return
    elapsed = max(0.0, end_ts - float(session.get("started_ts") or end_ts))
    cap = session.get("max_seconds")
    if isinstance(cap, (int, float)):
        elapsed = min(elapsed, float(cap))
    usage = _day_usage(store, session.get("day") or _paris_today(),
                       str(session.get("user_id") or ""))
    usage["voice_seconds"] = float(usage.get("voice_seconds") or 0) + elapsed


def _finalise_stale_sessions(store: dict, now_ts: float) -> None:
    for session_id, session in list(store["sessions"].items()):
        last_seen = float(session.get("last_seen_ts") or 0)
        if now_ts - last_seen > VOICE_SESSION_STALE_SECONDS:
            _finalise_session(store, session_id, last_seen)


def _voice_used_seconds(store: dict, user_id: str, day: str,
                        now_ts: float) -> float:
    used = float((_day_usage(store, day, user_id)
                  .get("voice_seconds") or 0))
    for session in store["sessions"].values():
        if str(session.get("user_id")) == user_id and \
                session.get("day") == day:
            elapsed = max(0.0, now_ts - float(session.get("started_ts") or now_ts))
            cap = session.get("max_seconds")
            if isinstance(cap, (int, float)):
                elapsed = min(elapsed, float(cap))
            used += elapsed
    return used


def _voice_session_start(kind: str | None, user: dict | None
                         ) -> tuple[int, dict]:
    """Check the voice limits and open a metered session.
    Returns (http_status, payload)."""
    if kind != "user" or not isinstance(user, dict):
        return 200, {"session_id": None, "max_seconds": None,
                     "limit_note": ""}
    user_id = str(user.get("id") or "")
    limits = _role_limits(kind, user, "voiceAI")
    per_day = _limit_number(limits.get("maxMinutesPerDay"))
    per_session = _limit_number(limits.get("maxMinutesPerSession"))
    now_ts = time.time()
    day = _paris_today()
    with _usage_lock:
        store = _load_usage()
        _finalise_stale_sessions(store, now_ts)
        remaining = None
        if per_day is not None:
            remaining = per_day * 60 - _voice_used_seconds(
                store, user_id, day, now_ts)
            if remaining <= 0:
                _save_usage(store)
                return 403, {
                    "error": "voice-limit-reached",
                    "message": (
                        f"Voice limit reached: {int(per_day)} minutes "
                        "of voice per day for your role, and today's "
                        "allowance is used up. It resets at midnight "
                        "(Europe/Paris).")}
        caps = [c for c in (remaining,
                            per_session * 60 if per_session else None)
                if c is not None]
        max_seconds = int(min(caps)) if caps else None
        session_id = "vs-" + secrets.token_hex(8)
        store["sessions"][session_id] = {
            "user_id": user_id, "day": day,
            "started_ts": now_ts, "last_seen_ts": now_ts,
            "max_seconds": max_seconds}
        _save_usage(store)
    note = ""
    if max_seconds is not None:
        note = (f"This call can run up to {max(1, round(max_seconds / 60))} "
                "minute(s) under your role's voice limit.")
    return 200, {"session_id": session_id, "max_seconds": max_seconds,
                 "limit_note": note}


def _voice_session_heartbeat(kind: str | None, user: dict | None,
                             session_id: str) -> tuple[int, dict]:
    if kind != "user" or not session_id:
        return 200, {"should_end": False}
    user_id = str((user or {}).get("id") or "")
    now_ts = time.time()
    with _usage_lock:
        store = _load_usage()
        session = store["sessions"].get(session_id)
        if not session or str(session.get("user_id")) != user_id:
            return 200, {"should_end": True,
                         "message": "Voice session is no longer "
                                    "tracked — call ended."}
        session["last_seen_ts"] = now_ts
        elapsed = now_ts - float(session.get("started_ts") or now_ts)
        cap = session.get("max_seconds")
        if isinstance(cap, (int, float)) and elapsed >= float(cap):
            _finalise_session(store, session_id, now_ts)
            _save_usage(store)
            return 200, {"should_end": True,
                         "message": "Voice limit reached for this "
                                    "call — call ended. Daily voice "
                                    "allowance resets at midnight "
                                    "(Europe/Paris)."}
        _save_usage(store)
    return 200, {"should_end": False,
                 "elapsed_seconds": int(elapsed)}


def _voice_session_end(kind: str | None, user: dict | None,
                       session_id: str) -> tuple[int, dict]:
    if kind == "user" and session_id:
        user_id = str((user or {}).get("id") or "")
        with _usage_lock:
            store = _load_usage()
            session = store["sessions"].get(session_id)
            if session and str(session.get("user_id")) == user_id:
                _finalise_session(store, session_id, time.time())
                _save_usage(store)
    return 200, {"ok": True}


def _check_and_count_text_message(kind: str | None,
                                  user: dict | None
                                  ) -> tuple[bool, str, str]:
    """Count one chat message against the daily text limit.
    Returns (allowed, message, error_code). Unlimited roles are
    not counted."""
    if kind != "user" or not isinstance(user, dict):
        return True, "", ""
    per_day = _limit_number(
        _role_limits(kind, user, "textAI").get("maxMessagesPerDay"))
    if per_day is None:
        return True, "", ""
    user_id = str(user.get("id") or "")
    with _usage_lock:
        store = _load_usage()
        usage = _day_usage(store, _paris_today(), user_id)
        used = int(usage.get("text_messages") or 0)
        if used >= int(per_day):
            return False, (
                f"Text limit reached: {int(per_day)} chat messages "
                "per day for your role, and today's allowance is "
                "used up. It resets at midnight (Europe/Paris)."), \
                "text-limit-reached"
        usage["text_messages"] = used + 1
        _save_usage(store)
    return True, "", ""

# --- rate limiting ------------------------------------------------------

_rate_calls: dict[str, list[float]] = {}
_rate_lock = threading.Lock()


def _rate_ok(fp: str, limit: int) -> bool:
    """Sliding-window check for one token fingerprint. Returns False
    (and records nothing) when the limit is hit."""
    now = time.monotonic()
    cutoff = now - RATE_WINDOW_SECONDS
    with _rate_lock:
        stamps = [t for t in _rate_calls.get(fp, []) if t > cutoff]
        if len(stamps) >= limit:
            _rate_calls[fp] = stamps
            return False
        stamps.append(now)
        _rate_calls[fp] = stamps
        return True


# --- jobs ---------------------------------------------------------------

_jobs: dict[str, dict] = {}
_jobs_lock = threading.Lock()


def _sweep_jobs() -> None:
    now = time.monotonic()
    with _jobs_lock:
        for job_id in [j for j, v in _jobs.items()
                       if now - v["created"] > JOB_TTL_SECONDS]:
            del _jobs[job_id]


def _new_job(fp: str, question: str, confirmed: bool,
             task: str = "delegate", force_direct: bool = False,
             muse_allowed: bool = False,
             orchestration_allowed: bool = False,
             address_name: str | None = "Ben",
             is_owner: bool = True) -> dict:
    job_id = "job-" + secrets.token_hex(8)
    job = {"job_id": job_id, "status": "running", "kind": None,
           "result": None, "media": [], "created": time.monotonic(),
           "token_fp": fp, "question": question, "confirmed": confirmed,
           "task": task, "force_direct": force_direct,
           "muse_allowed": muse_allowed,
           "orchestration_allowed": orchestration_allowed,
           "address_name": address_name, "is_owner": is_owner}
    with _jobs_lock:
        _jobs[job_id] = job
    return job


def _running_job_for(fp: str) -> dict | None:
    with _jobs_lock:
        for job in _jobs.values():
            if job["token_fp"] == fp and job["status"] == "running":
                return job
    return None


# --- minimal bot-like object for the orchestrator -----------------------
# orchestrator.orchestrate / run_fan_out only touch
# opencode_key, opencode_session, system_prompt on the bridge (plus
# getattr(bridge, "fanout_confirm_template", None)); the delegate
# direct-answer path also uses relay_ben / ben_id for forward_to_muse.
# No Discord objects, no voice client, no channels.

class _WebBot:
    """The Jarvis bot as the text orchestrator sees it, minus Discord."""

    def __init__(self, address_name: str | None = "Ben",
                 is_owner: bool = True) -> None:
        from gemini import SYSTEM_PROMPTS
        from opencode import opencode_api_key, opencode_session_id
        self.address_name = address_name
        self.is_owner = is_owner
        self.opencode_key = opencode_api_key()
        self.opencode_session = opencode_session_id("web", "jarvis")
        self.system_prompt = (SYSTEM_PROMPTS["jarvis"] +
                              _identity_note(address_name, is_owner))
        self.fanout_confirm_template = None
        self.ben_id = ""
        try:
            cfg = json.loads((BOT_DIR / "config.json").read_text(
                encoding="utf-8"))
            self.ben_id = str(cfg.get("ben_discord_id") or "")
        except Exception as exc:  # noqa: BLE001 - relay id is best effort
            log.warning("could not read ben id from config.json: %s", exc)

    def relay_ben(self, author_name: str, author_id, where: str,
                  text: str) -> str:
        """Append one accepted message from Ben to the Jarvis inbox
        (same block format as bot.py), so Muse picks it up. Returns
        the message id."""
        msg_id = "m-" + uuid.uuid4().hex[:12]
        ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
        block = (
            f"## msg {msg_id}\n"
            f"at: {ts}\n"
            f"from: {author_name} (id {author_id})\n"
            f"where: {where}\n"
            f"text: |\n"
            f"{text}\n"
            f"---\n"
        )
        with INBOX_PATH.open("a", encoding="utf-8") as fh:
            fh.write(block)
        log.info("Relayed %s from %s (%s) to inbox",
                 msg_id, author_name, where)
        return msg_id


async def _delegate_direct_answer(bot, orchestrator, opencode,
                                question: str, decision: dict,
                                allow_media: bool = False,
                                allow_search: bool = False,
                                chat_mode: bool = False,
                                muse_allowed: bool = False
                                ) -> tuple[str, str, list]:
    """Single-model answer for a delegate/chat question: the
    decision was "answer", or a fan-out fell through. Mirrors
    ConvaiSession._delegate_direct_answer (convai_bridge.py) minus
    the Discord delivery. Returns (kind, text, media) — media is
    only non-empty for chat image/video routes.

    Media routes: on the voice delegate they cannot run (the voice
    agent has no way to show a picture), so they get the same
    "ask the text side" refusal as before; in chat they generate
    and return the media. Search routes: in chat, a question that
    needs live information is searched first and the results are
    fed to the model, mirroring the text bot's _handle_search;
    on the voice delegate the model answers from knowledge."""
    route = decision.get("route")
    muse_blocked = False
    if route in ("image", "video"):
        if allow_media:
            return await _chat_media_answer(question, decision)
        return ("answer", "That is an image or video request — "
                "image and video generation happen on the text "
                "side. Ask me there and I will make it.", [])
    if route == "forward_to_muse" and muse_allowed:
        try:
            who = getattr(bot, "address_name", None) or "Preview user"
            bot.relay_ben(
                f"{who} (page {'chat' if chat_mode else 'voice'})",
                bot.ben_id if getattr(bot, "is_owner", True) else "",
                "jarvis status page voice", question)
        except Exception as exc:  # noqa: BLE001 - relay is best effort
            log.warning("ConvAI delegate relay failed: %s", exc)
        return ("answer", "I have passed that on to Muse — he will "
                "pick it up from the inbox.", [])
    if route == "forward_to_muse":
        # No Muse integration for this account: never relay.
        # Answer with the normal cloud models instead, and say so.
        muse_blocked = True
        decision = dict(decision, route="chat_hard", model=None)
    if allow_search:
        searched = await _chat_search_answer(
            bot, orchestrator, opencode, question, decision)
        if searched is not None:
            if muse_blocked and searched[0] == "answer":
                return (searched[0],
                        "Muse integration is not enabled for this "
                        "account, so I answered with the normal "
                        "models instead.\n\n" + searched[1],
                        searched[2])
            return searched
    model = decision.get("model") or orchestrator.strong_model()
    reply = None
    try:
        reply, _flag, _actual = await opencode.opencode_chat(
            bot.opencode_key, model, bot.system_prompt,
            question, bot.opencode_session)
    except Exception as exc:  # noqa: BLE001 - chat failure is a note
        log.warning("ConvAI delegate direct answer failed: %s", exc)
    if not reply:
        if chat_mode:
            return ("failed", "I didn't get an answer back — "
                    "try again in a bit?", [])
        return ("failed", "the text side did not answer — ask the "
                "text side instead.", [])
    if muse_blocked:
        reply = ("Muse integration is not enabled for this "
                 "account, so I answered with the normal models "
                 "instead.\n\n" + reply)
    return "answer", reply, []


async def _delegate_orchestrate(bot, question: str,
                              confirmed: bool,
                              chat_mode: bool = False,
                              has_voice: bool = True,
                              force_direct: bool = False,
                              muse_allowed: bool = False,
                              orchestration_allowed: bool = True
                              ) -> tuple[str, str, list]:
    """Run the text orchestration for one page-voice question or
    chat message. Mirrors ConvaiSession._delegate_orchestrate
    (convai_bridge.py): the context carries has_voice=True when it
    came from a voice session and no channel, so subagents
    defaults apply. Returns (kind, text, media): kind "answer" (a
    result), "confirm" (uncertain fan-out — Ben must be asked
    first), or "failed" (an honest failure reason, never a guessed
    answer). Media is only ever non-empty for chat image/video
    routes. chat_mode=True is the text-chat path: media routes
    generate, search questions are searched, and failure wording
    is addressed to the chat user. force_direct=True skips the
    orchestration (the chat "No, just answer" path) and answers
    with a single strong model. orchestration_allowed=False does
    the same whatever muse_allowed says: direct cloud-model answer
    only, no fan-out and no Muse relay."""
    import orchestrator as _orchestrator
    import opencode as _opencode

    if force_direct or not orchestration_allowed:
        return await _delegate_direct_answer(
            bot, _orchestrator, _opencode, question,
            {"action": "answer", "route": "chat_hard", "model": None},
            allow_media=chat_mode, allow_search=chat_mode,
            chat_mode=chat_mode, muse_allowed=muse_allowed)

    context = {"is_reply": False, "reply_parent": None,
               "has_voice": has_voice, "has_photo": False,
               "command": None,
               "user_name": getattr(bot, "address_name", None),
               "is_owner": getattr(bot, "is_owner", True)}
    try:
        decision = await _orchestrator.orchestrate(
            bot, question, context, subagents=None)
    except Exception as exc:  # noqa: BLE001 - orchestration failure
        log.warning("ConvAI delegate orchestrate failed: %s", exc)
        if chat_mode:
            return "failed", ("the reply hit a problem "
                              f"({exc}) — try again in a bit?", [])
        return "failed", ("the research hit a problem "
                          f"({exc}) — ask the text side instead.", [])
    action = (decision or {}).get("action")
    if action == "fan_out" or (action == "confirm_fan_out" and confirmed):
        parts = list((decision or {}).get("parts") or [])
        if not parts:
            return await _delegate_direct_answer(
                bot, _orchestrator, _opencode, question,
                decision or {}, allow_media=chat_mode,
                allow_search=chat_mode, chat_mode=chat_mode,
                muse_allowed=muse_allowed)
        result = await _orchestrator.run_fan_out(
            bot, question, parts,
            max_parts=_orchestrator.MAX_FANOUT_PARTS,
            max_depth=_orchestrator.MAX_FANOUT_DEPTH)
        if result.get("needs_confirmation") is not None:
            log.info("ConvAI delegate nested split unsure — direct answer")
            return await _delegate_direct_answer(
                bot, _orchestrator, _opencode, question,
                decision or {}, allow_media=chat_mode,
                allow_search=chat_mode, chat_mode=chat_mode,
                muse_allowed=muse_allowed)
        if result.get("text"):
            return "answer", result["text"], []
        log.warning("ConvAI delegate fan-out produced no text")
        return await _delegate_direct_answer(
            bot, _orchestrator, _opencode, question,
            decision or {}, allow_media=chat_mode,
            allow_search=chat_mode, chat_mode=chat_mode,
            muse_allowed=muse_allowed)
    if action == "confirm_fan_out":
        question_text = _orchestrator.format_fanout_confirmation(
            bot, (decision or {}).get("reason", ""),
            list((decision or {}).get("parts") or []),
            (decision or {}).get("confirm_question", ""))
        return "confirm", question_text, []
    return await _delegate_direct_answer(
        bot, _orchestrator, _opencode, question,
        decision or {}, allow_media=chat_mode,
        allow_search=chat_mode, chat_mode=chat_mode,
        muse_allowed=muse_allowed)


def _run_job(job: dict) -> None:
    """Worker thread for one delegate/chat job: its own event loop,
    a hard time cap, and an honest failure string on any error.
    Chat and delegate share the machinery; the chat path adds
    media generation and search, and may run up to 600 s (Agnes
    video). A job that ends with no text and no media reports
    "The research came back empty." so the UI never shows a blank
    result. Never raises."""
    is_chat = job.get("task") == "chat"
    timeout = CHAT_TIMEOUT_SECONDS if is_chat else DELEGATE_TIMEOUT_SECONDS
    try:
        bot = _WebBot(address_name=job.get("address_name", "Ben"),
                      is_owner=job.get("is_owner", True))
    except Exception as exc:  # noqa: BLE001 - bot build failure is honest
        log.warning("ConvAI delegate bot setup failed: %s", exc)
        kind, text, media = "failed", (
            "the reply could not start "
            f"({exc}) — try again in a bit?"
            if is_chat else
            "the research could not start "
            f"({exc}) — ask the text side instead."), []
    else:
        loop = asyncio.new_event_loop()
        try:
            kind, text, media = loop.run_until_complete(
                asyncio.wait_for(
                    _delegate_orchestrate(bot, job["question"],
                                          job["confirmed"],
                                          chat_mode=is_chat,
                                          has_voice=not is_chat,
                                          force_direct=job.get(
                                              "force_direct", False),
                                          muse_allowed=job.get(
                                              "muse_allowed", False),
                                          orchestration_allowed=job.get(
                                              "orchestration_allowed",
                                              False)),
                    timeout=timeout))
        except asyncio.TimeoutError:
            log.warning("ConvAI delegate job %s timed out", job["job_id"])
            kind, text, media = "failed", (
                "that took too long — try again in a bit?"
                if is_chat else
                "the research took too long — "
                "ask the text side instead."), []
        except Exception as exc:  # noqa: BLE001 - never raise from a job
            log.warning("ConvAI delegate job %s failed: %s",
                        job["job_id"], exc)
            kind, text, media = "failed", (
                "the reply hit a problem "
                f"({exc}) — try again in a bit?"
                if is_chat else
                "the research hit a problem "
                f"({exc}) — ask the text side instead."), []
        finally:
            loop.close()
    with _jobs_lock:
        job["status"] = "done"
        job["kind"] = kind
        job["result"] = (text or "").strip()
        job["media"] = media or []
        if not job["result"] and not job["media"]:
            job["result"] = "The research came back empty."
    log.info("ConvAI %s job %s done (%s, %d chars, %d media)",
             job.get("task"), job["job_id"], kind,
             len(job["result"]), len(job["media"]))


# --- tool handlers ------------------------------------------------------

def _handle_web_search(params: dict,
                       address_name: str | None = "Ben") -> str:
    """Mirror of the bridge's _handle_web_search_tool: same strings,
    same formatting. Never raises."""
    if _search is None:
        return SEARCH_UNAVAILABLE
    try:
        query = str((params or {}).get("query") or "").strip()
        if not query:
            return ("No search query was given — ask "
                f"{address_name or 'the user'} what to search for.")
        results = _search.web_search(query, max_results=3)
    except Exception as exc:  # noqa: BLE001 - never raise out of a tool
        log.warning("ConvAI web_search tool failed for %r: %s",
                    str((params or {}).get("query"))[:60], exc)
        return SEARCH_FAILED
    if not results:
        return (f"No web results found for '{query}'. The live search is "
                "unavailable right now — say so plainly instead of "
                "guessing, and offer to pass the question to the text side.")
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


def _media_prompt(text: str) -> str:
    """Strip a leading /image or /video from a chat message so the
    generation prompt is just the description."""
    prompt = (text or "").strip()
    for prefix in ("/image", "/video"):
        if prompt.lower().startswith(prefix):
            return prompt[len(prefix):].strip()
    return prompt


def _generate_image_uri(prompt: str) -> tuple:
    """Pollinations image (free tier, no key) -> (data URI, None),
    or (None, plain-language reason) when it fails."""
    import media as _media
    data = _media.pollinations_generate_image(prompt)
    if data is None:
        err = (_media.last_error or "").lower()
        if "rate limit" in err:
            return None, ("The free image service is busy right now "
                          "(one image at a time) — try again in a "
                          "minute?")
        return None, ("I couldn't generate that image just now — "
                      "the image service failed. Try again in a bit?")
    return ("data:image/jpeg;base64,"
            + base64.b64encode(data).decode("ascii")), None


def _generate_video_uri(prompt: str) -> tuple:
    """Agnes first, Pollinations fallback (media.generate_video) ->
    (data URI, None), or (None, plain-language reason). A missing
    video key is reported as exactly that, with the free fix."""
    import media as _media
    data = _media.generate_video(prompt)
    if data is None:
        err = (_media.last_error or "the video service failed").lower()
        if "api key" in err:
            return None, ("Video needs a free API key — easiest is "
                          "Agnes AI: sign up free (no card) at "
                          "platform.agnes-ai.com, create an API key, "
                          "and hand it to Muse to set AGNES_API_KEY. "
                          "Pollinations is the paid fallback (about "
                          "$0.05 per video).")
        return None, ("I couldn't generate that video just now "
                      f"({_media.last_error}). Try again in a bit?")
    return ("data:video/mp4;base64,"
            + base64.b64encode(data).decode("ascii")), None


async def _chat_media_answer(question: str,
                             decision: dict) -> tuple[str, str, list]:
    """Generate media for a chat image/video route. Image and
    video generation are synchronous calls into media.py, so they
    run in a thread. Returns (kind, text, media): kind is the
    route ("image" or "video"); text is "" on a clean success or
    the plain-language note when one leg failed; media is the
    generated [{kind, data}] list (both, when media_kind is
    "both"). No media at all -> kind "failed" with the reason."""
    route = decision.get("route")
    kinds = ["image", "video"] if decision.get("media_kind") == "both" \
        else [route]
    media_items = []
    note = None
    for kind in kinds:
        prompt = _media_prompt(question)
        if kind == "image":
            data_uri, err = await asyncio.to_thread(
                _generate_image_uri, prompt)
        else:
            data_uri, err = await asyncio.to_thread(
                _generate_video_uri, prompt)
        if data_uri:
            media_items.append({"kind": kind, "data": data_uri})
        elif err:
            note = err
    if not media_items:
        return "failed", note or ("I couldn't generate that just now "
                                  "— try again in a bit?"), []
    return route, note or "", media_items


async def _chat_search_answer(bot, orchestrator, opencode,
                              question: str,
                              decision: dict) -> tuple | None:
    """Search-then-answer for a chat message, mirroring the text
    bot's _handle_search: search_intent decides whether the
    question needs live information; if so the results are fed to
    the model with the sources, and a raw-results fallback is
    used when the model returns nothing. Returns (kind, text,
    media) or None to fall through to a plain direct answer."""
    if _search is None:
        return None
    query = _search.search_intent(question)
    if query is None:
        return None
    if not query:
        return ("answer", "What should I search for? Send e.g. "
                "/search when does Green Hell VR co-op come to "
                "Steam?", [])
    results = _search.web_search(query)
    if not results:
        return None
    prompt = (_search.format_search_context(query, results)
              + f"\n\n{getattr(bot, 'address_name', None) or 'The user'}'s question: " + question
              + "\n\n" + _search.format_sources(results))
    model = decision.get("model") or orchestrator.strong_model()
    reply = None
    try:
        reply, _flag, _actual = await opencode.opencode_chat(
            bot.opencode_key, model, bot.system_prompt, prompt,
            bot.opencode_session)
    except Exception as exc:  # noqa: BLE001 - chat failure is a note
        log.warning("ConvAI chat search answer failed: %s", exc)
    if not reply:
        lines = [f'Here is what I found for "{query}":']
        for item in results:
            snippet = f" — {item['snippet']}" if item.get("snippet") \
                else ""
            lines.append(f"- {item['title']}{snippet} ({item['url']})")
        reply = "\n".join(lines)
    return ("answer", reply, [])


def _start_delegate(params: dict, fp: str,
                    muse_allowed: bool = False,
                    orchestration_allowed: bool = False,
                    address_name: str | None = "Ben",
                    is_owner: bool = True
                    ) -> tuple[str, str]:
    """Start (or reuse) a delegate job. Returns (job_id, ack)."""
    question = str((params or {}).get("question") or "").strip()
    confirmed = bool((params or {}).get("confirmed", False))
    if not question:
        return "", ("No question was given — ask "
                    f"{address_name or 'the user'} what to look into.")
    existing = _running_job_for(fp)
    if existing is not None:
        log.info("ConvAI delegate busy for %s — reusing %s",
                 fp[:8], existing["job_id"])
        return existing["job_id"], _delegate_busy(address_name)
    job = _new_job(fp, question, confirmed,
                   muse_allowed=muse_allowed,
                   orchestration_allowed=orchestration_allowed,
                   address_name=address_name, is_owner=is_owner)
    thread = threading.Thread(target=_run_job, args=(job,),
                              name=f"convai-delegate-{job['job_id']}",
                              daemon=True)
    thread.start()
    log.info("ConvAI delegate job %s started for %s (%r)",
             job["job_id"], fp[:8], question[:60])
    return job["job_id"], _delegate_ack(address_name)


def _start_chat(params: dict, fp: str,
                muse_allowed: bool = False,
                orchestration_allowed: bool = False,
                address_name: str | None = "Ben",
                is_owner: bool = True
                ) -> tuple[str, str]:
    """Start (or reuse) a text-chat job. Returns (job_id, ack).
    The message is the chat text; confirmed=true continues a job
    that asked for confirmation; force_direct=true is the chat
    "No, just answer" path (skip orchestration, single model).
    An empty message is a plain-language refusal, not a job."""
    message = str((params or {}).get("message") or "").strip()
    confirmed = bool((params or {}).get("confirmed", False))
    force_direct = bool((params or {}).get("force_direct", False))
    if not message:
        return "", "No message was given — type something to send to Jarvis."
    existing = _running_job_for(fp)
    if existing is not None:
        log.info("ConvAI chat busy for %s — reusing %s",
                 fp[:8], existing["job_id"])
        return existing["job_id"], CHAT_BUSY
    job = _new_job(fp, message, confirmed, task="chat",
                   force_direct=force_direct,
                   muse_allowed=muse_allowed,
                   orchestration_allowed=orchestration_allowed,
                   address_name=address_name, is_owner=is_owner)
    thread = threading.Thread(target=_run_job, args=(job,),
                              name=f"convai-chat-{job['job_id']}",
                              daemon=True)
    thread.start()
    log.info("ConvAI chat job %s started for %s (%r)",
             job["job_id"], fp[:8], message[:60])
    return job["job_id"], CHAT_ACK


# --- HTTP ----------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        origin = self.headers.get("Origin")
        if origin in ALLOWED_ORIGINS:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
        self.end_headers()
        self.wfile.write(body)

    def _bearer_token(self) -> str:
        auth = self.headers.get("Authorization") or ""
        if auth.startswith("Bearer "):
            return auth[len("Bearer "):].strip()
        return (self.headers.get("X-Voice-Token") or "").strip()

    def do_OPTIONS(self):
        self.send_response(204)
        origin = self.headers.get("Origin")
        if origin in ALLOWED_ORIGINS:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers",
                         "Content-Type, Authorization, X-Voice-Token")
        self.send_header("Access-Control-Max-Age", "86400")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path != "/api/convai-tool":
            self._send_json(404, {"error": "not-found"})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        try:
            raw = self.rfile.read(max(0, length))
            body = json.loads(raw.decode("utf-8", "replace")) if raw else {}
        except Exception:
            self._send_json(400, {"error": "bad-json"})
            return
        if not isinstance(body, dict):
            self._send_json(400, {"error": "bad-json"})
            return
        token = str(body.get("token") or "")
        fp = _token_fingerprint(token) if token else ""
        kind, user = authenticate_token(token)
        if kind is None:
            log.info("convai-tool rejected: bad token (%s)",
                     fp[:8] if fp else "none")
            self._send_json(401, {"error": "unauthorised"})
            return
        tool = str(body.get("tool") or "")
        # Voice heartbeats arrive every 20 s during a call; they
        # are metering, not tool work, so they skip the tool rate
        # limit (auth and role checks still apply).
        if tool not in ("voice_session_heartbeat",
                        "voice_session_end") and \
                not _rate_ok(fp, RATE_LIMIT_MAX_CALLS):
            log.warning("convai-tool rate-limited: %s", fp[:8])
            self._send_json(429, {"error": "rate-limited"})
            return
        params = body.get("params") or {}
        if not isinstance(params, dict):
            params = {}
        if tool not in TOOLS:
            log.info("convai-tool rejected: unknown tool %r", tool[:40])
            self._send_json(400, {"error": "unknown-tool"})
            return
        allowed, why, err = _tool_allowed(kind, user, tool)
        if not allowed:
            log.info("convai-tool forbidden: %s for %s", tool, fp[:8])
            self._send_json(403, {"error": err or "forbidden",
                                  "message": why})
            return
        muse_allowed = _muse_allowed(kind, user)
        orchestration_allowed = _orchestration_allowed(kind, user)
        address_name = _address_name(kind, user)
        is_owner = _is_owner(kind, user)
        if tool == "web_search":
            result = _handle_web_search(params, address_name)
            log.info("convai-tool web_search ok for %s", fp[:8])
            self._send_json(200, {"result": result})
            return
        if tool == "delegate_to_orchestration":
            job_id, ack = _start_delegate(params, fp, muse_allowed,
                                          orchestration_allowed,
                                          address_name, is_owner)
            if not job_id:
                self._send_json(200, {"result": ack})
                return
            self._send_json(200, {"job_id": job_id, "ack": ack,
                                  "result": ack})
            return
        if tool == "voice_session_start":
            status, payload = _voice_session_start(kind, user)
            self._send_json(status, payload)
            return
        if tool == "voice_session_heartbeat":
            status, payload = _voice_session_heartbeat(
                kind, user, str(params.get("session_id") or ""))
            self._send_json(status, payload)
            return
        if tool == "voice_session_end":
            status, payload = _voice_session_end(
                kind, user, str(params.get("session_id") or ""))
            self._send_json(status, payload)
            return
        if tool == "chat":
            # Count a genuinely new message against the daily
            # text limit. Confirmation continuations and busy
            # reuses of a running job do not count again.
            message = str(params.get("message") or "").strip()
            continuation = bool(params.get("confirmed")) or \
                bool(params.get("force_direct"))
            if message and not continuation and \
                    _running_job_for(fp) is None:
                ok, why, err = _check_and_count_text_message(kind, user)
                if not ok:
                    self._send_json(403, {"error": err,
                                          "message": why})
                    return
            job_id, ack = _start_chat(params, fp, muse_allowed,
                                      orchestration_allowed,
                                      address_name, is_owner)
            if not job_id:
                self._send_json(200, {"result": ack})
                return
            self._send_json(200, {"job_id": job_id, "ack": ack,
                                  "result": ack})
            return

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path != "/api/convai-tool":
            self._send_json(404, {"error": "not-found"})
            return
        query = urllib.parse.parse_qs(parsed.query)
        job_id = (query.get("job") or [""])[0]
        if not job_id:
            self._send_json(400, {"error": "missing-job"})
            return
        token = self._bearer_token()
        fp = _token_fingerprint(token) if token else ""
        kind, user = authenticate_token(token)
        if kind is None:
            self._send_json(401, {"error": "unauthorised"})
            return
        if not _rate_ok(fp, RATE_LIMIT_MAX_POLLS):
            self._send_json(429, {"error": "rate-limited"})
            return
        _sweep_jobs()
        with _jobs_lock:
            job = _jobs.get(job_id)
        if job is None or job["token_fp"] != fp:
            self._send_json(404, {"error": "unknown-job"})
            return
        # The token authorising the job must still be permitted for
        # that job's tool (a role change revokes polling too).
        job_tool = ("chat" if job.get("task") == "chat"
                    else "delegate_to_orchestration")
        allowed, why, err = _tool_allowed(kind, user, job_tool)
        if not allowed:
            self._send_json(403, {"error": err or "forbidden",
                                  "message": why})
            return
        payload = {"job_id": job["job_id"],
                   "status": job["status"],
                   "kind": job["kind"],
                   "result": job["result"]}
        if job.get("media"):
            payload["media"] = job["media"]
        self._send_json(200, payload)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    _load_tokens_env()
    log.info("convai-tool API listening on %s:%d (bot dir %s)",
             HOST, PORT, BOT_DIR)
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
