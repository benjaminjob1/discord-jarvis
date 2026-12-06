#!/usr/bin/env python3
"""Model routing for the bridge bots (Telegram and Discord).

OpenCode Go has NO built-in auto-router: every request names a model
explicitly, so routing lives here and in orchestrator.py, in the
direct-reply path. The orchestrator (orchestrator.py) decides per
message; this module holds the tier constants, the cheap heuristic
used by the orchestrator's fast paths, the /model command, and the
reply annotations (Fable no-credits note, model tag, fan-out report).

Tiers:
  cheap  — Claude Haiku 5.5 (claude-haiku-5-5), $0.10 in / $0.50 out
           per 1M, fast, good for plain chat. On Go.
  strong — Fable 5.2 (claude-fable-5-2), $8 in / $40 out per 1M, the
           strong model for hard messages. Pay-as-you-go ONLY, not on
           Go: the Go models endpoint does not list it, so it is called
           through the pay-as-you-go base URL
           https://opencode.ai/inference (verified from OpenCode's
           official Harnesses doc: pay-as-you-go is served from
           /inference, Go from /inference/go; the Anthropic Messages
           path is /anthropic/v1/messages). Same Personal API key —
           billing is workspace-level Console credits.
  fallback — Gemini 4 Argon (gemini-4-argon), $4 in / $20 out per 1M,
           on Go. When a Fable call fails because there are no Console
           credits (402/403/entitlement), the orchestrator answers with
           Argon via Go instead (once, never a loop), then Gemini,
           then the inbox relay. Argon is also the explicit /model
           argon choice.

The strong model is configurable via OPENCODE_STRONG_MODEL (default
claude-fable-5-2); OPENCODE_MODEL is honoured as a fallback for it, so
an existing explicit model choice keeps working. The code still works
with gemini-4-argon as the strong-model value (Go Google endpoint).
No env var is needed for the cheap tier.

Heuristic (route_model, also the orchestrator's fast path): a message
goes to the STRONG model if ANY of these hold, otherwise to the CHEAP
model:
  1. longer than 600 characters;
  2. contains a fenced code block (```);
  3. contains a code marker: def, class, import, function, traceback,
     exception, debug, compile, syntax, udon, refactor, "stack trace",
     "error:", or a .py/.cs/.js/.ts filename;
  4. longer than 150 characters AND contains a complex-task marker:
     explain, compare, design, architect, optimise/optimize,
     troubleshoot, analyse/analyze, "step by step", "pros and cons",
     "trade-off"/"tradeoff", "should i", "how do/does/can i/we/you",
     "why do/does/is/are/did";
  5. asks three or more questions ("?" appears 3+ times).
Short plain chat, greetings and simple questions go to Haiku. The
complex-task words only count for messages over 150 characters, so a
short "explain X" still goes to Haiku.

/model command (see parse_model_command): "/model <name> <message>"
forces that model for that one message only; "/model" on its own shows
the current mode; "/model auto <message>" (or no override) routes
automatically. Valid names: haiku, argon, fable, auto. An explicit
/model fable is attempted for real (pay-as-you-go path); if Fable is
unavailable the bot says briefly that it needs Console credits first
and does NOT answer with another model for that message.

Reply annotations (text replies only — never in voice output):
  * Fable no-credits note: when a reply fell back from Fable to Argon
    specifically because there are no Console credits, one short line
    is appended (at most once per hour per bot, tracked in memory on
    the bridge). Fallbacks for other reasons get no note.
  * Model tag: Argon is the middle/default model, so Argon replies
    carry no tag. Haiku and Fable replies get one short trailing line
    ("— via Haiku" / "— via Fable") naming the model that actually
    produced the answer, after any fallback.
  * Fan-out report: when sub-agents ran, the report is a tree inside
    the reply message (see orchestrator.format_fanout_tree): each
    worker line shows its assignment (a few words) and its model,
    nested workers indented under their parent.
"""

from __future__ import annotations

import os
import re
import time

CHEAP_MODEL = "claude-haiku-5-5"
CHEAP_MODEL_NAME = "Claude Haiku 5.5"
FABLE_MODEL = "claude-fable-5-2"
FABLE_MODEL_NAME = "Fable 5.2"
ARGON_MODEL = "gemini-4-argon"
ARGON_MODEL_NAME = "Gemini 4 Argon"
STRONG_MODEL_DEFAULT = FABLE_MODEL

# Models that are pay-as-you-go only and must go through the
# pay-as-you-go base URL, never the Go endpoint. Fable is the only one
# wired today; add another model here (not to the Go path) if one is
# ever verified as pay-as-you-go only.
PAYGO_ONLY_MODELS = frozenset({FABLE_MODEL})

LONG_MESSAGE_CHARS = 600
COMPLEX_MIN_CHARS = 150

# Throttle for the Fable no-credits note: at most one note per bot per
# hour, so it informs Ben without nagging on every hard message while
# credits are empty.
FABLE_NOTE_INTERVAL_SECONDS = 3600

_CODE_RE = re.compile(
    r"(?i)\b(def|class|import|function|traceback|exception|debug|compile"
    r"|syntax|udon|refactor|stack trace|script|python|javascript"
    r"|typescript|code)\b|c#|c\+\+|error:|\.(py|cs|js|ts)\b")
_COMPLEX_RE = re.compile(
    r"(?i)\b(explain|compare|design|architect|optimis|optimize"
    r"|troubleshoot|analys|analyze|step[- ]by[- ]step|pros and cons"
    r"|trade[- ]off|should i|how (do|does|can) (i|we|you)"
    r"|why (do|does|is|are|did))\b")


def strong_model() -> str:
    """The strong-tier model id: OPENCODE_STRONG_MODEL, else
    OPENCODE_MODEL (an existing explicit choice), else claude-fable-5-2."""
    return (os.environ.get("OPENCODE_STRONG_MODEL", "").strip()
            or os.environ.get("OPENCODE_MODEL", "").strip()
            or STRONG_MODEL_DEFAULT)


def contains_code_marker(text: str) -> bool:
    return bool(_CODE_RE.search(text or ""))


def contains_complex_marker(text: str) -> bool:
    return bool(_COMPLEX_RE.search(text or ""))


def route_model(text: str) -> str:
    """Pick the model for one message. Returns CHEAP_MODEL or
    strong_model(); see the module docstring for the exact heuristic."""
    t = text or ""
    if len(t) > LONG_MESSAGE_CHARS:
        return strong_model()
    if "```" in t:
        return strong_model()
    if contains_code_marker(t):
        return strong_model()
    if len(t) > COMPLEX_MIN_CHARS and contains_complex_marker(t):
        return strong_model()
    if t.count("?") >= 3:
        return strong_model()
    return CHEAP_MODEL


def model_mode_text() -> str:
    """Short text for a bare /model: the current routing mode."""
    return (
        "Model routing is automatic: quick chat uses "
        f"{CHEAP_MODEL_NAME}, harder messages use {strong_model()} "
        "(Fable via Console credits, falling back to Argon on Go). "
        "Force one message with /model haiku <message>, "
        "/model argon <message> or /model fable <message>."
    )


FABLE_REPLY = ("Fable needs Console credits first, so I can't use it yet.")


def parse_model_command(text: str) -> tuple[str, str]:
    """Parse a leading /model command (the @username suffix, if any,
    must already be stripped). Returns (name, message):
      ("show", "")    — bare "/model" (or "/model auto" with no message)
      ("haiku", msg)  — "/model haiku <message>"
      ("argon", msg)  — "/model argon <message>"
      ("fable", msg)  — "/model fable <message>" (attempted for real via
                        the pay-as-you-go path; FABLE_REPLY if it is
                        unavailable)
      ("auto", msg)   — "/model auto <message>"
      ("unknown", name) — "/model <anything else> ..."
    A valid name with no message returns ("needs-message", name)."""
    stripped = (text or "").strip()
    if not stripped.lower().startswith("/model"):
        return ("not-a-command", stripped)
    rest = stripped[len("/model"):].strip()
    if not rest:
        return ("show", "")
    parts = rest.split(None, 1)
    name = parts[0].lower()
    message = parts[1].strip() if len(parts) > 1 else ""
    if name == "auto" and not message:
        return ("show", "")
    if name == "fable":
        if not message:
            return ("needs-message", name)
        return ("fable", message)
    if name in ("haiku", "argon", "auto"):
        if not message:
            return ("needs-message", name)
        return (name, message)
    return ("unknown", name)


def resolve_model(name: str) -> str | None:
    """Model id for a /model name, or None for automatic routing."""
    if name == "haiku":
        return CHEAP_MODEL
    if name == "argon":
        return ARGON_MODEL
    if name == "fable":
        return FABLE_MODEL
    return None


# --- Reply annotations -------------------------------------------------

# Default Fable no-credits note (one short line). Bots may override it
# with their own voice via the bridge's `fable_note` attribute (the
# per-bot config in bot.py); the default is neutral and fits either.
DEFAULT_FABLE_NOTE = ("Quick note: Fable needs Console credits, "
                      "so Argon answered instead.")


def fable_note_for(bridge) -> str:
    """The no-credits note line for this bot (its own voice if the
    bridge carries one, else the neutral default)."""
    return getattr(bridge, "fable_note", None) or DEFAULT_FABLE_NOTE


def should_send_fable_note(bridge) -> bool:
    """True if the Fable no-credits note may be sent now (at most once
    per hour per bot). Updates the bridge's in-memory last-noted time
    when it returns True. The bridge is one process per bot, so the
    timestamp is naturally per-bot."""
    now = time.monotonic()
    last = getattr(bridge, "_fable_note_last_ts", None)
    if last is not None and now - last < FABLE_NOTE_INTERVAL_SECONDS:
        return False
    bridge._fable_note_last_ts = now
    return True


def model_display_name(model: str | None) -> str:
    """Short display name for a model id ("Haiku", "Fable", "Argon",
    "Gemini", or the raw id for anything else)."""
    if model == CHEAP_MODEL:
        return "Haiku"
    if model == FABLE_MODEL:
        return "Fable"
    if model == ARGON_MODEL:
        return "Argon"
    if model and model.startswith("gemini-"):
        return "Gemini"
    return model or "?"


def model_tag(model: str | None) -> str | None:
    """Trailing model-indicator line for a text reply, or None when the
    answering model carries no tag (Argon is the middle/default model;
    Gemini fallback replies are untagged too). Reflects the model that
    actually produced the answer, after any fallback."""
    if model == CHEAP_MODEL:
        return "— via Haiku"
    if model == FABLE_MODEL:
        return "— via Fable"
    return None
