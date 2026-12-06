#!/usr/bin/env python3
"""Orchestrator for the bridge bots (Telegram and Discord).

Two tiers, split by who is clever enough for the decision:

  Tier 1 — Claude Haiku 5.5 (cheap, Go). Simple classification and
  simple answers ONLY. It decides which bucket a message falls into
  (plain chat, code, image, video, voice, search, forward to Muse)
  and it answers simple messages directly. That is all it decides.
  Haiku NEVER decides fan-out, writes worker briefs, or judges whether
  a task is complex enough to split.

  Tier 2 — the strong model (Fable 5.2 by default, pay-as-you-go;
  Argon via Go when credits are absent — NEVER Haiku for these
  decisions). Every judgment call: deciding whether to fan out into
  sub-agents, how to split the work, what each worker is told to do,
  and which model each worker gets. A worker that needs to reason hard
  never runs on Haiku just because it is cheap; the strong model picks
  each worker's model to fit its subtask (simple subtasks get Haiku,
  hard subtasks get the strong model). The confirmation question
  itself (reason + ask Ben) is composed by the strong model, not
  Haiku.

A triage step (tier 1) runs first on every incoming message that
passes the group-gating check. The orchestrator decides which handler
runs; the existing handlers do the work (pic/picture triggers, /voice,
/search, tell-Muse forwarding).

Routes: chat_simple (Haiku answers), chat_hard (strong model answers),
code (strong model), image (image generation), video (video
generation), voice (STT plus voice reply), search (web search),
forward_to_muse (relay to main Muse).

Fast paths — obvious messages skip the triage call entirely:
  * an explicit command (context["command"]) goes straight to its
    handler (image / video / search / voice);
  * a message matching the tell-Muse pattern goes straight to
    forward_to_muse;
  * a voice note (context["has_voice"]) goes straight to voice;
  * a very short plain message (60 characters or fewer, no code block)
    goes straight to Haiku (chat_simple);
  * a message containing a fenced code block (```) goes straight to
    the strong model (code);
  * a message over 600 characters goes straight to the strong model
    (chat_hard).
Only the ambiguous middle ground gets a triage call. If triage is
uncertain (confidence below 0.5) or the triage call fails, the
orchestrator defaults to the strong model — the safe choice, never a
cheap wrong answer. Fast-path strong messages are single answers; the
tier-2 planning call runs only for triaged chat_hard/code messages.

Multi-subagent fan-out: for chat_hard/code tasks that are large AND
split into clearly independent parts (research from several angles;
design with separate lore/mechanics/asset parts; code plus tests plus
review), tier 2 may propose a fan-out of at most 3 sub-agents, each
with its own model, run in parallel and combined into one reply. A
single straightforward question always gets a single direct answer,
never a fan-out. Confirmation gate: when tier 2 says fan-out is
warranted but is NOT certain (the task might be simple, the split
might produce conflicting results, or it would cost noticeably more),
the bot does NOT fan out silently — it replies with the reason it is
considering fan-out and asks Ben for confirmation first (a yes/no
question, composed by the strong model), and holds the task. The
caller tracks one pending confirmation per chat; Ben's next message
in that chat confirms or declines it. A "no" means the original
message is answered directly with a single model.

Nested sub-agents: a worker may itself spin up sub-agents, up to a
maximum depth of 2 levels below the orchestrator (orchestrator ->
worker -> sub-worker, no deeper). Only workers running on the strong
model may propose a split (Haiku workers always answer directly —
Haiku never decides fan-out, at any level). Caps per user message: at
most 3 children per parent, at most 9 workers total across all levels.
A worker at max depth, or one whose split would break a cap, answers
directly instead of fanning out. The same rules apply at every level:
the confirmation gate, the graceful fallback chain, and the model tag
rules.

Tree report: the fan-out report is a tree inside the bot's reply
message, not a new message per level. Each worker line shows its
assignment (a few words) and its model; nested workers appear
indented under their parent worker. In the tree every worker shows
its model, including Argon. The bot edits its own reply message as
nesting happens (the caller sends the reply with the first level,
then edits it to add nested lines as sub-workers spawn and finish);
if an edit fails the last good version is left in place, never a new
message per level. The final edited message shows the full tree plus
the combined answer.

The /model command overrides the orchestrator for that one message
(see routing.parse_model_command); it is handled before orchestrate()
is ever called, so no fan-out applies to it.

The strong model is configurable via OPENCODE_STRONG_MODEL (default
claude-fable-5-2, pay-as-you-go; see routing.py). Fable failures fall
back to Argon via Go inside opencode.opencode_chat; run_fan_out
reports whether any call fell back for missing credits so the caller
can add the (throttled) no-credits note.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re

from routing import (ARGON_MODEL, CHEAP_MODEL, FABLE_MODEL,
                     LONG_MESSAGE_CHARS, model_display_name, strong_model)
from opencode import opencode_chat, opencode_reply

log = logging.getLogger("orchestrator")

ROUTES = ("chat_simple", "chat_hard", "code", "image", "video", "voice",
          "search", "forward_to_muse")
CHAT_ROUTES = ("chat_simple", "chat_hard", "code")
FANOUT_ROUTES = ("chat_hard", "code")  # only these may fan out

FAST_PATH_MAX_CHARS = 60
MAX_FANOUT_PARTS = 3
MAX_CHILDREN_PER_PARENT = 3
MAX_WORKERS_TOTAL = 9
MAX_FANOUT_DEPTH = 2  # orchestrator -> worker (depth 1) -> sub-worker (2)
TRIAGE_MODEL = CHEAP_MODEL  # Haiku via Go: cheap, fast, in the allowance
UNCERTAIN_CONFIDENCE = 0.5  # below this, triage is uncertain -> strong

_COMMAND_ROUTES = {
    "image": "image",
    "video": "video",
    "search": "search",
    "voice": "voice",
}

# --- Confirmation parsing ---------------------------------------------
# Ben's next message in a chat with a pending fan-out confirmation
# answers it. Prefix matching: the first recognised phrase wins
# (longest phrase first, so "just answer" beats "just").

_YES_PREFIXES = (
    "yes please", "yeah go ahead", "yes go ahead", "let's do it",
    "go for it", "go ahead", "please do", "do it", "proceed",
    "confirmed", "fan out", "yes", "yeah", "yep", "yup", "sure",
    "okay", "ok",
)
_NO_PREFIXES = (
    "just answer", "just reply", "answer directly",
    "answer it directly", "don't", "do not", "not really",
    "no thanks", "nope", "nah", "skip it", "no",
)


def parse_confirmation(text: str) -> str | None:
    """"yes" / "no" / None for a reply to a pending fan-out
    confirmation. Anything else (a new question, an unrelated message)
    returns None and the pending confirmation is dropped."""
    t = (text or "").strip().lower().rstrip(".!?,")
    if not t:
        return None
    for phrase in sorted(_NO_PREFIXES, key=len, reverse=True):
        if t == phrase or t.startswith(phrase + " ") or t.startswith(phrase + ","):
            return "no"
    for phrase in sorted(_YES_PREFIXES, key=len, reverse=True):
        if t == phrase or t.startswith(phrase + " ") or t.startswith(phrase + ","):
            return "yes"
    return None


# --- Fast paths --------------------------------------------------------

def fast_path(text: str, context: dict | None) -> dict | None:
    """Fast-path decision for an obvious message, or None when the
    message needs triage. `context` carries is_reply, has_voice,
    has_photo and command (the command name if the message is an
    explicit command, else None). Returns a decision dict like
    orchestrate() does, with "via": "fast_path"."""
    ctx = context or {}
    command = ctx.get("command")
    if command in _COMMAND_ROUTES:
        return {"action": "answer", "route": _COMMAND_ROUTES[command],
                "model": None, "via": "fast_path"}
    t = text or ""
    # Tell-Muse is a deterministic pattern — no triage needed. (The
    # import is local: addressing has no imports from this module.)
    from addressing import detect_tell_muse
    if detect_tell_muse(t):
        return {"action": "answer", "route": "forward_to_muse",
                "model": None, "via": "fast_path"}
    if ctx.get("has_voice"):
        return {"action": "answer", "route": "voice",
                "model": None, "via": "fast_path"}
    if "```" in t:
        return {"action": "answer", "route": "code",
                "model": strong_model(), "via": "fast_path"}
    if len(t) > LONG_MESSAGE_CHARS:
        return {"action": "answer", "route": "chat_hard",
                "model": strong_model(), "via": "fast_path"}
    if len(t) <= FAST_PATH_MAX_CHARS:
        return {"action": "answer", "route": "chat_simple",
                "model": CHEAP_MODEL, "via": "fast_path"}
    return None


# --- Tier 1: Haiku classification only ---------------------------------

def parse_triage_response(text: str) -> dict | None:
    """Parse a tier-1 triage reply (JSON, optionally wrapped in a
    fenced code block or prose) into {"route", "confidence"}. Tier 1
    only classifies — any "model" or "fan_out" key in the reply is
    ignored (Haiku never decides those). Returns None when there is no
    usable JSON or the route is unknown."""
    if not text:
        return None
    raw = text.strip()
    data = None
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        start = raw.find("{")
        if start >= 0:
            try:
                data, _ = json.JSONDecoder().raw_decode(raw[start:])
            except (json.JSONDecodeError, ValueError):
                data = None
    if not isinstance(data, dict):
        return None
    route = data.get("route")
    if route not in ROUTES:
        return None
    try:
        confidence = float(data.get("confidence", UNCERTAIN_CONFIDENCE))
    except (TypeError, ValueError):
        confidence = UNCERTAIN_CONFIDENCE
    return {
        "route": route,
        "confidence": max(0.0, min(1.0, confidence)),
    }


TRIAGE_SYSTEM_PROMPT = (
    "You are the triage classifier for Ben's personal AI assistant. "
    "Read Ben's message and the context, and reply with ONLY a JSON "
    "object (no other text): {\"route\": ..., \"confidence\": 0.0-1.0}. "
    "Routes: chat_simple (short plain chat, greetings, simple "
    "questions), chat_hard (long, complex or reasoning questions), "
    "code (writing, debugging or explaining code), image (Ben wants an "
    "image generated), video (Ben wants a video generated), voice (Ben "
    "wants a voice reply), search (Ben wants a web search), "
    "forward_to_muse (Ben is asking to pass something on to Muse, the "
    "main assistant — e.g. 'tell Muse...'). confidence: how sure you "
    "are (0-1); below 0.5 the orchestrator defaults to the strong "
    "model. You only classify — you never decide whether to split a "
    "task, write worker briefs, or pick models."
)


async def triage_via_go(bridge, text: str, context: dict | None) -> dict | None:
    """Run the tier-1 Haiku triage call. Returns the parsed decision
    or None (no key, call failed, or unparsable — the caller defaults
    to the strong model). Never raises."""
    if not getattr(bridge, "opencode_key", ""):
        return None
    ctx = context or {}
    user_text = (
        f"Message: {text}\n"
        f"Context: reply={bool(ctx.get('is_reply'))}, "
        f"voice_note={bool(ctx.get('has_voice'))}, "
        f"photo={bool(ctx.get('has_photo'))}, "
        f"command={ctx.get('command') or 'none'}"
    )
    try:
        raw = await opencode_reply(
            bridge.opencode_key, TRIAGE_MODEL, TRIAGE_SYSTEM_PROMPT,
            user_text, bridge.opencode_session)
    except Exception as exc:  # noqa: BLE001 - triage failure -> strong
        log.warning("Triage call failed: %s", exc)
        return None
    if not raw:
        return None
    decision = parse_triage_response(raw)
    if decision is None:
        log.warning("Triage reply did not parse as a routing decision")
    return decision


# --- Tier 2: strong-model planning (the judgment calls) ----------------

def _normalise_model(name) -> str:
    """A planner/worker model name to a real model id. Haiku stays
    Haiku; the strong model (or its aliases fable/argon) stays the
    strong model; anything unknown defaults to the strong model (safe
    choice — a hard subtask never lands on Haiku by accident)."""
    if not isinstance(name, str):
        return strong_model()
    n = name.strip().lower()
    if n in (CHEAP_MODEL, "haiku", "claude-haiku-5-5"):
        return CHEAP_MODEL
    return strong_model()


def _normalise_parts(raw) -> list[dict]:
    """Validate a parts list from a planner/worker reply. Each part
    needs a title (a few words) and a self-contained prompt; the model
    is the planner's choice (Haiku for simple subtasks, strong for
    hard ones). Capped at 3 parts."""
    parts = []
    if not isinstance(raw, list):
        return parts
    for part in raw:
        if not isinstance(part, dict):
            continue
        prompt = (part.get("prompt") or "").strip()
        if not prompt:
            continue
        parts.append({
            "title": (part.get("title") or "a part").strip() or "a part",
            "prompt": prompt,
            "model": _normalise_model(part.get("model")),
        })
        if len(parts) >= MAX_FANOUT_PARTS:
            break
    return parts


def _planner_prompt() -> str:
    strong = strong_model()
    return (
        "You are the planning tier for Ben's personal AI assistant. "
        "You make the judgment calls: whether a task should be split "
        "into sub-agents, how to split it, what each worker is told "
        "to do, and which model each worker gets. Read Ben's message "
        "and reply with ONLY a JSON object (no other text): "
        "{\"fan_out\": {\"warranted\": true/false, \"certain\": "
        "true/false, \"reason\": \"one sentence on why splitting "
        "helps\", \"confirm_question\": \"the full yes/no question to "
        "Ben if you are not certain (the reason, the split, and the "
        "ask)\", \"parts\": [{\"title\": \"a few words, e.g. 'lore'\", "
        "\"prompt\": \"the self-contained instruction for that part\", "
        "\"model\": \"claude-haiku-5-5\" or \"" + strong + "\"}]}} — at "
        "most 3 parts. Set warranted true only for tasks that are "
        "large AND split into clearly independent parts (research "
        "from several angles; design with separate lore, mechanics "
        "and asset parts; code plus tests plus review). 'certain': "
        "true only when the split is clearly right; false when the "
        "task might be simple, the parts might conflict, or it would "
        "cost noticeably more — then the bot asks Ben first. Assign "
        "each part the model that fits it: Haiku for simple subtasks, "
        "the strong model for hard ones — never give a hard subtask "
        "to Haiku. Never fan out a single straightforward question."
    )


def parse_planner_response(text: str) -> dict | None:
    """Parse a tier-2 planner reply into {"warranted", "certain",
    "reason", "confirm_question", "parts"}. Returns None when there
    is no usable JSON or no fan_out block."""
    if not text:
        return None
    raw = text.strip()
    data = None
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        start = raw.find("{")
        if start >= 0:
            try:
                data, _ = json.JSONDecoder().raw_decode(raw[start:])
            except (json.JSONDecodeError, ValueError):
                data = None
    if not isinstance(data, dict):
        return None
    fan_out = data.get("fan_out")
    if not isinstance(fan_out, dict):
        return None
    parts = _normalise_parts(fan_out.get("parts"))
    if not fan_out.get("warranted") or not parts:
        return {"warranted": False, "certain": False, "reason": "",
                "confirm_question": "", "parts": []}
    return {
        "warranted": True,
        "certain": bool(fan_out.get("certain")),
        "reason": (fan_out.get("reason") or "").strip(),
        "confirm_question": (fan_out.get("confirm_question") or "").strip(),
        "parts": parts,
    }


async def plan_fan_out(bridge, text: str) -> dict | None:
    """Run the tier-2 planning call (strong model; Fable falls back
    to Argon via opencode_chat when credits are absent — never Haiku
    for these decisions). Returns the parsed plan or None (no key,
    call failed, or unparsable — the caller answers directly with the
    strong model). Never raises."""
    if not getattr(bridge, "opencode_key", ""):
        return None
    try:
        reply, _flag, _actual = await opencode_chat(
            bridge.opencode_key, strong_model(), bridge.system_prompt,
            f"Ben's message: {text}\n\n{_planner_prompt()}",
            bridge.opencode_session)
    except Exception as exc:  # noqa: BLE001 - planning failure -> direct
        log.warning("Tier-2 planning call failed: %s", exc)
        return None
    if not reply:
        return None
    plan = parse_planner_response(reply)
    if plan is None:
        log.warning("Tier-2 planning reply did not parse")
    return plan


def _strong_default(via: str) -> dict:
    """The safe default decision: single answer, strong model."""
    return {"action": "answer", "route": "chat_hard",
            "model": strong_model(), "via": via}


async def orchestrate(bridge, text: str, context: dict | None = None,
                      model_override: str | None = None,
                      triage_fn=None, plan_fn=None) -> dict:
    """Decide how one message is answered. Returns a decision dict:
      {"action": "answer"|"fan_out"|"confirm_fan_out",
       "route": one of ROUTES,
       "model": the model id for a chat answer (None for handler routes),
       "parts": fan-out parts (fan_out / confirm_fan_out only),
       "reason": the fan-out reason (fan_out / confirm_fan_out only),
       "confirm_question": the strong model's confirmation question
         (confirm_fan_out only, may be ""),
       "via": "override"|"fast_path"|"tier1"|"tier2"|"default"}
    Order: /model override, then fast paths, then the tier-1 Haiku
    classification, then — for triaged chat_hard/code only — the
    tier-2 strong-model planning call, then the strong default when
    triage is uncertain or fails. Fan-out only ever comes from tier 2,
    only for chat_hard/code, and only when tier 2 says it is
    warranted; when tier 2 is not certain about it, the action is
    "confirm_fan_out" (ask Ben first) instead of "fan_out"."""
    if model_override:
        return {"action": "answer",
                "route": ("chat_simple" if model_override == CHEAP_MODEL
                          else "chat_hard"),
                "model": model_override, "via": "override"}
    decision = fast_path(text, context)
    if decision is not None:
        return decision
    fn = triage_fn or triage_via_go
    try:
        triage = await fn(bridge, text, context)
    except Exception as exc:  # noqa: BLE001 - triage failure -> strong
        log.warning("Triage failed: %s", exc)
        triage = None
    if triage is None or triage.get("confidence", 0) < UNCERTAIN_CONFIDENCE:
        return _strong_default("default")
    route = triage["route"]
    if route == "chat_simple":
        # Tier 1 answers simple messages directly.
        return {"action": "answer", "route": route, "model": CHEAP_MODEL,
                "via": "tier1"}
    if route not in FANOUT_ROUTES:
        return {"action": "answer", "route": route, "model": None,
                "via": "tier1"}
    # chat_hard / code: tier 2 decides single answer vs fan-out.
    planner = plan_fn or plan_fan_out
    try:
        plan = await planner(bridge, text)
    except Exception as exc:  # noqa: BLE001 - planning failure -> direct
        log.warning("Tier-2 planning failed: %s", exc)
        plan = None
    if plan is None or not plan.get("warranted"):
        return {"action": "answer", "route": route,
                "model": strong_model(), "via": "tier2"}
    base = {"route": route, "model": strong_model(),
            "parts": plan["parts"], "reason": plan["reason"],
            "confirm_question": plan.get("confirm_question", ""),
            "via": "tier2"}
    if plan["certain"]:
        return {"action": "fan_out", **base}
    return {"action": "confirm_fan_out", **base}


# --- Fan-out: workers, nesting, tree ------------------------------------

DEFAULT_FANOUT_REASON = "The parts are independent, so they could run in parallel."

# Neutral confirmation question. Bots may override it with their own
# voice via the bridge's `fanout_confirm_template` attribute (the
# per-bot config in bot.py). Placeholders: {reason}, {n}, {titles}.
# The strong model's own confirm_question (from tier 2 or a worker)
# is used first when present; this template is the fallback.
FANOUT_CONFIRM_TEMPLATE = (
    "{reason} I could split this into {n} parts — {titles} — and run "
    "them in parallel, then combine the answers. It would cost a bit "
    "more. Want me to go ahead? (yes / no)"
)

# Shown under the tree while nested work is still running; the caller
# replaces the whole message with the final answer + tree when done.
INTERIM_SUFFIX = ("\n\nWorking on the split parts — this message will "
                  "update as they finish.")


def format_fanout_confirmation(bridge, reason: str, parts: list[dict],
                               confirm_question: str = "") -> str:
    """The confirmation question for an uncertain fan-out. The strong
    model's own question is used when present (it composed the reason
    and the ask); otherwise the bot's template is filled in."""
    if (confirm_question or "").strip():
        return confirm_question.strip()
    template = (getattr(bridge, "fanout_confirm_template", None)
                or FANOUT_CONFIRM_TEMPLATE)
    titles = ", ".join(p.get("title", "a part") for p in parts)
    return template.format(
        reason=(reason or DEFAULT_FANOUT_REASON),
        n=len(parts), titles=titles)


def pending_fanout_entry(text: str, decision: dict,
                         nested: dict | None = None) -> dict:
    """One pending fan-out confirmation for a chat: the original
    message plus the plan, so Ben's next message can confirm or
    decline it. The caller stores one of these per chat id. `nested`
    carries the in-flight fan-out state for a nested split (see
    run_fan_out's needs_confirmation payload); None for a top-level
    confirmation. The caller adds "message_ref" (how to edit the
    reply message on resume) after sending the question."""
    return {
        "text": text,
        "parts": decision["parts"],
        "reason": decision.get("reason", ""),
        "confirm_question": decision.get("confirm_question", ""),
        "route": decision["route"],
        "model": decision["model"],
        "nested": nested,
    }


def _count_nodes(nodes: list[dict]) -> int:
    return sum(1 + _count_nodes(n.get("children") or []) for n in nodes)


def format_fanout_tree(nodes: list[dict]) -> str:
    """The fan-out report tree: a header plus one line per worker —
    its assignment (a few words) and its model, nested workers
    indented two spaces under their parent. Every worker shows its
    model, including Argon. Example:
      — combined from 5 workers:
      • lore — Haiku
        • sources — Haiku
        • timeline — Argon
      • mechanics — Fable
      • asset list — Haiku"""
    lines = [f"— combined from {_count_nodes(nodes)} workers:"]
    _tree_lines(nodes, 0, lines)
    return "\n".join(lines)


def _tree_lines(nodes: list[dict], depth: int, lines: list[str]) -> None:
    for node in nodes:
        indent = "  " * depth
        lines.append(f"{indent}• {node.get('title', 'a part')} — "
                     f"{model_display_name(node.get('model'))}")
        _tree_lines(node.get("children") or [], depth + 1, lines)


def _worker_split_prompt(part: dict) -> str:
    """The prompt for a strong-model worker at a depth where it may
    itself split: answer the subtask, or — if it clearly splits into
    2-3 independent parts — reply with ONLY the split JSON. Haiku
    workers never get this prompt (they always answer directly)."""
    strong = strong_model()
    return (
        "You are a worker sub-agent. Your subtask: " + part["prompt"]
        + "\n\nFirst decide: does this subtask split into 2-3 clearly "
          "independent parts? If yes, reply with ONLY this JSON (no "
          "other text): {\"split\": true, \"certain\": true/false, "
          "\"reason\": \"one sentence on why splitting helps\", "
          "\"confirm_question\": \"the full yes/no question to Ben if "
          "you are not certain (the reason, the split, and the ask)\", "
          "\"parts\": [{\"title\": \"a few words\", \"prompt\": \"the "
          "self-contained instruction for that part\", \"model\": "
          "\"claude-haiku-5-5\" or \"" + strong + "\"}]} — at most 3 "
          "parts. 'certain': true only when the split is clearly "
          "right; false when it might be overkill, the parts might "
          "conflict, or it would cost noticeably more. Assign each "
          "part the model that fits it: Haiku for simple subtasks, "
          "the strong model for hard ones — never give a hard subtask "
          "to Haiku. If no split is warranted, just answer the "
          "subtask directly (no JSON, no mention of splitting)."
    )


def parse_worker_reply(text: str) -> tuple[str, dict | None]:
    """A worker's reply is either ("answer", None) — the text is the
    answer — or ("split", proposal) when the whole reply parses as a
    split JSON with a valid parts list. Anything else is an answer."""
    if not text:
        return "answer", None
    raw = text.strip()
    data = None
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        start = raw.find("{")
        if start >= 0:
            try:
                data, _ = json.JSONDecoder().raw_decode(raw[start:])
            except (json.JSONDecodeError, ValueError):
                data = None
    if not isinstance(data, dict) or data.get("split") is not True:
        return "answer", None
    parts = _normalise_parts(data.get("parts"))
    if not parts:
        return "answer", None
    return "split", {
        "certain": bool(data.get("certain")),
        "reason": (data.get("reason") or "").strip(),
        "confirm_question": (data.get("confirm_question") or "").strip(),
        "parts": parts,
    }


async def _run_worker(bridge, part: dict, depth: int) -> dict:
    """Run one worker. Returns {"kind": "answer", "title", "model",
    "text", "flag"} or {"kind": "split", "title", "model", "proposal",
    "flag"}. Only a strong-model worker below the max depth gets the
    split option; every other worker answers directly. "flag" is
    "no_credits" when the call fell back from Fable to Argon for
    missing Console credits."""
    can_split = (part["model"] == strong_model()
                 and depth < MAX_FANOUT_DEPTH)
    prompt = (_worker_split_prompt(part) if can_split else part["prompt"])
    reply, flag, actual = await opencode_chat(
        bridge.opencode_key, part["model"], bridge.system_prompt,
        prompt, bridge.opencode_session)
    if not reply:
        return {"kind": "failed", "title": part["title"],
                "model": part["model"], "flag": flag}
    if can_split:
        kind, proposal = parse_worker_reply(reply)
        if kind == "split":
            return {"kind": "split", "title": part["title"],
                    "model": actual or part["model"],
                    "proposal": proposal, "flag": flag}
    return {"kind": "answer", "title": part["title"],
            "model": actual or part["model"], "text": reply, "flag": flag}


async def _combine(bridge, text: str, leaves: list[dict]) -> tuple[str | None, str | None, str | None]:
    """Combine the leaf results into one reply (strong model, with
    the Fable -> Argon fallback). Returns (combined, flag, combiner).
    Falls back to joining the leaves with headers when the combine
    call fails."""
    combine_prompt = (
        "Combine the results below into one concise reply to Ben. "
        f"Original request: {text}\n"
        + "\n".join(f"Part {i + 1} ({p['title']}): {p['text']}"
                    for i, p in enumerate(leaves))
        + "\nWrite one coherent answer; keep it concise (a few "
          "sentences per part unless more is genuinely needed). Do not "
          "mention that sub-agents were used."
    )
    combined, flag, actual = await opencode_chat(
        bridge.opencode_key, strong_model(), bridge.system_prompt,
        combine_prompt, bridge.opencode_session)
    if combined:
        return combined, flag, actual
    return ("\n\n".join(f"{p['title']}: {p['text']}" for p in leaves),
            flag, actual)


async def run_fan_out(bridge, text: str, parts: list[dict], depth: int = 1,
                      workers_used: int = 0,
                      on_progress=None) -> dict:
    """Run a fan-out level: each part gets its own worker call, in
    parallel (at most 3 per parent), then the strong model combines
    the leaf results into one reply. Workers may themselves split
    (depth < 2, strong model only); nested splits run after their
    parent proposes them, and on_progress(nodes) is called whenever
    the tree gains a level so the caller can send/edit the reply
    message. Returns {"text": combined reply or None, "nodes": the
    tree (each {"title", "model", "children"}), "no_credits": True if
    any call fell back from Fable to Argon for missing Console
    credits, "combiner": the model that combined the answer (or
    None), "workers_used": total workers run, "needs_confirmation":
    None, or the nested-split payload when a worker was unsure about
    splitting (the caller asks Ben and resumes with resume_fan_out)}.
    If every part fails, "text" is None and the caller answers the
    message directly with a single model instead. Never raises."""
    results = await asyncio.gather(*[
        _run_worker(bridge, part, depth) for part in parts
    ])
    workers_used += len(parts)
    leaves: list[dict] = []
    nodes: list[dict] = []
    no_credits = False
    uncertain = None  # first uncertain split in this level (gates it)
    for part, res in zip(parts, results):
        if res.get("flag") == "no_credits":
            no_credits = True
        if res["kind"] == "answer":
            leaves.append({"title": res["title"], "model": res["model"],
                           "text": res["text"]})
            nodes.append({"title": res["title"], "model": res["model"],
                          "children": []})
        elif res["kind"] == "split":
            proposal = res["proposal"]
            over_cap = (workers_used + len(proposal["parts"])
                        > MAX_WORKERS_TOTAL)
            if over_cap:
                # Caps win: the worker answers its subtask directly.
                log.info("Nested split for %r refused: worker cap reached",
                         res["title"])
                reply, flag, actual = await opencode_chat(
                    bridge.opencode_key, part["model"],
                    bridge.system_prompt, part["prompt"],
                    bridge.opencode_session)
                if flag == "no_credits":
                    no_credits = True
                if reply:
                    leaves.append({"title": res["title"],
                                   "model": actual or part["model"],
                                   "text": reply})
                    nodes.append({"title": res["title"],
                                  "model": actual or part["model"],
                                  "children": []})
                continue
            if not proposal["certain"]:
                # Confirmation gate, at this level too. The first
                # uncertain split gates the level; any other uncertain
                # split in the same level is dropped with its parent
                # (its worker produced no answer). The payload is
                # built after the loop, so it includes every sibling
                # that already answered.
                if uncertain is None:
                    uncertain = {"parent": part, "proposal": proposal,
                                 "depth": depth,
                                 "workers_used": workers_used}
                continue
            # Certain split: run the sub-workers now. (Sub-workers run
            # at depth + 1, which is the max depth, so they never
            # propose a further split — no deeper confirmation can
            # arise from the recursion below.)
            nodes.append({"title": res["title"],
                          "model": res["model"], "children": []})
            if on_progress is not None:
                await on_progress([dict(n) for n in nodes])
            sub = await run_fan_out(
                bridge, text, proposal["parts"], depth + 1,
                workers_used, on_progress)
            workers_used = sub["workers_used"]
            if sub.get("no_credits"):
                no_credits = True
            nodes[-1]["children"] = sub["nodes"]
            leaves.extend(sub.get("leaves", []))
            if on_progress is not None:
                await on_progress([dict(n) for n in nodes])
        # "failed" workers are dropped silently; the combine uses the
        # parts that succeeded.
    if uncertain is not None:
        return {"text": None, "nodes": nodes, "no_credits": no_credits,
                "combiner": None, "workers_used": workers_used,
                "needs_confirmation": {
                    **uncertain,
                    "completed_leaves": list(leaves),
                    "completed_nodes": [dict(n) for n in nodes],
                    "no_credits": no_credits,
                }}
    if not leaves:
        return {"text": None, "nodes": nodes, "no_credits": no_credits,
                "combiner": None, "workers_used": workers_used,
                "needs_confirmation": None}
    combined, flag, actual = await _combine(bridge, text, leaves)
    if flag == "no_credits":
        no_credits = True
    return {"text": combined, "nodes": nodes, "leaves": leaves,
            "no_credits": no_credits, "combiner": actual,
            "workers_used": workers_used, "needs_confirmation": None}


async def resume_fan_out(bridge, pending: dict, confirmed: bool) -> dict:
    """Resume a fan-out held at a nested confirmation gate. `pending`
    is the entry from pending_fanout_entry (with "nested" set to the
    needs_confirmation payload from run_fan_out). On "yes" the
    proposed sub-workers run; on "no" the parent worker answers its
    subtask directly. The remaining leaves are then combined exactly
    as in run_fan_out. Returns the same dict shape (with
    "needs_confirmation" always None — a resumed fan-out does not ask
    again). Never raises."""
    nested = pending["nested"]
    proposal = nested["proposal"]
    parent = nested["parent"]
    leaves = list(nested["completed_leaves"])
    nodes = [dict(n) for n in nested["completed_nodes"]]
    no_credits = nested.get("no_credits", False)
    text = pending["text"]
    if confirmed:
        sub = await run_fan_out(
            bridge, text, proposal["parts"], nested["depth"] + 1,
            nested["workers_used"])
        if sub.get("no_credits"):
            no_credits = True
        # The parent node is the last node added for this level.
        nodes.append({"title": parent["title"],
                      "model": parent["model"], "children": sub["nodes"]})
        leaves.extend(sub.get("leaves", []))
        workers_used = sub["workers_used"]
    else:
        reply, flag, actual = await opencode_chat(
            bridge.opencode_key, parent["model"], bridge.system_prompt,
            parent["prompt"], bridge.opencode_session)
        if flag == "no_credits":
            no_credits = True
        if reply:
            leaves.append({"title": parent["title"],
                           "model": actual or parent["model"],
                           "text": reply})
            nodes.append({"title": parent["title"],
                          "model": actual or parent["model"],
                          "children": []})
        workers_used = nested["workers_used"]
    if not leaves:
        return {"text": None, "nodes": nodes, "no_credits": no_credits,
                "combiner": None, "workers_used": workers_used,
                "needs_confirmation": None}
    combined, flag, actual = await _combine(bridge, text, leaves)
    if flag == "no_credits":
        no_credits = True
    return {"text": combined, "nodes": nodes, "leaves": leaves,
            "no_credits": no_credits, "combiner": actual,
            "workers_used": workers_used, "needs_confirmation": None}
