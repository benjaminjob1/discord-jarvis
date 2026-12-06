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
import random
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


# --- Smart addressing: unnamed group messages ---------------------------
# Ben's rule (6 Dec 2026): naming neither bot no longer means silence.
# A message that names one bot goes only to that bot, and "both of you"
# goes to both — but a message naming neither is JUDGED (strong model,
# Argon via Go — never Haiku for a judgment call, per the two-tier
# rule): answer when it is clearly directed at the bots, stay silent
# when it clearly is not, and when unsure stay silent. The judgment is
# one short call, only for unnamed Ben group messages; messages that
# name a bot, bot-chat control phrases, and pending fan-out
# confirmations never reach it. A failed judgment (no key, call
# failure, unparsable reply) means silence — fail closed.

JUDGE_SYSTEM_PROMPT = (
    "You decide whether Ben's message in a group chat is directed at "
    "the AI assistant bots in the chat. Reply with ONLY a JSON object "
    "(no other text): {\"directed\": true/false, \"confidence\": "
    "0.0-1.0}. Directed (answer): a question to the group about the "
    "bots or something they do (\"What are your usage btw\", \"what can "
    "you do\"), a greeting to the group (\"I said hello\", \"hi guys\"), "
    "a request for the bots (\"tell me a joke\", \"make me an image\"). "
    "Not directed (stay silent): a message clearly about something "
    "else, to another person, or needing no reply (\"I need to buy "
    "milk\", \"ok\", \"lol\"). When unsure, directed false with low "
    "confidence."
)
JUDGE_MIN_CONFIDENCE = 0.5


def _extract_json(text: str) -> dict | None:
    """Parse a JSON object out of a model reply (bare JSON, or JSON
    embedded in prose / a fenced block). Returns the dict or None."""
    if not text:
        return None
    raw = text.strip()
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        start = raw.find("{")
        if start >= 0:
            try:
                data, _ = json.JSONDecoder().raw_decode(raw[start:])
            except (json.JSONDecodeError, ValueError):
                data = None
        else:
            data = None
    return data if isinstance(data, dict) else None


def parse_judgment_response(text: str) -> dict | None:
    """Parse a smart-addressing judgment reply into {"directed",
    "confidence"}. Returns None when there is no usable JSON."""
    data = _extract_json(text)
    if data is None or "directed" not in data:
        return None
    try:
        confidence = float(data.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    return {
        "directed": bool(data.get("directed")),
        "confidence": max(0.0, min(1.0, confidence)),
    }


async def judge_addressed(bridge, text: str) -> dict | None:
    """Judge whether an unnamed Ben group message is directed at the
    bots. Returns {"directed", "confidence"}; {"directed": True,
    "confidence": 0.0, "fallback": True} when the judgment call itself
    failed (timeout, error, empty or unparsable reply — the caller
    answers anyway rather than silently dropping Ben's message); or
    None when no key is configured (no judgment possible — the caller
    stays silent). Never raises. Uses Argon via Go directly: the
    judgment is tiny, Fable would cost pay-as-you-go credits for it,
    and Haiku never makes judgment calls."""
    if not getattr(bridge, "opencode_key", ""):
        return None
    try:
        reply, _flag, _actual = await opencode_chat(
            bridge.opencode_key, ARGON_MODEL, JUDGE_SYSTEM_PROMPT,
            f"Ben's message: {text}", bridge.opencode_session)
    except Exception as exc:  # noqa: BLE001 - judgment failure -> fallback
        log.warning("Addressing judgment call failed: %s", exc)
        return {"directed": True, "confidence": 0.0, "fallback": True}
    if not reply:
        log.warning("Addressing judgment got an empty reply")
        return {"directed": True, "confidence": 0.0, "fallback": True}
    verdict = parse_judgment_response(reply)
    if verdict is None:
        log.warning("Addressing judgment reply did not parse")
        return {"directed": True, "confidence": 0.0, "fallback": True}
    return verdict


# --- Smart voice trigger: typed messages asking to hear it --------------
# Ben's rule (6 Dec 2026): a typed message that asks the bot to SAY
# something or TALK gets a voice reply + text by default; a normal
# typed message stays text-only. The intent is JUDGED by the strong
# model (Argon via Go — never Haiku for a judgment call, and never a
# keyword list alone): "say hello" is asking to vocalise, "say what
# you think about X" is asking for an opinion and stays text-only.
# The keyword pre-screen below only decides whether the judgment call
# is worth making; it never decides the answer. An explicit
# /voicereply setting (voice/text/both) overrides the trigger in the
# handler — the orchestrator only reports the intent. A failed
# judgment (no key, call failure, unparsable reply) means text-only —
# fail closed.

VOICE_JUDGE_SYSTEM_PROMPT = (
    "You decide whether Ben's typed message asks the AI assistant to "
    "SPEAK out loud — to say something in its voice. Reply with ONLY "
    "a JSON object (no other text): {\"wants_voice\": true/false, "
    "\"confidence\": 0.0-1.0}. Wants voice (reply voice + text): he "
    "asks the bot to say or speak something, or to talk — \"say "
    "hello\", \"talk to me\", \"speak\", \"say that out loud\", \"use "
    "your voice\", \"say it\". Text only: he asks for an opinion or "
    "information that happens to use the word 'say' — \"say what you "
    "think about VR\", \"tell me about the poll\" — or any normal "
    "typed message. When unsure, wants_voice false with low "
    "confidence."
)
VOICE_MIN_CONFIDENCE = 0.5

# Cheap pre-screen for the voice judgment: words that plausibly ask
# the bot to speak. Only gates whether the strong-model call runs.
_VOICE_REQUEST_WORDS = (
    "say", "speak", "talk", "voice", "aloud", "out loud", "sing",
    "read it", "read this",
)


def looks_like_voice_request(text: str) -> bool:
    """True when the message plausibly asks the bot to speak (so the
    strong-model voice judgment is worth running). A keyword list
    alone never decides — the judgment does."""
    t = (text or "").lower()
    return any(w in t for w in _VOICE_REQUEST_WORDS)


def parse_voice_response(text: str) -> dict | None:
    """Parse a smart-voice judgment reply into {"wants_voice",
    "confidence"}. Returns None when there is no usable JSON."""
    data = _extract_json(text)
    if data is None or "wants_voice" not in data:
        return None
    try:
        confidence = float(data.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    return {
        "wants_voice": bool(data.get("wants_voice")),
        "confidence": max(0.0, min(1.0, confidence)),
    }


async def judge_voice_intent(bridge, text: str) -> dict | None:
    """Judge whether a typed message asks the bot to speak out loud.
    Returns {"wants_voice", "confidence"} or None (no key, call
    failed, or unparsable — the caller stays text-only). Never raises.
    Uses Argon via Go directly: the judgment is tiny, Fable would
    cost pay-as-you-go credits for it, and Haiku never makes judgment
    calls."""
    if not getattr(bridge, "opencode_key", ""):
        return None
    try:
        reply, _flag, _actual = await opencode_chat(
            bridge.opencode_key, ARGON_MODEL, VOICE_JUDGE_SYSTEM_PROMPT,
            f"Ben's message: {text}", bridge.opencode_session)
    except Exception as exc:  # noqa: BLE001 - judgment failure -> text
        log.warning("Voice-intent judgment call failed: %s", exc)
        return None
    if not reply:
        return None
    verdict = parse_voice_response(reply)
    if verdict is None:
        log.warning("Voice-intent judgment reply did not parse")
    return verdict


async def apply_voice_intent(bridge, text: str, decision: dict) -> dict:
    """Apply the smart voice trigger to a direct-answer decision
    (route chat_simple / chat_hard / code, or "voice" from triage).
    Handler routes (commands, forward_to_muse, voice notes) pass
    through untouched. When the pre-screen matches, the strong model
    judges the intent: wants_voice flips the route to "voice" (the
    decision's model is kept — a cheap Haiku answer can still be
    spoken). When triage said "voice" but the strong judge disagrees,
    the route falls back to a strong direct answer (a hard question
    never lands on Haiku by accident). Logs the verdict either way."""
    route = decision.get("route")
    if route not in ("chat_simple", "chat_hard", "code", "voice"):
        return decision
    if not looks_like_voice_request(text):
        return decision
    verdict = await judge_voice_intent(bridge, text)
    if verdict is None:
        return decision
    if verdict["wants_voice"] and verdict["confidence"] >= VOICE_MIN_CONFIDENCE:
        log.info("Smart voice trigger: wants voice (confidence %.2f) "
                 "for %r — voice reply", verdict["confidence"], text[:60])
        return {**decision, "route": "voice"}
    log.info("Smart voice trigger: text only (confidence %.2f) for %r",
             verdict["confidence"], text[:60])
    if route == "voice":
        return {**decision, "route": "chat_hard",
                "model": strong_model()}
    return decision


# --- Media intent: image / video generation --------------------------
# Ben's rule (6 Dec 2026): media requests were answered as chat
# because IMAGE_TRIGGERS / VIDEO_TRIGGERS were exact phrases —
# "Image and video generation pls" matched none of them, and the
# fast path (<=60 chars -> Haiku) meant triage never even ran. Media
# intent is now detected by MEANING, in two layers:
#   1. detect_media_intent (deterministic, no model call): verbs +
#      media nouns, "X generation", "/image" / "/video", "an image
#      please". A capability QUESTION ("can you generate images?",
#      no prompt subject) is NOT a request — it gets a chat answer.
#      A bare request (no prompt subject) is "bare": the caller asks
#      Ben for a prompt and remembers the pending request. A request
#      whose only subject is "random" invents a prompt and generates.
#   2. judge_media_intent (strong model, never Haiku): the safety net
#      for phrasings the deterministic check misses. It runs inside
#      orchestrate() when triage said chat_simple/chat_hard and the
#      message contains a media word. A failed judgment means chat —
#      fail closed.

_MEDIA_IMAGE_RE = re.compile(
    r"\b(images?|pics?|pictures?|photos?|drawings?|draw)\b")
_MEDIA_VIDEO_RE = re.compile(r"\b(videos?|clips?|movies?|films?)\b")
_MEDIA_VERB_RE = re.compile(
    r"\b(generate|generating|make|making|create|creating|draw|drawing|"
    r"render|rendering|produce|producing|paint|painting)\b")
_MEDIA_WORD_RE = re.compile(
    r"\b(images?|pics?|pictures?|photos?|videos?|clips?|movies?|"
    r"films?|draw|paint|drawing)\b")
# Words that carry no prompt subject: stripping them (and
# punctuation) leaves the actual subject, if any.
_MEDIA_RESIDUE_RE = re.compile(
    r"\b(generate|generating|make|making|create|creating|draw|drawing|"
    r"render|rendering|produce|producing|paint|painting|image|images|"
    r"pic|pics|picture|pictures|photo|photos|video|videos|clip|clips|"
    r"movie|movies|film|films|generation|please|pls|for|me|a|an|the|of|"
    r"and|or|random|can|could|will|would|you|just|some|one|it|to|do|"
    r"show|us)\b", re.IGNORECASE)
_QUESTION_START_RE = re.compile(
    r"^(can|could|do|does|is|are|will|would|should)\b")
# Action verbs that mean the media word is NOT being generated
# ("send me that image") — the "please" rule does not fire for them.
_MEDIA_OTHER_VERB_RE = re.compile(
    r"\b(send|show|find|get|open|share|post|upload|download|look)\b")


def _media_residue(text: str) -> str:
    """What is left of a media request once the request framing is
    stripped: the prompt subject, if any ("" when there is none)."""
    t = _MEDIA_RESIDUE_RE.sub(" ", text or "")
    t = re.sub(r"[^\w\s-]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _media_kinds(low: str) -> tuple[bool, bool]:
    """(mentions an image, mentions a video) in the lowercased text."""
    return (bool(_MEDIA_IMAGE_RE.search(low)),
            bool(_MEDIA_VIDEO_RE.search(low)))


def _media_both(low: str) -> bool:
    """True when the text asks for BOTH an image and a video: the two
    media words joined by "and"/"or", or both "X generation" phrases.
    (A media word inside the prompt subject — "an image of a video
    game" — does not count.)"""
    if ("image generation" in low and "video generation" in low):
        return True
    join = r"\b(and|or)\b"
    return bool(
        re.search(r"\bimages?\b.{0,14}" + join + r".{0,14}\bvideos?\b", low)
        or re.search(r"\bvideos?\b.{0,14}" + join + r".{0,14}\bimages?\b",
                     low))


def is_capability_question(text: str) -> bool:
    """True when the message asks ABOUT the capability ("can you
    generate images?") rather than asking for a generation: no prompt
    subject after the request framing, phrased as a question. Such a
    message gets a chat answer, not a generation."""
    if not text or not (text or "").strip():
        return False
    return (not _media_residue(text)
            and bool(_QUESTION_START_RE.search(text.strip().lower())))


def detect_media_intent(text: str) -> dict | None:
    """Detect a media-generation request by meaning. Returns
    {"kind": "image"|"video"|"both", "prompt": str|None,
     "bare": bool, "random": bool} or None (not a request, or a
    capability question). `prompt` is the text to generate from
    (the whole message for plain-English requests, the rest of the
    line for /image and /video); None when bare or random."""
    if not text or not (text or "").strip():
        return None
    stripped = text.strip()
    low = stripped.lower()
    # /image and /video commands: the rest of the line is the prompt.
    if low.startswith("/image"):
        rest = stripped[len("/image"):].strip()
        if not rest:
            return {"kind": "image", "prompt": None, "bare": True,
                    "random": False}
        if is_open_prompt(rest):
            return {"kind": "image", "prompt": None, "bare": False,
                    "random": True}
        return {"kind": "image", "prompt": rest, "bare": False,
                "random": False}
    if low.startswith("/video"):
        rest = stripped[len("/video"):].strip()
        if not rest:
            return {"kind": "video", "prompt": None, "bare": True,
                    "random": False}
        if is_open_prompt(rest):
            return {"kind": "video", "prompt": None, "bare": False,
                    "random": True}
        return {"kind": "video", "prompt": rest, "bare": False,
                "random": False}
    has_image, has_video = _media_kinds(low)
    if not has_image and not has_video:
        # "draw me a cat" / "paint me a cat": the verb alone carries it.
        if low.startswith("draw me") or low.startswith("paint me"):
            return {"kind": "image", "prompt": stripped, "bare": False,
                    "random": False}
        return None
    has_verb = bool(_MEDIA_VERB_RE.search(low))
    has_generation = "generation" in low
    please = "please" in low or "pls" in low
    please_request = (please and not _MEDIA_OTHER_VERB_RE.search(low))
    is_request = ((has_verb or has_generation or please_request)
                  and (has_image or has_video))
    if not is_request:
        return None
    residue = _media_residue(stripped)
    random = "random" in low.split()
    if not residue:
        # No prompt subject. A question about the capability ("can
        # you generate images?") is a question, not a request.
        if _QUESTION_START_RE.search(low):
            return None
        return {"kind": ("both" if _media_both(low)
                         else "image" if has_image else "video"),
                "prompt": None, "bare": not random, "random": random}
    return {"kind": ("both" if _media_both(low)
                     else "image" if has_image else "video"),
            "prompt": stripped, "bare": False, "random": False}


_OPEN_PROMPT_PHRASES = (
    "whatever you want", "you pick", "you choose", "surprise me",
    "up to you", "your choice", "i don't mind", "anything goes",
    "dealer's choice", "dealers choice", "your call", "you decide",
)
_OPEN_PROMPT_WHOLE = {
    "random", "anything", "whatever", "random even", "anything random",
    "just random", "something random", "totally random",
    "completely random",
}


def is_open_prompt(text: str) -> bool:
    """True when Ben's message defers the prompt to the bot
    ("whatever you want", "random", "anything", "you pick") — the
    bot invents a prompt itself and generates. Only the whole
    message counts: "a random cat" is a prompt, not a deferral."""
    t = (text or "").strip().lower()
    t = re.sub(r"[^\w\s']", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    if t in _OPEN_PROMPT_WHOLE:
        return True
    return any(p in t for p in _OPEN_PROMPT_PHRASES)


_CANCEL_PROMPT_WORDS = {
    "cancel", "never mind", "nevermind", "forget it", "don't bother",
    "dont bother", "no thanks", "no thank you", "cancel that",
    "forget about it", "no, never mind", "never mind that",
}


def is_cancel_prompt(text: str) -> bool:
    """True when Ben's message cancels a pending request ("cancel",
    "never mind", "forget it") instead of giving a prompt."""
    t = (text or "").strip().lower()
    t = re.sub(r"[^\w\s']", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t in _CANCEL_PROMPT_WORDS or t.startswith("cancel ")


# Fun prompts the bot invents when Ben says "whatever" / "random".
# All dark-navy-cyber-otter flavoured (Ben's fursona), varied settings.
INVENTED_MEDIA_PROMPTS = (
    "a dark navy cyber-otter surfing a neon wave at sunset",
    "a dark navy cyber-otter astronaut floating above a ringed planet",
    "a dark navy cyber-otter DJ in a VR club, lasers and vinyl",
    "a dark navy cyber-otter chef flipping pancakes in zero gravity",
    "a dark navy cyber-otter riding a vintage motorcycle through Marseille",
    "a dark navy cyber-otter wizard casting a glowing spell in a library",
    "a dark navy cyber-otter in a tiny submarine exploring a coral reef",
    "a dark navy cyber-otter snowboarding down a mountain of glowing powder",
    "a dark navy cyber-otter detective in a rainy neon city",
    "a dark navy cyber-otter gardener tending a garden of luminous mushrooms",
)


def invent_media_prompt() -> str:
    """Pick one invented prompt for a "whatever" / "random" request."""
    return random.choice(INVENTED_MEDIA_PROMPTS)


# scrub-protect-start
# --- Smart media prompts (6 Dec 2026) ----------------------------------
# detect_media_intent hands the WHOLE message to the generator as the
# prompt ("Hey bots can one of you generate a pic for this group (that
# has me, Jarvis and NeonOtter obs) thx") — and Pollinations does its
# best with the request framing, the meta-talk ("why this, pls generate
# better") and names it cannot picture. Ben's 6 Dec incident: three
# anime girls for a group pic, then a white cat for a group icon.
# build_media_prompt turns the request into a proper generation prompt:
# known subjects are described in words a generator can depict,
# request framing and meta-talk are stripped, and the style (icon,
# group portrait) is spelled out. Deterministic, no model call.

_MEDIA_SUBJECT_DESCRIPTIONS = {
    "ben": "Ben, a young man",
    "jarvis": "Jarvis, a silver robot butler in a black tuxedo",
    "neonotter": "NeonOtter, a dark navy cyber-otter",
}

# Meta-talk and request framing that must never reach the generator.
_MEDIA_META_RE = re.compile(
    r"\b(why this|why that|generate better|make it better|do it better|"
    r"try again|again|thx|thanks|thank you|hey bots|hey|hi|"
    r"can one of you|one of you|either of you|can you|could you|"
    r"would you|for this group|for the group|for our group|that has|"
    r"obs|obvs|obviously|pls|please)\b",
    re.IGNORECASE)

# Words left in the residue that carry no scene (fillers, style words
# the composer handles itself, subject words already described).
_MEDIA_SCENE_FILLERS = {
    "this", "that", "has", "with", "in", "on", "at", "group", "icon",
    "simple", "telegram", "jarvis", "neonotter", "neon", "otter", "ben",
    "me", "cyber", "us", "together", "better",
}


def _media_mentioned_subjects(text: str, reply_parent: str | None) -> list[str]:
    """Known subjects named in the request (or its replied-to parent):
    "ben", "jarvis", "neonotter", in Ben-first order. "me" counts as
    Ben only in a group context (another subject named, or "group" /
    "us" / "together" in the text) — "draw me a cat" is a request, not
    a portrait of Ben."""
    hay = f"{text or ''}\n{reply_parent or ''}"
    low = hay.lower()
    found: list[str] = []
    if re.search(r"\bben\b", low):
        found.append("ben")
    if re.search(r"\bjarvis\b", low):
        found.append("jarvis")
    if re.search(r"\bneon\s*otter\b|\bneonotter\b|\botter\b", low):
        found.append("neonotter")
    if "ben" not in found and re.search(r"\bme\b", low):
        groupish = ("group" in low or "together" in low
                    or re.search(r"\bus\b", low) is not None
                    or len(found) > 0)
        if groupish:
            found.insert(0, "ben")
    order = ["ben", "jarvis", "neonotter"]
    return sorted(found, key=order.index)


def _media_scene(text: str) -> str:
    """The scene left after the request framing, the meta-talk, the
    subject words and the style words are stripped."""
    residue = _media_residue(text)
    residue = _MEDIA_META_RE.sub(" ", residue)
    # Split hyphenated words too ("cyber-otter" -> "cyber", "otter"),
    # so subject words are recognised inside them.
    residue = residue.replace("-", " ")
    words = [w for w in re.split(r"\s+", residue.strip().lower()) if w]
    words = [w for w in words if w not in _MEDIA_SCENE_FILLERS]
    return " ".join(words)


def _join_subjects(descriptions: list[str]) -> str:
    if len(descriptions) == 1:
        return descriptions[0]
    if len(descriptions) == 2:
        return f"{descriptions[0]} and {descriptions[1]}"
    return ", ".join(descriptions[:-1]) + f", and {descriptions[-1]}"


def build_media_prompt(text: str, kind: str,
                       reply_parent: str | None = None) -> str:
    """Build a proper generation prompt from a media request.

    `kind` is "image", "video" or "both" (same prompt for both).
    `reply_parent` is the replied-to message's text when the request
    is a reply (e.g. "generate better" after a bad image) — it
    resolves who "this" is about. Returns a prompt; never empty
    (falls back to the stripped original text)."""
    raw = (text or "").strip()
    if not raw:
        return raw
    low = raw.lower()
    subjects = _media_mentioned_subjects(raw, reply_parent)
    scene = _media_scene(raw)
    described = [_MEDIA_SUBJECT_DESCRIPTIONS[s] for s in subjects]
    is_icon = "icon" in low
    is_group = "group" in low or len(subjects) > 1
    photo = "photo" in low or "realistic" in low
    if is_icon:
        prompt = ("Simple flat vector icon, minimal, bold shapes, plain "
                  "background: " + _join_subjects(described))
        if len(described) > 1:
            prompt += ", together in one icon"
        if scene:
            prompt += f", {scene}"
        return prompt
    if described:
        prompt = _join_subjects(described)
        if is_group:
            prompt = f"Group portrait, {len(described)} friends together: " + prompt
        if scene:
            prompt += f", {scene}"
        if photo:
            prompt += ", photorealistic style"
        else:
            prompt += ", digital art"
        return prompt
    if scene:
        prompt = scene
        if photo:
            prompt += ", photorealistic style"
        return prompt
    return raw


# scrub-protect-end
# --- Voice scripts (6 Dec 2026) ---------------------------------------
# Same idea as build_media_prompt, for "say ...": the bot should speak
# the CONTENT Ben asked for, not a chat reply about it. "say hello to
# the group" -> "Hello!" — not "Sure, I'll say hello". Opinion asks
# ("say what you think about X", "tell me a joke") are NOT scripts:
# they need a generated answer, so this returns None for them.

_VOICE_SCRIPT_RE = re.compile(
    r"^\s*(?:please\s+)?(?:say|speak|tell (?:us|me|everyone|the group|them|ben))"
    r"\b[\s,:]+(.+)$",
    re.IGNORECASE | re.DOTALL)
_VOICE_SCRIPT_NOT = re.compile(
    r"^(what you think|what you feel|something about|about|up|louder|"
    r"(a|an|the|me|us)\s+(joke|story|something|anything)\b)",
    re.IGNORECASE)
_VOICE_SCRIPT_TAIL_RE = re.compile(
    r"\s+to (the group|everyone|us|them|ben)\s*$", re.IGNORECASE)


def extract_voice_script(text: str) -> str | None:
    """Extract the speakable script from an explicit "say ..." /
    "speak ..." / "tell the group ..." request, or None when the
    message is not a script request (opinion asks, jokes, chat)."""
    if not text or not text.strip():
        return None
    match = _VOICE_SCRIPT_RE.match(text.strip())
    if match is None:
        return None
    script = match.group(1).strip()
    script = _VOICE_SCRIPT_TAIL_RE.sub("", script).strip()
    script = re.sub(r"[.!\s]+$", "", script)
    if not script or _VOICE_SCRIPT_NOT.match(script):
        return None
    script = script[0].upper() + script[1:]
    if not script.endswith(("!", "?", ".")):
        script += "!"
    return script


MEDIA_JUDGE_SYSTEM_PROMPT = (
    "You decide whether Ben's message mainly asks the AI assistant to "
    "GENERATE an image or a video. Reply with ONLY a JSON object (no "
    "other text): {\"kind\": \"image\"/\"video\"/\"both\"/\"none\", "
    "\"confidence\": 0.0-1.0}. Generate (image/video/both): his main "
    "ask is a new image or video — \"paint me a cyber-otter\", \"I "
    "want a picture of the moon\", \"make something visual\". None: "
    "he asks ABOUT the capability (\"can you generate images?\"), "
    "mentions an image or video in passing, or wants an existing one "
    "sent or shown (\"send me that photo\"). When unsure, kind none "
    "with low confidence."
)
MEDIA_MIN_CONFIDENCE = 0.5


def looks_like_media_request(text: str) -> bool:
    """True when the message contains a media word (so the
    strong-model media judgment is worth running). A keyword list
    alone never decides — the judgment does."""
    return bool(_MEDIA_WORD_RE.search((text or "").lower()))


def parse_media_response(text: str) -> dict | None:
    """Parse a media-intent judgment reply into {"kind",
    "confidence"}. Returns None when there is no usable JSON."""
    data = _extract_json(text)
    if data is None or "kind" not in data:
        return None
    kind = str(data.get("kind") or "").strip().lower()
    if kind not in ("image", "video", "both", "none"):
        return None
    try:
        confidence = float(data.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    return {
        "kind": kind,
        "confidence": max(0.0, min(1.0, confidence)),
    }


async def judge_media_intent(bridge, text: str) -> dict | None:
    """Judge whether a message mainly asks to GENERATE an image or
    video. Returns {"kind", "confidence"} or None (no key, call
    failed, or unparsable — the caller answers as chat). Never raises.
    Uses Argon via Go directly: the judgment is tiny, Fable would
    cost pay-as-you-go credits for it, and Haiku never makes judgment
    calls."""
    if not getattr(bridge, "opencode_key", ""):
        return None
    try:
        reply, _flag, _actual = await opencode_chat(
            bridge.opencode_key, ARGON_MODEL, MEDIA_JUDGE_SYSTEM_PROMPT,
            f"Ben's message: {text}", bridge.opencode_session)
    except Exception as exc:  # noqa: BLE001 - judgment failure -> chat
        log.warning("Media-intent judgment call failed: %s", exc)
        return None
    if not reply:
        return None
    verdict = parse_media_response(reply)
    if verdict is None:
        log.warning("Media-intent judgment reply did not parse")
    return verdict


async def apply_media_intent(bridge, text: str, decision: dict) -> dict:
    """Apply the media safety net to a direct-answer decision (route
    chat_simple / chat_hard only). When the message contains a media
    word, the strong model judges whether its main ask is to GENERATE
    an image or video; a confident yes reroutes it to generation
    ("both" rides as media_kind on an image route — the caller runs
    both handlers). A failed or negative judgment leaves the decision
    untouched. Handler routes pass through unchanged."""
    route = decision.get("route")
    if route not in ("chat_simple", "chat_hard"):
        return decision
    if not looks_like_media_request(text):
        return decision
    media = await judge_media_intent(bridge, text)
    if (media is not None and media["kind"] in ("image", "video", "both")
            and media["confidence"] >= MEDIA_MIN_CONFIDENCE):
        log.info("Media intent: %s (confidence %.2f) for %r — "
                 "routing to generation", media["kind"],
                 media["confidence"], text[:60])
        out = {**decision,
               "route": ("video" if media["kind"] == "video" else "image"),
               "model": None, "via": "tier2"}
        if media["kind"] == "both":
            out["media_kind"] = "both"
        return out
    log.info("Media intent: none (confidence %.2f) for %r — chat",
             media["confidence"] if media else 0.0, text[:60])
    return decision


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
    "wants a voice reply — he asks the bot to SAY something out loud, "
    "e.g. 'say hello', 'talk to me', 'say that out loud'; NOT when he "
    "asks for an opinion, e.g. 'say what you think about X' — that is "
    "chat_simple or chat_hard), search (Ben wants a web search), "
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
    # A reply carries its parent's text (6 Dec 2026): without it the
    # router judges a bare "ignore that" with nothing to resolve it
    # against. One level, already truncated by the caller.
    if ctx.get("reply_parent"):
        user_text += f"\nReplying to: {ctx['reply_parent']}"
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


def _normalise_parts(raw, max_parts: int = MAX_FANOUT_PARTS) -> list[dict]:
    """Validate a parts list from a planner/worker reply. Each part
    needs a title (a few words) and a self-contained prompt; the model
    is the planner's choice (Haiku for simple subtasks, strong for
    hard ones). Capped at `max_parts` (the /subagents setting, default
    3 — the hard 9-worker total cap in run_fan_out still applies)."""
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
        if len(parts) >= max(1, max_parts):
            break
    return parts


def _planner_prompt(max_parts: int = MAX_FANOUT_PARTS) -> str:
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
        f"most {max(1, max_parts)} parts. Set warranted true only for tasks that are "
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


def parse_planner_response(text: str,
                           max_parts: int = MAX_FANOUT_PARTS) -> dict | None:
    """Parse a tier-2 planner reply into {"warranted", "certain",
    "reason", "confirm_question", "parts"}. Returns None when there
    is no usable JSON or no fan_out block. Parts are capped at
    `max_parts` (the /subagents setting)."""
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
    parts = _normalise_parts(fan_out.get("parts"), max_parts)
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


async def plan_fan_out(bridge, text: str,
                       max_parts: int = MAX_FANOUT_PARTS) -> dict | None:
    """Run the tier-2 planning call (strong model; Fable falls back
    to Argon via opencode_chat when credits are absent — never Haiku
    for these decisions). Returns the parsed plan or None (no key,
    call failed, or unparsable — the caller answers directly with the
    strong model). Never raises. `max_parts` (the /subagents setting)
    caps the plan's parts."""
    if not getattr(bridge, "opencode_key", ""):
        return None
    try:
        reply, _flag, _actual = await opencode_chat(
            bridge.opencode_key, strong_model(), bridge.system_prompt,
            f"Ben's message: {text}\n\n{_planner_prompt(max_parts)}",
            bridge.opencode_session)
    except Exception as exc:  # noqa: BLE001 - planning failure -> direct
        log.warning("Tier-2 planning call failed: %s", exc)
        return None
    if not reply:
        return None
    plan = parse_planner_response(reply, max_parts)
    if plan is None:
        log.warning("Tier-2 planning reply did not parse")
    return plan


def _strong_default(via: str) -> dict:
    """The safe default decision: single answer, strong model."""
    return {"action": "answer", "route": "chat_hard",
            "model": strong_model(), "via": via}


async def orchestrate(bridge, text: str, context: dict | None = None,
                      model_override: str | None = None,
                      triage_fn=None, plan_fn=None,
                      subagents: dict | None = None) -> dict:
    """Decide how one message is answered. Returns a decision dict:
      {"action": "answer"|"fan_out"|"confirm_fan_out",
       "route": one of ROUTES,
       "model": the model id for a chat answer (None for handler routes),
       "parts": fan-out parts (fan_out / confirm_fan_out only),
       "reason": the fan-out reason (fan_out / confirm_fan_out only),
       "confirm_question": the strong model's confirmation question
         (confirm_fan_out only, may be ""),
       "media_kind": "both" when the media judgment says image AND
         video (route is "image"; the caller runs both handlers),
       "via": "override"|"fast_path"|"tier1"|"tier2"|"default"}
    Order: /model override, then fast paths, then the tier-1 Haiku
    classification, then — for triaged chat_hard/code only — the
    tier-2 strong-model planning call, then the strong default when
    triage is uncertain or fails. Fan-out only ever comes from tier 2,
    only for chat_hard/code, and only when tier 2 says it is
    warranted; when tier 2 is not certain about it, the action is
    "confirm_fan_out" (ask Ben first) instead of "fan_out".
    `subagents` is the /subagents setting dict {"on", "max", "depth"}
    (botchat.subagents_setting; None = defaults: on, 3, 2). When off,
    the planner is never called and the answer is always a single
    direct strong-model reply — no fan-out confirmation question can
    arise. `max_parts` caps the plan's parts; `max_depth` caps
    nesting (0 = workers never split further). The 9-worker total cap
    is a hard internal ceiling, never user-settable."""
    if model_override:
        return await apply_voice_intent(bridge, text, {
            "action": "answer",
            "route": ("chat_simple" if model_override == CHEAP_MODEL
                      else "chat_hard"),
            "model": model_override, "via": "override"})
    decision = fast_path(text, context)
    if decision is not None:
        decision = await apply_voice_intent(bridge, text, decision)
        return await apply_media_intent(bridge, text, decision)
    fn = triage_fn or triage_via_go
    try:
        triage = await fn(bridge, text, context)
    except Exception as exc:  # noqa: BLE001 - triage failure -> strong
        log.warning("Triage failed: %s", exc)
        triage = None
    if triage is None or triage.get("confidence", 0) < UNCERTAIN_CONFIDENCE:
        return _strong_default("default")
    route = triage["route"]
    # Smart voice trigger: triage may have said "voice" (Haiku's
    # guess) or a chat route for a message asking to hear it — the
    # strong model confirms either way before the route is used.
    checked = await apply_voice_intent(bridge, text, {
        "action": "answer", "route": route, "model": None,
        "via": "tier1"})
    route = checked["route"]
    if route == "voice":
        return {"action": "answer", "route": route, "model": None,
                "via": "tier1"}
    # Media safety net: triage (Haiku) can miss a generation request
    # the deterministic check missed too ("paint me a cyber-otter").
    # The strong model judges it — never Haiku for a judgment call.
    if route in ("chat_simple", "chat_hard"):
        checked = await apply_media_intent(bridge, text, {
            "action": "answer", "route": route, "model": None,
            "via": "tier1"})
        if checked["route"] in ("image", "video"):
            return checked
        route = checked["route"]
    if route == "chat_simple":
        # Tier 1 answers simple messages directly.
        return {"action": "answer", "route": route, "model": CHEAP_MODEL,
                "via": "tier1"}
    if route not in FANOUT_ROUTES:
        return {"action": "answer", "route": route, "model": None,
                "via": "tier1"}
    # chat_hard / code: tier 2 decides single answer vs fan-out.
    # /subagents off: skip the planner entirely — a single direct
    # strong-model answer, never a fan-out confirmation question.
    max_parts = MAX_FANOUT_PARTS
    if subagents is not None:
        try:
            max_parts = max(1, min(MAX_WORKERS_TOTAL,
                                   int(subagents.get("max", MAX_FANOUT_PARTS))))
        except (TypeError, ValueError):
            max_parts = MAX_FANOUT_PARTS
        if not subagents.get("on", True):
            log.info("Subagents OFF for this chat — direct strong answer")
            return {"action": "answer", "route": route,
                    "model": strong_model(), "via": "tier2"}
    planner = plan_fn or plan_fan_out
    try:
        if plan_fn is not None:
            # Injected planners (tests) take only (bridge, text).
            plan = await planner(bridge, text)
        else:
            plan = await planner(bridge, text, max_parts)
    except Exception as exc:  # noqa: BLE001 - planning failure -> direct
        log.warning("Tier-2 planning failed: %s", exc)
        plan = None
    if plan is None or not plan.get("warranted"):
        return {"action": "answer", "route": route,
                "model": strong_model(), "via": "tier2"}
    # Safety net: a planner (real or injected) that returned more
    # parts than the setting allows is clamped here.
    plan = dict(plan)
    plan["parts"] = list(plan["parts"])[:max_parts]
    if not plan["parts"]:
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


def parse_worker_reply(text: str,
                       max_parts: int = MAX_FANOUT_PARTS) -> tuple[str, dict | None]:
    """A worker's reply is either ("answer", None) — the text is the
    answer — or ("split", proposal) when the whole reply parses as a
    split JSON with a valid parts list. Anything else is an answer.
    Parts are capped at `max_parts` (the /subagents setting)."""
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
    parts = _normalise_parts(data.get("parts"), max_parts)
    if not parts:
        return "answer", None
    return "split", {
        "certain": bool(data.get("certain")),
        "reason": (data.get("reason") or "").strip(),
        "confirm_question": (data.get("confirm_question") or "").strip(),
        "parts": parts,
    }


async def _run_worker(bridge, part: dict, depth: int,
                      max_depth: int = MAX_FANOUT_DEPTH,
                      max_parts: int = MAX_FANOUT_PARTS) -> dict:
    """Run one worker. Returns {"kind": "answer", "title", "model",
    "text", "flag"} or {"kind": "split", "title", "model", "proposal",
    "flag"}. Only a strong-model worker below the max depth gets the
    split option; every other worker answers directly. "flag" is
    "no_credits" when the call fell back from Fable to Argon for
    missing Console credits. `max_depth` is the /subagents depth
    (0 = workers never split); a split into fewer than 2 parts is
    never offered."""
    can_split = (part["model"] == strong_model()
                 and depth < max_depth and max_parts >= 2)
    prompt = (_worker_split_prompt(part) if can_split else part["prompt"])
    reply, flag, actual = await opencode_chat(
        bridge.opencode_key, part["model"], bridge.system_prompt,
        prompt, bridge.opencode_session)
    if not reply:
        return {"kind": "failed", "title": part["title"],
                "model": part["model"], "flag": flag}
    if can_split:
        kind, proposal = parse_worker_reply(reply, max_parts)
        if kind == "split":
            return {"kind": "split", "title": part["title"],
                    "model": actual or part["model"],
                    "proposal": proposal, "flag": flag}
    return {"kind": "answer", "title": part["title"],
            "model": actual or part["model"], "text": reply, "flag": flag}


async def _combine(bridge, text: str, leaves: list[dict],
                   peer_context: str | None = None
                   ) -> tuple[str | None, str | None, str | None]:
    """Combine the leaf results into one reply (strong model, with
    the Fable -> Argon fallback). Returns (combined, flag, combiner).
    Falls back to joining the leaves with headers when the combine
    call fails. `peer_context` (the other bot's recent group messages)
    is prepended so the combined answer can use what the other bot
    actually said."""
    combine_prompt = (
        "Combine the results below into one concise reply to Ben. "
        f"Original request: {text}\n"
        + "\n".join(f"Part {i + 1} ({p['title']}): {p['text']}"
                    for i, p in enumerate(leaves))
        + "\nWrite one coherent answer; keep it concise (a few "
          "sentences per part unless more is genuinely needed). Do not "
          "mention that sub-agents were used."
    )
    if peer_context:
        combine_prompt = peer_context + "\n\n" + combine_prompt
    combined, flag, actual = await opencode_chat(
        bridge.opencode_key, strong_model(), bridge.system_prompt,
        combine_prompt, bridge.opencode_session)
    if combined:
        return combined, flag, actual
    return ("\n\n".join(f"{p['title']}: {p['text']}" for p in leaves),
            flag, actual)


async def run_fan_out(bridge, text: str, parts: list[dict], depth: int = 1,
                      workers_used: int = 0,
                      on_progress=None,
                      peer_context: str | None = None,
                      max_parts: int = MAX_FANOUT_PARTS,
                      max_depth: int = MAX_FANOUT_DEPTH) -> dict:
    """Run a fan-out level: each part gets its own worker call, in
    parallel (at most `max_parts` per parent — the /subagents setting),
    then the strong model combines the leaf results into one reply.
    Workers may themselves split (depth < `max_depth`, strong model
    only); nested splits run after their parent proposes them, and
    on_progress(nodes) is called whenever the tree gains a level so
    the caller can send/edit the reply message. Returns {"text":
    combined reply or None, "nodes": the tree (each {"title", "model",
    "children"}), "no_credits": True if any call fell back from Fable
    to Argon for missing Console credits, "combiner": the model that
    combined the answer (or None), "workers_used": total workers run,
    "needs_confirmation": None, or the nested-split payload when a
    worker was unsure about splitting (the caller asks Ben and resumes
    with resume_fan_out)}.
    If every part fails, "text" is None and the caller answers the
    message directly with a single model instead. Never raises. The
    9-worker total cap (MAX_WORKERS_TOTAL) is a hard internal ceiling
    on top of the per-message `max_parts` setting."""
    parts = list(parts)[:max(1, max_parts)]
    results = await asyncio.gather(*[
        _run_worker(bridge, part, depth, max_depth, max_parts) for part in parts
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
            # at depth + 1; when that reaches the max depth they never
            # propose a further split — no deeper confirmation can
            # arise from the recursion below.)
            nodes.append({"title": res["title"],
                          "model": res["model"], "children": []})
            if on_progress is not None:
                await on_progress([dict(n) for n in nodes])
            sub = await run_fan_out(
                bridge, text, proposal["parts"], depth + 1,
                workers_used, on_progress, peer_context,
                max_parts, max_depth)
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
    combined, flag, actual = await _combine(bridge, text, leaves,
                                            peer_context)
    if flag == "no_credits":
        no_credits = True
    return {"text": combined, "nodes": nodes, "leaves": leaves,
            "no_credits": no_credits, "combiner": actual,
            "workers_used": workers_used, "needs_confirmation": None}


async def resume_fan_out(bridge, pending: dict, confirmed: bool,
                         peer_context: str | None = None,
                         max_parts: int = MAX_FANOUT_PARTS,
                         max_depth: int = MAX_FANOUT_DEPTH) -> dict:
    """Resume a fan-out held at a nested confirmation gate. `pending`
    is the entry from pending_fanout_entry (with "nested" set to the
    needs_confirmation payload from run_fan_out). On "yes" the
    proposed sub-workers run; on "no" the parent worker answers its
    subtask directly. The remaining leaves are then combined exactly
    as in run_fan_out. Returns the same dict shape (with
    "needs_confirmation" always None — a resumed fan-out does not ask
    again). Never raises. `max_parts`/`max_depth` are the CURRENT
    /subagents setting, re-read by the caller at resume time."""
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
            nested["workers_used"], peer_context=peer_context,
            max_parts=max_parts, max_depth=max_depth)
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
    combined, flag, actual = await _combine(bridge, text, leaves,
                                            peer_context)
    if flag == "no_credits":
        no_credits = True
    return {"text": combined, "nodes": nodes, "leaves": leaves,
            "no_credits": no_credits, "combiner": actual,
            "workers_used": workers_used, "needs_confirmation": None}
