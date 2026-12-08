#!/usr/bin/env python3
"""Shared voice-channel state for the two Discord bots (convai_bridge.py).

Two independent ElevenLabs ConvAI sessions share one voice channel, so
they need shared state that text messaging already has and voice did
not (6 Dec 2026): which bot Ben is talking to, whose turn it is to
speak, and a guard against the two agents talking to each other
forever. This module is the single place that state lives — one JSON
file per bridge directory, read-modify-write under an exclusive flock,
in the same style as botchat.py's state file.

State file (voice-state.json), keyed by voice channel id:
    {"channels": { "<channel_id>": {
        "sessions": {"otherbot": {"started_at": ts, "heartbeat": ts}, ...},
        "floor": {"holder": "jarvis" | None, "since": ts},
        "active_partner": "otherbot" | "jarvis" | "both" | None,
        "peer_exchanges": 0,
        "peer_response_texts": [{"text": "...", "ts": 0.0}, ...],
    }}}

- sessions: live ConvAI sessions in the channel, with heartbeats.
  A session is live when its heartbeat is fresh (30 s). This is how
  a bot knows the peer is in the channel at all — and therefore
  whether single-bot behaviour (feed live, no gating) or two-bot
  behaviour (addressing + floor) applies.
- floor: the voice floor. Only the holder's agent audio reaches the
  channel. A bot claims it when it starts speaking and releases it
  when its output drains; a claim on a stale holder (dead session or
  a claim older than 30 s) succeeds, so a crashed peer can never
  wedge the channel silent.
- active_partner: conversation continuity — which bot Ben is talking
  to (one bot's name, "both", or None when no turn has decided it
  yet). A turn that names neither bot keeps the current partner; a
  turn naming the other bot (or inviting it in) switches it.
- peer_exchanges: peer-triggered responses (bot-to-bot turns) inside
  the rolling window (PEER_EXCHANGE_WINDOW_SECONDS). Reset whenever
  Ben speaks or types in the session's text channel, and on session
  register/unregister — a new session never starts capped. The loop
  guard caps it (MAX_PEER_EXCHANGES) — after that many peer-only
  turns inside the window the bots go quiet until Ben speaks again
  or the window moves on. The 60-minute session cap in
  convai_bridge.py is the backstop behind it.

decide_voice_turn() is the voice mirror of the text addressing rules
(addressing.py): name one bot -> only it answers; name both ("you
two", "both of you", both names) -> both answer, priority bot first;
"one of you" -> the priority bot only; name neither -> continuity
(the active partner keeps answering, or the priority bot when there
is none yet). Pure function, no I/O — unit-tested in
test_voice_state.py.

No bot is named as a literal here except as a dict key / in
docstrings, so the per-bot scrub renames consistently (the same
"jarvis" -> "otherbot" rename as botchat.py's PRIORITY_DEFAULT).
"""
from __future__ import annotations

import contextlib
import difflib
import fcntl
import json
import os
import re
import time
from pathlib import Path

from addressing import (contains_both_phrase, contains_bot_name,
                        contains_one_of_you_phrase, is_addressed_to_both)

# --- tunables (6 Dec 2026, bot-to-bot voice) ----------------------------

# A live session's heartbeat goes stale after this: a crashed peer
# stops being "live" and the survivor falls back to single-bot mode.
PEER_SESSION_STALE_SECONDS = 30.0
# How often a live session refreshes its heartbeat (the floor task).
PEER_HEARTBEAT_SECONDS = 10.0
# A floor claim older than this with a dead holder is stale and can
# be taken over. A live holder keeps its claim by speaking (its
# output refreshes the claim's age through the release watcher).
FLOOR_STALE_SECONDS = 30.0
# In a both-addressed turn the non-priority bot waits this long after
# its turn decision before claiming the floor, so the priority bot
# (Jarvis by default) speaks first. If the priority bot never claims
# (its agent stayed silent), the other bot speaks after the delay.
BOTH_ORDER_DELAY_SECONDS = 2.5
# Consecutive peer-triggered responses before the loop guard stops
# the exchange (Ben speaking resets the count to 0).
MAX_PEER_EXCHANGES = 4
# The cap counts only exchanges inside this rolling window (6 Dec
# 2026, loop-guard fix): an exchange older than the window falls out
# of the count, so the guard is a backstop against a runaway echo,
# not a one-way ratchet that stays tripped for the rest of the
# session — or into the next one.
PEER_EXCHANGE_WINDOW_SECONDS = 60.0
# Same-content repeat cap (6 Dec 2026, repeat-cap fix — Ben's rule:
# the bot-to-bot back-and-forth should CONTINUE, but the same line
# must not repeat more than 2-3 times). A peer-triggered response
# whose normalized text already appears this many times among the
# recent peer responses is suppressed (the 3rd occurrence): the
# exchange cap above limits RATE, not repetition, and the bots fall
# back to ~6 stock standby lines when Ben is silent, so a rate cap
# alone never stops the loop. Repeats are tracked per session in
# voice-state.json (peer_response_texts), like peer_exchange_times.
MAX_PEER_REPEATS = 2
# Repeat history window: a line may come back after this long
# without counting as a repeat.
PEER_REPEAT_WINDOW_SECONDS = 300.0
# Near-duplicate threshold for the repeat cap (difflib ratio on the
# normalized text, vs any of the last PEER_REPEAT_RECENT peer
# responses). Garbled peer audio doubles words, so normalization
# must collapse stutter first — see normalize_peer_text.
PEER_REPEAT_SIMILARITY = 0.85
# Second-gate thresholds for the repeat cap (7 Dec 2026, item 7):
# token-set Jaccard and token-set containment (overlap / smaller
# set). A concatenated re-transcription ("A. B." vs "A. B. A. B.")
# scores below the difflib gate but its token sets are near-identical,
# so either gate catching it counts as a duplicate. Same min-length
# gate as difflib (4+ words, 20+ chars) applies — see
# _is_near_duplicate.
PEER_REPEAT_JACCARD = 0.75
PEER_REPEAT_CONTAINMENT = 0.85
PEER_REPEAT_RECENT = 4
# Most peer-response texts kept per channel (a bound on the state
# file, not a behaviour: the window prunes first).
PEER_RESPONSE_HISTORY_MAX = 50
# How long a response may sit in the gated buffer waiting for the
# floor before it is dropped as stale (a new turn supersedes it
# sooner — see ConvaiSession._on_user_transcript).
# Largest gated (buffered, unplayed) response the bridge will hold:
# ~120 s of 16 kHz mono PCM. A response held while the peer holds
# the floor is dropped whole once it exceeds this (a response that
# long means the floor is stuck, and a half-response played
# mid-sentence is worse than none).
GATED_BUFFER_MAX_BYTES = 3840000

# scrub-protect-start
# Identity keys ("neonotter"/"jarvis") are shared across both bots
# through voice-state.json on the VM — both bots read and write the
# same file, so these keys must stay real in both per-bot repos. The
# scrub normally renames the other bot; renaming here would make the
# stored active-partner value ambiguous (each bot maps the other to
# "otherbot", so a partner written by one bot could not be read back
# by the other). Voice-only address aliases: Ben says "Neon" aloud,
# which is not in ADDRESS_NAMES (bot.py). Whole-word matching
# (addressing.py) means "neon" never matches "neonotter", so this
# cannot false-positive.
VOICE_NAME_ALIASES = {"neonotter": ("neon",), "jarvis": ()}


def other_bot_name(bot_name: str) -> str:
    """The other bot's key, given this bot's ("neonotter" <-> "jarvis").
    Unknown names map to "" (no peer)."""
    if bot_name == "neonotter":
        return "jarvis"
    if bot_name == "jarvis":
        return "neonotter"
    return ""


def voice_names(my_bot: str, base_names) -> tuple:
    """My address names for voice, including the voice-only aliases.
    The aliases are looked up by the bot key; when the key is unknown
    (a per-bot repo copy renames the peer to "otherbot", so the key
    is ""), they are resolved from the base names instead — the base
    names always include the bot's canonical name, so the alias still
    applies. Without this, "Neon" would not address the other bot in
    a renamed copy."""
    names = tuple(base_names)
    aliases = VOICE_NAME_ALIASES.get(my_bot, ())
    if not aliases:
        for name in names:
            aliases = VOICE_NAME_ALIASES.get(name, ())
            if aliases:
                break
    return names + tuple(aliases)
# scrub-protect-end


# --- state file ----------------------------------------------------------

def voice_state_path(base_dir: Path) -> Path:
    return Path(base_dir) / "voice-state.json"


def _voice_lock_path(base_dir: Path) -> Path:
    return Path(base_dir) / "voice-state.lock"


def _default_channel_state() -> dict:
    return {"sessions": {}, "floor": {"holder": None, "since": 0.0},
            "active_partner": None, "peer_exchanges": 0,
            "peer_exchange_times": [], "peer_response_texts": []}


def _load_voice_state(base_dir: Path) -> dict:
    path = voice_state_path(base_dir)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return {"channels": {}}
    except (OSError, json.JSONDecodeError):
        return {"channels": {}}
    if not isinstance(data.get("channels"), dict):
        data["channels"] = {}
    return data


def _save_voice_state(base_dir: Path, state: dict) -> None:
    path = voice_state_path(base_dir)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(tmp, path)


@contextlib.contextmanager
def _voice_lock(base_dir: Path):
    """Exclusive flock on the voice lock file for one read-modify-
    write. Yields the loaded state dict; the caller saves it."""
    lock = _voice_lock_path(base_dir)
    with lock.open("a+", encoding="utf-8") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield _load_voice_state(base_dir)
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _update_voice_state(base_dir: Path, fn):
    """Run fn(state) under the voice lock and save. Returns fn's
    return value."""
    with _voice_lock(base_dir) as state:
        result = fn(state)
        _save_voice_state(base_dir, state)
        return result


def _channel_state(state: dict, channel_id) -> dict:
    key = str(channel_id)
    channel = state["channels"].get(key)
    if not isinstance(channel, dict):
        channel = _default_channel_state()
        state["channels"][key] = channel
    for field, default in _default_channel_state().items():
        channel.setdefault(field, default)
    if not isinstance(channel.get("sessions"), dict):
        channel["sessions"] = {}
    if not isinstance(channel.get("floor"), dict):
        channel["floor"] = {"holder": None, "since": 0.0}
    if not isinstance(channel.get("peer_exchange_times"), list):
        channel["peer_exchange_times"] = []
    if not isinstance(channel.get("peer_response_texts"), list):
        channel["peer_response_texts"] = []
    return channel


def _prune_peer_exchanges(channel: dict, now: float) -> list:
    """Drop peer-exchange timestamps older than the rolling window
    and sync the stored count to what is left. A legacy channel with
    no timestamp list (written before the window existed) starts
    clean — its stale count is dropped, never carried forward."""
    times = channel.get("peer_exchange_times")
    if not isinstance(times, list):
        times = []
    cutoff = now - PEER_EXCHANGE_WINDOW_SECONDS
    kept = [t for t in times
            if isinstance(t, (int, float)) and t > cutoff]
    channel["peer_exchange_times"] = kept
    channel["peer_exchanges"] = len(kept)
    return kept


# --- session registry ----------------------------------------------------

def register_voice_session(base_dir: Path, channel_id,
                           bot_name: str) -> None:
    """Mark this bot's ConvAI session live in the channel (with a
    fresh heartbeat). Idempotent. Also resets the peer-exchange cap
    (6 Dec 2026, loop-guard fix): a new session never starts capped
    by the previous session's exchanges. And recomputes the active
    partner (6 Dec 2026, repeat-cap fix): when the peer is already
    live, the conversation is a both-bot one — "both" — set here as
    well as at join, so a join-order race can't leave peer turns at
    disposition "silent" (the 6 Dec 17:54 failure mode)."""
    now = time.time()

    def _fn(state):
        channel = _channel_state(state, channel_id)
        channel["sessions"][bot_name] = {"started_at": now,
                                         "heartbeat": now}
        channel["peer_exchanges"] = 0
        channel["peer_exchange_times"] = []
        channel["peer_response_texts"] = []
        live_others = [name for name, entry
                       in (channel["sessions"] or {}).items()
                       if name != bot_name and isinstance(entry, dict)
                       and now - float(entry.get("heartbeat", 0) or 0)
                       <= PEER_SESSION_STALE_SECONDS]
        if live_others:
            channel["active_partner"] = "both"
        return None
    _update_voice_state(base_dir, _fn)


def unregister_voice_session(base_dir: Path, channel_id,
                             bot_name: str) -> None:
    """Remove this bot's session from the channel (on stop). Also
    releases the floor if this bot held it, and resets the
    peer-exchange cap (6 Dec 2026, loop-guard fix) — a session that
    ends leaves no tripped cap behind for the next one. No-op when
    absent."""
    def _fn(state):
        channel = _channel_state(state, channel_id)
        channel["sessions"].pop(bot_name, None)
        floor = channel["floor"]
        if floor.get("holder") == bot_name:
            floor["holder"] = None
            floor["since"] = 0.0
        channel["peer_exchanges"] = 0
        channel["peer_exchange_times"] = []
        channel["peer_response_texts"] = []
        return None
    _update_voice_state(base_dir, _fn)


def heartbeat_voice_session(base_dir: Path, channel_id,
                            bot_name: str) -> None:
    """Refresh this bot's session heartbeat (no-op when not
    registered — a stop that raced the heartbeat must not resurrect
    the entry)."""
    now = time.time()

    def _fn(state):
        channel = _channel_state(state, channel_id)
        entry = channel["sessions"].get(bot_name)
        if isinstance(entry, dict):
            entry["heartbeat"] = now
        return None
    _update_voice_state(base_dir, _fn)


def live_voice_sessions(base_dir: Path, channel_id,
                        now: float | None = None) -> list:
    """Bot names with a live session in the channel (heartbeat fresh).
    Plain read, no lock — a stale read only delays a mode flip by a
    heartbeat."""
    now = time.time() if now is None else now
    state = _load_voice_state(base_dir)
    channel = state["channels"].get(str(channel_id))
    if not isinstance(channel, dict):
        return []
    sessions = channel.get("sessions") or {}
    return [name for name, entry in sessions.items()
            if isinstance(entry, dict)
            and now - float(entry.get("heartbeat", 0) or 0)
            <= PEER_SESSION_STALE_SECONDS]


def peer_voice_live(base_dir: Path, channel_id, my_bot: str,
                    now: float | None = None) -> bool:
    """True when a session OTHER than mine is live in the channel."""
    return any(name != my_bot
               for name in live_voice_sessions(base_dir, channel_id, now))


# --- floor ---------------------------------------------------------------

def claim_voice_floor(base_dir: Path, channel_id, bot_name: str) -> bool:
    """Claim the voice floor for this bot. Succeeds when the floor is
    free, when I already hold it, or when the holder's claim is stale
    (holder's session dead, or the claim older than
    FLOOR_STALE_SECONDS). Atomic under the voice lock."""
    now = time.time()

    def _fn(state):
        channel = _channel_state(state, channel_id)
        floor = channel["floor"]
        holder = floor.get("holder")
        if holder is None or holder == bot_name:
            floor["holder"] = bot_name
            floor["since"] = now
            return True
        live = [name for name, entry
                in (channel["sessions"] or {}).items()
                if isinstance(entry, dict)
                and now - float(entry.get("heartbeat", 0) or 0)
                <= PEER_SESSION_STALE_SECONDS]
        if holder not in live:
            floor["holder"] = bot_name
            floor["since"] = now
            return True
        if now - float(floor.get("since", 0) or 0) > FLOOR_STALE_SECONDS:
            floor["holder"] = bot_name
            floor["since"] = now
            return True
        return False
    return bool(_update_voice_state(base_dir, _fn))


def release_voice_floor(base_dir: Path, channel_id, bot_name: str) -> None:
    """Release the floor, but only when I hold it (a peer's claim is
    never released by me)."""
    def _fn(state):
        channel = _channel_state(state, channel_id)
        if channel["floor"].get("holder") == bot_name:
            channel["floor"]["holder"] = None
            channel["floor"]["since"] = 0.0
        return None
    _update_voice_state(base_dir, _fn)


def voice_floor_holder(base_dir: Path, channel_id) -> str | None:
    """The floor holder's bot name, or None when the floor is free
    (a stale holder counts as free). Plain read, no lock."""
    state = _load_voice_state(base_dir)
    channel = state["channels"].get(str(channel_id))
    if not isinstance(channel, dict):
        return None
    floor = channel.get("floor") or {}
    holder = floor.get("holder")
    if holder is None:
        return None
    if (time.time() - float(floor.get("since", 0) or 0)
            > FLOOR_STALE_SECONDS):
        return None
    return holder


# --- active partner (continuity) -----------------------------------------

def get_active_partner(base_dir: Path, channel_id):
    """Which bot Ben is talking to in this channel: a bot name,
    "both", or None (no turn has decided it yet). Plain read."""
    state = _load_voice_state(base_dir)
    channel = state["channels"].get(str(channel_id))
    if not isinstance(channel, dict):
        return None
    return channel.get("active_partner")


def set_active_partner(base_dir: Path, channel_id, partner) -> None:
    """Store the active partner (a bot name, "both", or None)."""
    def _fn(state):
        _channel_state(state, channel_id)["active_partner"] = partner
        return None
    _update_voice_state(base_dir, _fn)


# --- loop guard ----------------------------------------------------------

def peer_exchange_count(base_dir: Path, channel_id) -> int:
    """Peer-triggered responses in this channel inside the rolling
    window (6 Dec 2026, loop-guard fix). A legacy channel with no
    timestamp list falls back to the stored count."""
    state = _load_voice_state(base_dir)
    channel = state["channels"].get(str(channel_id))
    if not isinstance(channel, dict):
        return 0
    times = channel.get("peer_exchange_times")
    if isinstance(times, list):
        cutoff = time.time() - PEER_EXCHANGE_WINDOW_SECONDS
        return sum(1 for t in times
                   if isinstance(t, (int, float)) and t > cutoff)
    try:
        return int(channel.get("peer_exchanges", 0) or 0)
    except (TypeError, ValueError):
        return 0


def try_peer_exchange(base_dir: Path, channel_id) -> bool:
    """Atomically check the loop guard and count one peer-triggered
    response: True when the exchange may continue (fewer than
    MAX_PEER_EXCHANGES inside the rolling window, now incremented),
    False when the cap is reached and the bots must go quiet until
    Ben speaks or the window moves on."""
    def _fn(state):
        channel = _channel_state(state, channel_id)
        kept = _prune_peer_exchanges(channel, time.time())
        if len(kept) >= MAX_PEER_EXCHANGES:
            return False
        kept.append(time.time())
        channel["peer_exchange_times"] = kept
        channel["peer_exchanges"] = len(kept)
        return True
    return bool(_update_voice_state(base_dir, _fn))


def reset_peer_exchanges(base_dir: Path, channel_id) -> None:
    """Ben spoke (or typed in the session's text channel): the
    peer-exchange count and its window reset to 0."""
    def _fn(state):
        channel = _channel_state(state, channel_id)
        channel["peer_exchanges"] = 0
        channel["peer_exchange_times"] = []
        return None
    _update_voice_state(base_dir, _fn)


def _collapse_repeats(words: list[str]) -> list[str]:
    """Collapse adjacent repeated runs of 1 or 2 words, to a fixed
    point: ["we're", "we're", "ready", "ready"] -> ["we're", "ready"],
    ["on", "your", "on", "your", "mind"] -> ["on", "your", "mind"].
    Garbled peer audio doubles words (and word pairs) in the
    transcript, so a stuttered repeat must normalize to the same
    text as the clean line — otherwise each repeat looks new."""
    changed = True
    while changed:
        changed = False
        for n in (2, 1):
            out: list[str] = []
            i = 0
            while i < len(words):
                if (i + 2 * n <= len(words)
                        and words[i:i + n] == words[i + n:i + 2 * n]):
                    out.extend(words[i:i + n])
                    i += 2 * n
                    changed = True
                else:
                    out.append(words[i])
                    i += 1
            words = out
    return words


def normalize_peer_text(text: str) -> str:
    """Normalize a peer response for the repeat cap: lowercase,
    punctuation stripped, whitespace collapsed, stutter-doubling
    collapsed (repeated adjacent words / word pairs). Pure function —
    unit-tested in test_voice_state.py."""
    if not text:
        return ""
    words = re.findall(r"[a-z0-9']+", text.lower())
    return " ".join(_collapse_repeats(words))


def _prune_peer_responses(channel: dict, now: float) -> list:
    """Drop peer-response entries older than the repeat window and
    cap the list length; returns what is left (newest last)."""
    entries = channel.get("peer_response_texts")
    if not isinstance(entries, list):
        entries = []
    cutoff = now - PEER_REPEAT_WINDOW_SECONDS
    kept = [e for e in entries
            if isinstance(e, dict)
            and isinstance(e.get("ts"), (int, float))
            and e["ts"] > cutoff
            and isinstance(e.get("text"), str)]
    channel["peer_response_texts"] = kept[-PEER_RESPONSE_HISTORY_MAX:]
    return channel["peer_response_texts"]


def _is_near_duplicate(a: str, b: str) -> bool:
    """True when two normalized peer-response texts are the same line
    (or close enough that the other bot would hear them as one):
    exact match, or difflib ratio at or above
    PEER_REPEAT_SIMILARITY. Short lines are never fuzzy-matched:
    "reply 0" vs "reply 1" scores 0.86 yet is genuinely different
    content — only lines with enough substance to compare
    (4+ words, 20+ chars) can be near-duplicates. Second gate
    (7 Dec 2026, item 7): a concatenated re-transcription merges
    two lines into one ("A. B." vs "A. B. A. B."), which scores
    below the difflib gate even though it is the same content
    repeated — so a token-set Jaccard at or above
    PEER_REPEAT_JACCARD, or token-set containment at or above
    PEER_REPEAT_CONTAINMENT, also counts as a duplicate."""
    if a == b:
        return True
    if not a or not b:
        return False
    if (len(a) < 20 or len(b) < 20
            or len(a.split()) < 4 or len(b.split()) < 4):
        return False
    if (difflib.SequenceMatcher(None, a, b).ratio()
            >= PEER_REPEAT_SIMILARITY):
        return True
    set_a, set_b = set(a.split()), set(b.split())
    if not set_a or not set_b:
        return False
    overlap = len(set_a & set_b)
    jaccard = overlap / len(set_a | set_b)
    if jaccard >= PEER_REPEAT_JACCARD:
        return True
    containment = overlap / min(len(set_a), len(set_b))
    return containment >= PEER_REPEAT_CONTAINMENT


def try_peer_response(base_dir: Path, channel_id, text: str) -> bool:
    """Atomically check the same-content repeat cap and record one
    peer-triggered response: True when the response may be spoken
    (its normalized text appears fewer than MAX_PEER_REPEATS times
    among the last PEER_REPEAT_RECENT peer responses), False when
    this would be the (MAX_PEER_REPEATS + 1)th occurrence — the
    response must be suppressed and the agent nudged to say
    something different. The suppressed occurrence is recorded too,
    so the line stays suppressed while it keeps repeating. An empty
    (unnormalizable) text never counts as a repeat. Only the
    peer-triggered path calls this — Ben-addressed responses are
    never capped."""
    normalized = normalize_peer_text(text)
    if not normalized:
        return True

    def _fn(state):
        channel = _channel_state(state, channel_id)
        kept = _prune_peer_responses(channel, time.time())
        recent = kept[-PEER_REPEAT_RECENT:]
        repeats = sum(1 for e in recent
                      if _is_near_duplicate(normalized, e["text"]))
        kept.append({"text": normalized, "ts": time.time()})
        channel["peer_response_texts"] = kept[-PEER_RESPONSE_HISTORY_MAX:]
        return repeats < MAX_PEER_REPEATS
    return bool(_update_voice_state(base_dir, _fn))


def is_fragment_transcript(text: str) -> bool:
    """True when a transcribed turn is too short to be a real turn:
    fewer than 3 words after stripping punctuation. Garbled peer
    audio transcribes as fragments ("...", "Yeah", "Hey, Dave") —
    noise must not burn the loop-guard cap (6 Dec 2026, loop-guard
    fix). Pure function — unit-tested in test_voice_state.py."""
    if not text or not text.strip():
        return True
    words = re.findall(r"[A-Za-z0-9']+", text)
    return len(words) < 3


# Deterministic voice leave (7 Dec 2026, item 3): a Ben-attributed
# voice turn asking to leave ends the session through the stop path.
# The agent's end_call tool is discretionary — it ended sessions
# unprompted on its own garbled "take my leave" lines instead, and
# ignored Ben's spoken leave requests. Only the Ben branch of
# _on_user_transcript calls this (peer turns never reach it), so the
# detector itself only has to recognise the request and its
# negations. A "goodbye" on its own counts only when it IS the turn
# (a short sign-off): "I said goodbye to Gareth yesterday" is a
# story, not a request to end the call.
_LEAVE_INTENT_VERB_RE = re.compile(
    r"\b(?:leave|step\s+out|disconnect|hang\s+up|drop\s+out|get\s+out|"
    r"sign\s+off)\b|\bend\s+(?:the\s+|this\s+)?(?:call|conversation|session)\b",
    re.IGNORECASE)
_LEAVE_INTENT_NEGATION_RE = re.compile(
    r"\b(?:don'?t|do\s+not|never|not)\b[^.?!]{0,25}?\b"
    r"(?:leave|step\s+out|disconnect|hang\s+up|drop\s+out|get\s+out|"
    r"sign\s+off|end\s+(?:the\s+|this\s+)?(?:call|conversation|session))\b",
    re.IGNORECASE)
_LEAVE_INTENT_OBJECT_RE = re.compile(
    r"\b(?:leave|step\s+out|disconnect|hang\s+up|drop\s+out)\b\s+"
    r"(?:it|that|this|me|us|him|her|them|the\s+(?:poll|game|topic|"
    r"channel\s+name))\b",
    re.IGNORECASE)
_LEAVE_INTENT_GOODBYE_RE = re.compile(
    r"\b(?:goodbye|good\s+bye|bye|good\s+night|see\s+you)\b",
    re.IGNORECASE)


def detect_voice_leave_intent(text: str) -> bool:
    """True when a Ben voice turn asks to end the call: a leave verb
    ("leave", "step out", "disconnect", "hang up", "drop out",
    "end the call") with a voice/conversation object — or with no
    object at all ("both of you leave please") — or a short goodbye
    sign-off. False for negations ("don't leave", "do not leave"),
    for "leave it / leave that / leave me alone" (another object),
    and for a goodbye mentioned in passing ("I said goodbye to
    Gareth"). Pure function — unit-tested in test_voice_state.py."""
    if not text or not text.strip():
        return False
    low = text.strip()
    if _LEAVE_INTENT_NEGATION_RE.search(low):
        return False
    if _LEAVE_INTENT_VERB_RE.search(low):
        if _LEAVE_INTENT_OBJECT_RE.search(low):
            return False
        return True
    if _LEAVE_INTENT_GOODBYE_RE.search(low):
        words = re.findall(r"[A-Za-z0-9']+", low)
        if len(words) <= 5:
            return True
    return False


# --- garbled name matching (8 Dec 2026, named voice leave) ---------
# Speech-to-text stutters names ("Ne-NeonOtherBot"), which the
# whole-word match in contains_bot_name cannot see. The fallback
# below splits a turn into hyphen/space pieces, squashes each piece
# (lowercase, alphanumerics only) and looks for a squashed name
# inside a piece ("NeonOtherBot" contains "otherbot"). Short
# aliases ("neon") only match inside a SINGLE piece: joining
# adjacent pieces would false-positive on ordinary words
# ("phone on" -> "phoneon" contains "neon"), so a joined pair is
# only tried for long names (>= 6 chars: "otherbot", "jarvis").
# "Officer" matches neither name, so it counts as unnamed.

def _squash_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (name or "").lower())


def contains_bot_name_garbled(text: str, names) -> bool:
    """Garble-tolerant name match: True when any of `names` appears
    inside one hyphen/space piece of `text`, or (long names only) a
    name split across two adjacent pieces ("Neon Otter" stuttered as
    "Ne-Neon Otter"). Callers try contains_bot_name first — this is
    the fallback for stuttered transcripts only. Pure function —
    unit-tested in test_voice_state.py."""
    if not text:
        return False
    pieces = [_squash_name(p)
              for p in re.split(r"[\s\-–—]+", text)]
    pieces = [p for p in pieces if p]
    if not pieces:
        return False
    squashed = [(_squash_name(n)) for n in (names or [])]
    squashed = [s for s in squashed if s]
    long_names = [s for s in squashed if len(s) >= 6]
    for piece in pieces:
        for name in squashed:
            if name in piece:
                return True
    for a, b in zip(pieces, pieces[1:]):
        joined = a + b
        for name in long_names:
            if name in joined:
                return True
    return False


def classify_voice_leave_target(text: str, my_names,
                                other_names) -> str:
    """Which bot(s) a Ben voice leave turn targets: "me" (only this
    bot), "other" (only the other bot), "both" (a both-phrase, or
    both names), or "neither" (no name at all — an unnamed leave
    ends both sessions). Clean whole-word match first, garbled
    fallback second. Pure function — unit-tested in
    test_voice_state.py."""
    me = (contains_bot_name(text, my_names)
          or contains_bot_name_garbled(text, my_names))
    other = (contains_bot_name(text, other_names)
             or contains_bot_name_garbled(text, other_names))
    if contains_both_phrase(text) or (me and other):
        return "both"
    if me:
        return "me"
    if other:
        return "other"
    return "neither"


# A hyphenated token is a stuttered token ("N-n-no", "le-leave",
# "p-please") — the mark of a garbled transcript.
_LEAVE_STUTTER_TOKEN_RE = re.compile(r"[A-Za-z]+(?:-[A-Za-z]+)+")
# Leave-verb fragments a stuttered token may carry ("le-leave" ->
# "leleave" contains "leave"). "end" is deliberately absent: a
# stuttered "e-end" still reads as a clear "end the call".
_LEAVE_VERB_FRAGMENTS = ("leave", "disconnect", "hangup", "stepout",
                         "dropout", "getout", "signoff", "bye",
                         "goodbye", "endcall", "endthecall")


def classify_voice_leave_strength(text: str) -> str:
    """'clear' or 'weak' for a turn detect_voice_leave_intent
    already accepted. Weak when the leave verb itself is stuttered
    ("le-leave", "l-leave", "b-b-bye") or the turn carries heavy
    garbling (2+ hyphen-stuttered tokens). A bare "leave" / "bye"
    turn is a direct command and counts as clear, and one stuttered
    token that is only the name ("Ne-OtherBot, leave please")
    still leaves at once — the verb is clean. Pure function —
    unit-tested in test_voice_state.py."""
    if not text or not text.strip():
        return "weak"
    stuttered = _LEAVE_STUTTER_TOKEN_RE.findall(text)
    for token in stuttered:
        squashed = re.sub(r"[^a-z]+", "", token.lower())
        if any(v in squashed for v in _LEAVE_VERB_FRAGMENTS):
            return "weak"
    if len(stuttered) >= 2:
        return "weak"
    return "clear"


def count_humans_in_channel(members) -> int:
    """Humans in a voice channel's member list: members whose .bot
    flag is false (discord.Member.bot; a member without the
    attribute counts as human). Bots — this bot and the peer — never
    count. Pure function — unit-tested in test_voice_state.py."""
    return sum(1 for m in (members or [])
               if not getattr(m, "bot", False))


# --- addressing decision (pure) ------------------------------------------

def decide_voice_turn(text: str, my_names, other_names, active_partner,
                      priority: str, my_bot: str, other_bot: str):
    """Decide whether THIS bot answers one voice turn, mirroring the
    text addressing rules (addressing.py).

    Returns (disposition, new_partner):
    - disposition: "answer" (only I answer), "silent" (I stay
      silent), "answer_both" (both bots answer; the floor orders
      them, priority bot first).
    - new_partner: the active partner to store, or None to leave it
      unchanged.
    - my_names / other_names: the address names (my_names already
      includes the voice aliases — see voice_names()).
    - priority: the chat's priority setting ("jarvis" default,
      "otherbot", or "both") — the same setting as text.
    """
    if not text or not text.strip():
        return "silent", None
    # "one of you" / "either of you": a single actor — the priority
    # bot only, even when both names appear (text rule).
    if contains_one_of_you_phrase(text):
        if priority == "both":
            return "answer_both", "both"
        if priority == my_bot:
            return "answer", my_bot
        return "silent", priority
    # Both bots named, or a both-phrase ("you two", "both of you").
    if is_addressed_to_both(text, my_names, other_names):
        return "answer_both", "both"
    # Only me named.
    if contains_bot_name(text, my_names):
        return "answer", my_bot
    # Only the other bot named.
    if contains_bot_name(text, other_names):
        return "silent", other_bot
    # Neither named: continuity — the active partner keeps the
    # conversation, or the priority bot when there is none yet.
    if active_partner == my_bot:
        return "answer", None
    if active_partner == other_bot:
        return "silent", None
    if active_partner == "both":
        return "answer_both", None
    if priority == "both":
        return "answer_both", "both"
    if priority == my_bot:
        return "answer", my_bot
    return "silent", priority
