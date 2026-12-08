#!/usr/bin/env python3
"""Bot-to-bot visibility and talk control, shared by the bridge bots
(Telegram and Discord).

Two bots run in separate processes (one per bot) but share one
directory per platform on the VM, so the shared state lives in files
there — the same file-bridge idea as the inbox/outbox pair:

  group-context-<chat-id>.jsonl  — one JSON object per line, every
      group/server reply this bot sends in that chat (bot name, text,
      timestamp). The OTHER bot reads the last few lines before
      answering in the same chat, so it answers about the other bot
      from what the other bot actually said, not from its prompt.
      DMs are never written here: DM content stays private.
  botchat-state.json  — per-chat talk control plus per-bot flags:
      {"chats": {chat_id: {"on": bool, "turns": int,
                           "one_off": {"for", "asked_by", "at"} | None,
                           "last_control": {"action", "by", "at"} | None,
                           "voicereply": "both" | "voice" | "text" | None,
                           "priority": "jarvis" | "otherbot" | "both" | None,
                           "claims": {message_id: {"bot", "at"}}}},
       "bot": {"greetings": bool, "last_ben_ts": float}}
      "on" is bot-chat (may the bots reply to each other in this
      chat; default ON since 6 Dec 2026 — Ben expects the bots to
      talk to each other unless he turns it off with /botchat off); "turns" counts bot-to-bot turns since Ben's last message
      in the chat (loop guard, max 3); "one_off" is a single-exchange
      permission for the other bot, set when Ben asks one bot to ask
      the other something; "voicereply" is the voice-reply mode for
      that chat — None (unset) is the smart default: voice notes get
      voice + text, typed messages get voice only when Ben asks to
      hear it (the smart voice trigger); an explicit "both"/"voice"/
      "text" overrides that for every reply in the chat; "greetings"
      is the per-bot presence/welcome-back flag (default off);
      "priority" is which bot answers a general (neither-named)
      message or bare command in that chat — "jarvis" (default),
      "otherbot", or "both"; "claims" records which bot claimed
      which message (for the priority fallback, see priority_gate);
      "last_ben_ts" is when Ben last messaged this bot (any chat).

State updates are read-modify-write under an exclusive flock on
botchat-state.lock, so the two processes cannot lose each other's
turn counts or control claims. Plain reads take no lock (the state
file is replaced atomically, so a reader always sees a complete
version). Context appends are O_APPEND JSON lines (atomic per
write); pruning rewrites via temp file + os.replace.

No bot names are hardcoded here: callers pass their own bot name,
the other bot's names and the other bot's display name. The same file
is used by every bot on a platform.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import logging
import os
import re
import time
from pathlib import Path

log = logging.getLogger("botchat")

# Loop guard: at most this many bot-to-bot turns since Ben's last
# message in a chat, then silence until Ben speaks again.
BOTCHAT_MAX_TURNS = 3
# How many of the other bot's recent group messages go into the
# answering context.
CONTEXT_KEEP = 10
# How many recent turns (text + voice) go into the voice agent's
# session-start context, and how long that block may be.
VOICE_CONTEXT_KEEP = 10
CONTEXT_MAX_CHARS = 2000
# The author marker for Ben's own messages recorded in the context
# file (6 Dec 2026, voice<->text sharing): Ben's lines are context,
# not peer-bot messages, so peer readers skip them.
BEN_AUTHOR = "Ben"
# Context file pruning: rewrite keeping the last N lines once the
# file grows past M lines (best effort; losing a few context lines
# is harmless).
CONTEXT_MAX_LINES = 200
CONTEXT_PRUNE_KEEP = 100
# Welcome-back gap: Ben's first message after this long with no
# messages from him to this bot gets the welcome-back line.
WELCOME_BACK_GAP_SECONDS = 6 * 3600
# Dedup window for a bot-chat control action claimed by the other bot
# (two bots processing the same "talk to each other" message).
CONTROL_DEDUP_SECONDS = 10.0

VOICEREPLY_MODES = ("both", "voice", "text")
VOICEREPLY_DEFAULT = "both"

# --- subagents (per chat) ------------------------------------------------
# Fan-out defaults match the orchestrator's current behaviour: on, up to
# 3 sub-agents per message, up to depth 2. The 9-worker total cap and
# the depth-2 ceiling are hard internal limits, never user-settable.
SUBAGENTS_DEFAULT_MAX = 3
SUBAGENTS_MAX_LIMIT = 9
SUBAGENTS_DEFAULT_DEPTH = 2
SUBAGENTS_DEPTH_LIMIT = 2

# --- file paths ---------------------------------------------------------

def context_path(base_dir: Path, chat_id) -> Path:
    return Path(base_dir) / f"group-context-{chat_id}.jsonl"


def state_path(base_dir: Path) -> Path:
    return Path(base_dir) / "botchat-state.json"


def _lock_path(base_dir: Path) -> Path:
    return Path(base_dir) / "botchat-state.lock"


# --- shared group context (visibility) ----------------------------------

def record_group_message(base_dir: Path, chat_id, bot_name: str,
                         text: str, source: str | None = None) -> None:
    """Append one of this bot's group replies to the shared context
    file for the chat. Never raises (a failed write must never break
    a reply). DMs are never recorded — the caller checks that.
    `bot_name` is the writing bot, or BEN_AUTHOR for one of Ben's own
    messages in the server (6 Dec 2026, voice<->text sharing — the
    voice agent reads the recent thread at session start). `source`
    marks a non-text origin ("voice" for live-voice turns, written
    by record_voice_turn); it is omitted from the entry when None,
    so older entries without it read exactly as before."""
    if not text:
        return
    path = context_path(base_dir, chat_id)
    entry = {"bot": bot_name, "text": text,
             "ts": time.time()}
    if source is not None:
        entry["source"] = source
    try:
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        _prune_context(path)
    except Exception:  # noqa: BLE001 - context is best effort
        pass


def _prune_context(path: Path) -> None:
    """Keep the context file bounded: rewrite keeping the last
    CONTEXT_PRUNE_KEEP lines once it passes CONTEXT_MAX_LINES.
    Best effort; a race that loses a few lines is harmless."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
        if len(lines) <= CONTEXT_MAX_LINES:
            return
        keep = lines[-CONTEXT_PRUNE_KEEP:]
        tmp = path.with_suffix(".jsonl.tmp")
        tmp.write_text("\n".join(keep) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except Exception:  # noqa: BLE001 - pruning is best effort
        pass


def read_peer_messages(base_dir: Path, chat_id, my_bot: str,
                       limit: int = CONTEXT_KEEP) -> list[dict]:
    """The other bot's recent messages in this chat (oldest first),
    at most `limit`. Unparsable lines are skipped. Never raises.
    Ben's own recorded messages (bot == BEN_AUTHOR) are not peer-bot
    messages, and live-voice turns (source == "voice") have their
    own reader — both are skipped here so the "Recent messages from
    X" block never misattributes them to the other bot."""
    path = context_path(base_dir, chat_id)
    entries: list[dict] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return entries
    for line in lines:
        try:
            entry = json.loads(line)
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(entry, dict) or entry.get("bot") == my_bot:
            continue
        if entry.get("bot") == BEN_AUTHOR:
            continue
        if entry.get("source") == "voice":
            continue
        if not entry.get("text"):
            continue
        entries.append({"bot": entry["bot"], "text": entry["text"],
                        "ts": entry.get("ts", 0)})
    return entries[-limit:] if limit else entries


def peer_context_text(base_dir: Path, chat_id, my_bot: str,
                      peer_display_name: str,
                      limit: int = CONTEXT_KEEP) -> str | None:
    """The other bot's recent group messages as one context block for
    the answering LLM, or None when the other bot has said nothing in
    this chat yet. The block is prepended to the user's message (not
    to the system prompt), so it only applies to that one answer."""
    entries = read_peer_messages(base_dir, chat_id, my_bot, limit)
    if not entries:
        return None
    lines = [f"Recent messages from {peer_display_name} in this group chat:"]
    for entry in entries:
        lines.append(f"- {entry['text']}")
    lines.append(f"Use these when Ben asks about {peer_display_name}; "
                 "they are what he actually said.")
    return "\n".join(lines)


# --- voice <-> text sharing (6 Dec 2026) -------------------------------
# The text bot could not see a live voice session: the transcript
# lived only inside the ElevenLabs ConvAI session. Each voice turn is
# now written to the same group-context file, marked source="voice",
# so the text side can answer about the voice channel; and when a
# voice session starts, the recent thread is handed to the agent as
# a contextual update (see convai_bridge.py). Voice turns are Ben's
# own speech in his own server, stored on his own VM alongside the
# text messages already stored the same way — no new exposure.

def record_voice_turn(base_dir: Path, chat_id, bot_name: str,
                      speaker: str, text: str) -> None:
    """Append one live-voice turn to the shared context file for the
    chat: Ben's spoken utterance (speaker == BEN_AUTHOR) or the
    agent's spoken reply (speaker == the bot's display name). The
    entry carries source="voice" so peer readers skip it (it has its
    own reader below) and the bot's own text side still sees it.
    Never raises."""
    if not text:
        return
    path = context_path(base_dir, chat_id)
    entry = {"bot": bot_name, "text": text, "ts": time.time(),
             "source": "voice", "speaker": speaker}
    try:
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        _prune_context(path)
    except Exception:  # noqa: BLE001 - context is best effort
        pass


def correct_voice_turn(base_dir: Path, chat_id, speaker: str,
                       original: str, corrected_text: str) -> bool:
    """Replace the garbled voice turn `original` (spoken by
    `speaker`) with `corrected_text` in the shared context file —
    the ElevenLabs correction of a response this bot just spoke.
    Returns True when a line was replaced, False when no recorded
    line matched (the response was dropped by the gate, so Ben never
    heard it and there is nothing to correct — the caller must NOT
    append the corrected line instead, or a response Ben never
    heard would appear in the context). Matching is exact text
    first, then the most recent voice turn by that speaker (the
    correction is about the response just spoken, so its text may
    differ in punctuation from the recorded line). Never raises."""
    if not corrected_text:
        return False
    path = context_path(base_dir, chat_id)
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return False
    target = None
    last_by_speaker = None
    last_exact = None
    for idx, line in enumerate(lines):
        try:
            entry = json.loads(line)
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(entry, dict):
            continue
        if entry.get("source") != "voice":
            continue
        if entry.get("speaker") != speaker:
            continue
        if not entry.get("text"):
            continue
        last_by_speaker = idx
        if original and entry["text"] == original:
            last_exact = idx
    # The most recent exact match wins (the same line can occur
    # twice); otherwise the speaker's most recent voice turn — the
    # correction is about the response just spoken.
    target = last_exact if last_exact is not None else last_by_speaker
    if target is None:
        return False
    try:
        entry = json.loads(lines[target])
        entry["text"] = corrected_text
        lines[target] = json.dumps(entry, ensure_ascii=False)
        tmp = path.with_suffix(".jsonl.tmp")
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        os.replace(tmp, path)
        return True
    except Exception:  # noqa: BLE001 - context is best effort
        return False


def read_voice_turns(base_dir: Path, chat_id,
                     limit: int = VOICE_CONTEXT_KEEP) -> list[dict]:
    """Live-voice turns in this chat (oldest first), at most `limit`.
    Each item is {"speaker", "text", "ts"}. Never raises."""
    path = context_path(base_dir, chat_id)
    turns: list[dict] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return turns
    for line in lines:
        try:
            entry = json.loads(line)
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(entry, dict):
            continue
        if entry.get("source") != "voice" or not entry.get("text"):
            continue
        turns.append({"speaker": entry.get("speaker") or entry.get("bot", "?"),
                      "text": entry["text"],
                      "ts": entry.get("ts", 0)})
    return turns[-limit:] if limit else turns


def _fit_turn_lines(turn_lines: list[str], header: str, footer: str,
                    max_chars: int) -> list[str]:
    """Drop the oldest turn lines until header + turns + footer fit
    max_chars (keeps at least the newest turn)."""
    fixed = len(header) + 1 + (len(footer) + 1 if footer else 0)
    while (len(turn_lines) > 1
           and sum(len(line) + 1 for line in turn_lines) + fixed > max_chars):
        turn_lines.pop(0)
    return turn_lines


def voice_context_text(base_dir: Path, chat_id,
                       limit: int = VOICE_CONTEXT_KEEP,
                       max_chars: int = CONTEXT_MAX_CHARS) -> str | None:
    """Recent live-voice turns in this chat as one context block for
    the answering LLM, or None when there are none. Speaker labels
    distinguish Ben's spoken words from the bot's spoken replies.
    The block is prepended to the user's message (not to the system
    prompt), so it only applies to that one answer."""
    turns = read_voice_turns(base_dir, chat_id, limit)
    if not turns:
        return None
    header = ("Recent live voice conversation with Ben in this server "
              "(spoken aloud in the voice channel, not typed here):")
    footer = ("Use these when Ben asks about the voice channel; they "
              "are what was actually said there.")
    turn_lines = [f"- {turn['speaker']} (voice): {turn['text']}"
                  for turn in turns]
    turn_lines = _fit_turn_lines(turn_lines, header, footer, max_chars)
    return "\n".join([header] + turn_lines + [footer])


def thread_context_text(base_dir: Path, chat_id,
                        display_names: dict | None = None,
                        limit: int = VOICE_CONTEXT_KEEP,
                        max_chars: int = CONTEXT_MAX_CHARS) -> str | None:
    """The recent thread in this chat — Ben's text messages, bot
    replies, and live-voice turns — as one short block, for handing
    to the voice agent when a session starts. Oldest first, so it
    reads chronologically. None when the file has nothing usable.
    `display_names` maps the bot keys stored in the file
    ("otherbot"/"jarvis") to display names; without it the stored
    values are used as-is."""
    path = context_path(base_dir, chat_id)
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return None
    entries = []
    for line in lines:
        try:
            entry = json.loads(line)
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(entry, dict) or not entry.get("text"):
            continue
        entries.append(entry)
    entries = entries[-limit:] if limit else entries
    if not entries:
        return None
    names = display_names or {}
    turn_lines = []
    for entry in entries:
        if entry.get("source") == "voice":
            speaker = (entry.get("speaker")
                       or names.get(entry.get("bot", ""), entry.get("bot", "?")))
            turn_lines.append(f"- {speaker} (voice): {entry['text']}")
        else:
            who = entry.get("bot", "?")
            turn_lines.append(f"- {names.get(who, who)}: {entry['text']}")
    header = ("Context from this server's text chat just before this "
              "voice session started. Use it if Ben refers back to "
              "something said there; don't bring it up unprompted.")
    turn_lines = _fit_turn_lines(turn_lines, header, "", max_chars)
    return "\n".join([header] + turn_lines)


# --- state file ----------------------------------------------------------

# --- priority constants --------------------------------------------------
# Which bot answers a general (neither-named) message or bare command
# in a chat: "jarvis" (default — Ben's suggestion), "otherbot", or
# "both" (the old behaviour: both answer). The first-priority bot
# writes a claim for the message BEFORE its LLM call; the other bot
# checks for a live claim before answering and stays silent while
# one is live. If the claim is older than the timeout with no reply
# from the first bot in the group context, the other bot answers
# anyway (the first bot is down or stuck).
PRIORITY_DEFAULT = "jarvis"
PRIORITY_BOTS = ("jarvis", "otherbot", "both")
# Timeout justification: double replies are worse than a slow
# fallback. A direct LLM reply normally lands in 2-8s, so 15s is
# ~2x the slow end — a claim older than that with no reply means the
# first bot is not going to answer, and waiting longer would leave
# Ben hanging.
PRIORITY_CLAIM_TIMEOUT_SECONDS = 15.0
# How long the other bot waits for the first bot's claim to appear
# when none is recorded yet: both bots got the message at once, and
# the first bot may not have written its claim yet. 2s is long enough
# for the first bot to claim (it claims before any LLM call) and
# short enough that Ben barely notices when the first bot is down.
PRIORITY_CLAIM_WAIT_SECONDS = 2.0
# Claims older than this are pruned on write.
PRIORITY_CLAIM_PRUNE_SECONDS = 60.0
# No-claim peer check (see priority_gate): the other bot's reply
# counts only if it landed in the group context at or after the
# receipt time of Ben's message. No tolerance is added on purpose:
# any positive window false-positives on the other bot's reply to
# an EARLIER message (6 Dec 2026: a 2s tolerance suppressed the
# fallback for a voice note because of a context entry from an
# earlier test step). A reply to THIS message always lands after
# receipt, so receipt time is the exact reference.


def _default_chat_state() -> dict:
    return {"on": True, "turns": 0, "one_off": None,
            "last_control": None, "voicereply": None,
            "pending_media": None, "subagents": None,
            "priority": None, "claims": None, "voicechat": True,
            "last_voicechat": None, "alone_timeout": None}


def _default_state() -> dict:
    return {"chats": {}, "bot": {"greetings": False, "last_ben_ts": 0.0}}


def _load_state(base_dir: Path) -> dict:
    path = state_path(base_dir)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return _default_state()
    except (OSError, json.JSONDecodeError):
        return _default_state()
    data.setdefault("chats", {})
    data.setdefault("bot", {"greetings": False, "last_ben_ts": 0.0})
    if not isinstance(data["chats"], dict):
        data["chats"] = {}
    if not isinstance(data["bot"], dict):
        data["bot"] = {"greetings": False, "last_ben_ts": 0.0}
    return data


def _save_state(base_dir: Path, state: dict) -> None:
    path = state_path(base_dir)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(tmp, path)


@contextlib.contextmanager
def _state_lock(base_dir: Path):
    """Exclusive flock on the state lock file for one read-modify-
    write. Yields the loaded state dict; the caller saves it."""
    lock = _lock_path(base_dir)
    with lock.open("a+", encoding="utf-8") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield _load_state(base_dir)
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _update_state(base_dir: Path, fn):
    """Run fn(state) under the state lock and save. Returns fn's
    return value."""
    with _state_lock(base_dir) as state:
        result = fn(state)
        _save_state(base_dir, state)
        return result


def _chat_state(state: dict, chat_id) -> dict:
    key = str(chat_id)
    chat = state["chats"].get(key)
    if not isinstance(chat, dict):
        chat = _default_chat_state()
        state["chats"][key] = chat
    for field, default in _default_chat_state().items():
        chat.setdefault(field, default)
    return chat


def get_chat_state(base_dir: Path, chat_id) -> dict:
    """A copy of one chat's state (defaults when never seen)."""
    state = _load_state(base_dir)
    return dict(_chat_state(state, chat_id))


def note_ben_message(base_dir: Path, chat_id) -> None:
    """Ben spoke in this chat: the bot-to-bot turn count resets. A
    pending one-off permission is cleared only when it is stale
    (older than a minute) — a fresh one may have just been set by the
    other bot for this very message (Ben asked it to ask this bot
    something), and both bots process Ben's message at the same time,
    so clearing unconditionally would race with setting it."""
    def _fn(state):
        chat = _chat_state(state, chat_id)
        chat["turns"] = 0
        one_off = chat.get("one_off") or {}
        if one_off and time.time() - float(one_off.get("at", 0) or 0) > 60:
            chat["one_off"] = None
        return None
    _update_state(base_dir, _fn)


def botchat_on(base_dir: Path, chat_id) -> bool:
    return bool(get_chat_state(base_dir, chat_id).get("on", False))


def turns_since_ben(base_dir: Path, chat_id) -> int:
    try:
        return int(get_chat_state(base_dir, chat_id).get("turns", 0))
    except (TypeError, ValueError):
        return 0


def set_botchat(base_dir: Path, chat_id, on: bool) -> None:
    """Set bot-chat on/off for this chat, with no dedup claim — the
    caller decides who confirms. Used for a bare /botchat command,
    which both bots apply; only the first-priority bot confirms."""
    def _fn(state):
        chat = _chat_state(state, chat_id)
        chat["on"] = bool(on)
        chat["last_control"] = {"action": "on" if on else "off",
                                "by": None, "at": time.time()}
        return None
    _update_state(base_dir, _fn)


def claim_control(base_dir: Path, chat_id, action: str,
                  by_bot: str, window: float = CONTROL_DEDUP_SECONDS
                  ) -> bool:
    """Atomically set bot-chat on/off for this chat and record who
    claimed the control. Returns False when the OTHER bot already
    claimed this same action within `window` seconds — the caller
    then stays silent (the state is already set, so only the
    confirmation reply is deduped). True means this bot claimed it
    and should confirm the change to Ben."""
    def _fn(state):
        chat = _chat_state(state, chat_id)
        last = chat.get("last_control") or {}
        if (last.get("action") == action and last.get("by") not in (None, by_bot)
                and time.time() - float(last.get("at", 0) or 0) < window):
            return False
        chat["on"] = (action == "on")
        chat["last_control"] = {"action": action, "by": by_bot,
                                "at": time.time()}
        return True
    return bool(_update_state(base_dir, _fn))


def set_one_off(base_dir: Path, chat_id, for_bot: str,
                asked_by: str) -> None:
    """A one-off permission: `for_bot` may answer one message from
    `asked_by` in this chat (Ben asked one bot to ask the other).
    Consumed by the first answer; cleared when Ben speaks again."""
    def _fn(state):
        chat = _chat_state(state, chat_id)
        chat["one_off"] = {"for": for_bot, "asked_by": asked_by,
                           "at": time.time()}
        return None
    _update_state(base_dir, _fn)


def claim_bot_turn(base_dir: Path, chat_id, my_bot: str) -> bool:
    """Claim one bot-to-bot turn in this chat. Allowed when bot-chat
    is on for the chat, or a one-off permission covers this bot — and
    the loop guard (fewer than BOTCHAT_MAX_TURNS turns since Ben's
    last message) still has room. A claimed turn increments the
    counter; a one-off permission is consumed by the claim. Returns
    False when this bot must stay silent."""
    def _fn(state):
        chat = _chat_state(state, chat_id)
        if int(chat.get("turns", 0)) >= BOTCHAT_MAX_TURNS:
            return False
        one_off = chat.get("one_off") or {}
        # A one-off permission older than ten minutes is stale (Ben
        # moved on long ago) — it no longer counts.
        if one_off and time.time() - float(one_off.get("at", 0) or 0) > 600:
            chat["one_off"] = None
            one_off = {}
        via_one_off = one_off.get("for") in (my_bot, "both")
        if not chat.get("on") and not via_one_off:
            return False
        chat["turns"] = int(chat.get("turns", 0)) + 1
        if via_one_off:
            chat["one_off"] = None
        return True
    return bool(_update_state(base_dir, _fn))


# --- bot-to-bot voice chat (per chat) --------------------------------------
# /voicechat on|off|status (6 Dec 2026, Ben: the bots would not stop
# talking to each other in voice). Per chat, persisted like botchat
# state; default ON (the bots speaking to each other is the current
# behaviour — the switch is the off-ramp, not the default). When off,
# a bot never responds to a peer turn in voice — it only ever
# responds to Ben; the peer audio is still transcribed into context.
# Independent of text botchat: the two switches do not touch each
# other. The loop guard stays the runaway backstop either way.

def voicechat_on(base_dir: Path, chat_id) -> bool:
    """True when bot-to-bot voice chat is on for this chat (default
    True when never set)."""
    return bool(get_chat_state(base_dir, chat_id).get("voicechat", True))


def set_voicechat(base_dir: Path, chat_id, on: bool) -> None:
    """Set bot-to-bot voice chat on/off for this chat, with no dedup
    claim — the caller decides who confirms. Used for a bare
    /voicechat command, which both bots apply; only the
    first-priority bot confirms."""
    def _fn(state):
        chat = _chat_state(state, chat_id)
        chat["voicechat"] = bool(on)
        chat["last_voicechat"] = {"action": "on" if on else "off",
                                  "by": None, "at": time.time()}
        return None
    _update_state(base_dir, _fn)


def claim_voicechat_control(base_dir: Path, chat_id, action: str,
                            by_bot: str,
                            window: float = CONTROL_DEDUP_SECONDS
                            ) -> bool:
    """Atomically set voicechat on/off for this chat and record who
    claimed the control — the voicechat mirror of claim_control.
    Returns False when the OTHER bot already claimed this same
    action within `window` seconds (the caller then stays silent)."""
    def _fn(state):
        chat = _chat_state(state, chat_id)
        last = chat.get("last_voicechat") or {}
        if (last.get("action") == action and last.get("by") not in (None, by_bot)
                and time.time() - float(last.get("at", 0) or 0) < window):
            return False
        chat["voicechat"] = (action == "on")
        chat["last_voicechat"] = {"action": action, "by": by_bot,
                                  "at": time.time()}
        return True
    return bool(_update_state(base_dir, _fn))


# --- auto-leave when alone in voice (per chat) ---------------------------
# /alone-timeout <seconds>|off|default|status (8 Dec 2026, Ben: Jarvis
# sat alone in the voice channel burning ConvAI minutes after everyone
# left). When no human is left in the voice channel (only one or both
# bots), the ConvAI watchdog leaves after this delay — default 30 s
# (Ben: "Can you make 30 seconds starting point?"), off means never.
# Stored seconds (clamped 5-600); 0 = off; None = unset = default.
# A human rejoining cancels the timer (the watchdog re-arms it only
# while the channel stays human-free).

ALONE_TIMEOUT_DEFAULT_SECONDS = 30
ALONE_TIMEOUT_MIN_SECONDS = 5
ALONE_TIMEOUT_MAX_SECONDS = 600


def _normalise_alone_timeout(raw) -> int | None:
    """Effective alone-timeout seconds for one chat: int seconds, or
    None when off. Unset (None) is the default; 0 is off; anything
    else is clamped to 5-600 s."""
    if raw is None:
        return ALONE_TIMEOUT_DEFAULT_SECONDS
    try:
        seconds = int(raw)
    except (TypeError, ValueError):
        return ALONE_TIMEOUT_DEFAULT_SECONDS
    if seconds <= 0:
        return None
    return max(ALONE_TIMEOUT_MIN_SECONDS,
               min(ALONE_TIMEOUT_MAX_SECONDS, seconds))


def alone_timeout_setting(base_dir: Path, chat_id) -> int | None:
    """This chat's auto-leave-when-alone delay in seconds, or None
    when off. Default 30 s when Ben never set one."""
    return _normalise_alone_timeout(
        get_chat_state(base_dir, chat_id).get("alone_timeout"))


def set_alone_timeout(base_dir: Path, chat_id,
                      seconds: int | None) -> int | None:
    """Set this chat's alone-timeout: seconds (clamped 5-600), 0 for
    off, None to clear back to the default. Returns the effective
    setting (seconds, or None when off)."""
    if seconds is None:
        stored = None
    else:
        try:
            seconds = int(seconds)
        except (TypeError, ValueError):
            stored = None
        else:
            stored = 0 if seconds <= 0 else max(
                ALONE_TIMEOUT_MIN_SECONDS,
                min(ALONE_TIMEOUT_MAX_SECONDS, seconds))

    def _fn(state):
        chat = _chat_state(state, chat_id)
        chat["alone_timeout"] = stored
        return None
    _update_state(base_dir, _fn)
    return _normalise_alone_timeout(stored)


# --- voice-reply mode (per chat) -----------------------------------------
# None (unset) is the smart default: voice notes get voice + text,
# typed messages get voice only when the smart voice trigger fires.
# An explicit mode overrides the default for every reply in the
# chat: "both" = voice + text, "voice" = voice only, "text" = text
# only (the smart trigger is suppressed).

def voicereply_setting(base_dir: Path, chat_id) -> str | None:
    """This chat's explicitly set voice-reply mode, or None when Ben
    never set one (smart default)."""
    mode = get_chat_state(base_dir, chat_id).get("voicereply")
    return mode if mode in VOICEREPLY_MODES else None


def voicereply_mode(base_dir: Path, chat_id) -> str:
    mode = voicereply_setting(base_dir, chat_id)
    return mode if mode is not None else VOICEREPLY_DEFAULT


def set_voicereply(base_dir: Path, chat_id, mode: str | None) -> None:
    """Set this chat's voice-reply mode; None clears it back to the
    smart default (/voicereply default)."""
    def _fn(state):
        chat = _chat_state(state, chat_id)
        chat["voicereply"] = mode if mode in VOICEREPLY_MODES else None
        return None
    _update_state(base_dir, _fn)


# --- subagents (per chat) ------------------------------------------------
# None (unset) is the default: fan-out ON, up to 3 sub-agents per
# message, up to depth 2. Off means always a single direct answer —
# never a fan-out confirmation question. Stored as {"on", "max",
# "depth"}; old state files backfill through _default_chat_state.

def _normalise_subagents(raw) -> dict:
    """The effective subagents setting for one chat: {"on", "max",
    "depth"}, clamped (max 1-9, depth 0-2), defaults when unset."""
    setting = {"on": True, "max": SUBAGENTS_DEFAULT_MAX,
               "depth": SUBAGENTS_DEFAULT_DEPTH}
    if not isinstance(raw, dict):
        return setting
    if isinstance(raw.get("on"), bool):
        setting["on"] = raw["on"]
    try:
        setting["max"] = max(1, min(SUBAGENTS_MAX_LIMIT,
                                    int(raw.get("max", SUBAGENTS_DEFAULT_MAX))))
    except (TypeError, ValueError):
        setting["max"] = SUBAGENTS_DEFAULT_MAX
    try:
        setting["depth"] = max(0, min(SUBAGENTS_DEPTH_LIMIT,
                                      int(raw.get("depth", SUBAGENTS_DEFAULT_DEPTH))))
    except (TypeError, ValueError):
        setting["depth"] = SUBAGENTS_DEFAULT_DEPTH
    return setting


def subagents_setting(base_dir: Path, chat_id) -> dict:
    """This chat's subagents setting: {"on", "max", "depth"} (clamped,
    defaults when Ben never set one)."""
    return _normalise_subagents(get_chat_state(base_dir, chat_id).get("subagents"))


def set_subagents(base_dir: Path, chat_id, on: bool | None = None,
                  max_parts: int | None = None,
                  depth: int | None = None) -> dict:
    """Merge a subagents change for this chat (None = leave unchanged)
    and return the new effective setting. max clamps to 1-9, depth to
    0-2. Turning off keeps the max/depth values, so re-enabling
    restores them."""
    def _fn(state):
        chat = _chat_state(state, chat_id)
        setting = _normalise_subagents(chat.get("subagents"))
        if on is not None:
            setting["on"] = bool(on)
        if max_parts is not None:
            try:
                setting["max"] = max(1, min(SUBAGENTS_MAX_LIMIT, int(max_parts)))
            except (TypeError, ValueError):
                pass
        if depth is not None:
            try:
                setting["depth"] = max(0, min(SUBAGENTS_DEPTH_LIMIT, int(depth)))
            except (TypeError, ValueError):
                pass
        chat["subagents"] = setting
        return setting
    return _update_state(base_dir, _fn)


# --- priority (per chat) ---------------------------------------------------
# /priority jarvis|otherbot|both|status. Only the first-priority bot
# answers a general (neither-named) message or a bare command in the
# chat; named messages, DMs, and explicit "both of you" are unchanged.
# Settings commands are different: both bots APPLY a bare settings
# command (so their per-chat settings stay in sync) but only the
# first-priority bot sends the confirmation reply — see
# should_confirm_settings.

def _normalise_priority(raw) -> str:
    """The effective priority for one chat: "jarvis" (default),
    "otherbot", or "both"."""
    if raw in PRIORITY_BOTS:
        return raw
    return PRIORITY_DEFAULT


def priority_setting(base_dir: Path, chat_id) -> str:
    """This chat's priority: "jarvis" | "otherbot" | "both"
    (default "jarvis" when Ben never set one)."""
    return _normalise_priority(get_chat_state(base_dir, chat_id).get("priority"))


def set_priority(base_dir: Path, chat_id, value) -> str:
    """Set this chat's priority (unknown values are ignored) and
    return the new effective setting."""
    def _fn(state):
        chat = _chat_state(state, chat_id)
        if value in PRIORITY_BOTS:
            chat["priority"] = value
        return _normalise_priority(chat.get("priority"))
    return _update_state(base_dir, _fn)


def _prune_claims(chat: dict, now: float) -> dict:
    """This chat's claims dict, with entries older than the prune
    window dropped. Claims are {message_id: {"bot", "at"}}."""
    claims = chat.get("claims")
    if not isinstance(claims, dict):
        claims = {}
        chat["claims"] = claims
        return claims
    stale = [k for k, v in claims.items()
             if not isinstance(v, dict)
             or now - float(v.get("at", 0) or 0) > PRIORITY_CLAIM_PRUNE_SECONDS]
    for key in stale:
        del claims[key]
    return claims


def claim_reply(base_dir: Path, chat_id, message_id, bot_name: str) -> None:
    """Record that this bot is answering message_id in this chat.
    Called BEFORE the LLM call, so the other bot sees a live claim
    and holds its reply. The write is logged (INFO) so a missing
    claim is diagnosable from the logs alone: if the other bot ever
    falls back on no-claim while this bot answered, the claim line
    shows whether the write happened at all."""
    def _fn(state):
        chat = _chat_state(state, chat_id)
        claims = _prune_claims(chat, time.time())
        claims[str(message_id)] = {"bot": bot_name, "at": time.time()}
        return None
    _update_state(base_dir, _fn)
    log.info("Priority claim: %s claims message %s in chat %s",
             bot_name, message_id, chat_id)


def _claim_entry(base_dir: Path, chat_id, message_id) -> dict | None:
    """The recorded claim for message_id, or None. A peek — it does
    not prune or expire anything."""
    chat = get_chat_state(base_dir, chat_id)
    claims = chat.get("claims")
    if not isinstance(claims, dict):
        return None
    entry = claims.get(str(message_id))
    return entry if isinstance(entry, dict) else None


def priority_gate(base_dir: Path, chat_id, message_id,
                  my_bot_name: str, since_ts: float | None = None) -> str:
    """Decide whether this bot answers a general (neither-named)
    message. Returns "answer", "silent", or "no_claim":
    - priority "both" -> "answer" (both bots answer, as before);
    - priority is this bot -> write a claim, "answer";
    - priority is the other bot: a live claim from it -> "silent";
      a stale claim -> "answer" only if it has not replied in the
      group context since the claim (a reply there means it did
      answer, so stay silent even though the claim is stale);
      no claim at all -> "silent" if the other bot already replied
      in the group context at or after `since_ts` (its claim never
      landed, but its reply did — 6 Dec 2026 bare-/help incident),
      else "no_claim" (the caller waits briefly for the first bot's
      claim to appear, then answers as fallback). `since_ts` is the
      receipt time of Ben's message (no tolerance: a reply to THIS
      message always lands after receipt)."""
    setting = priority_setting(base_dir, chat_id)
    if setting == "both":
        return "answer"
    if setting == my_bot_name:
        claim_reply(base_dir, chat_id, message_id, my_bot_name)
        return "answer"
    entry = _claim_entry(base_dir, chat_id, message_id)
    if entry is None:
        if since_ts is not None:
            for peer in read_peer_messages(base_dir, chat_id, my_bot_name):
                if float(peer.get("ts", 0) or 0) >= since_ts:
                    return "silent"
        return "no_claim"
    at = float(entry.get("at", 0) or 0)
    if time.time() - at > PRIORITY_CLAIM_TIMEOUT_SECONDS:
        for peer in read_peer_messages(base_dir, chat_id, my_bot_name):
            if peer.get("ts", 0) >= at:
                return "silent"
        return "answer"
    return "silent"


def should_confirm_settings(base_dir: Path, chat_id,
                            my_bot_name: str) -> bool:
    """Whether this bot sends the confirmation reply for a bare
    settings command in this chat. Both bots apply the setting; only
    the first-priority bot confirms (with priority "both", both
    confirm, as before)."""
    setting = priority_setting(base_dir, chat_id)
    return setting == "both" or setting == my_bot_name


# --- pending media (per chat) ------------------------------------------
# When the bot asks Ben for a prompt (a bare /image, /video, or media
# request with no prompt subject), the open request is remembered
# here: {"kind": "image"|"video"|"both", "by": bot_name, "at": ts}.
# Ben's next message is the prompt ("whatever you want" / "random"
# means the bot invents one). Only the bot that asked takes it — the
# other bot leaves it alone. Expires after an hour.
PENDING_MEDIA_TTL_SECONDS = 3600


def set_pending_media(base_dir: Path, chat_id, kind: str, by: str) -> None:
    """Remember an open media request for this chat (the bot asked
    Ben for a prompt). `kind` is "image", "video" or "both"."""
    if kind not in ("image", "video", "both"):
        return

    def _fn(state):
        chat = _chat_state(state, chat_id)
        chat["pending_media"] = {"kind": kind, "by": by,
                                 "at": time.time()}
        return None
    _update_state(base_dir, _fn)


def pending_media(base_dir: Path, chat_id) -> dict | None:
    """The open media request for this chat, or None (none, or
    expired). A peek — it does not clear the entry."""
    entry = get_chat_state(base_dir, chat_id).get("pending_media")
    if not isinstance(entry, dict):
        return None
    if entry.get("kind") not in ("image", "video", "both"):
        return None
    at = entry.get("at") or 0
    if time.time() - float(at) > PENDING_MEDIA_TTL_SECONDS:
        return None
    return entry


def clear_pending_media(base_dir: Path, chat_id) -> None:
    """Drop this chat's open media request (answered or cancelled)."""

    def _fn(state):
        chat = _chat_state(state, chat_id)
        chat["pending_media"] = None
        return None
    _update_state(base_dir, _fn)


# --- greetings / welcome-back (per bot) -----------------------------------

def greetings_on(base_dir: Path) -> bool:
    state = _load_state(base_dir)
    return bool(state.get("bot", {}).get("greetings", False))


def set_greetings(base_dir: Path, on: bool) -> None:
    def _fn(state):
        state.setdefault("bot", {"greetings": False, "last_ben_ts": 0.0})
        state["bot"]["greetings"] = bool(on)
        return None
    _update_state(base_dir, _fn)


def note_ben_activity(base_dir: Path) -> None:
    """Ben messaged this bot (any chat): remember when, for the
    welcome-back gap. Called from the relay path, which every
    accepted Ben message passes through."""
    def _fn(state):
        state.setdefault("bot", {"greetings": False, "last_ben_ts": 0.0})
        state["bot"]["last_ben_ts"] = time.time()
        return None
    _update_state(base_dir, _fn)


def seconds_since_ben(base_dir: Path) -> float | None:
    state = _load_state(base_dir)
    last = float(state.get("bot", {}).get("last_ben_ts", 0.0) or 0.0)
    if last <= 0:
        return None
    return max(0.0, time.time() - last)


def should_welcome_back(base_dir: Path,
                        gap_seconds: float = WELCOME_BACK_GAP_SECONDS
                        ) -> bool:
    """True when greetings are on for this bot and Ben's last message
    to it was at least `gap_seconds` ago (or never — a first message
    after a long silence also counts, but a bot that has never heard
    from Ben has no gap to measure, so that is False)."""
    if not greetings_on(base_dir):
        return False
    gap = seconds_since_ben(base_dir)
    return gap is not None and gap >= gap_seconds


# --- command parsing -------------------------------------------------------
# /botchat on|off|status, /voicereply voice|text|both|default|status,
# /greetings on|off|status, /subagents on|off|max <n>|depth <n>|status,
# /priority jarvis|otherbot|both|status.
# A @username suffix on the command must already be stripped by the
# caller.

def _parse_command(text: str, command: str, verbs: tuple[str, ...]
                   ) -> tuple[str, str]:
    stripped = (text or "").strip()
    if not stripped.lower().startswith("/" + command):
        return ("not-a-command", stripped)
    rest = stripped[len(command) + 1:].strip()
    if not rest:
        return ("show", "")
    parts = rest.split(None, 1)
    verb = parts[0].lower()
    if verb in verbs:
        return (verb, parts[1].strip() if len(parts) > 1 else "")
    return ("unknown", verb)


def parse_botchat_command(text: str) -> tuple[str, str]:
    """("show", "") — bare /botchat; ("on"/"off"/"status", "");
    ("unknown", verb) — anything else."""
    return _parse_command(text, "botchat", ("on", "off", "status"))


def parse_voicechat_command(text: str) -> tuple[str, str]:
    """("show", "") — bare /voicechat; ("on"/"off"/"status", "");
    ("unknown", verb) — anything else."""
    return _parse_command(text, "voicechat", ("on", "off", "status"))


def parse_alone_timeout_command(text: str) -> tuple[str, str]:
    """("show", "") — bare /alone-timeout; ("status"/"off"/"default",
    ""); ("seconds", "<n>") — a plain number of seconds, with an
    optional s/sec/seconds suffix; ("unknown", verb) — anything
    else. A @username suffix on the command must already be
    stripped by the caller."""
    stripped = (text or "").strip()
    if not stripped.lower().startswith("/alone-timeout"):
        return ("not-a-command", stripped)
    rest = stripped[len("/alone-timeout"):].strip()
    if not rest:
        return ("show", "")
    parts = rest.split(None, 1)
    verb = parts[0].lower()
    if verb in ("off", "status", "default"):
        return (verb, "")
    match = re.fullmatch(r"(\d+)\s*(?:s|sec|seconds?)?", verb)
    if match:
        return ("seconds", match.group(1))
    return ("unknown", verb)


def parse_voicereply_command(text: str) -> tuple[str, str]:
    """("show", "") — bare /voicereply; ("voice"/"text"/"both"/
    "default"/"status", ""); ("unknown", verb) — anything else.
    "default" clears the explicit mode back to the smart default."""
    return _parse_command(text, "voicereply",
                          ("voice", "text", "both", "default", "status"))


def parse_greetings_command(text: str) -> tuple[str, str]:
    """("show", "") — bare /greetings; ("on"/"off"/"status", "");
    ("unknown", verb) — anything else."""
    return _parse_command(text, "greetings", ("on", "off", "status"))


def parse_subagents_command(text: str) -> tuple[str, str]:
    """("show", "") — bare /subagents; ("on"/"off"/"status", "");
    ("max"/"depth", "<n>") — the number is the rest, clamped by the
    setter (max 1-9, depth 0-2); ("unknown", verb) — anything else."""
    return _parse_command(text, "subagents",
                          ("on", "off", "status", "max", "depth"))


def parse_priority_command(text: str) -> tuple[str, str]:
    """("show", "") — bare /priority; ("jarvis"/"otherbot"/"both"/
    "status", ""); ("unknown", verb) — anything else."""
    return _parse_command(text, "priority",
                          ("jarvis", "otherbot", "both", "status"))


# --- plain-word triggers ----------------------------------------------------
# Whole-phrase matches (like addressing.contains_bot_name). Off phrases
# are checked FIRST: "don't talk to each other" contains the on phrase
# "talk to each other", so the order matters.

_BOTCHAT_ON_PHRASES = (
    "talk to each other",
    "you two can talk",
    "chat amongst yourselves",
    "discuss it together",
)
_BOTCHAT_OFF_PHRASES = (
    "don't talk to each other",
    "stop talking to each other",
    "only talk to me",
    "don't chat amongst yourselves",
)


def _contains_phrase(text: str, phrase: str) -> bool:
    if not text:
        return False
    return bool(re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)",
                          text, re.IGNORECASE))


def detect_botchat_off(text: str) -> bool:
    """True if `text` tells the bots to stop talking to each other."""
    return any(_contains_phrase(text, p) for p in _BOTCHAT_OFF_PHRASES)


def detect_botchat_on(text: str) -> bool:
    """True if `text` tells the bots they may talk to each other.
    Check detect_botchat_off first — off phrases contain on phrases."""
    return any(_contains_phrase(text, p) for p in _BOTCHAT_ON_PHRASES)


# Plain-word stop phrases for voice chat (6 Dec 2026): typed, not
# spoken — "stop talking to each other" / "you two stop" turns
# bot-to-bot VOICE chat off for the chat when a voice session is
# live. Note "stop talking to each other" and "don't talk to each
# other" are also bot-chat-off phrases (see _BOTCHAT_OFF_PHRASES):
# the caller checks voicechat first when a session is live, and the
# bot-chat meaning applies when none is.
_VOICECHAT_OFF_PHRASES = (
    "stop talking to each other",
    "don't talk to each other",
    "do not talk to each other",
    "you two stop",
    "stop chatting to each other",
)


def detect_voicechat_off(text: str) -> bool:
    """True if `text` tells the bots to stop talking to each other
    in voice."""
    return any(_contains_phrase(text, p) for p in _VOICECHAT_OFF_PHRASES)


# --- "ask the other bot" (one-off) -------------------------------------------
# Ben: "<this bot>, ask <other bot> what he thinks" — an instruction to
# ASK the other bot, not a question this bot should answer from
# context. "What does <other bot> think?" (no "ask") is different:
# this bot answers it from the shared group context instead. The
# patterns are built from the other bot's names at call time, so no
# bot names are hardcoded here (the same file ships in both bots'
# repos, and the Discord repos must not name the other bot).

_THINKS_RE = re.compile(
    r"^(what (?:he|she|you|they) thinks?)\s*", re.IGNORECASE)


def _ask_patterns(other_names):
    """The "ask the other bot" patterns for one bot's names."""
    names = sorted((n for n in (other_names or []) if n),
                   key=len, reverse=True)
    if not names:
        return ()
    alt = "|".join(re.escape(n) for n in names)
    return (
        re.compile(r"\bask\s+(?P<other>" + alt + r")\b", re.IGNORECASE),
        re.compile(r"\bget\s+(?P<other>" + alt + r")['\u2019]s\s+"
                   r"(take|opinion|thoughts)\b", re.IGNORECASE),
        re.compile(r"\bcheck with\s+(?P<other>" + alt + r")\b",
                   re.IGNORECASE),
    )


def detect_ask_other(text: str, other_names) -> dict | None:
    """{"other": bot name, "question": the question to pass on} when
    Ben's message asks this bot to ask the other bot something, else
    None. `other_names` are the other bot's addressing names. The
    matched name is normalised to the single-word bot name (a
    two-word name becomes one word)."""
    if not text:
        return None
    for pattern in _ask_patterns(other_names):
        match = pattern.search(text)
        if match is None:
            continue
        other = match.group("other").lower().replace(" ", "")
        remainder = text[match.end():].strip(" ,")
        return {"other": other, "question": _ask_question(remainder)}
    return None


def _ask_question(remainder: str) -> str:
    """Turn the text after "ask <other>" into a question for the other
    bot: "what he thinks about X" -> "what do you think about X?";
    "to review my code" -> "could you review my code?"; empty ->
    "what do you think?"."""
    q = (remainder or "").strip().strip(",")
    m = re.match(r"what (?:he|she|you|they) thinks?"
                 r"(?:\s+about\s+(.+))?$", q,
                 re.IGNORECASE | re.DOTALL)
    if m:
        topic = (m.group(1) or "").strip().rstrip("?.!")
        q = ("what do you think about " + topic) if topic \
            else "what do you think"
    else:
        q = _THINKS_RE.sub("", q).strip()
        if q.lower().startswith("to "):
            q = "could you " + q[3:].strip()
    if not q:
        q = "what do you think"
    elif not q.endswith(("?", ".", "!")):
        q += "?"
    return q


def format_ask_message(other_display: str, question: str) -> str:
    """The message this bot posts to the group for the other bot."""
    return f"{other_display}, Ben asked me to ask you: {question}"


# --- status texts (neutral; bots add their own voice when confirming) -----

def botchat_status_text(on: bool, turns: int) -> str:
    if on:
        return ("Bot chat is ON for this chat — we can talk to each other "
                f"here (up to {BOTCHAT_MAX_TURNS} turns between your "
                "messages).")
    return ("Bot chat is OFF for this chat — we only talk to you, not to "
            "each other.")


def voicechat_status_text(on: bool) -> str:
    """The /voicechat status line."""
    if on:
        return ("Voice chat is ON for this chat — in voice we can talk "
                "to each other as well as to you.")
    return ("Voice chat is OFF for this chat — in voice we only talk "
            "to you, not to each other.")


def alone_timeout_status_text(setting: int | None) -> str:
    """The /alone-timeout status line. `setting` is
    alone_timeout_setting()'s seconds, or None when off."""
    if setting is None:
        return ("Auto-leave when alone is OFF for this chat — I'll stay "
                "in the voice channel even when no human is left in it.")
    return (f"Auto-leave when alone is ON for this chat — when no human "
            f"is left in the voice channel, I'll leave after {setting} "
            f"seconds.")


def voicereply_status_text(mode: str | None) -> str:
    """The /voicereply status line. `mode` is the explicit setting
    (None = smart default)."""
    if mode == "voice":
        return "Voice replies here are voice only (no text)."
    if mode == "text":
        return "Voice replies here are text only (no voice note)."
    if mode == "both":
        return "Voice replies here are voice and text."
    return ("Voice replies here are on the smart default — voice notes "
            "get voice and text; typed messages get voice only when "
            "you ask to hear it.")


def greetings_status_text(on: bool) -> str:
    if on:
        return ("Greetings are ON — I'll greet you when you come online "
                "or start a game, and say welcome back after a long gap.")
    return ("Greetings are OFF — no presence greetings and no "
            "welcome-back lines.")


def subagents_status_text(setting: dict) -> str:
    """The /subagents status line. `setting` is subagents_setting()'s
    {"on", "max", "depth"} dict."""
    if not setting.get("on", True):
        return ("Subagents are OFF for this chat — I always answer "
                "directly.")
    return (f"Subagents are ON for this chat — up to {setting['max']} "
            f"per message, up to depth {setting['depth']}.")


def priority_status_text(setting: str) -> str:
    """The /priority status line. `setting` is priority_setting()'s
    "jarvis" | "otherbot" | "both"."""
    if setting == "otherbot":
        return ("Priority is OtherBot — OtherBot answers general "
                "messages first in this chat; Jarvis steps in if "
                "OtherBot doesn't reply within 15 seconds.")
    if setting == "both":
        return ("Priority is both — we both answer general messages "
                "in this chat.")
    return ("Priority is Jarvis — Jarvis answers general messages "
            "first in this chat; OtherBot steps in if Jarvis doesn't "
            "reply within 15 seconds.")
