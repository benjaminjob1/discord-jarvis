#!/usr/bin/env python3
"""Presence + server-members features (phase 3) for the Discord bots.

Two privileged gateway intents, both enabled in the Developer Portal AND
in code (``discord.Intents`` with ``presences=True, members=True`` in
``bot.BridgeBot``):

  Server Members intent — answer Ben's questions about the server from
  REAL guild data: "how many people are on the server", "who's online",
  "is Gareth online", "what is Gareth playing". Answers are built
  deterministically from ``guild.members`` (no Gemini guessing), so the
  counts and names are exact.

  Presence intent — notice when Ben comes online or starts a game and
  say something about it. Ben only, never other members unprompted, and
  rate-limited (once per hour per game) so it never spams. Greetings go
  to Ben by DM, and are logged in the inbox like any other exchange.

Everything here is pure/testable except ``get_members`` (cache-or-fetch).
No network calls in this module besides that one guild fetch fallback.
"""

from __future__ import annotations

import re
import time

# One greeting per hour per activity — a game session never gets greeted
# twice, and coming online never greets more than hourly.
GREET_COOLDOWN_SECONDS = 3600
# Cap on names listed in one answer, so a big server never floods chat.
MAX_NAMES_LISTED = 20

# ---------------------------------------------------------------- activities

def game_description(member) -> str | None:
    """The member's REAL game as a short description ("playing X"), or
    None when they are not playing a game.

    Only a Game activity, or a generic Activity whose type is playing,
    counts — and never an activity named "Custom Status" (Discord
    reports Ben's custom status as an activity literally named that,
    and the greeter used to greet him about it as if it were a game).
    Listening, watching, streaming and competing are not games, and
    neither is a custom status, however it arrives. Duck-typed like
    describe_activity, so test fakes work too."""
    activities = list(getattr(member, "activities", None) or [])
    if not activities and getattr(member, "activity", None) is not None:
        activities = [member.activity]
    for act in activities:
        name = (getattr(act, "name", "") or "").strip()
        if not name or name.lower() == "custom status":
            continue
        kind = type(act).__name__
        if kind == "Game":
            return f"playing {name}"
        if kind in ("Spotify", "Streaming", "CustomActivity"):
            continue
        act_type = str(getattr(act, "type", "") or "").lower()
        if "playing" in act_type:
            return f"playing {name}"
    return None


def describe_activity(member) -> str | None:
    """Short plain-English description of what a member is doing, or None.

    Duck-typed so it works with real discord.py activity objects and with
    test fakes: Spotify ("listening to X by Y"), Game ("playing X"),
    Streaming ("streaming X"), CustomActivity (its state text), generic
    Activity (mapped from its type).
    """
    activities = list(getattr(member, "activities", None) or [])
    if not activities and getattr(member, "activity", None) is not None:
        activities = [member.activity]
    for act in activities:
        kind = type(act).__name__
        if kind == "Spotify" or (hasattr(act, "title") and hasattr(act, "artist")):
            title = getattr(act, "title", "") or ""
            artist = getattr(act, "artist", "") or ""
            if title:
                return f"listening to {title}" + (f" by {artist}" if artist else "")
            continue
        if kind == "CustomActivity":
            state = getattr(act, "state", "") or getattr(act, "name", "") or ""
            if state:
                return state
            continue
        name = getattr(act, "name", "") or ""
        if kind == "Game":
            return f"playing {name}" if name else "playing a game"
        if kind == "Streaming":
            return f"streaming {name}" if name else "streaming"
        # Generic discord.Activity: map its type.
        act_type = str(getattr(act, "type", "") or "").lower()
        if "playing" in act_type:
            return f"playing {name}" if name else "playing a game"
        if "listening" in act_type:
            return f"listening to {name}" if name else "listening to something"
        if "watching" in act_type:
            return f"watching {name}" if name else "watching something"
        if "competing" in act_type:
            return f"competing in {name}" if name else "competing"
        if name:
            return name
    return None


def _status_of(member) -> str:
    """Member status as a plain word: online / idle / dnd / offline."""
    return str(getattr(member, "status", "offline") or "offline").lower()


def _display_name(member) -> str:
    return getattr(member, "display_name", None) or getattr(member, "name", "?") or "?"


def _is_bot(member) -> bool:
    return bool(getattr(member, "bot", False))


# ---------------------------------------------------------------- snapshots

def member_snapshot(members: list, guild_name: str = "") -> dict:
    """Summarise a guild's members for question answering.

    Returns counts plus per-status name lists. Each online/idle/dnd name
    carries its activity where known, e.g. "Ben (playing Green Hell VR)".
    "humans_online" is the humans who are not offline (for the short
    "who is on" summary); "in_voice" is who is in a voice channel,
    e.g. "Ben (in General)"; "bots_online" counts non-offline bots.
    """
    snap = {
        "guild_name": guild_name,
        "total": 0, "humans": 0, "bots": 0,
        "online": [], "idle": [], "dnd": [], "offline": [],
        "online_count": 0, "humans_online": [], "in_voice": [],
        "bots_online": 0,
    }
    for m in members:
        snap["total"] += 1
        if _is_bot(m):
            snap["bots"] += 1
        else:
            snap["humans"] += 1
        status = _status_of(m)
        label = _display_name(m)
        activity = describe_activity(m)
        if activity:
            label = f"{label} ({activity})"
        if status in ("online", "idle", "dnd"):
            # "Online right now" counts people, not bots.
            if not _is_bot(m):
                snap["online_count"] += 1
                snap["humans_online"].append(label)
            else:
                snap["bots_online"] += 1
            snap[status].append(label)
        else:
            snap["offline"].append(label)
        voice = getattr(m, "voice", None)
        channel = getattr(voice, "channel", None) if voice else None
        channel_name = getattr(channel, "name", None) if channel else None
        if channel_name:
            snap["in_voice"].append(f"{_display_name(m)} (in {channel_name})")
    return snap


def _short_list(names: list[str], cap: int = MAX_NAMES_LISTED) -> str:
    if not names:
        return "—"
    shown = names[:cap]
    extra = len(names) - len(shown)
    text = ", ".join(shown)
    if extra:
        text += f", and {extra} more"
    return text


def _find_member(members: list, query: str):
    """Find members by name: exact display-name match first, then
    case-insensitive substring on display name / username. Returns a
    list (possibly empty)."""
    q = (query or "").strip().lower()
    if not q:
        return []
    exact = [m for m in members if _display_name(m).lower() == q
             or (getattr(m, "name", "") or "").lower() == q]
    if exact:
        return exact
    return [m for m in members
            if q in _display_name(m).lower()
            or q in (getattr(m, "name", "") or "").lower()]


# ---------------------------------------------------------------- questions

# (kind, name-group) — checked in order; "who's online" must come before
# the "is X online" pattern, or "anyone" would be read as a name.
_QUESTION_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("count", re.compile(
        r"how many (people|members|users|folks)|"
        r"how many .* (on|in) (the )?server|"
        r"member count|server (member )?count|how big is (the )?server",
        re.IGNORECASE)),
    ("who_online", re.compile(
        r"who'?s (online|on|here|in the server)|"
        r"who is (online|on|here|in the server)|"
        r"any(one|body) (online|on|here)|"
        r"who'?s (on|in) the server|who is (on|in) the server",
        re.IGNORECASE)),
    ("what_playing", re.compile(
        r"what(?:'s| is) (.+?) playing|"
        r"what game is (.+?) playing|"
        r"what(?:'s| is) (.+?) doing",
        re.IGNORECASE)),
    ("is_online", re.compile(
        r"is (.+?) (online|on|here)\b",
        re.IGNORECASE)),
    ("list_members", re.compile(
        r"(list|show)( me)? (the )?(server )?members|"
        r"(list|show) (everyone|everybody|all|all members|all the members)\b|"
        r"who'?s in the server|who is in the server",
        re.IGNORECASE)),
]


def detect_server_question(text: str) -> tuple[str, str | None] | None:
    """Detect a server/presence question. Returns (kind, name) or None.

    kind is one of count / who_online / what_playing / is_online /
    list_members. name is the person asked about (what_playing,
    is_online), or None. "me"/"i"/"am i" resolves to the asker (Ben),
    handled by the caller passing ben's member record.
    """
    low = (text or "").strip().lower()
    if not low:
        return None
    # "Am I online / what game am I on" — the asker means themself (Ben).
    # is_online is checked first: a combined question ("am I online and
    # what game am I on") routes to is_online, whose answer already
    # appends the activity, so Ben gets both facts. "i am online"
    # covers "do you know if I am online"; "what game ... on" covers
    # "what game am I on" / "what game is X on" (no "playing" needed).
    if re.search(r"(?<!what game )\b(i am|am i) (online|on|here)\b", low):
        return ("is_online", "am i")
    game_match = re.search(
        r"\bwhat game (?:am i|is (.+?)) (?:on|playing)\b", low)
    if game_match:
        name = game_match.group(1)
        if name is None:
            return ("what_playing", "am i")
        return ("what_playing", name.strip().strip("?.,!"))
    if re.search(r"\bwhat am i (playing|doing)\b", low):
        return ("what_playing", "am i")
    for kind, pattern in _QUESTION_PATTERNS:
        match = pattern.search(low)
        if not match:
            continue
        if kind in ("what_playing", "is_online"):
            name = next((g for g in match.groups() if g), None)
            if name:
                name = name.strip().strip("?.,!")
            return kind, name or None
        return kind, None
    return None


def answer_server_question(members: list, guild_name: str, text: str,
                           ben_display_name: str = "Ben",
                           author_member=None) -> str | None:
    """Deterministic answer to a server/presence question from real member
    data, or None if `text` is not such a question. Never raises: on any
    surprise, returns None so the caller falls through to the normal
    Gemini/relay path. `author_member` is the message author's own
    member record: a question about themself ("am I online") is
    answered from it directly, never by searching the name "Ben" across
    the guild (6 Dec 2026: that search matched a bot and two other
    names and asked "which one?")."""
    try:
        detected = detect_server_question(text)
        if detected is None:
            return None
        kind, name = detected
        snap = member_snapshot(members, guild_name)
        server = guild_name or "the server"

        if kind == "count":
            return (
                f"There are {snap['total']} people on {server} — "
                f"{snap['humans']} humans and {snap['bots']} bot"
                f"{'s' if snap['bots'] != 1 else ''}. "
                f"{snap['online_count']} online right now."
            )

        if kind == "who_online":
            # Short smart summary by default: how many humans are
            # online, who is in voice, and the bots as a count — never
            # a wall of names, and never the offline list. The full
            # list is only for an explicit "list everyone".
            humans = snap["humans_online"]
            if not humans:
                return f"Nobody is online on {server} right now."
            parts = [f"{snap['online_count']} online on {server}: "
                     f"{_short_list(humans, cap=10)}."]
            if snap["in_voice"]:
                parts.append(f"In voice: {_short_list(snap['in_voice'], cap=10)}.")
            if snap["bots_online"]:
                parts.append(f"Plus {snap['bots_online']} bot"
                             f"{'s' if snap['bots_online'] != 1 else ''} online.")
            parts.append("Say 'list everyone' for the full list.")
            return " ".join(parts)

        if kind == "list_members":
            all_names = (snap["online"] + snap["idle"] + snap["dnd"]
                         + snap["offline"])
            return f"Members of {server} ({snap['total']}): {_short_list(all_names)}."

        # Person-specific kinds need a member lookup — except a question
        # about the asker themself, which uses the author's own member
        # record directly, never a name search (6 Dec 2026: searching
        # "Ben" matched a bot and two other names and asked "which
        # one?").
        member = None
        if name and name.lower() in ("me", "i", "am i", "myself"):
            # Use the author's own record only when it actually
            # carries member data (a name and a status); a bare author
            # object (no display name / no status) falls back to the
            # name search, which finds the real member record.
            if (author_member is not None
                    and _display_name(author_member) != "?"
                    and hasattr(author_member, "status")):
                member = author_member
            else:
                name = ben_display_name
        if member is None:
            if not name:
                return None
            found = _find_member(members, name)
            if not found:
                return f"I don't see anyone called {name} on {server}."
            if len(found) > 1:
                names = ", ".join(_display_name(m) for m in found[:5])
                return f"More than one match for {name}: {names} — which one?"
            member = found[0]
        label = _display_name(member)
        status = _status_of(member)
        activity = describe_activity(member)
        if kind == "is_online":
            if status == "offline":
                return f"{label} is offline right now."
            if activity:
                return f"{label} is {status}, {activity}."
            return f"{label} is {status}."
        if kind == "what_playing":
            if status == "offline":
                return f"{label} is offline, so not playing anything."
            if activity:
                return f"{label} is {activity}."
            return f"{label} isn't playing anything right now."
        return None
    except Exception:  # noqa: BLE001 - fall through to the normal reply path
        return None


async def get_members(guild) -> list:
    """Guild members from the cache when populated, else fetched via the
    API (needs the Server Members intent; without it the cache stays
    empty and the fetch returns what the API allows)."""
    cached = list(getattr(guild, "members", None) or [])
    if cached:
        return cached
    try:
        return [m async for m in guild.fetch_members(limit=None)]
    except Exception:  # noqa: BLE001 - empty list means "no data", not a crash
        return cached


# ---------------------------------------------------------------- greetings

_GREET_LINES = {
    "otherbot": {
        "online": "Hey, you're back online! What are we getting into today?",
        "game": "Oh nice — {activity}! Want me to look anything up about it, or just enjoy?",
    },
    "jarvis": {
        "online": "Good to see you back online, sir.",
        "game": "I see you've started {activity}, sir. Shall I keep things ready in the meantime?",
    },
}


# A game greeting that would fire within this long of an "online"
# greeting is the same arrival, not a new event: Discord sends the
# status change and the activity change as separate presence updates,
# so coming online with a game already active used to greet twice
# (once "online", once for the game). Suppress the second one.
SUPPRESS_GAME_AFTER_ONLINE_SECONDS = 120


class PresenceGreeter:
    """Decides when a presence change deserves a greeting. Ben only, and
    at most once per cooldown window per activity, so a game session is
    greeted once and coming online is greeted at most hourly. Only a
    REAL game is ever greeted (see game_description): a custom status
    or a listening/watching/streaming/competing activity never is, and
    coming online with a game active gets ONE greeting, not two."""

    def __init__(self, cooldown_seconds: int = GREET_COOLDOWN_SECONDS) -> None:
        self.cooldown_seconds = cooldown_seconds
        self._last_greeted: dict[str, float] = {}
        self._last_online_at: float | None = None

    def _due(self, key: str, now: float) -> bool:
        last = self._last_greeted.get(key)
        return last is None or (now - last) >= self.cooldown_seconds

    def check(self, before, after, ben_id: str,
              now: float | None = None) -> tuple[str, str | None] | None:
        """Return ("online", None) or ("game", activity) when a greeting
        is due for this presence change, else None. `before`/`after` are
        discord.Member objects (before may be None on first sight)."""
        if now is None:
            now = time.monotonic()
        if str(getattr(after, "id", "")) != str(ben_id):
            return None
        before_status = _status_of(before) if before is not None else "offline"
        after_status = _status_of(after)
        # Coming back online (from offline) — greet once per cooldown.
        if before_status == "offline" and after_status != "offline":
            key = f"{ben_id}:online"
            if self._due(key, now):
                self._last_greeted[key] = now
                self._last_online_at = now
                return ("online", None)
            return None
        # New game while already online — greet once per game. Any
        # other activity (custom status, listening, watching,
        # streaming, competing) never greets, and a game that starts
        # within moments of coming online is the same arrival as
        # the online greeting, so it stays silent too.
        before_game = game_description(before) if before is not None else None
        after_game = game_description(after)
        if after_game and after_game != before_game:
            if (self._last_online_at is not None
                    and now - self._last_online_at
                    < SUPPRESS_GAME_AFTER_ONLINE_SECONDS):
                return None
            key = f"{ben_id}:activity:{after_game}"
            if self._due(key, now):
                self._last_greeted[key] = now
                return ("game", after_game)
        return None

    @staticmethod
    def greet_line(bot_name: str, kind: str, activity: str | None) -> str:
        """In-character greeting for a due presence event."""
        lines = _GREET_LINES.get(bot_name, _GREET_LINES["otherbot"])
        template = lines.get(kind, lines["online"])
        return template.format(activity=activity or "")
