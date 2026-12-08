#!/usr/bin/env python3
"""Addressing rules shared by the bridge bots (Telegram and Discord).

Pure functions, no I/O: group/server gating helpers and "tell Muse"
forwarding detection. The caller passes its own bot's names — this
module never names a bot itself, so the same file is used by every bot.

Group rule (6 Dec 2026): in a group or server channel a bot replies
only when the message is addressed to IT specifically — by name, by
@mention, or as a reply to one of its own messages. A message naming
the other bot, or neither bot, gets silence. Exception: a message
addressed to BOTH bots ("both of you", "you two", "you guys", "you
all", "you both", "both bots", "you bots", a leading "bots" vocative
— "Hey bots" — or a leading "both" vocative — "hey both", or naming
both bots) is addressed to both, so both answer. Exception to the
exception: a message asking for ONE actor ("one of you", "either of
you") goes to the first-priority bot only, even when both names
appear. DMs are unchanged: the bot always replies there. Only Ben is
ever answered (the caller's allowlist still applies first).

"tell Muse" rule (6 Dec 2026): when Ben says "tell Muse ...", "ask
Muse ...", "pass this on to Muse ..." (or the same with "main" / "the
main one" as the target), the bot must NOT generate a reply. The
message is forwarded to main Muse through the existing inbox relay and
the bot sends only its short acknowledgement. "Tell <bot>" without
"muse" or "main" is just addressing the bot, not forwarding.
"""

from __future__ import annotations

import re

# Verbs that start a forward-to-Muse request, after an optional greeting
# ("hi", "hey"), "please", and "could/can you".
_TELL_MUSE_RE = re.compile(
    r"^\s*(?:(?:hi|hey|hello)[, ]+)?(?:please\s+)?"
    r"(?:(?:could|can) you\s+)?"
    r"(tell|ask|pass|forward)\b.{0,60}?\b(muse|main)\b",
    re.IGNORECASE | re.DOTALL,
)

# Questions ABOUT Muse are not forwards ("tell me about Muse" asks the
# bot, it does not ask it to relay).
_NOT_A_FORWARD_RES = (
    re.compile(r"^\s*(?:(?:hi|hey|hello)[, ]+)?(?:please\s+)?tell me about\b",
               re.IGNORECASE),
    re.compile(r"^\s*(?:(?:hi|hey|hello)[, ]+)?(?:please\s+)?ask me about\b",
               re.IGNORECASE),
)


# Phrases that address both bots at once (see contains_both_phrase).
BOTH_PHRASES = ("both of you", "you two", "you guys", "you all", "you both",
                "both bots", "you bots")

# A leading "bots" vocative ("Hey bots", "bots, ...", "good evening
# bots") and a leading "both" vocative ("hey both", "both, ..."):
# Ben addresses the bots as a group this way (8 Dec 2026: "Hey bots"
# and "Hey both bots" both expected an answer from both bots, but
# neither matched a both-phrase, so Jarvis-first priority claimed
# them). Scoped to the START of the message: "the bots are down"
# mid-sentence is not an address. "both" needs a greeting, comma,
# punctuation or end-of-message after it, so "both options are
# fine" does not match — and "both join pls" does not match either,
# so it stays a voice command (voice.addresses_both_bots).
_BOTS_VOCATIVE_RE = re.compile(
    r"^\s*(?:(?:hi|hey|hello|yo|good\s+(?:morning|afternoon|evening))[,:\s]+)?"
    r"bots(?!\w)", re.IGNORECASE)
_BOTH_VOCATIVE_RE = re.compile(
    r"^\s*(?:(?:hi|hey|hello|yo)[,:\s]+)?both\s*(?:[,!?.]|$)", re.IGNORECASE)

# Phrases that ask for a SINGLE actor (see contains_one_of_you_phrase):
# "can one of you generate a pic" means one bot answers — the
# first-priority bot — even when both names appear in the text
# (6 Dec 2026: Ben asked for one bot, both answered).
ONE_OF_YOU_PHRASES = ("one of you", "either of you", "any one of you")


def contains_both_phrase(text: str) -> bool:
    """True if `text` addresses BOTH bots at once — "both of you", "you
    two", "you guys", "you all", "you both", "both bots", "you bots",
    a leading "bots" vocative ("Hey bots") or a leading "both"
    vocative ("hey both", "both, ...") — whole phrase / whole word,
    case-insensitive. "you always" does NOT match "you all"; "both
    options are fine" and "both join pls" do NOT match the "both"
    vocative."""
    if not text:
        return False
    for phrase in BOTH_PHRASES:
        if re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)",
                     text, re.IGNORECASE):
            return True
    return bool(_BOTS_VOCATIVE_RE.search(text)
                or _BOTH_VOCATIVE_RE.search(text))


def contains_bot_name(text: str, names) -> bool:
    """True if any of `names` appears in `text` as a whole word or phrase,
    case-insensitive. "neon otter" matches "Neon Otter what can you do";
    "otherbot" does not match "otherbotbot"."""
    if not text:
        return False
    for name in names:
        if not name:
            continue
        if re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)",
                     text, re.IGNORECASE):
            return True
    return False


def contains_one_of_you_phrase(text: str) -> bool:
    """True if `text` asks for a single actor — "one of you", "either
    of you", "any one of you" (whole phrase, case-insensitive). "one of
    your ..." does NOT match."""
    if not text:
        return False
    for phrase in ONE_OF_YOU_PHRASES:
        if re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)",
                     text, re.IGNORECASE):
            return True
    return False


def is_addressed_to_both(text: str, my_names, other_names) -> bool:
    """True when `text` addresses BOTH bots — a both-phrase ("both of
    you", "you two") or both bots' names in the text."""
    if not text:
        return False
    if contains_both_phrase(text):
        return True
    return (contains_bot_name(text, my_names)
            and contains_bot_name(text, other_names))


def addresses_only_other(text: str, my_names, other_names) -> bool:
    """True when `text` names the OTHER bot and does not name this bot or
    both bots (6 Dec 2026). Used for voice-note captions and transcripts:
    a name spoken aloud or written as a caption is addressing, not chat —
    "Hey Jarvis!" names Jarvis only, so OtherBot stays silent instead of
    sending a deferral. A text naming neither bot, both bots, or this bot
    returns False (the bare-voice-note rule still applies: both answer)."""
    if not text:
        return False
    if contains_both_phrase(text):
        return False
    if contains_bot_name(text, my_names):
        return False
    return contains_bot_name(text, other_names)


def strip_leading_name(text: str, names) -> str:
    """Strip one leading bot name from `text` ("OtherBot, tell Muse ..."
    -> "tell Muse ..."), plus a trailing comma/colon and space. Only the
    start of the message is touched; names later in the text are kept."""
    if not text:
        return text
    stripped = text.strip()
    for name in sorted(names, key=len, reverse=True):
        if not name:
            continue
        match = re.match(r"(?i)" + re.escape(name) + r"\s*[:,]?\s*",
                         stripped)
        if match:
            return stripped[match.end():]
    return stripped


def detect_tell_muse(text: str) -> bool:
    """True if `text` asks the bot to forward something to main Muse:
    "tell Muse ...", "tell main Muse ...", "tell <bot> main ...",
    "tell the main one ...", "ask Muse ...", "pass this on to Muse ...",
    "forward this to Muse ...", with an optional "please" / "could you"
    / greeting in front. False for anything else, including "tell
    <bot> ..." with no muse/main target and questions about Muse."""
    if not text:
        return False
    stripped = text.strip()
    if any(p.search(stripped) for p in _NOT_A_FORWARD_RES):
        return False
    return bool(_TELL_MUSE_RE.search(stripped))
