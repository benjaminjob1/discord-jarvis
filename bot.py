#!/usr/bin/env python3
"""Jarvis Discord bridge bot — phase 1 (text) + phase 2
(voice notes, photos, image generation, voice-channel speak).

The Jarvis bot application, one process. It has its own token and
its own bridge files.

  inbox-<bot>.md   — bot appends Ben's incoming Discord messages here.
                     Muse reads this file.
  outbox-<bot>.md  — Muse appends reply blocks here. The bot polls this
                     file and sends each reply to the right DM or channel,
                     then records the reply id in state-<bot>.json so it is
                     never sent twice.

There is no API to chat with this Muse instance directly, so the file pair
per bot IS the bridge. The persona lives in config.json and in how Muse
replies — the bot itself only relays.

Scope (phase 1): 1:1 DMs with Ben, and Ben's messages in any server
channel the bot has been added to — but only when addressed to IT
specifically: by name ("OtherBot" / "Neon Otter" / "Jarvis"), by
@mention, or as a reply to one of its own messages (see addressing.py).
A message naming the other bot gets silence — even from Ben. A message
naming NEITHER bot is judged by the strong model (smart addressing, see
orchestrator.judge_addressed): the bot answers when the message is
clearly directed at the bots, and stays silent when it clearly is not
or when unsure. Commands (/image, /search, /video, /voice, /model,
/botchat, /voicereply, /greetings, /help, /start, !join, !leave) need the
same addressing in a server channel, except a bare /help, which both
bots answer. Group DMs are NOT supported — Discord does not let bots
join group DMs at all (platform limit, see README).

Bot-to-bot (see botchat.py): in a server channel each bot's replies are
written to a shared group-context file, so the other bot can see them
(DMs are never shared). Before answering in a server, a bot reads the
other bot's recent messages there and includes them in its LLM context.
Speaking to each other is OFF by default (/botchat on|off|status, or
plain words — "talk to each other", "don't talk to each other" — and a
one-off "ask the other bot what he thinks"); at most 3 bot-to-bot turns
since Ben's last message, then silence until Ben speaks again.

Voice replies (see media.py): a voice note gets a voice reply + text by
default; /voicereply voice|text|both|default|status sets the mode per
channel. A typed message asking the bot to say something ("say hello")
gets voice + text too (smart voice trigger, judged by the strong
model); a normal typed message stays text-only. A bare voice note from
Ben in a server is the "neither named" case, so only the
first-priority bot answers it (/priority jarvis | otherbot | both |
status, Jarvis first by default); replying to one bot's message with a
voice note addresses only that bot. Live voice in a voice channel
(!join / !leave, see convai_bridge.py): Ben talks and the ElevenLabs
agent answers in real time, Ben-only hearing, 60-minute session cap;
past the 75 included minutes a month the bot asks Ben to confirm
first. If live voice cannot start, !join falls back to the turn-based
listener (voice.py) and spoken replies.

Presence greetings (see presence.py): OFF by default; /greetings
on|off|status controls them. When on, the bot DMs Ben when he comes
online or starts a REAL game (never for a custom status or a
listening/watching/streaming/competing activity, and never two
greetings for one arrival). Telegram has no presence API, so there the
equivalent is a one-line welcome-back prepended to the reply on Ben's
first message after a 6+ hour gap, also gated by /greetings.

"tell Muse": when Ben says "tell Muse ...", "ask Muse ...", "pass this
on to Muse ..." (or the same with "main" / "the main one"), the bot does
NOT generate a reply — the message is forwarded to main Muse through
the inbox relay and the bot sends only its short acknowledgement.
"Tell OtherBot" with no "main" is just addressing the bot.

Direct-LLM mode (phase 2, see opencode.py): when OPENCODE_API_KEY is set,
the bot answers Ben itself via OpenCode Go (Gemini 4 Argon) instead of
waiting for Muse to reply through the outbox file. Gemini (see gemini.py)
is the fallback if the OpenCode call fails or the key is not set. The
incoming message AND the bot's own reply are still appended to the inbox,
so Muse keeps full visibility and can step in. If no key is set, or both
LLM calls fail, the bot falls back to the phase-1 relay: it appends the
message to the inbox and sends the short "passing that on" ack (DM) or ✅
reaction (server channel) while Muse replies via the outbox.

Phase 2 media (see media.py and search.py): voice-note / audio attachments are
transcribed with ElevenLabs Scribe and photos are described with OpenCode
vision (Gemini vision as fallback), both landing in the inbox as "[voice] ..." / "[photo] ..." lines.
"/image ..." (or "generate an image" etc.) generates an image with Gemini
when billing is on, else the free Pollinations tier (no key). "/video ..."
generates a short clip on Pollinations (needs a free Pollinations API key
— free signup at enter.pollinations.ai, free Quest credits, then about
$0.05 per video). "/search ..." and
time-sensitive questions ("what's the latest on ...") get live Brave
Search results fed to the direct LLM as context, with sources. "!join" /
"!leave" in a server channel make the bot join / leave the voice channel
Ben is in. !join starts a live ConvAI session (convai_bridge.py) when
available — Ben talks, the agent answers in real time — and falls back
to the turn-based listener (voice.py) with spoken direct-LLM replies
when it cannot. While a live session is running, text replies stay
text-only (no TTS talking over the agent).

Phase 3 presence + server members (see presence.py): with the Presence
and Server Members intents on (portal AND code), Ben can ask "how many
people are on the server", "who's online", "is Gareth online", "what is
Gareth playing" and get answers from real guild data — and the bot
greets Ben (only Ben, by DM, at most once an hour per game) when he
comes online or starts a game.

Safety: each bot only ever talks to Ben (matched by Discord user id). Every
other user is ignored and logged. No admin/mod powers, no deleting messages.

Config: config.json in this directory, overridden by environment variables.
Tokens come from the environment only, never from a file:
  DISCORD_TOKEN_OTHERBOT   (OtherBot's bot token)
  DISCORD_TOKEN_JARVIS      (Jarvis's bot token)
  BEN_DISCORD_ID            (Ben's Discord user id; see README)

Egress proxy: this VM routes outbound traffic through an HTTP proxy
(https_proxy / HTTP_PROXY env, basic-auth in the URL). discord.py ignores
env proxies, so bot.py reads the proxy URL at runtime (egress_proxy())
and passes it to discord.Client — REST and gateway both use it. No proxy
env (e.g. the GCP VM) means a direct connection. Proxy credentials are
never logged or written to a file.

Usage:
  ./run.sh otherbot [--check]   # start OtherBot (or validate setup)
  ./run.sh jarvis [--check]      # start Jarvis
  ./supervise.sh otherbot       # keep OtherBot running, restarting on crashes
  ./supervise.sh jarvis          # same for Jarvis
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import logging
import os
import re
import shutil
import sys
import tempfile
import time
import urllib.parse
import uuid
from datetime import datetime, timezone
from pathlib import Path

import aiohttp
import discord

import botchat
import media
import presence as presence_mod
import search
import voice as voice_mod
import voice_state

try:
    import convai_bridge
except ImportError:  # live voice unavailable; !join stays turn-based
    convai_bridge = None
from addressing import (addresses_only_other, contains_bot_name,
                        contains_both_phrase, contains_one_of_you_phrase,
                        detect_tell_muse, is_addressed_to_both,
                        strip_leading_name)
from botchat import (detect_ask_other, detect_botchat_off,
                     detect_botchat_on, detect_voicechat_off,
                     parse_alone_timeout_command, parse_botchat_command,
                     parse_greetings_command, parse_priority_command,
                     parse_subagents_command, parse_voicechat_command,
                     parse_voicereply_command)
from gemini import SYSTEM_PROMPTS, gemini_api_key, gemini_model
from opencode import (
    describe_image, opencode_api_key, opencode_model, opencode_session_id,
    try_direct_reply,
)
from orchestrator import (INTERIM_SUFFIX, MAX_FANOUT_DEPTH,
                          MAX_FANOUT_PARTS, build_media_prompt,
                          detect_media_intent, extract_voice_script,
                          format_fanout_confirmation, format_fanout_tree,
                          invent_media_prompt, is_cancel_prompt,
                          is_capability_question, is_open_prompt,
                          judge_addressed, orchestrate,
                          parse_confirmation, pending_fanout_entry,
                          resume_fan_out, run_fan_out)
from routing import (FABLE_REPLY, fable_note_for, model_mode_text,
                     model_tag, parse_model_command, resolve_model,
                     should_send_fable_note, strong_model)

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config.json"
LOG_PATH = BASE_DIR / "bot.log"

BOT_NAMES = ("jarvis",)

# Names Ben uses to address each bot in a server channel (see
# addressing.py).
ADDRESS_NAMES = {
    "otherbot": ("otherbot", "neon otter"),
    "jarvis": ("jarvis",),
}

# The other bot's Discord user id, keyed by THIS bot's name (the value
# is the other bot's id). Config ("other_bot_id" in the per-bot block)
# wins when set; this is the fallback. The other bot's display name
# and address names come from config too ("other_name" /
# "other_address_names") — no other-bot name is a code literal here,
# so the per-bot repo copies stay clean of the other bot.
OTHER_BOT_IDS = {
    "otherbot": 1578790788773449888,  # JarvisBot#8151
    "jarvis": 1578782262445609020,  # OtherBot#1470
}

# Phase 2 media limits (see media.py).
MAX_ATTACHMENT_BYTES = 5 * 1024 * 1024  # ~5 MB per attachment
# A reply quotes at most this much of its parent's text for the
# answering LLM (6 Dec 2026): without the quote a reply like
# "ignore that" is unresolvable.
REPLY_PARENT_MAX_CHARS = 500


def format_reply_context(author: str, text: str) -> str:
    """One context block for the answering LLM: this message replies
    to `author`'s message, quoted. The model resolves references
    like "that", "it" or "what I said" against the quote."""
    return (f"This message is a reply to a message from {author}: "
            f"\"{text}\"\nResolve references like \"that\", \"it\" or "
            "\"what I said\" against the quoted message.")


def combine_extra_context(*parts: str | None) -> str | None:
    """Join context blocks for one answer (reply parent, peer
    context, ...) — skips the empty ones, None when all are empty."""
    joined = "\n\n".join(p for p in parts if p)
    return joined or None
AUDIO_EXTS = {"ogg", "mp3", "wav", "m4a", "opus"}
IMAGE_EXTS = {"png", "jpg", "jpeg", "webp"}
# "pic" triggers also match "picture" ("generate a pic" is a substring of
# "generate a picture"), same as the Telegram bots. These are the common
# phrasings; orchestrator.detect_media_intent is the real detector
# (meaning, not exact phrases).
IMAGE_GEN_TRIGGERS = (
    "generate an image", "generate a picture", "generate a pic",
    "generate a random image", "make an image of", "make an image",
    "make a pic", "create an image of", "create a picture",
    "create a pic", "draw me", "draw a pic", "image generation",
    "an image please", "a picture please",
)
VIDEO_GEN_TRIGGERS = (
    "generate a video", "generate a random video", "make a video of",
    "make a video", "make me a video", "create a video of",
    "create a video", "video generation", "a video please",
)
FFMPEG_PATH = "/usr/bin/ffmpeg"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    handlers=[logging.FileHandler(LOG_PATH), logging.StreamHandler(sys.stdout)],
)

# Per-bot file paths, set by init_paths(bot_name).
PATHS: dict[str, Path] = {}


def init_paths(bot_name: str) -> dict[str, Path]:
    global PATHS
    PATHS = {
        "inbox": BASE_DIR / f"inbox-{bot_name}.md",
        "outbox": BASE_DIR / f"outbox-{bot_name}.md",
        "state": BASE_DIR / f"state-{bot_name}.json",
    }
    return PATHS


def bridge_dir() -> Path:
    """Directory holding the botchat shared files (state + group
    context). Follows PATHS when the tests point them elsewhere."""
    return PATHS["inbox"].parent if PATHS.get("inbox") else BASE_DIR


# Settings commands (/botchat, /voicereply, /greetings, /subagents,
# /priority, /alone-timeout): a bare one in a server is applied by BOTH bots (so
# their per-channel settings stay in sync) and only the
# first-priority bot confirms it — so the priority gate in on_message
# must let these through untouched. Any other command is an action
# command (only the first-priority bot acts on a bare one).
_SETTINGS_COMMANDS = ("botchat", "voicechat", "voicereply", "greetings",
                      "subagents", "priority", "alone-timeout")


def _strip_quoted_spans(text: str) -> str:
    """Remove quoted spans ('...' / "...") from `text` before a
    name-addressing check: a name inside a quote is being MENTIONED,
    not addressed. 7 Dec 2026, item 8: OtherBot's reply "I don't see
    a voice channel called 'Jarvis what did I say in voice channel
    btw' here." quoted Jarvis's name, and Jarvis's bot-chat handler
    treated the quote as an address and answered twice. The opening
    quote must not follow a letter or digit, so "don't" is not
    treated as a quote; a span must hold at least 2 chars."""
    if not text:
        return text
    return re.sub(r"(?<![A-Za-z0-9])'[^']{2,}'|(?<![A-Za-z0-9])\"[^\"]{2,}\"",
                  " ", text)


def _is_settings_command(text: str) -> bool:
    """True when the message is a settings command (bare or with an
    @username suffix / argument)."""
    stripped = (text or "").strip().lower()
    if not stripped.startswith("/"):
        return False
    word = stripped[1:].split(None, 1)[0].split("@", 1)[0]
    return word in _SETTINGS_COMMANDS


def _settings_command_word(text: str) -> str:
    """The command word of a settings command ("/voicechat off" ->
    "voicechat"), or "" when the text is not a settings command."""
    stripped = (text or "").strip().lower()
    if not _is_settings_command(stripped):
        return ""
    return stripped[1:].split(None, 1)[0].split("@", 1)[0]


def _resets_voice_guard(text: str) -> bool:
    """True when Ben's typed message (already stripped of its
    addressing, and already known to be addressed to the bots by the
    caller) should reset the voice loop-guard cap. Voice-control
    commands do NOT reset it (6 Dec 2026, repeat-cap fix): a
    join/leave, /voicechat or /botchat message must not re-arm the
    cap, or the guard never bites while Ben types commands — the
    6 Dec retest failure, where five typed messages in four minutes
    kept the cap at zero. Anything else (including a blank text,
    which a bare voice note leaves behind) resets: Ben is
    participating in the conversation."""
    stripped = (text or "").strip()
    if not stripped:
        return True
    low = stripped.lower()
    # !join / !leave, bare or embedded ("Jarvis!leave").
    if voice_mod.detect_embedded_voice_command(low) is not None:
        return False
    # Natural-language join/leave ("Bots leave voice channel pls").
    if voice_mod.detect_voice_join_intent(low) is not None:
        return False
    # /voicechat and /botchat commands (any form, incl. status).
    if _settings_command_word(low) in ("voicechat", "botchat",
                                       "alone-timeout"):
        return False
    # Plain-words bot-chat / voice-chat control ("stop talking to
    # each other", "you two stop", "talk to each other").
    if detect_botchat_off(low) or detect_botchat_on(low):
        return False
    if detect_voicechat_off(low):
        return False
    return True


def _settings_name_text(text: str) -> str:
    """The text of a settings command with the command word and its
    first argument removed — for addressing checks. The argument is
    a value (a bot name for /priority, a number for /subagents), not
    addressing, so it must not count as naming a bot. A name before
    the command ("Jarvis, /priority ...") stays, as does anything
    after the argument."""
    stripped = (text or "").strip()
    match = re.search(r"/\S+", stripped)
    if not match:
        return stripped
    rest = stripped[match.end():]
    arg = re.match(r"\s+\S+", rest)
    after = rest[arg.end():] if arg else rest
    before = stripped[:match.start()]
    return (before + " " + after).strip()


def strip_command_username(text: str, username: str) -> str:
    """Strip a @username suffix from a command ("/botchat@OtherBot on"
    -> "/botchat on") so the command parsers (botchat.py) see the bare
    command. Discord @mentions normally arrive as <@id>, so this only
    matters for a literally typed @name."""
    if not username:
        return text
    return re.sub(rf"@{re.escape(username)}\b", "", text,
                  flags=re.IGNORECASE).strip()


# Bot-chat control confirmations, per bot (see botchat.py). No bot
# names needed: "we" is both bots.
BOTCHAT_CONFIRM = {
    "otherbot": {
        "on": "Got it — we can chat to each other in this server now.",
        "off": "Got it — we'll only talk to you here, not to each other.",
    },
    "jarvis": {
        "on": "Very good, sir — we may talk to each other here now.",
        "off": "Very good, sir — we shall only address you here.",
    },
}

# /voicechat confirmations (per channel), per bot. Same rule as
# BOTCHAT_CONFIRM: this bot speaking as itself, never naming the
# other bot.
VOICECHAT_CONFIRM = {
    "otherbot": {
        "on": "Got it — in voice we can chat to each other again.",
        "off": "Got it — in voice I'll only talk to you, not to the other bot.",
    },
    "jarvis": {
        "on": "Very good, sir — we may speak to each other in voice again.",
        "off": "Very good, sir — in voice I shall address only you.",
    },
}

# /voicereply confirmations (per channel), per bot.
VOICEREPLY_CONFIRM = {
    "otherbot": {
        "voice": "Got it — voice-note replies here are voice only from now on.",
        "text": "Got it — voice-note replies here are text only from now on.",
        "both": "Got it — voice-note replies here are voice and text again.",
    },
    "jarvis": {
        "voice": "Very good, sir — voice-note replies here will be voice only.",
        "text": "Very good, sir — voice-note replies here will be text only.",
        "both": "Very good, sir — voice-note replies here will be voice and text.",
    },
}

# /greetings confirmations (per bot), per bot.
GREETINGS_CONFIRM = {
    "otherbot": {
        "on": "Got it — greetings are on. I'll say welcome back after a long gap.",
        "off": "Got it — greetings are off. No welcome-back lines.",
    },
    "jarvis": {
        "on": "Very good, sir — greetings are on.",
        "off": "Very good, sir — greetings are off.",
    },
}

# /priority confirmations (per bot).
PRIORITY_CONFIRM = {
    "otherbot": {
        "jarvis": "Got it — Jarvis answers general messages first here. I'll step in if he doesn't reply within 15 seconds.",
        "otherbot": "Got it — I'll answer general messages first here.",
        "both": "Got it — we'll both answer general messages here.",
    },
    "jarvis": {
        "jarvis": "Very good, sir — I shall answer general messages first here.",
        "otherbot": "Very good, sir — OtherBot answers general messages first here. I shall step in if he doesn't reply within 15 seconds.",
        "both": "Very good, sir — we shall both answer general messages here.",
    },
}

# /subagents confirmations (per bot). on/off are fixed lines; max/depth
# are formatted with the clamped number by the dispatcher.
SUBAGENTS_CONFIRM = {
    "otherbot": {
        "on": "Got it — subagents are on for this channel.",
        "off": "Got it — subagents are off for this channel. I'll always answer directly.",
        "max": "Got it — up to {n} subagents per message in this channel.",
        "depth": "Got it — subagents here go up to depth {n}.",
    },
    "jarvis": {
        "on": "Very good, sir — subagents are on for this channel.",
        "off": "Very good, sir — subagents are off for this channel. I shall always answer directly.",
        "max": "Very good, sir — up to {n} subagents per message in this channel.",
        "depth": "Very good, sir — subagents here go up to depth {n}.",
    },
}

# /alone-timeout confirmations (per bot). "seconds" is formatted
# with the clamped number by the dispatcher.
ALONE_TIMEOUT_CONFIRM = {
    "otherbot": {
        "seconds": "Got it — when no human is left in the voice channel, I'll leave after {n} seconds.",
        "off": "Got it — auto-leave when alone is off. I'll stay in the voice channel even when nobody's left in it.",
        "default": "Got it — auto-leave when alone is back to the default 30 seconds.",
    },
    "jarvis": {
        "seconds": "Very good, sir — when no human is left in the voice channel, I shall leave after {n} seconds.",
        "off": "Very good, sir — auto-leave when alone is off. I shall stay in the voice channel even when nobody is left in it.",
        "default": "Very good, sir — auto-leave when alone is back to the default 30 seconds.",
    },
}

# Welcome-back lines (one line, prepended to the reply when Ben's
# first message after a 6+ hour gap arrives and greetings are on —
# see botchat.should_welcome_back). Discord has presence greetings
# too; this is the same flag, the text/voice equivalent.
WELCOME_BACK_LINES = {
    "otherbot": "Welcome back, Ben — good to see you again.",
    "jarvis": "Welcome back, sir.",
}

# /help text (per bot — each notes its own name). The same fourteen
# commands as the Telegram bots, plus !join / !leave; Discord has no
# setMyCommands equivalent for prefix commands, so /help itself is the
# menu.
_HELP_BODY = (
    "/voice <message> — answer with a voice note and text\n"
    "/model <haiku|argon|fable|auto> <message> — answer with one model, just this once\n"
    "/botchat on|off|status — let us talk to each other in this server, or not\n"
    "/voicechat on|off|status — let us talk to each other in voice, or not\n"
    "/voicereply voice|text|both|default|status — how voice replies come back\n"
    "!join / !leave \u2014 talk live in a voice channel (or leave it); or just ask in plain words, e.g. \"join voice\"\n"
    "/greetings on|off|status — welcome-back lines and presence greetings\n"
    "/subagents on|off|max <n>|depth <n>|status — control fan-out to sub-agents\n"
    "/priority jarvis|otherbot|both|status — who answers general messages first\n"
    "/alone-timeout <seconds>|off|default|status — leave voice when no human is left\n"
    "/image <prompt> — generate an image\n"
    "/video <prompt> — generate a short video\n"
    "/search <question> — search the web\n"
    "/start — say hello\n"
    "/help — this list"
)
_HELP_FOOTER = (
    "\n\nIn a server, address me by name, @mention, or reply to one of "
    "my messages. \"Both of you\" gets us both."
)
HELP_TEXTS = {
    "otherbot": "I'm OtherBot — here's what I can do:\n" + _HELP_BODY + _HELP_FOOTER,
    "jarvis": "I'm Jarvis, sir — here is what I can do:\n" + _HELP_BODY + _HELP_FOOTER.replace("gets us both.", "gets us both, sir."),
}


# ---------------------------------------------------------------- config

def load_config() -> dict:
    cfg: dict = {
        "ben_discord_id": None,
        "poll_seconds": 2,
        "bots": {
            "otherbot": {
                "name": "OtherBot",
                "persona": "Muse — the main assistant, same as in the main chat. Casual, direct, a bit playful.",
                "token_env": "DISCORD_TOKEN_OTHERBOT",
                "ack_dm": "Noted — passing that on.",
                "status_activity": {"type": "playing", "name": "in VR worlds"},
                # The other bot (for bot-to-bot visibility and talk
                # control): its Discord user id, display name and the
                # names Ben uses for it. Config values win over these
                # defaults (see the per-bot merge below).
                "other_bot_id": OTHER_BOT_IDS["otherbot"],
                "other_name": "Jarvis",
                "other_address_names": ["jarvis"],
                # Per-bot voice for the Fable no-credits note and the
                # fan-out confirmation question ({reason}, {n}, {titles}).
                "fable_note": "Quick note: Fable needs Console credits, so Argon answered instead.",
                "fanout_confirm_template": ("{reason} I could split this into {n} parts — {titles} — "
                                            "and run them in parallel, then combine the answers. "
                                            "It'd cost a bit more. Want me to go ahead? (yes / no)"),
            },
            "jarvis": {
                "name": "Jarvis",
                "persona": "J.A.R.V.I.S. from the Iron Man films — polite, dry-witted British butler, calls Ben 'sir'.",
                "token_env": "DISCORD_TOKEN_JARVIS",
                "ack_dm": "Very good, sir — passing that on.",
                "status_activity": {"type": "listening", "name": "sir"},
                "other_bot_id": OTHER_BOT_IDS["jarvis"],
                "other_name": "OtherBot",
                "other_address_names": ["otherbot", "neon otter"],
                "fable_note": "A note, sir: Fable needs Console credits, so Argon answered instead.",
                "fanout_confirm_template": ("{reason} I could split this into {n} parts — {titles} — "
                                            "and run them in parallel, then combine the answers. It "
                                            "would cost somewhat more. Shall I proceed, sir? (yes / no)"),
            },
        },
    }
    if CONFIG_PATH.exists():
        try:
            file_cfg = json.loads(CONFIG_PATH.read_text())
        except Exception as exc:  # noqa: BLE001 - config must never kill the bot
            logging.getLogger("config").warning("Could not read %s: %s", CONFIG_PATH, exc)
        else:
            # Per-bot blocks merge into the defaults (a config file
            # that only sets a name or token must not wipe the other
            # defaults — other_bot_id / other_name / the per-bot
            # fable note and fan-out template included).
            for key, val in file_cfg.items():
                if key == "bots" and isinstance(val, dict):
                    for bname, bblock in val.items():
                        if (bname in cfg["bots"]
                                and isinstance(bblock, dict)):
                            cfg["bots"][bname].update(bblock)
                        else:
                            cfg["bots"][bname] = bblock
                else:
                    cfg[key] = val
    if os.environ.get("BEN_DISCORD_ID"):
        cfg["ben_discord_id"] = os.environ["BEN_DISCORD_ID"]
    if os.environ.get("POLL_SECONDS"):
        try:
            cfg["poll_seconds"] = float(os.environ["POLL_SECONDS"])
        except ValueError:
            pass
    return cfg


def bot_config(cfg: dict, bot_name: str) -> dict:
    return cfg["bots"][bot_name]


def status_activity(bot_cfg: dict):
    """Per-bot status line shown when the bot comes online, from
    config.json ("status_activity": {"type", "name"}).

    {"type": "playing", "name": "in VR worlds"} -> Playing in VR worlds.
    {"type": "listening", "name": "sir"} -> Listening to sir.
    Also supports watching / streaming / competing / custom. Unknown type
    or missing/empty name -> None (no status set).
    """
    status = bot_cfg.get("status_activity") or {}
    name = (status.get("name") or "").strip()
    kind = (status.get("type") or "").strip().lower()
    if not name:
        return None
    if kind == "playing":
        return discord.Game(name=name)
    if kind in ("listening", "watching", "streaming", "competing"):
        activity_type = {
            "listening": discord.ActivityType.listening,
            "watching": discord.ActivityType.watching,
            "streaming": discord.ActivityType.streaming,
            "competing": discord.ActivityType.competing,
        }[kind]
        return discord.Activity(type=activity_type, name=name)
    if kind == "custom":
        return discord.CustomActivity(name=name)
    return None


# ---------------------------------------------------------------- bridge files

def new_msg_id() -> str:
    return "m-" + uuid.uuid4().hex[:12]


def format_inbox_block(msg_id: str, author_name: str, author_id: int | str,
                       where: str, text: str) -> str:
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return (
        f"## msg {msg_id}\n"
        f"at: {ts}\n"
        f"from: {author_name} (id {author_id})\n"
        f"where: {where}\n"
        f"text: |\n"
        f"{text}\n"
        f"---\n"
    )


def append_inbox(block: str) -> None:
    with PATHS["inbox"].open("a", encoding="utf-8") as fh:
        fh.write(block)


def parse_outbox_blocks(text: str) -> list[dict]:
    """Parse reply blocks from an outbox file.

    Block format:
        ## reply <reply-id>
        in-reply-to: <msg-id>
        to: dm | <channel-id>
        text: |
        <reply text, any lines, until a line that is exactly --->
        ---
    Anything outside a ## reply block is ignored (comments, notes).
    """
    replies: list[dict] = []
    current: dict | None = None
    in_text = False
    text_lines: list[str] = []

    def flush() -> None:
        nonlocal current, in_text, text_lines
        if current is not None:
            current["text"] = "\n".join(text_lines).strip("\n")
            replies.append(current)
        current, in_text, text_lines = None, False, []

    for line in text.splitlines():
        header = re.match(r"^## reply\s+(\S+)\s*$", line)
        if header:
            flush()
            current = {"id": header.group(1), "in_reply_to": "", "to": "", "text": ""}
            continue
        if current is None:
            continue
        if in_text:
            if line.strip() == "---":
                flush()
            else:
                text_lines.append(line)
            continue
        if line.startswith("in-reply-to:"):
            current["in_reply_to"] = line.split(":", 1)[1].strip()
        elif line.startswith("to:"):
            current["to"] = line.split(":", 1)[1].strip()
        elif line.strip() == "text: |":
            in_text = True
    flush()
    return [r for r in replies if r["id"] and r["to"] and r["text"]]


def load_state() -> dict:
    if PATHS["state"].exists():
        try:
            state = json.loads(PATHS["state"].read_text())
            if isinstance(state, dict) and isinstance(state.get("sent_replies"), list):
                return state
        except Exception as exc:  # noqa: BLE001
            logging.getLogger("state").warning("Could not read %s: %s", PATHS["state"], exc)
    return {"sent_replies": []}


def mark_sent(reply_id: str) -> None:
    state = load_state()
    if reply_id not in state["sent_replies"]:
        state["sent_replies"].append(reply_id)
        PATHS["state"].write_text(json.dumps(state, indent=2))


# ---------------------------------------------------------------- egress proxy

def egress_proxy() -> tuple[str | None, aiohttp.BasicAuth | None, str]:
    """Egress HTTP proxy for discord.py, read from the environment.

    This VM routes outbound traffic through an egress proxy (https_proxy /
    HTTP_PROXY / all_proxy, basic-auth credentials in the URL). discord.py
    builds its aiohttp session with trust_env off, so it ignores those
    variables and tries a direct TLS connection to discord.com — which the
    network intercepts, failing with SSL WRONG_VERSION_NUMBER. Passing the
    proxy explicitly to discord.Client fixes login: discord.py uses it for
    both the REST calls and the gateway websocket.

    Returns (proxy_url, proxy_auth, label). The URL has credentials
    stripped, auth carries them separately, and label is just
    "host:port" for safe logging. No proxy env (e.g. the GCP VM) means
    (None, None, "none") and a direct connection. Credentials are never
    logged or written anywhere.
    """
    raw = (
        os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY")
        or os.environ.get("http_proxy") or os.environ.get("HTTP_PROXY")
        or os.environ.get("all_proxy") or os.environ.get("ALL_PROXY")
    )
    if not raw:
        return None, None, "none"
    try:
        parts = urllib.parse.urlparse(raw)
        if not parts.hostname:
            return None, None, "none"
    except ValueError:
        return None, None, "none"
    label = f"{parts.hostname}:{parts.port or 3128}"
    clean = urllib.parse.urlunparse((parts.scheme or "http", label, "", "", "", ""))
    auth = None
    if parts.username:
        auth = aiohttp.BasicAuth(
            urllib.parse.unquote(parts.username),
            urllib.parse.unquote(parts.password or ""),
        )
    return clean, auth, label


# ---------------------------------------------------------------- bot

class BridgeBot(discord.Client):
    def __init__(self, cfg: dict, bot_name: str) -> None:
        intents = discord.Intents.default()
        intents.message_content = True  # privileged intent; enable in portal
        # Phase 3: Presence + Server Members intents — also enable both in
        # the Developer Portal (Bot tab, Privileged Gateway Intents).
        intents.presences = True
        intents.members = True
        # Egress proxy (see egress_proxy): without it the login attempt goes
        # direct and dies with SSL WRONG_VERSION_NUMBER on this VM.
        proxy, proxy_auth, proxy_label = egress_proxy()
        super().__init__(intents=intents, proxy=proxy, proxy_auth=proxy_auth)
        self.cfg = cfg
        self.bot_name = bot_name
        self.bot_cfg = bot_config(cfg, bot_name)
        self.log = logging.getLogger(bot_name)
        self.log.info("Egress proxy: %s%s", proxy_label,
                      " (auth set)" if proxy_auth else "")
        self.ben_id = str(cfg.get("ben_discord_id") or "")
        # The other bot (for bot-to-bot visibility and talk control):
        # its Discord user id, display name and the names Ben uses
        # for it — all from this bot's config block, never literals,
        # so the per-bot repo copies stay clean of the other bot.
        self.other_bot_id = int(self.bot_cfg.get("other_bot_id")
                                or OTHER_BOT_IDS[bot_name])
        self.other_display = (self.bot_cfg.get("other_name")
                              or "the other bot")
        self.other_address_names = tuple(
            self.bot_cfg.get("other_address_names") or ())
        # This bot's own address names (6 Dec 2026, bot-to-bot voice):
        # the names Ben may say in a voice channel to address this bot
        # ("otherbot", "neon otter" / "jarvis"). Same source as the
        # text handler's ADDRESS_NAMES, so voice and text agree.
        self.address_names = tuple(
            ADDRESS_NAMES.get(bot_name, (bot_name,)))
        self.botchat_confirm = BOTCHAT_CONFIRM.get(bot_name, {})
        self.voicechat_confirm = VOICECHAT_CONFIRM.get(bot_name, {})
        self.voicereply_confirm = VOICEREPLY_CONFIRM.get(bot_name, {})
        self.greetings_confirm = GREETINGS_CONFIRM.get(bot_name, {})
        self.subagents_confirm = SUBAGENTS_CONFIRM.get(bot_name, {})
        self.priority_confirm = PRIORITY_CONFIRM.get(bot_name, {})
        self.alone_timeout_confirm = ALONE_TIMEOUT_CONFIRM.get(bot_name, {})
        self.welcome_back_line = WELCOME_BACK_LINES.get(bot_name, "")
        # Direct-LLM mode (phase 2): OpenCode Go first, Gemini fallback;
        # no keys at all = relay-only mode.
        self.gemini_key = gemini_api_key()
        self.gemini_model = gemini_model(cfg)
        self.opencode_key = opencode_api_key()
        self.opencode_model = opencode_model(cfg)
        self.opencode_session = opencode_session_id("discord", bot_name)
        self.system_prompt = SYSTEM_PROMPTS.get(
            bot_name,
            # Unknown bot name (only ever in a scrubbed per-bot copy,
            # where the other bot is "otherbot" and gemini.py is not
            # scrubbed): fall back to any prompt rather than crashing.
            # Production only ever creates the two real bot names.
            next(iter(SYSTEM_PROMPTS.values())))
        # Discord-only: live server presence is a real capability
        # here (Telegram has no presence API). The deterministic
        # lookup runs before the LLM answers, so the model must never
        # guess about presence or claim it cannot see it.
        self.system_prompt += (
            "\nOn Discord you can check live server presence — who is "
            "online and what game someone is playing — the live lookup "
            "runs before you answer, so never guess about presence and "
            "never claim you cannot see it.")
        # Per-bot voice for the Fable no-credits note and the fan-out
        # confirmation question (routing/orchestrator fall back to
        # neutral defaults when these are absent, e.g. in tests).
        self.fable_note = self.bot_cfg.get("fable_note")
        self.fanout_confirm_template = self.bot_cfg.get("fanout_confirm_template")
        # One pending fan-out confirmation per channel (channel id ->
        # entry from orchestrator.pending_fanout_entry, plus the
        # "message" key holding the question message to edit on
        # resume); Ben's next message in that channel confirms or
        # declines it.
        self.pending_fanout = {}
        # Live voice (ConvAI, convai_bridge.py): the session object
        # while talking live, and one pending monthly-overage
        # confirmation per channel (channel id -> ConvaiSession
        # awaiting Ben's yes/no).
        self.convai_session = None
        self.pending_convai = {}
        # One pending "which voice channel?" question per text channel
        # (channel id -> True); Ben's next message in that channel
        # answers it with a channel name (6 Dec 2026, natural-language
        # voice join).
        self.pending_voice_join = {}
        # One reply per addressed message per bot (7 Dec 2026, item
        # 8c): (message id, normalized text) -> time claimed. A
        # redelivered message, or the same message reaching the bot
        # through two paths (pending-answer + main flow, Haiku +
        # strong model), is answered once — the second claim loses.
        # Keyed on (id, text) rather than id alone: test fakes reuse
        # message ids across distinct messages. Pruned in
        # _claim_ben_reply (entries older than an hour, cap 500).
        self._ben_reply_claims = {}
        # Phase 3 presence greeter (Ben only, rate-limited) and the last
        # channel Ben spoke in (fallback destination for greetings).
        self.presence_greeter = presence_mod.PresenceGreeter()
        self._last_channel = None
        # Live voice (phase 2.3, voice.py): set while in a voice channel.
        self.voice_session = None
        self.voice_client = None
        # Voice-channel connection (phase 2 speak); None when not joined.
        self._voice_client: discord.VoiceClient | None = None

    def append_voice_transcript(self, where: str, text: str,
                                speaker: str | None = None,
                                speaker_id: str | None = None) -> str:
        """Append a transcribed voice-call utterance to the inbox.
        Defaults to Ben; `speaker`/`speaker_id` override it for the
        other bot's voice turns (6 Dec 2026, bot-to-bot voice)."""
        msg_id = new_msg_id()
        if speaker is None:
            author, author_id = "Ben (voice call)", self.ben_id
        else:
            author = f"{speaker} (voice call)"
            author_id = speaker_id or "bot"
        append_inbox(format_inbox_block(msg_id, author, author_id,
                                        where, f"[voice call] {text}"))
        return msg_id

    def append_voice_reply(self, where: str, text: str) -> str:
        """Append the bot's own voice-call reply to the inbox."""
        msg_id = new_msg_id()
        author = f"{self.bot_cfg['name']} (voice reply)"
        author_id = self.user.id if self.user else "bot"
        append_inbox(format_inbox_block(msg_id, author, author_id,
                                        where, f"[voice call] {text}"))
        return msg_id

    def append_reply_block(self, where: str, text: str) -> str:
        """Append the bot's own direct-LLM reply to the inbox, so Muse can
        see the full conversation and step in. Server replies are also
        recorded in the shared group context, so the other bot can see
        them (DM replies are never recorded — DMs stay private). The
        channel id is parsed out of `where` ("#name in Guild (channel
        123)"), which this file formats itself."""
        msg_id = new_msg_id()
        author = f"{self.bot_cfg['name']} (direct reply)"
        author_id = self.user.id if self.user else "bot"
        append_inbox(format_inbox_block(msg_id, author, author_id, where, text))
        if where != "dm":
            match = re.search(r"\(channel (\d+)\)", where)
            if match:
                botchat.record_group_message(bridge_dir(), match.group(1),
                                             self.bot_name, text)
        return msg_id

    def relay_ben(self, author_name: str, author_id, where: str,
                  text: str) -> str:
        """Append one accepted message from Ben to the inbox. Every
        accepted message counts as activity for the welcome-back gap
        (any chat); other authors never reach here."""
        msg_id = new_msg_id()
        append_inbox(format_inbox_block(msg_id, author_name, author_id, where, text))
        self.log.info("Relayed %s from Ben (%s) to inbox", msg_id, where)
        botchat.note_ben_activity(bridge_dir())
        return msg_id

    def peer_context(self, chat_id) -> str | None:
        """The other bot's recent messages in this server channel,
        plus recent live-voice turns with Ben there, as one context
        block for the answering LLM (None when there is nothing).
        Voice turns are shared, so both bots see the same ones."""
        peer = botchat.peer_context_text(bridge_dir(), chat_id,
                                         self.bot_name, self.other_display)
        voice = botchat.voice_context_text(bridge_dir(), chat_id)
        return combine_extra_context(peer, voice)

    def voice_mode(self, chat_id) -> str:
        """This channel's voice-note reply mode: "both" (default),
        "voice" or "text" (see /voicereply)."""
        return botchat.voicereply_mode(bridge_dir(), chat_id)

    def voicereply_setting(self, chat_id) -> str | None:
        """This channel's explicitly set voice-reply mode, or None when
        Ben never set one (the smart default: voice notes get
        voice + text, typed messages get voice only when the smart
        voice trigger fires)."""
        return botchat.voicereply_setting(bridge_dir(), chat_id)

    def subagents_setting(self, chat_id) -> dict:
        """This channel's subagents setting: {"on", "max", "depth"}
        (see botchat.subagents_setting)."""
        return botchat.subagents_setting(bridge_dir(), chat_id)

    def _will_speak(self, chat_id, had_voice: bool = False,
                    force_voice: bool = False,
                    smart_voice: bool = False) -> bool:
        """True when a reply in this channel WILL be spoken aloud: the
        bot is in a voice channel (every reply is spoken there too),
        or a voice delivery branch is taken (voice note answered,
        /voice forced it, the smart voice trigger fired, or the
        /voicereply setting says "both"/"voice") AND the mode says
        voice — an explicit "text" setting makes even a voice note or
        a smart-voice reply text-only. Computed the same way the
        delivery branches below decide, so the voice_delivery flag on
        a direct reply always matches the actual delivery (6 Dec 2026
        — the model must know the reply will be spoken, or it asks
        "want me to reply with a voice note?" while the voice note is
        already being sent)."""
        if self._voice_client is not None and self._voice_client.is_connected():
            return True
        if not (had_voice or force_voice or smart_voice
                or self.voicereply_setting(chat_id) in ("both", "voice")):
            return False
        mode = "both" if force_voice else self.voice_mode(chat_id)
        return mode in ("both", "voice")

    def welcome_prefix(self) -> str | None:
        """The welcome-back line for Ben's first message after a 6+
        hour gap (greetings must be on for this bot), else None.
        Checked BEFORE the message is relayed (relaying updates the
        gap), so the caller computes it first."""
        if botchat.should_welcome_back(bridge_dir()):
            return self.welcome_back_line or None
        return None

    @staticmethod
    def botchat_group_only_reply() -> str:
        """What to say when Ben tries bot-chat control in a DM: it
        only applies in server channels, where both bots can see each
        other's messages."""
        return ("Bot chat only works in server channels — that's where we "
                "can see each other's messages. Say it in the server, "
                "addressed to one of us.")

    async def _resolve_reference(self, message: discord.Message):
        """The message `message` replies to, or None. Uses the
        resolved reference when cached, else fetches it. Never
        raises (an unresolvable reference is just no parent)."""
        ref = getattr(message, "reference", None)
        if ref is None:
            return None
        resolved = getattr(ref, "resolved", None)
        if resolved is None and getattr(ref, "message_id", None):
            try:
                resolved = await message.channel.fetch_message(ref.message_id)
            except Exception as exc:  # noqa: BLE001 - unresolvable reference
                self.log.debug("Could not resolve reply reference: %s", exc)
                return None
        return resolved

    async def _reply_to_user_id(self, message: discord.Message):
        """The user id of the message this one replies to, or None."""
        resolved = await self._resolve_reference(message)
        if resolved is None:
            return None
        author = getattr(resolved, "author", None)
        return getattr(author, "id", None) if author is not None else None

    async def _reply_parent(self, message: discord.Message):
        """(author name, truncated text) of the message `message`
        replies to, or (None, None). One level only — the parent's
        own reference is never followed. A reply to a photo / voice
        note has no text to quote.

        Without this the bots cannot resolve references: the
        reference was only ever resolved for addressing (who the
        reply is to), never for content — the same gap the Telegram
        bots had (6 Dec 2026)."""
        resolved = await self._resolve_reference(message)
        if resolved is None:
            return None, None
        text = (getattr(resolved, "content", None) or "").strip()
        if not text:
            return None, None
        if len(text) > REPLY_PARENT_MAX_CHARS:
            text = text[:REPLY_PARENT_MAX_CHARS].rstrip() + "…"
        author = getattr(resolved, "author", None)
        name = (getattr(author, "display_name", None)
                or getattr(author, "name", None) or "someone")
        return name, text

    async def _is_reply_to_other(self, message: discord.Message) -> bool:
        """True if `message` replies to one of the OTHER bot's messages."""
        reply_id = await self._reply_to_user_id(message)
        return (reply_id is not None and self.other_bot_id is not None
                and str(reply_id) == str(self.other_bot_id))

    async def _addressed_to_other(self, message: discord.Message,
                                  raw_text: str) -> bool:
        """True if the message is addressed to the OTHER bot (by name,
        @mention or reply) and NOT to this bot and not to both bots —
        i.e. the other bot handles it and this one stays silent. For
        a settings command the command word and its first argument
        are stripped for the name checks: the argument is a value (a
        bot name for /priority), not addressing."""
        if contains_both_phrase(raw_text):
            return False
        name_text = (_settings_name_text(raw_text)
                     if _is_settings_command(raw_text) else raw_text)
        if (contains_bot_name(name_text, ADDRESS_NAMES[self.bot_name])
                or (self.user is not None
                    and self.user in (message.mentions or []))
                or await self._is_reply_to_me(message)):
            return False
        # A ROLE mention naming a bot counts as addressing that bot
        # (8 Dec 2026, Bug 1: Ben's "@Jarvis !leave" arrived as
        # <@&1578804369967677645> — the Jarvis role, name "Jarvis".
        # No bot name appears in the text and no user is mentioned,
        # so the name and user-mention checks both missed it and the
        # message fell through to the priority fallback, which both
        # bots answered. The OtherBot role is "Neon Otter".)
        if self._role_mentions_me(message):
            return False
        role_names = [getattr(r, "name", "") or ""
                      for r in (getattr(message, "role_mentions", None)
                                or [])]
        if any(contains_bot_name(n, self.other_address_names)
               for n in role_names):
            return True
        if contains_bot_name(name_text, self.other_address_names):
            return True
        if (self.other_bot_id is not None
                and (f"<@{self.other_bot_id}>" in raw_text
                     or f"<@!{self.other_bot_id}>" in raw_text)):
            return True
        if any(getattr(u, "id", None) == self.other_bot_id
               for u in (message.mentions or [])):
            return True
        return await self._is_reply_to_other(message)

    def _role_mentions_me(self, message: discord.Message) -> bool:
        """True if one of the message's role mentions is a role named
        like this bot (8 Dec 2026, Bug 1: "@Jarvis !leave" arrives
        as a role mention <@&...> — the role is named after the bot,
        "Jarvis" / "Neon Otter" — so the name in the text is the
        role-mention syntax, not the bot's name). Never raises."""
        try:
            return any(
                contains_bot_name(getattr(r, "name", "") or "",
                                  ADDRESS_NAMES[self.bot_name])
                for r in (getattr(message, "role_mentions", None) or []))
        except Exception:  # noqa: BLE001 - a detection failure is "no"
            return False

    async def _send_voice_and_text(self, message: discord.Message,
                                   reply: str, chat_id=None,
                                   force_both: bool = False) -> None:
        """Send a reply as a voice note AND/OR as text, per this
        channel's voice-reply mode (/voicereply: both/voice/text;
        unset = the smart default, which for a voice note is both).
        `force_both` is the /voice command: voice AND text for that
        one typed message, whatever the mode says. The voice file is
        best-effort — if TTS or the voice send fails, the text still
        lands and the failure is logged, not shown to Ben twice."""
        mode = "both" if force_both else (
            self.voice_mode(chat_id) if chat_id is not None else "both")
        if mode in ("both", "text"):
            await self._send_text(message.channel, reply)
        if mode in ("both", "voice"):
            await self._send_voice_file(message.channel, reply)

    async def setup_hook(self) -> None:
        self.loop.create_task(self._outbox_poller())

    async def on_ready(self) -> None:
        self.log.info("Logged in as %s (id %s)", self.user, self.user.id)
        # Per-bot status line (config-driven): OtherBot "Playing in VR
        # worlds", Jarvis "Listening to sir". Never fatal if it fails.
        activity = status_activity(self.bot_cfg)
        if activity is not None:
            try:
                await self.change_presence(activity=activity)
                self.log.info("Status set: %s %s", activity.type, activity.name)
            except Exception as exc:  # noqa: BLE001 - status must never kill the bot
                self.log.warning("Could not set status: %s", exc)
        if not self.ben_id:
            self.log.warning(
                "BEN_DISCORD_ID is not set — I will log incoming messages "
                "but reply to nobody until Ben's Discord user id is configured."
            )
        # Stale voice sweep (8 Dec 2026, stuck Jarvis): a restart can
        # leave the bot visibly in a voice channel with no session and
        # no voice client (the gateway resumes, the process does not)
        # — every later !leave then says "not in a voice channel" and
        # the bot stays stuck. On first login, leave any voice channel
        # with no live session behind it. Skipped entirely when a
        # session is live (a mid-process re-identify must never drop
        # a real call). Once per process.
        if not getattr(self, "_stale_voice_swept", False):
            self._stale_voice_swept = True
            if (getattr(self, "convai_session", None) is None
                    and getattr(self, "voice_session", None) is None
                    and getattr(self, "_voice_client", None) is None):
                try:
                    for guild in list(getattr(self, "guilds", []) or []):
                        if await voice_mod.force_leave_guild_voice(guild):
                            self.log.info(
                                "Left stale voice channel in %s on startup",
                                getattr(guild, "name", guild))
                except Exception as exc:  # noqa: BLE001 - sweep is best effort
                    self.log.warning("Stale voice sweep failed: %s", exc)

    def _claim_ben_reply(self, message_id, text: str) -> bool:
        """Claim the right to reply to one (message id, text) pair:
        True on the first claim, False when this bot already replied
        to it (7 Dec 2026, item 8c — Ben's rule: when he names one
        bot, ONLY that bot replies, exactly ONCE). Entries older
        than 3600 s are pruned on each call; the dict is capped at
        500 entries. A message with no id cannot be claimed — fail
        open (True). Never raises."""
        try:
            if message_id is None:
                return True
            now = time.time()
            claims = self._ben_reply_claims
            for key in [k for k, ts in claims.items()
                        if now - ts > 3600.0]:
                del claims[key]
            key = (message_id, (text or "").strip().lower())
            if key in claims:
                return False
            claims[key] = now
            while len(claims) > 500:
                claims.pop(next(iter(claims)))
            return True
        except Exception:  # noqa: BLE001 - a claim failure fails open
            return True

    async def _send_text(self, channel, text: str) -> None:
        """Send a plain text message, logging (never raising) on failure."""
        try:
            await channel.send(text)
        except discord.DiscordException as exc:
            self.log.warning("Could not send message: %s", exc)

    async def _send_voice_file(self, channel, text: str) -> None:
        """Send a TTS voice note (MP3 attachment) of `text`. The text
        itself is sent separately by the caller. Never raises; on TTS
        failure just logs — the text reply already went out."""
        audio = await asyncio.to_thread(
            media.tts_bytes, text, media.VOICE_IDS[self.bot_name])
        if audio is None:
            self.log.warning("Voice reply TTS failed; text reply already sent")
            return
        try:
            await channel.send(file=discord.File(io.BytesIO(audio), filename="voice.mp3"))
        except discord.DiscordException as exc:
            self.log.warning("Could not send voice reply: %s", exc)

    async def _handle_voice_command(self, message: discord.Message, cmd: str) -> None:
        """!join / !leave (Ben only, server channels). !join starts a
        live ConvAI session when available and falls back to the
        turn-based listener (voice.py) when it cannot; !leave ends
        whichever is running. One reply per message (7 Dec 2026,
        item 8c): a redelivered command must not act or confirm
        twice."""
        # A voice command naming ONLY the other bot is the other
        # bot's to answer (8 Dec 2026: "Jarvis !leave" was answered
        # by OtherBot too — the voice path ran before the addressing
        # gate). Stay silent, act on nothing. Checked here, in the
        # handler itself, so no caller can bypass it. Server channels
        # only: in a DM there is no other bot to answer, so a DM
        # asking about the other bot ("what does Jarvis use?") is
        # still this bot's to answer.
        if (message.guild is not None
                and await self._addressed_to_other(message, message.content or "")):
            self.log.info("Voice command names %s, not @%s — ignoring",
                          self.other_display, self.bot_cfg["name"])
            return
        if not self._claim_ben_reply(getattr(message, "id", None), message.content or ""):
            self.log.info("Voice command already handled for message %s — "
                          "skipping duplicate", message.id)
            return
        if message.guild is None:
            await self._send_text(
                message.channel,
                "Voice join only works in a server channel — join a voice "
                "channel there first, then type !join.",
            )
            return
        if cmd == "!leave":
            left = False
            session = getattr(self, "convai_session", None)
            if session is not None and session.live:
                await session.stop()
                left = True
            if getattr(self, "voice_session", None) is not None:
                await voice_mod.leave_voice(self)
                left = True
            # The real Discord voice connection (8 Dec 2026, stuck
            # Jarvis): a session stop should have closed it, but a
            # dead voice websocket can leave the bot visibly in the
            # channel with no session and no voice-client reference
            # — every later leave then says "not in a voice channel"
            # and the bot stays stuck. Check discord.py's own voice
            # client for the guild, then the guild voice state
            # itself, and force-leave if still in.
            vc = self._voice_client
            if vc is None and message.guild is not None:
                vc = getattr(message.guild, "voice_client", None)
            if vc is not None and vc.is_connected():
                try:
                    await vc.disconnect()
                except Exception as exc:  # noqa: BLE001 - disconnect must not crash
                    self.log.warning("Voice disconnect error: %s", exc)
                left = True
            self._voice_client = None
            self.voice_client = None
            if message.guild is not None:
                if await voice_mod.force_leave_guild_voice(message.guild):
                    left = True
            await self._send_text(
                message.channel,
                "Left the voice channel." if left
                else "I'm not in a voice channel right now.")
            return
        # !join — join the voice channel Ben is currently in. The
        # channel comes from the Discord API (author.voice.channel),
        # never a name search for the author.
        channel = voice_mod.author_voice_channel(message.author)
        if channel is None:
            await self._send_text(
                message.channel,
                "You're not in a voice channel right now — join one first, "
                "then type !join.",
            )
            return
        await self._join_voice_channel(message, channel)

    async def _join_voice_channel(self, message: discord.Message,
                                  channel) -> None:
        """Join `channel`: the shared join routine for `!join` and for
        natural-language requests. Already-connected handling, live
        ConvAI first, turn-based fallback. Replies in text about what
        happened — a failure is said plainly, never left hanging."""
        vc = self._voice_client
        if vc is not None and vc.is_connected():
            if vc.channel == channel:
                session = getattr(self, "convai_session", None)
                if session is not None and session.live:
                    await self._send_text(
                        message.channel,
                        "I'm already talking live in your voice channel.")
                    return
                if getattr(self, "voice_session", None) is not None:
                    await self._send_text(message.channel, "I'm already in your voice channel.")
                    return
                # Connected but no listener attached — attach turn-based.
                listen_msg = await voice_mod.attach_listening(self, vc, channel)
                await self._send_text(message.channel, listen_msg)
                return
            # In a different channel: leave it first so the new session
            # connects fresh (discord.py refuses a second connect).
            if getattr(self, "voice_session", None) is not None:
                await voice_mod.leave_voice(self)
            else:
                try:
                    await vc.disconnect()
                except Exception as exc:  # noqa: BLE001 - disconnect must not crash
                    self.log.warning("Voice disconnect error: %s", exc)
            self._voice_client = None
        # Live ConvAI first; turn-based is the fallback.
        if convai_bridge is not None:
            session, status, note = await convai_bridge.start_convai_session(
                self, channel, message.channel, PATHS["state"])
            if status == "live":
                # Two-bot voice (6 Dec 2026, loop-guard fix): the
                # active partner is decided at join — "both" when the
                # peer is already live in this channel, else this bot
                # alone. Without this, peer turns are disposition
                # "silent" (partner None) until Ben first speaks a
                # both-address in voice — the 6 Dec silence, where
                # the bots never answered each other at all.
                try:
                    if voice_state.peer_voice_live(
                            bridge_dir(), channel.id, self.bot_name):
                        voice_state.set_active_partner(
                            bridge_dir(), channel.id, "both")
                    else:
                        voice_state.set_active_partner(
                            bridge_dir(), channel.id, self.bot_name)
                except Exception as exc:  # noqa: BLE001 - best effort
                    self.log.debug("Voice partner set at join failed: %s",
                                   exc)
                await self._send_text(message.channel, note)
                return
            if status == "needs_confirm":
                self.pending_convai[message.channel.id] = session
                await self._send_text(message.channel, note)
                return
            if status == "error":
                await self._send_text(message.channel, note)
                return
            # "fallback": fall through to turn-based below; the note is
            # prepended to the join message so Ben knows why.
            await self._join_turn_based(message, channel, prefix=note + " ")
            return
        await self._join_turn_based(message, channel)

    async def _handle_voice_join_intent(self, message: discord.Message,
                                        text: str) -> bool:
        """Natural-language voice join/leave (6 Dec 2026, #bots-chat):
        "OtherBot can you join voice channel pls" must ACT, not ask
        the LLM "which channel?" and then stall. Runs after the exact
        !join/!leave check and before the presence/orchestrator paths,
        so a join request never reaches the model and "the one I am on"
        never becomes a member-name search. Returns True when handled
        (including a plain failure reply); False when the text is not a
        voice join/leave request."""
        low = (text or "").strip()
        if not low:
            return False
        # A voice join/leave naming ONLY the other bot is the other
        # bot's to answer (8 Dec 2026 — see _handle_voice_command).
        # Consumed silently (True) so the message never falls through
        # to the LLM as chat. The raw message content carries the
        # name — `text` here is already addressing-stripped. Server
        # channels only: in a DM there is no other bot to answer.
        if (message.guild is not None
                and await self._addressed_to_other(message, message.content or "")):
            self.log.info("Voice intent names %s, not @%s — ignoring",
                          self.other_display, self.bot_cfg["name"])
            return True
        # A reply to the bot's own "which channel?" question: the
        # message is a channel answer first, whatever else it says.
        if self.pending_voice_join.get(message.channel.id):
            del self.pending_voice_join[message.channel.id]
            target = voice_mod.detect_pending_voice_answer(low)
            if target is not None:
                if not self._claim_ben_reply(getattr(message, "id", None),
                                             message.content or ""):
                    self.log.info("Voice answer already handled for "
                                  "message %s — skipping duplicate",
                                  message.id)
                    return True
                if message.guild is None:
                    await self._send_text(
                        message.channel,
                        "Voice join only works in a server channel — join a voice "
                        "channel there first, then type !join.")
                    return True
                return await self._join_voice_target(message, target,
                                                     asked=True)
            # Not a channel answer: the question lapses, and the
            # message takes its normal path below.
        # A !join/!leave command embedded in a longer message
        # ("OtherBot and Jarvis !leave", "<@id> !join"): the
        # exact-match check in on_message only catches a bare
        # command, so a named command fell through to the LLM
        # instead of acting (6 Dec 2026).
        cmd = voice_mod.detect_embedded_voice_command(low)
        if cmd is not None:
            await self._handle_voice_command(message, cmd)
            return True
        intent = voice_mod.detect_voice_join_intent(low)
        if intent is None:
            return False
        if message.guild is None:
            if not self._claim_ben_reply(getattr(message, "id", None), message.content or ""):
                self.log.info("Voice intent already handled for message "
                              "%s — skipping duplicate", message.id)
                return True
            await self._send_text(
                message.channel,
                "Voice join only works in a server channel — join a voice "
                "channel there first, then type !join.")
            return True
        kind, name = intent
        if kind == "leave":
            await self._handle_voice_command(message, "!leave")
            return True
        if kind == "join-maybe":
            # Bare "join X": only a join when X is actually a voice
            # channel here — otherwise this is not a voice request at
            # all ("join the VR poll") and the message takes its normal
            # path. Never ask about a channel that does not exist.
            channel, _amb = voice_mod.resolve_voice_channel(
                list(getattr(message.guild, "voice_channels", []) or []),
                name)
            if channel is None:
                return False
            # One reply per message (7 Dec 2026, item 8c): a
            # redelivered voice request must not join or confirm
            # twice. Claimed only once the request is known to act
            # (a join-maybe with no matching channel falls through
            # to chat, and the main flow claims it there instead).
            if not self._claim_ben_reply(getattr(message, "id", None), message.content or ""):
                self.log.info("Voice intent already handled for message "
                              "%s — skipping duplicate", message.id)
                return True
            await self._join_voice_channel(message, channel)
            return True
        if not self._claim_ben_reply(getattr(message, "id", None), message.content or ""):
            self.log.info("Voice intent already handled for message %s — "
                          "skipping duplicate", message.id)
            return True
        return await self._join_voice_target(message, intent, asked=False)

    async def _join_voice_target(self, message: discord.Message,
                                 target, asked: bool) -> bool:
        """Join the channel a voice-join intent points at. target is
        ("join", name) / ("join-self", None) / ("join-any", None).
        `asked` is True when this answers the bot's own "which
        channel?" question. Always returns True: a failure to join is
        a plain reply, never a fall-through to the LLM."""
        kind, name = target
        if kind == "join":
            channel, ambiguous = voice_mod.resolve_voice_channel(
                list(getattr(message.guild, "voice_channels", []) or []),
                name)
            if channel is not None:
                await self._join_voice_channel(message, channel)
                return True
            if ambiguous:
                names = ", ".join(c.name for c in ambiguous[:5])
                self.pending_voice_join[message.channel.id] = True
                await self._send_text(
                    message.channel,
                    f"More than one voice channel matches {name!r}: {names} — which one?")
                return True
            if asked:
                # The answer named no channel: one plain reply, and the
                # question lapses (it was already consumed above).
                await self._send_text(
                    message.channel,
                    f"I don't see a voice channel called {name!r} here.")
                return True
            self.pending_voice_join[message.channel.id] = True
            await self._send_text(
                message.channel,
                f"I don't see a voice channel called {name!r} here — which one should I join?")
            return True
        # join-self / join-any: the author's own voice channel, read
        # from the Discord API — never a name search for the author.
        channel = voice_mod.author_voice_channel(message.author)
        if channel is None:
            self.pending_voice_join[message.channel.id] = True
            await self._send_text(
                message.channel,
                "You're not in a voice channel right now — which one should I join? Say the channel name.")
            return True
        await self._join_voice_channel(message, channel)
        return True

    async def _join_turn_based(self, message: discord.Message, channel,
                               prefix: str = "") -> None:
        """Turn-based !join (voice.py): connect + attach the listener,
        then tell Ben the bot will speak its replies aloud. `prefix`
        carries the ConvAI fallback reason when one applies."""
        try:
            ok, reason = voice_mod.voice_available()
            if ok:
                from discord.ext import voice_recv
                self._voice_client = await channel.connect(cls=voice_recv.VoiceRecvClient)
            else:
                self.log.warning("Voice receive unavailable (%s); joining speak-only", reason)
                self._voice_client = await channel.connect()
        except Exception as exc:  # noqa: BLE001 - join failure is a plain reply
            self.log.warning("Could not join voice channel %s: %s", channel, exc)
            self._voice_client = None
            await self._send_text(
                message.channel,
                "I couldn't join the voice channel — check I have permission "
                "to connect and speak there.",
            )
            return
        listen_msg = await voice_mod.attach_listening(self, self._voice_client, channel)
        await self._send_text(
            message.channel,
            f"{prefix}Joined {channel.name} — I'll speak my replies out loud here. "
            f"{listen_msg} Type !leave when you're done.",
        )

    def _cleanup_tts_file(self, path: str, err: Exception | None) -> None:
        if err:
            self.log.warning("Voice playback error: %s", err)
        try:
            os.unlink(path)
        except OSError:
            pass

    async def _speak_reply(self, text: str) -> None:
        """Speak a direct-LLM reply into the joined voice channel (if any),
        in addition to the text that was already sent. No-op when not in
        a voice channel. TTS failure just means text-only."""
        vc = self._voice_client
        if vc is None or not vc.is_connected():
            return
        audio = await asyncio.to_thread(
            media.tts_bytes, text, media.VOICE_IDS[self.bot_name])
        if audio is None:
            self.log.warning("TTS failed; reply was sent as text only")
            return
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
                tmp.write(audio)
                tmp_path = tmp.name
            if vc.is_playing():
                vc.stop()
            source = discord.FFmpegPCMAudio(tmp_path, executable=FFMPEG_PATH)
            vc.play(source, after=lambda err: self._cleanup_tts_file(tmp_path, err))
        except Exception as exc:  # noqa: BLE001 - speak failure must not crash
            self.log.warning("Could not play TTS audio: %s", exc)
            if tmp_path:
                self._cleanup_tts_file(tmp_path, None)

    async def _process_attachments(self, message: discord.Message
                                   ) -> tuple[list[str], list[str]]:
        """Transcribe voice/audio attachments and describe image ones.

        Returns (media_lines, problems): lines like "[voice] ..." /
        "[photo] ..." for the inbox, and plain-English notes about anything
        that could not be handled. Never raises."""
        lines: list[str] = []
        problems: list[str] = []
        for att in message.attachments:
            name = att.filename or "attachment"
            ext = Path(name).suffix.lower().lstrip(".")
            ctype = (att.content_type or "").lower()
            if (att.size or 0) > MAX_ATTACHMENT_BYTES:
                problems.append(f"[attachment skipped] {name} is over the 5 MB cap.")
                continue
            is_audio = ext in AUDIO_EXTS or ctype.startswith("audio/")
            is_image = ext in IMAGE_EXTS or ctype.startswith("image/")
            if not is_audio and not is_image:
                problems.append(f"[attachment skipped] {name} is not a voice note or photo I can read.")
                continue
            try:
                data = await att.read()
            except discord.DiscordException as exc:
                self.log.warning("Could not download attachment %s: %s", name, exc)
                problems.append(f"[attachment] I couldn't download {name}.")
                continue
            if is_audio:
                transcript = await asyncio.to_thread(
                    media.stt_text, data, ctype or "audio/ogg")
                if transcript:
                    lines.append(f"[voice] {transcript}")
                else:
                    problems.append(
                        "[voice note] I couldn't transcribe that voice note — "
                        "speech-to-text failed. Could you send it as text instead?")
            else:
                if not self.opencode_key and not self.gemini_key:
                    problems.append(
                        f"[photo] I can't describe {name} — no LLM API key is set, "
                        "so image description is off. Set OPENCODE_API_KEY or "
                        "GEMINI_API_KEY to turn it on.")
                    continue
                desc = await asyncio.to_thread(
                    describe_image, self, data, ctype or "image/jpeg",
                    "Describe this image briefly: what is in it, and any text visible.")
                if desc:
                    lines.append(f"[photo] {desc}")
                else:
                    problems.append(
                        f"[photo] I couldn't describe {name} — the image check failed. "
                        "Try again, or describe it in words?")
        return lines, problems

    @staticmethod
    def _is_image_request(text: str) -> bool:
        """True when the text asks for an image (by meaning — see
        orchestrator.detect_media_intent)."""
        intent = detect_media_intent(text)
        return intent is not None and intent["kind"] in ("image", "both")

    @staticmethod
    def _is_video_request(text: str) -> bool:
        """True when the text asks for a video (by meaning)."""
        intent = detect_media_intent(text)
        return intent is not None and intent["kind"] in ("video", "both")

    @staticmethod
    def _video_prompt(text: str) -> str:
        prompt = text.strip()
        if prompt.lower().startswith("/video"):
            prompt = prompt[len("/video"):].strip()
        return prompt

    async def _send_generated_image(self, message: discord.Message,
                                    where: str, prompt: str) -> None:
        """Generate one image from `prompt` and send it as a file
        attachment. The outcome is appended to the inbox. Order: the
        free Pollinations tier first — it waits out a 402 rate limit
        or a 503 service-unavailable and retries once internally. A
        rate-limited free tier is a
        "busy, try again in a minute" answer — it never falls through
        to Gemini, whose depleted-prepayment 402 used to surface as a
        billing error (6 Dec 2026: Jarvis answered the billing error
        on Telegram while OtherBot's Pollinations call, seconds
        later, worked). Gemini is the fallback only when Pollinations
        fails for another reason, and a Gemini failure is reported
        generically — a billing error is never surfaced for image
        generation, because the free path exists."""
        image = await asyncio.to_thread(
            media.pollinations_generate_image, prompt)
        via = "Pollinations (free tier)"
        if image is None and "rate limit" in (media.last_error or "").lower():
            reply = ("The free image service is busy right now (one image at "
                     "a time) — try again in a minute?")
            self.append_reply_block(where, reply)
            await self._send_text(message.channel, reply)
            return
        if image is None and self.gemini_key:
            image = await asyncio.to_thread(
                media.gemini_generate_image, self.gemini_key, prompt)
            via = "Gemini"
        if image is None:
            reply = ("I couldn't generate that image just now — the image "
                     "service failed. Try again in a bit?")
            self.append_reply_block(where, reply)
            await self._send_text(message.channel, reply)
            return
        self.append_reply_block(where, f"[image] {prompt} (image sent, via {via})")
        try:
            await message.channel.send(file=discord.File(io.BytesIO(image), filename="image.jpg"))
        except discord.DiscordException as exc:
            self.log.warning("Could not send generated image: %s", exc)

    async def _send_generated_video(self, message: discord.Message,
                                    where: str, prompt: str) -> None:
        """Generate one short video from `prompt` and send it as a file
        attachment. The outcome is appended to the inbox. Free first:
        Agnes AI free tier (AGNES_API_KEY, no card), then Pollinations
        as the paid fallback. A clip takes a couple of minutes on the
        free tier (queue + render); without any video key the bot tells
        Ben how to get the free Agnes key."""
        await self._send_text(message.channel, "Rendering that video — it can take a couple of minutes on the free tier…")
        video = await asyncio.to_thread(media.generate_video, prompt)
        if video is None:
            err = media.last_error or "the video service failed"
            if "api key" in err.lower():
                reply = ("Video needs a free API key — easiest is Agnes AI: sign up "
                         "free (no card) at platform.agnes-ai.com, create an API key, "
                         "and hand it to Muse. Pollinations is the paid fallback "
                         "(about $0.05 per video).")
            else:
                reply = (f"I couldn't generate that video just now ({err}). "
                         "Try again in a bit?")
            self.append_reply_block(where, reply)
            await self._send_text(message.channel, reply)
            return
        self.append_reply_block(where, f"[video] {prompt} (video sent, via {media.last_video_provider or 'video service'})")
        try:
            await message.channel.send(file=discord.File(io.BytesIO(video), filename="video.mp4"))
        except discord.DiscordException as exc:
            self.log.warning("Could not send generated video: %s", exc)

    async def _handle_media_request(self, message: discord.Message,
                                    where: str, text: str,
                                    intent: dict | None = None,
                                    kind: str | None = None,
                                    prompt: str | None = None) -> bool:
        """Generate media for Ben's text. Returns True when the text
        was a media request (handled here). Three ways in: `intent`
        (a detect_media_intent result), `kind` + `prompt` (a
        pending-media follow-up, or a route the orchestrator's media
        judgment chose), or nothing (detect it here). A bare request
        asks Ben for a prompt and remembers the open request (pending
        media, per channel); "random" invents a prompt and generates.
        "both" generates one image AND one video (same prompt). The
        request itself is relayed to the inbox once, here."""
        if intent is None and kind is None:
            intent = detect_media_intent(text)
            if intent is None:
                return False
            kind = intent["kind"]
        if kind is None:
            kind = intent["kind"]
        self.relay_ben(str(message.author), str(message.author.id), where, text)
        if intent is not None and intent["bare"]:
            if kind == "both":
                reply = ("What should I make? Send a description for the image "
                         "and the video — or just say 'whatever you want' and "
                         "I'll pick something fun.")
            elif kind == "image":
                reply = ("What should I draw? Send a description, e.g. /image a "
                         "dark navy cyber-otter in a VR world — or just say "
                         "'whatever you want' and I'll pick something fun.")
            else:
                reply = ("What should the video show? Send a description, e.g. "
                         "/video a dark navy cyber-otter waving — or just say "
                         "'whatever you want' and I'll pick something fun.")
            botchat.set_pending_media(bridge_dir(), message.channel.id,
                                      kind, self.bot_name)
            self.append_reply_block(where, reply)
            await self._send_text(message.channel, reply)
            return True
        if prompt is None:
            if intent is not None and intent["random"]:
                prompt = invent_media_prompt()
            elif intent is not None:
                # The raw request text is NOT a generation prompt
                # (framing, meta-talk, names the generator cannot
                # picture): build a proper one. A reply's parent
                # resolves who "this" is about.
                _, parent_text = await self._reply_parent(message)
                prompt = build_media_prompt(intent["prompt"], kind,
                                            parent_text)
            else:
                _, parent_text = await self._reply_parent(message)
                prompt = build_media_prompt(text, kind, parent_text)
        self.log.info("Media request (%s) from Ben (%s): %.80s",
                      kind, where, prompt)
        if kind == "both":
            await self._send_generated_image(message, where, prompt)
            await self._send_generated_video(message, where, prompt)
            return True
        if kind == "image":
            await self._send_generated_image(message, where, prompt)
            return True
        await self._send_generated_video(message, where, prompt)
        return True

    async def _handle_image_generation(self, message: discord.Message,
                                       where: str, text: str) -> bool:
        """Generate an image if Ben's text asks for one. Returns True
        when handled. Delegates to _handle_media_request (which also
        covers "both")."""
        intent = detect_media_intent(text)
        if intent is None or intent["kind"] not in ("image", "both"):
            return False
        return await self._handle_media_request(message, where, text,
                                                intent=intent)

    async def _handle_video_generation(self, message: discord.Message,
                                       where: str, text: str) -> bool:
        """Generate a short video if Ben's text asks for one. Returns
        True when handled. Delegates to _handle_media_request."""
        intent = detect_media_intent(text)
        if intent is None or intent["kind"] not in ("video", "both"):
            return False
        return await self._handle_media_request(message, where, text,
                                                intent=intent)

    async def _handle_search(self, message: discord.Message,
                             where: str, text: str) -> bool:
        """Answer a web-search question with live results. Returns True if
        the text was a search request (handled here). Live results (Brave,
        no key) are fed to the direct LLM as context; with no LLM key the raw
        results are sent instead. On a search failure returns False so the
        caller falls through to the normal direct-LLM/relay path."""
        query = search.search_intent(text)
        if query is None:
            return False
        if not query:
            reply = "What should I search for? Send e.g. /search when does Green Hell VR co-op come to Steam?"
            self.append_reply_block(where, reply)
            await self._send_text(message.channel, reply)
            return True
        results = await asyncio.to_thread(search.web_search, query)
        if not results:
            self.log.info("Search found nothing for %r; falling through to normal reply", query[:60])
            return False
        reply = await try_direct_reply(
            self, search.format_search_context(query, results)
            + "\n\nBen's question: " + text,
            suffix="\n\n" + search.format_sources(results))
        if reply is None:
            lines = [f'Here is what I found for "{query}":']
            for item in results:
                snippet = f" — {item['snippet']}" if item.get("snippet") else ""
                lines.append(f"- {item['title']}{snippet} ({item['url']})")
            reply = "\n".join(lines)
        self.append_reply_block(where, reply)
        await self._send_text(message.channel, reply)
        return True

    async def _handle_server_question(self, message: discord.Message,
                                      where: str, text: str) -> bool:
        """Phase 3: answer server/presence questions ("how many people are
        on the server", "is Gareth online", "what is Gareth playing") from
        REAL guild data, not a Gemini guess. Returns True if the text was
        such a question (handled here). Works in a server channel, or in a
        DM when the bot is in exactly one server. The question is
        detected (a cheap regex) before any guild fetch, so ordinary
        messages never pay for the member list."""
        if presence_mod.detect_server_question(text) is None:
            return False
        guild = message.guild
        if guild is None:
            try:
                guilds = list(self.guilds)
            except Exception:  # noqa: BLE001 - no guilds known, fall through
                guilds = []
            if len(guilds) != 1:
                return False
            guild = guilds[0]
        # The author's own member record, for questions about themself
        # ("am I online"): answered from the record directly, never by
        # searching the name "Ben" across the guild (6 Dec 2026).
        author_member = message.author
        get_member = getattr(guild, "get_member", None)
        if callable(get_member):
            found_member = get_member(message.author.id)
            if found_member is not None:
                author_member = found_member
        reply = presence_mod.answer_server_question(
            await presence_mod.get_members(guild),
            getattr(guild, "name", ""), text, ben_display_name="Ben",
            author_member=author_member)
        if reply is None:
            return False
        author_id = str(message.author.id)
        msg_id = new_msg_id()
        append_inbox(format_inbox_block(msg_id, str(message.author), author_id, where, text))
        self.append_reply_block(where, reply)
        await self._send_text(message.channel, reply)
        return True

    async def on_presence_update(self, before: discord.Member,
                                 after: discord.Member) -> None:
        """Phase 3: greet Ben (only Ben) when he comes online or starts a
        game/activity. Rate-limited in presence.PresenceGreeter (once per
        hour per game). The greeting goes to Ben by DM, falling back to
        the last channel he spoke in, and is logged in the inbox.
        Greetings are OFF by default (/greetings controls them)."""
        if not self.ben_id:
            return
        if not botchat.greetings_on(bridge_dir()):
            return
        result = self.presence_greeter.check(before, after, self.ben_id)
        if result is None:
            return
        kind, activity = result
        line = presence_mod.PresenceGreeter.greet_line(self.bot_name, kind, activity)
        sent = False
        try:
            user = await self.fetch_user(int(self.ben_id))
            await user.send(line)
            sent = True
        except Exception as exc:  # noqa: BLE001 - DM may be closed; try the channel
            self.log.warning("Could not DM presence greeting to Ben: %s", exc)
        if not sent and self._last_channel is not None:
            try:
                await self._last_channel.send(line)
                sent = True
            except Exception as exc:  # noqa: BLE001 - greeting must never crash
                self.log.warning("Could not send presence greeting to last channel: %s", exc)
        if sent:
            self.log.info("Presence greeting sent to Ben (%s%s)", kind,
                          f": {activity}" if activity else "")
            msg_id = new_msg_id()
            author_id = self.user.id if self.user else "bot"
            append_inbox(format_inbox_block(
                msg_id, f"{self.bot_cfg['name']} (presence)", author_id,
                "dm", f"[presence] {line}"))

    async def _is_reply_to_me(self, message: discord.Message) -> bool:
        """True if `message` replies to one of this bot's own messages.
        Uses the resolved reference when cached, else fetches it."""
        resolved = await self._resolve_reference(message)
        if resolved is None:
            return False
        author = getattr(resolved, "author", None)
        return (author is not None and self.user is not None
                and author.id == self.user.id)

    async def _is_reply_to_answered_ben(self, message) -> bool:
        """True when `message` is a reply to a Ben message this bot
        already answered (7 Dec 2026, item 8c): the peer's reply to
        Ben's message is not a fresh address to this bot. The parent
        message's id must be in the reply-claim dict (any claimed
        text) and its author must be Ben. Never raises."""
        try:
            resolved = await self._resolve_reference(message)
            if resolved is None:
                return False
            author = getattr(resolved, "author", None)
            if author is None or str(getattr(author, "id", "")) != str(self.ben_id):
                return False
            parent_id = getattr(resolved, "id", None)
            if parent_id is None:
                return False
            return any(key[0] == parent_id
                       for key in self._ben_reply_claims)
        except Exception:  # noqa: BLE001 - a check failure is "not a reply"
            return False

    async def _fanout_final_text(self, result: dict, where: str,
                                 reply_prefix: str | None = None) -> str:
        """Build the final fan-out reply text (combined answer, plus
        the no-credits note, the worker tree and the combiner tag)
        and append it to the inbox. `result` is a run_fan_out /
        resume_fan_out return dict with text set. `reply_prefix`
        (the welcome-back line) goes first when given."""
        reply = result["text"]
        if result["no_credits"] and should_send_fable_note(self):
            reply += "\n" + fable_note_for(self)
        reply += "\n\n" + format_fanout_tree(result["nodes"])
        tag = model_tag(result["combiner"])
        if tag:
            reply += "\n" + tag
        if reply_prefix:
            reply = reply_prefix + "\n" + reply
        self.append_reply_block(where, reply)
        return reply

    async def _deliver_text(self, message: discord.Message, body: str,
                            ref_msg=None) -> bool:
        """Deliver one reply: edit the referenced message when given
        (a confirmation question being answered), else reply to the
        incoming message. Best effort; True when the text reached Ben."""
        if not self._claim_ben_reply(getattr(message, "id", None), body):
            # Already delivered this reply (a resumed fan-out re-run
            # for the same confirmation) — one reply per message.
            self.log.info("Reply already delivered for message %s — "
                          "skipping duplicate", message.id)
            return True
        if ref_msg is not None:
            try:
                await ref_msg.edit(content=body)
                return True
            except discord.DiscordException as exc:
                self.log.warning("Could not edit resumed message: %s", exc)
        try:
            await message.reply(body)
            return True
        except discord.DiscordException as exc:
            self.log.warning("Could not send reply: %s", exc)
            return False

    async def _run_fanout_reply(self, message: discord.Message, text: str,
                                where: str, parts: list[dict],
                                sent=None,
                                peer_context: str | None = None,
                                reply_prefix: str | None = None,
                                subagents: dict | None = None) -> bool:
        """Run a fan-out and deliver it as ONE message: sent with the
        first tree level, edited as nested lines land, ending with the
        combined answer + full tree. `sent` resumes editing an
        existing message (a confirmation question). `peer_context`
        (the other bot's recent server messages) goes to the combiner.
        `subagents` is this channel's /subagents setting (None = the
        defaults: on, up to 3 per message, up to depth 2).
        Returns True when delivered (or when a nested confirmation
        question is shown and pending), False when every part failed
        (caller falls back to a single direct answer) or the question
        never reached Ben."""
        chat_key = message.channel.id

        async def show(body: str) -> bool:
            """Show `body` in the fan-out message: send first, edit
            after. A failed edit leaves the last good version in
            place (never a new message per level)."""
            nonlocal sent
            if sent is not None:
                try:
                    await sent.edit(content=body)
                    return True
                except discord.DiscordException as exc:
                    self.log.warning("Could not edit fan-out message: %s", exc)
                    return False
            try:
                sent = await message.reply(body)
                return True
            except discord.DiscordException as exc:
                self.log.warning("Could not send fan-out message: %s", exc)
                return False

        async def on_progress(nodes) -> None:
            await show(format_fanout_tree(nodes) + INTERIM_SUFFIX)

        setting = subagents or {"on": True, "max": MAX_FANOUT_PARTS,
                                "depth": MAX_FANOUT_DEPTH}
        result = await run_fan_out(self, text, parts,
                                   on_progress=on_progress,
                                   peer_context=peer_context,
                                   max_parts=setting.get("max", MAX_FANOUT_PARTS),
                                   max_depth=setting.get("depth", MAX_FANOUT_DEPTH))
        if result.get("needs_confirmation") is not None:
            nc = result["needs_confirmation"]
            question = format_fanout_confirmation(
                self, nc["proposal"]["reason"], nc["proposal"]["parts"],
                nc["proposal"].get("confirm_question", ""))
            body = format_fanout_tree(result["nodes"]) + "\n\n" + question
            shown = await show(body)
            if not shown and sent is not None:
                # The edit failed: the question still has to reach
                # Ben. One new message (not one per level).
                try:
                    sent = await message.reply(body)
                    shown = True
                except discord.DiscordException as exc:
                    self.log.warning("Could not send fan-out question: %s", exc)
            if shown:
                entry = pending_fanout_entry(
                    text,
                    {"parts": parts,
                     "reason": nc["proposal"]["reason"],
                     "confirm_question": nc["proposal"].get(
                         "confirm_question", ""),
                     "route": "chat_hard", "model": strong_model()},
                    nested=nc)
                if sent is not None:
                    entry["message"] = sent
                self.pending_fanout[chat_key] = entry
                return True
            return False
        if result["text"] is None:
            return False  # every part failed
        final = await self._fanout_final_text(result, where, reply_prefix)
        if not await show(final):
            # Edit/send failed: one fresh reply so the answer arrives.
            try:
                await message.reply(final)
            except discord.DiscordException as exc:
                self.log.warning("Could not send fan-out reply: %s", exc)
        return True

    async def _on_other_bot_message(self, message: discord.Message,
                                    where: str) -> None:
        """A server message from the OTHER bot: reply only when
        bot-chat is on for this channel (or a one-off permission covers
        it) and the loop guard allows it — and only when the message
        addresses this bot by name/mention or as a reply to one of
        its messages. Otherwise stay silent (bot-chat on is the
        default). The other bot's messages are already in the shared
        group context; this handler never relays them to the inbox
        (they are not Ben's words)."""
        text = (message.content or "").strip()
        if not text:
            return
        names = ADDRESS_NAMES[self.bot_name]
        is_mention = self.user in message.mentions if self.user else False
        # A name inside a quoted span is mentioned, not addressed
        # (7 Dec 2026, item 8): the peer quoting Ben's words back
        # ("I don't see a voice channel called 'Jarvis ...'") must
        # not trigger a turn.
        unquoted = _strip_quoted_spans(text)
        addressed = (
            is_mention
            or contains_bot_name(unquoted, names)
            or contains_both_phrase(unquoted)
            or await self._is_reply_to_me(message)
        )
        if not addressed:
            self.log.info("Server message from %s not addressed to @%s — ignoring",
                          self.other_display, self.bot_cfg["name"])
            return
        # A peer message that is a reply to a Ben message this bot
        # already answered is not a fresh address (7 Dec 2026, item
        # 8c): answering it would double-reply to Ben's original
        # message through the bot-chat path.
        if await self._is_reply_to_answered_ben(message):
            self.log.info("Peer message replies to a Ben message already "
                          "answered — ignoring (no double reply)")
            return
        # Bot-chat trigger hygiene (7 Dec 2026, item 6): a turn about
        # the voice session must not be generated or sent once this
        # bot's own voice session has ended — after a session ends
        # the bots kept chattering about the voice chat they were no
        # longer in, from garbled transcripts, and inferred claims
        # about Ben's speaking ability from them. The check runs on
        # the peer's message before generating, and again on the
        # generated reply before sending (a reply can drift onto the
        # voice topic even when the peer's message did not).
        if (voice_mod.is_voice_session_topic(text)
                and not self._live_convai_in_channel(message.channel.id)):
            self.log.info("Bot-chat turn skipped: peer message is about "
                          "the voice session and this bot has no live "
                          "voice session in channel %s",
                          message.channel.id)
            return
        if not botchat.claim_bot_turn(bridge_dir(), message.channel.id,
                                      self.bot_name):
            self.log.info("Bot-chat turn not available in channel %s (off or "
                          "loop guard) — ignoring %s's message",
                          message.channel.id, self.other_display)
            return
        self.log.info("Replying to %s in channel %s (bot-chat turn)",
                      self.other_display, message.channel.id)
        clean = text
        if is_mention and self.user:
            clean = re.sub(rf"<@!?{self.user.id}>", "", clean).strip()
        clean = strip_leading_name(clean, names)
        if not clean:
            return
        # The other bot's message is the prompt: answer it directly
        # (peer context is this bot's own recent messages plus the
        # question itself, so the combiner/direct path sees it).
        peer_context = self.peer_context(message.channel.id)
        reply = await try_direct_reply(self, clean, annotate=False,
                                       extra_context=peer_context)
        if reply is None:
            return
        if (voice_mod.is_voice_session_topic(reply)
                and not self._live_convai_in_channel(message.channel.id)):
            self.log.info("Bot-chat reply skipped: generated reply is "
                          "about the voice session and this bot has no "
                          "live voice session in channel %s",
                          message.channel.id)
            return
        if not self._claim_ben_reply(getattr(message, "id", None), text):
            self.log.info("Bot-chat reply already sent for message %s — "
                          "skipping duplicate", message.id)
            return
        self.append_reply_block(where, reply)
        await self._send_text(message.channel, reply)

    async def _handle_botchat_control(self, message: discord.Message,
                                      text: str, where: str,
                                      action: str | None = None) -> None:
        """Apply a bot-chat control instruction (command or plain
        words) from Ben in a server: /botchat on|off (or the plain-word
        equivalents) turns bot-to-bot talk on/off for this channel. The
        setting is shared, so the first bot to claim the action
        applies it and confirms; the other bot stays silent (the
        claim dedups the two bots processing the same message).
        `action` is the already-parsed verb when the caller is the
        /botchat command handler — it must be used as-is, because
        detect_botchat_off("off") is False (the bare verb matches no
        plain-words off-phrase), so deriving the action from the verb
        would turn "/botchat off" ON. When `action` is None the action
        is derived from the plain-words text."""
        if action is None:
            action = "off" if detect_botchat_off(text) else "on"
        applied = botchat.claim_control(
            bridge_dir(), message.channel.id, action, self.bot_name)
        if not applied:
            # The other bot already claimed this action (same message,
            # both bots processing it) — stay silent, one confirmation.
            self.log.info("Bot-chat %s already claimed by the other bot — silent",
                          action)
            return
        self.log.info("Bot-chat turned %s in channel %s by Ben",
                      action, message.channel.id)
        reply = self.botchat_confirm.get(action, "")
        if reply:
            self.append_reply_block(where, reply)
            await self._send_text(message.channel, reply)

    async def _handle_voicechat_control(self, message: discord.Message,
                                        text: str, where: str,
                                        action: str | None = None) -> None:
        """Apply a voice-chat control instruction (command or plain
        words) from Ben in a server: /voicechat on|off (or the
        plain-word stop phrases) turns bot-to-bot VOICE chat on/off
        for this channel. The setting is shared, so the first bot to
        claim the action applies it and confirms; the other bot stays
        silent (the claim dedups the two bots processing the same
        message). Mirrors _handle_botchat_control; `action` is the
        already-parsed verb when the caller is the /voicechat command
        handler — it must be used as-is, because
        detect_voicechat_off("off") is False (the bare verb matches
        no plain-words off-phrase), so deriving the action from the
        verb would turn "/voicechat off" ON."""
        if action is None:
            action = "off" if detect_voicechat_off(text) else "on"
        applied = botchat.claim_voicechat_control(
            bridge_dir(), message.channel.id, action, self.bot_name)
        if not applied:
            # The other bot already claimed this action (same message,
            # both bots processing it) — stay silent, one confirmation.
            self.log.info("Voice-chat %s already claimed by the other bot — silent",
                          action)
            return
        self.log.info("Voice-chat turned %s in channel %s by Ben",
                      action, message.channel.id)
        reply = self.voicechat_confirm.get(action, "")
        if reply:
            self.append_reply_block(where, reply)
            await self._send_text(message.channel, reply)

    def _live_convai_in_channel(self, channel_id) -> bool:
        """True when this bot has a live ConvAI session whose text
        channel is `channel_id` — the voice session the plain-words
        voicechat stop applies to."""
        session = getattr(self, "convai_session", None)
        if session is None or not getattr(session, "live", False):
            return False
        text_channel = getattr(session, "text_channel", None)
        return (text_channel is not None
                and getattr(text_channel, "id", None) == channel_id)

    async def _notify_voicechat_toggle(self, channel_id, on: bool) -> None:
        """Tell this bot's live voice agent (if any, in this channel)
        that Ben flipped the voicechat switch — so it stops (or
        resumes) answering the other bot without a rejoin. Best
        effort; no-op when no session is live here."""
        session = getattr(self, "convai_session", None)
        if session is None or not getattr(session, "live", False):
            return
        text_channel = getattr(session, "text_channel", None)
        if text_channel is None or getattr(text_channel, "id", None) != channel_id:
            return
        try:
            await session.notify_voicechat(on)
        except Exception as exc:  # noqa: BLE001 - notice is best effort
            self.log.debug("Voicechat toggle notice failed: %s", exc)

    async def _handle_ask_other(self, message: discord.Message,
                                ask: dict, where: str) -> None:
        """Ben asked this bot to ask the other bot something: set the
        one-off permission, then post the question to the server
        addressed to the other bot. The other bot answers the posted
        question (one turn); this bot does not answer Ben's question
        itself."""
        botchat.set_one_off(bridge_dir(), message.channel.id, ask["other"],
                            self.bot_name)
        question = botchat.format_ask_message(self.other_display,
                                              ask["question"])
        self.log.info("Asking %s (one-off): %s", self.other_display,
                      ask["question"])
        self.append_reply_block(where, question)
        await self._send_text(message.channel, question)

    async def _priority_gate_or_silent(self, channel_id,
                                       message_id) -> bool:
        """True when this bot should answer a general (neither-named)
        message or bare action command in this channel: it is the
        first-priority bot (it writes a claim first), priority is
        "both", or the first bot has not claimed the message within a
        moment (the fallback — the first bot is down or stuck).
        False means stay silent; the first-priority bot is handling
        it. The gate is given since_ts (receipt time of Ben's
        message) so that a first bot which already replied without a
        visible claim is still detected: its reply in the shared
        group context counts as handling it (6 Dec 2026 bare-/help
        incident on Telegram)."""
        since_ts = time.time()
        verdict = await asyncio.to_thread(
            botchat.priority_gate, bridge_dir(), channel_id, message_id,
            self.bot_name, since_ts)
        if verdict == "no_claim":
            # Both bots got the message at once and the first bot may
            # not have written its claim yet — give it a moment
            # before falling back to answering.
            deadline = (time.monotonic()
                        + botchat.PRIORITY_CLAIM_WAIT_SECONDS)
            while verdict == "no_claim" and time.monotonic() < deadline:
                await asyncio.sleep(0.1)
                verdict = await asyncio.to_thread(
                    botchat.priority_gate, bridge_dir(), channel_id,
                    message_id, self.bot_name, since_ts)
            if verdict == "no_claim":
                # Still no claim: the first bot is down or stuck, so
                # this bot answers anyway (the fallback).
                self.log.info(
                    "Priority: no claim from %s for message %s in "
                    "channel %s after %.0fs — answering as fallback",
                    botchat.priority_setting(bridge_dir(), channel_id),
                    message_id, channel_id,
                    botchat.PRIORITY_CLAIM_WAIT_SECONDS)
                verdict = "answer"
        if verdict != "answer":
            self.log.info("Priority: %s answers general messages first "
                          "in channel %s — staying silent for message %s",
                          botchat.priority_setting(bridge_dir(), channel_id),
                          channel_id, message_id)
            return False
        return True

    def _settings_confirm(self, channel_id, via_general: bool) -> bool:
        """Whether this bot sends the confirmation reply for a
        settings command in this channel. An addressed command (or a
        DM) is always confirmed by this bot; a bare one in a server
        (via_general) is confirmed only by the first-priority bot
        (with priority "both", both confirm)."""
        if not via_general:
            return True
        return botchat.should_confirm_settings(bridge_dir(), channel_id,
                                               self.bot_name)

    async def _handle_help(self, message: discord.Message,
                           where: str) -> None:
        """Handle /help (Ben only). Lists every command, plus how to
        address the bot in a server. DMs always answer. In a server a
        BARE /help is the "neither named" case — only the
        first-priority bot answers it (with the fallback if it does
        not); /help addressed to one bot (@mention, name, or reply)
        gets only that bot; /help addressed to the other bot gets
        silence from this bot."""
        reply = HELP_TEXTS.get(self.bot_name, HELP_TEXTS["otherbot"])
        self.append_reply_block(where, reply)
        await self._send_text(message.channel, reply)

    async def on_message(self, message: discord.Message) -> None:
        # TEMPORARY (6 Dec 2026, Symptom B): log EVERY message this bot
        # receives — author id + text snippet — so we can tell whether
        # bot-to-bot messages are delivered at all. Remove once
        # bot-chat delivery is confirmed or replaced.
        self.log.info("Message received: author %s (bot=%s) in channel %s: %r",
                      message.author.id, message.author.bot,
                      message.channel.id, (message.content or "")[:80])
        # A message from a bot: only the OTHER bot's messages take the
        # bot-to-bot path (and only when bot-chat allows it); every
        # other bot is ignored.
        if message.author.bot:
            if (self.other_bot_id is not None
                    and str(message.author.id) == str(self.other_bot_id)
                    and message.guild is not None):
                where = (f"#{message.channel.name} in {message.guild.name} "
                         f"(channel {message.channel.id})")
                await self._on_other_bot_message(message, where)
            return
        is_dm = message.guild is None
        is_mention = self.user in message.mentions if self.user else False
        raw_text = message.content.strip()
        author_id = str(message.author.id)

        if not self.ben_id:
            self.log.info(
                "Ignoring message from %s (id %s) — BEN_DISCORD_ID not set. "
                "Ben: this id is yours if this is you; put it in config.json.",
                message.author, author_id,
            )
            return
        if author_id != self.ben_id:
            self.log.info("Ignoring message from non-Ben user %s (id %s)", message.author, author_id)
            return

        # Ben spoke in this server: the bot-to-bot turn count resets
        # (and a stale one-off permission lapses).
        if not is_dm:
            botchat.note_ben_message(bridge_dir(), message.channel.id)
            # Ben's own words in this server go into the shared context
            # too (6 Dec 2026, voice<->text sharing): the voice agent
            # reads the recent thread when a session starts, and the
            # text bot needs Ben's lines to answer about the voice
            # session. DMs stay out of the file, as before.
            if raw_text:
                botchat.record_group_message(bridge_dir(),
                                             message.channel.id, "Ben",
                                             raw_text)

        # A pending "which voice channel?" question (6 Dec 2026): Ben's
        # reply is directed at the bot by context, even without its
        # name — check it BEFORE the addressing gate, so "the one I am
        # on pls" joins instead of needing a name or the judge. The
        # pending entry is consumed by the check either way (a
        # non-answer lapses the question and the message takes its
        # normal path below) — EXCEPT when the message names the
        # OTHER bot only (7 Dec 2026, item 8b): that message is the
        # other bot's to answer, and it must not consume this bot's
        # pending question (the 00:06 incident: "Jarvis what did I
        # say in voice channel btw" consumed OtherBot's pending
        # question and produced a channel-name misparse).
        if self.pending_voice_join.get(message.channel.id):
            if not is_dm and await self._addressed_to_other(message, raw_text):
                self.log.info("Pending voice question left in place — "
                              "message names %s", self.other_display)
            else:
                pre_text = raw_text
                if is_mention and self.user:
                    pre_text = re.sub(rf"<@!?{self.user.id}>", "", pre_text).strip()
                pre_text = strip_leading_name(pre_text, ADDRESS_NAMES[self.bot_name])
                if await self._handle_voice_join_intent(message, pre_text):
                    return

        # A voice-message attachment with no text cannot carry a name,
        # so addressing is impossible: a BARE voice note in a server is
        # the "neither named" case (only the first-priority bot
        # answers it — the gate runs after the transcript check);
        # replying to one bot's message with a voice note addresses it
        # to that bot only. (A voice note WITH a caption is a normal
        # text message — the caption decides.)
        has_audio = any(
            (a.content_type or "").startswith("audio/")
            or (a.filename or "").lower().endswith(
                (".ogg", ".mp3", ".wav", ".m4a", ".opus"))
            for a in message.attachments)
        audio_only = has_audio and not raw_text
        if not is_dm and audio_only:
            if await self._is_reply_to_other(message):
                self.log.info("Server voice note from Ben replies to %s — ignoring",
                              self.other_display)
                return
            # Bare voice note, or a reply to this bot: both / this bot
            # answer. Fall through as addressed.
            addressed = True
        elif not is_dm:
            # Server channels: reply ONLY when addressed to THIS bot —
            # by @mention, by name, or as a reply to one of its own
            # messages. Exception: a message addressed to BOTH bots
            # ("both of you", "you two", "you guys", "you all", "you
            # both", or naming both bots) is addressed to both, so both
            # answer. A voice join/leave request addressed to both
            # ("Bots join voice channel pls", "both leave voice") is
            # addressed to both too — see voice.addresses_both_bots
            # (6 Dec 2026: "Bots join voice channel pls" joined only
            # the first-priority bot). DMs are always addressed.
            addressed = (
                is_mention
                or contains_bot_name(raw_text, ADDRESS_NAMES[self.bot_name])
                or contains_both_phrase(raw_text)
                or voice_mod.addresses_both_bots(raw_text)
                or await self._is_reply_to_me(message)
                or self._role_mentions_me(message)
            )
        else:
            addressed = True

        # True when the message reaches the main flow below through
        # smart addressing (not addressed to this bot by
        # @mention/name/reply): the "neither named" general case,
        # answered by the first-priority bot only. Settings commands
        # arriving this way are NOT gated (both bots apply them; only
        # the first-priority bot confirms).
        via_general = False
        if not addressed:
            # Not addressed to this bot. Exceptions, in order, before
            # silence: (1) a bot-chat control phrase with no name —
            # only OtherBot acts on it (the setting is shared, so
            # one confirmation is enough; Jarvis stays silent, and
            # neither bot runs the judgment on a control phrase);
            # (2) a bare /help — the first-priority bot answers it;
            # /help addressed to the other bot stays silent; (3) a
            # pending fan-out confirmation this bot is waiting on
            # ("yes"/"no"); (4) a message naming the OTHER bot but not
            # this one — the other bot handles it; (5) smart
            # addressing: the strong model judges whether the message
            # is directed at the bots at all.
            low_raw = raw_text.lower()
            # Voice-chat stop in plain words (6 Dec 2026, Ben: the
            # bots would not stop talking to each other in voice):
            # with a live voice session in this channel, "stop
            # talking to each other" / "you two stop" turns bot-to-bot
            # VOICE chat off — not text bot-chat, which keeps its
            # existing meaning below when no session is live.
            if (detect_voicechat_off(raw_text)
                    and self._live_convai_in_channel(message.channel.id)):
                where = (f"#{message.channel.name} in {message.guild.name} "
                         f"(channel {message.channel.id})")
                self.relay_ben(str(message.author), author_id, where, raw_text)
                await self._handle_voicechat_control(message, raw_text, where)
                return
            if detect_botchat_off(raw_text) or detect_botchat_on(raw_text):
                if self.bot_name == "otherbot":
                    where = (f"#{message.channel.name} in {message.guild.name} "
                             f"(channel {message.channel.id})")
                    self.relay_ben(str(message.author), author_id, where, raw_text)
                    await self._handle_botchat_control(message, raw_text, where)
                else:
                    self.log.info("Bot-chat control phrase in server, not "
                                  "addressed — OtherBot handles it, ignoring")
                return
            if low_raw == "/help" or low_raw.startswith("/help "):
                if await self._addressed_to_other(message, raw_text):
                    self.log.info("Ignoring /help from Ben in server — addressed to %s",
                                  self.other_display)
                    return
                # Bare /help: the "neither named" case — only the
                # first-priority bot answers it.
                if not await self._priority_gate_or_silent(
                        message.channel.id, message.id):
                    return
                where = (f"#{message.channel.name} in {message.guild.name} "
                         f"(channel {message.channel.id})")
                self.relay_ben(str(message.author), author_id, where, raw_text)
                await self._handle_help(message, where)
                return
            if (self.pending_fanout.get(message.channel.id) is not None
                    and parse_confirmation(raw_text) is not None):
                # Fall through to the main flow, which answers the
                # pending confirmation below.
                pass
            elif await self._addressed_to_other(message, raw_text):
                self.log.info("Server message names %s, not @%s — ignoring",
                              self.other_display, self.bot_cfg["name"])
                return
            else:
                # GATE FIRST (6 Dec 2026): only the first-priority bot
                # judges whether a neither-named message is directed at
                # the bots. Two independent judgments can disagree —
                # one bot's call times out while the other answers —
                # so the gate decides who judges at all. Settings
                # commands are exempt: both bots apply them (only the
                # first-priority bot confirms; the dispatch below
                # handles that via via_general).
                if not _is_settings_command(raw_text):
                    if not await self._priority_gate_or_silent(
                            message.channel.id, message.id):
                        return
                verdict = await judge_addressed(self, raw_text)
                if verdict is None:
                    # No judge available (no key): stay silent.
                    self.log.info("Smart addressing: not directed/unsure (%s) — "
                                  "ignoring", "no verdict")
                    return
                if verdict.get("fallback"):
                    # Judgment itself failed/timed out: do NOT silently
                    # drop Ben's message — answer anyway.
                    self.log.info("Smart addressing: judgment failed for %r — "
                                  "answering anyway", raw_text[:60])
                    via_general = True
                elif verdict["directed"] and verdict["confidence"] >= 0.5:
                    self.log.info("Smart addressing: directed (confidence %.2f) "
                                  "for %r — answering", verdict["confidence"],
                                  raw_text[:60])
                    via_general = True
                else:
                    self.log.info("Smart addressing: not directed/unsure (%s) — "
                                  "ignoring", verdict)
                    return

        # "One of you" (6 Dec 2026): Ben asked for a SINGLE actor —
        # even when both names appear in the text, only the
        # first-priority bot answers. Priority "both" keeps both
        # answering; a message naming only one bot is that bot's alone.
        # DMs are exempt: only this bot is in a DM, so silencing it
        # would leave nobody to answer.
        if (not is_dm and addressed
                and contains_one_of_you_phrase(raw_text)
                and is_addressed_to_both(
                    raw_text, ADDRESS_NAMES[self.bot_name],
                    self.other_address_names)):
            priority = botchat.priority_setting(
                bridge_dir(), message.channel.id)
            if priority != "both" and priority != self.bot_name:
                self.log.info("One-of-you request in server — %s is priority, ignoring",
                              priority)
                return

        # Remember where Ben last spoke — fallback destination for
        # presence greetings (phase 3) if his DMs are closed.
        self._last_channel = message.channel

        # The welcome-back line is computed BEFORE the message is
        # relayed (relaying updates the gap), and only once per
        # message; the accepted paths below share it.
        prefix = self.welcome_prefix()

        # Strip the addressing itself before routing, so "@Bot !join",
        # "OtherBot !join" and "!join" all reach the voice handler, and
        # "OtherBot, tell Muse ..." reaches the tell-Muse check clean.
        text = raw_text
        if is_mention and self.user:
            text = re.sub(rf"<@!?{self.user.id}>", "", text).strip()
        text = strip_leading_name(text, ADDRESS_NAMES[self.bot_name])
        # Ben typed in the live voice session's text channel: the
        # voice loop-guard cap resets — but only for a message
        # addressed to the bots that is NOT a voice-control command
        # (6 Dec 2026, repeat-cap fix): a join/leave, /voicechat or
        # /botchat message must not re-arm the cap, or the guard
        # never bites while Ben types commands. The voice-frame
        # reset in the bridge stays the main reset.
        if (not is_dm and (addressed or via_general)
                and _resets_voice_guard(text)):
            session = getattr(self, "convai_session", None)
            if (session is not None
                    and getattr(session, "live", False)
                    and getattr(session, "text_channel", None) is not None
                    and message.channel.id
                    == session.text_channel.id):
                try:
                    session.reset_peer_guard()
                except Exception:  # noqa: BLE001 - best effort
                    pass
        # !join / !leave need the same addressing as any other server
        # message (checked above); in a DM they get the server-only reply.
        is_voice_cmd = text.lower() in ("!join", "!leave")

        if is_voice_cmd:
            await self._handle_voice_command(message, text.lower())
            return

        # Natural-language voice join/leave ("can you join voice
        # channel pls"): act on it here, before the presence and
        # orchestrator paths, so it never reaches the LLM as a chat
        # message (6 Dec 2026: the bot claimed it could join and then
        # stalled, and "the one I am on" became a member-name search).
        if await self._handle_voice_join_intent(message, text):
            return

        if not text and not message.attachments:
            return

        if is_dm:
            where = "dm"
        else:
            where = f"#{message.channel.name} in {message.guild.name} (channel {message.channel.id})"

        # Addressed to this bot. One more exception: "<other bot>, ask
        # ME ..." is an instruction to the other bot, not to me — even
        # though my name appears in it. Stay silent; the other bot
        # relays the question and I answer that (the other bot is
        # named in the text, or the message replies to its message).
        if not is_dm and text:
            asked = detect_ask_other(text, ADDRESS_NAMES[self.bot_name])
            asker_named = contains_bot_name(text, self.other_address_names)
            asker_replied = await self._is_reply_to_other(message)
            if asked is not None and (asker_named or asker_replied):
                self.log.info("Ask-%s instruction addressed to %s — waiting for "
                              "the relayed question, ignoring",
                              self.bot_name, self.other_display)
                return

        # "tell Muse ..." — forwarded to main Muse via the inbox relay;
        # ack only, no generated reply and no image/video/search handling.
        if text and detect_tell_muse(text):
            self.relay_ben(str(message.author), author_id, where, text)
            await self._send_text(message.channel,
                                  self.bot_cfg.get("ack_dm", "Noted — passing that on."))
            return

        # Bot-chat control in a DM: it only applies in server channels,
        # where both bots can see each other's messages.
        if is_dm and (detect_botchat_off(text) or detect_botchat_on(text)):
            self.relay_ben(str(message.author), author_id, where, text)
            reply = self.botchat_group_only_reply()
            self.append_reply_block(where, reply)
            await self._send_text(message.channel, reply)
            return
        # "Ask the other bot" in a DM: this bot cannot reach the other
        # bot from a DM (DMs stay private), so say so briefly instead
        # of silently answering from group context.
        if is_dm and detect_ask_other(text, self.other_address_names) is not None:
            self.relay_ben(str(message.author), author_id, where, text)
            reply = (f"I can only ask {self.other_display} in the "
                     "server — say it there and I'll pass it on.")
            self.append_reply_block(where, reply)
            await self._send_text(message.channel, reply)
            return

        # /start — say hello (Ben only; addressed in a server).
        low = text.lower()
        if low == "/start" or low.startswith("/start "):
            self.relay_ben(str(message.author), author_id, where, text)
            reply = (f"Hello, Ben — {self.bot_cfg['name']} here. DM me, or address "
                     "me by name in a server.")
            self.append_reply_block(where, reply)
            await self._send_text(message.channel, reply)
            return

        # /voice <message> forces a voice reply (voice note + text), like
        # the Telegram bots. It takes priority over image/video/search
        # routing and is treated as a plain chat message.
        force_voice = False
        low = text.lower()
        if low == "/voice" or low.startswith("/voice "):
            force_voice = True
            text = text[len("/voice"):].strip()
            if not text and not message.attachments:
                reply = ("What should I say? Send /voice followed by a message, "
                         "e.g. /voice tell me a joke.")
                self.append_reply_block(where, reply)
                await self._send_text(message.channel, reply)
                return

        # /model <name> <message> forces one model for that one message
        # (like /voice); bare /model shows the current mode. Handled
        # before the orchestrator — it overrides it for this message.
        # Explicit commands bypass a pending fan-out confirmation (it
        # waits for Ben's next conversational message).
        low = text.lower()
        if low == "/model" or low.startswith("/model "):
            self.relay_ben(str(message.author), author_id, where, text)
            action, model_text = parse_model_command(text)
            if action == "show":
                reply = model_mode_text()
                self.append_reply_block(where, reply)
                await self._send_text(message.channel, reply)
                return
            if action == "fable":
                # Strict: Fable only, no silent fallback to Argon. If
                # it is unavailable, say briefly that it needs Console
                # credits first.
                peer_context = (None if is_dm
                                else self.peer_context(message.channel.id))
                reply = await try_direct_reply(
                    self, model_text, model=resolve_model("fable"),
                    strict=True, extra_context=peer_context)
                if reply is None:
                    self.append_reply_block(where, FABLE_REPLY)
                    await self._send_text(message.channel, FABLE_REPLY)
                    return
                self.append_reply_block(where, reply)
                await self._send_text(message.channel, reply)
                return
            if action == "unknown":
                reply = ("I don't know that model — use haiku, argon, fable or auto, "
                         "e.g. /model haiku tell me a joke.")
                self.append_reply_block(where, reply)
                await self._send_text(message.channel, reply)
                return
            if action == "needs-message":
                reply = (f"What should I ask? Send /model {model_text} followed by a message, "
                         f"e.g. /model {model_text} tell me a joke.")
                self.append_reply_block(where, reply)
                await self._send_text(message.channel, reply)
                return
            if detect_tell_muse(model_text):
                await self._send_text(message.channel,
                                      self.bot_cfg.get("ack_dm", "Noted — passing that on."))
                return
            peer_context = (None if is_dm
                            else self.peer_context(message.channel.id))
            reply = await try_direct_reply(self, model_text,
                                           model=resolve_model(action),
                                           extra_context=peer_context)
            if reply is None:
                await self._send_text(message.channel,
                                      self.bot_cfg.get("ack_dm", "Noted — passing that on."))
                return
            self.append_reply_block(where, reply)
            await self._send_text(message.channel, reply)
            return

        # /botchat on|off|status (Ben only). In a server it controls
        # bot-to-bot talk for that channel; in a DM it explains that
        # bot chat only works in servers. Bare /botchat shows the status.
        low = text.lower()
        if low == "/botchat" or low.startswith("/botchat "):
            if is_dm:
                self.relay_ben(str(message.author), author_id, where, text)
                reply = self.botchat_group_only_reply()
                self.append_reply_block(where, reply)
                await self._send_text(message.channel, reply)
                return
            action, _rest = parse_botchat_command(
                strip_command_username(text, self.user.name if self.user else ""))
            # A bare settings command in a server is applied by BOTH
            # bots; only the first-priority bot confirms it.
            confirm = self._settings_confirm(message.channel.id, via_general)
            if action in ("status", "show"):
                on = botchat.botchat_on(bridge_dir(), message.channel.id)
                turns = botchat.turns_since_ben(bridge_dir(), message.channel.id)
                reply = botchat.botchat_status_text(on, turns)
                if confirm:
                    self.append_reply_block(where, reply)
                    await self._send_text(message.channel, reply)
                return
            if action in ("on", "off"):
                self.relay_ben(str(message.author), author_id, where, text)
                if via_general:
                    botchat.set_botchat(bridge_dir(), message.channel.id,
                                        action == "on")
                    self.log.info("Bot-chat turned %s in channel %s by Ben "
                                  "(bare command)", action, message.channel.id)
                    if confirm:
                        reply = self.botchat_confirm.get(action, "")
                        if reply:
                            self.append_reply_block(where, reply)
                            await self._send_text(message.channel, reply)
                else:
                    await self._handle_botchat_control(message, action, where,
                                                       action=action)
                return
            reply = "Usage: /botchat on | /botchat off | /botchat status"
            if confirm:
                self.append_reply_block(where, reply)
                await self._send_text(message.channel, reply)
            return

        # /voicechat on|off|status (Ben only, per channel): let the
        # bots talk to each other in voice, or not. Mirrors /botchat
        # — a bare command in a server is applied by BOTH bots; only
        # the first-priority bot confirms it. The switch takes effect
        # immediately in a live voice session (no rejoin): the bridge
        # reads it on every peer turn, and the live agent is told
        # about the flip.
        low = text.lower()
        if low == "/voicechat" or low.startswith("/voicechat "):
            if is_dm:
                self.relay_ben(str(message.author), author_id, where, text)
                reply = self.botchat_group_only_reply()
                self.append_reply_block(where, reply)
                await self._send_text(message.channel, reply)
                return
            action, _rest = parse_voicechat_command(
                strip_command_username(text, self.user.name if self.user else ""))
            # A bare settings command in a server is applied by BOTH
            # bots; only the first-priority bot confirms it.
            confirm = self._settings_confirm(message.channel.id, via_general)
            if action in ("status", "show"):
                on = botchat.voicechat_on(bridge_dir(), message.channel.id)
                reply = botchat.voicechat_status_text(on)
                if confirm:
                    self.append_reply_block(where, reply)
                    await self._send_text(message.channel, reply)
                return
            if action in ("on", "off"):
                self.relay_ben(str(message.author), author_id, where, text)
                if via_general:
                    botchat.set_voicechat(bridge_dir(), message.channel.id,
                                          action == "on")
                    self.log.info("Voice-chat turned %s in channel %s by Ben "
                                  "(bare command)", action, message.channel.id)
                    if confirm:
                        reply = self.voicechat_confirm.get(action, "")
                        if reply:
                            self.append_reply_block(where, reply)
                            await self._send_text(message.channel, reply)
                else:
                    await self._handle_voicechat_control(message, action, where,
                                                         action=action)
                await self._notify_voicechat_toggle(message.channel.id,
                                                    action == "on")
                return
            reply = "Usage: /voicechat on | /voicechat off | /voicechat status"
            if confirm:
                self.append_reply_block(where, reply)
                await self._send_text(message.channel, reply)
            return

        # /voicereply voice|text|both|default|status (Ben only, per
        # channel). "default" clears the explicit mode back to the
        # smart default (voice notes get voice + text; typed messages
        # get voice only when you ask to hear it).
        low = text.lower()
        if low == "/voicereply" or low.startswith("/voicereply "):
            self.relay_ben(str(message.author), author_id, where, text)
            action, _rest = parse_voicereply_command(
                strip_command_username(text, self.user.name if self.user else ""))
            # A bare settings command in a server is applied by BOTH
            # bots; only the first-priority bot confirms it.
            confirm = self._settings_confirm(message.channel.id, via_general)
            if action in ("status", "show"):
                setting = self.voicereply_setting(message.channel.id)
                reply = botchat.voicereply_status_text(setting)
                if confirm:
                    self.append_reply_block(where, reply)
                    await self._send_text(message.channel, reply)
                return
            if action == "default":
                botchat.set_voicereply(bridge_dir(), message.channel.id, None)
                reply = ("Got it — voice replies here are back to the smart "
                         "default." if self.bot_name == "otherbot" else
                         "Very good, sir — voice replies here are back to the "
                         "smart default.")
                if confirm:
                    self.append_reply_block(where, reply)
                    await self._send_text(message.channel, reply)
                return
            if action in ("voice", "text", "both"):
                botchat.set_voicereply(bridge_dir(), message.channel.id, action)
                reply = self.voicereply_confirm.get(action, "")
                if reply and confirm:
                    self.append_reply_block(where, reply)
                    await self._send_text(message.channel, reply)
                return
            reply = ("Usage: /voicereply voice | /voicereply text | /voicereply both | "
                     "/voicereply default | /voicereply status")
            if confirm:
                self.append_reply_block(where, reply)
                await self._send_text(message.channel, reply)
            return

        # /greetings on|off|status (Ben only). The flag is per bot, not
        # per channel (the presence greeting is always a DM to Ben and
        # the welcome-back is per bot), so the command works in any
        # channel or DM and toggles this bot's flag.
        low = text.lower()
        if low == "/greetings" or low.startswith("/greetings "):
            self.relay_ben(str(message.author), author_id, where, text)
            action, _rest = parse_greetings_command(
                strip_command_username(text, self.user.name if self.user else ""))
            # A bare settings command in a server is applied by BOTH
            # bots; only the first-priority bot confirms it.
            confirm = self._settings_confirm(message.channel.id, via_general)
            if action in ("status", "show"):
                reply = botchat.greetings_status_text(
                    botchat.greetings_on(bridge_dir()))
                if confirm:
                    self.append_reply_block(where, reply)
                    await self._send_text(message.channel, reply)
                return
            if action in ("on", "off"):
                botchat.set_greetings(bridge_dir(), action == "on")
                reply = self.greetings_confirm.get(action, "")
                if reply and confirm:
                    self.append_reply_block(where, reply)
                    await self._send_text(message.channel, reply)
                return
            reply = "Usage: /greetings on | /greetings off | /greetings status"
            if confirm:
                self.append_reply_block(where, reply)
                await self._send_text(message.channel, reply)
            return

        # /subagents on|off|max <n>|depth <n>|status (Ben only, per
        # channel). Works in DMs too — fan-out happens there as well.
        # Bare /subagents (or /subagents status) shows the current
        # setting. max clamps to 1-9, depth to 0-2; the 9-worker total
        # cap and the depth-2 ceiling are hard internal limits.
        low = text.lower()
        if low == "/subagents" or low.startswith("/subagents "):
            self.relay_ben(str(message.author), author_id, where, text)
            action, rest = parse_subagents_command(
                strip_command_username(text, self.user.name if self.user else ""))
            # A bare settings command in a server is applied by BOTH
            # bots; only the first-priority bot confirms it.
            confirm = self._settings_confirm(message.channel.id, via_general)
            if action in ("status", "show"):
                reply = botchat.subagents_status_text(
                    self.subagents_setting(message.channel.id))
                if confirm:
                    self.append_reply_block(where, reply)
                    await self._send_text(message.channel, reply)
                return
            if action in ("on", "off"):
                botchat.set_subagents(bridge_dir(), message.channel.id,
                                      on=(action == "on"))
                reply = self.subagents_confirm.get(action, "")
                if reply and confirm:
                    self.append_reply_block(where, reply)
                    await self._send_text(message.channel, reply)
                return
            if action in ("max", "depth"):
                try:
                    n = int((rest or "").strip().split()[0])
                except (ValueError, IndexError):
                    n = None
                if n is None:
                    reply = f"Usage: /subagents {action} <number>"
                    if confirm:
                        self.append_reply_block(where, reply)
                        await self._send_text(message.channel, reply)
                    return
                kwarg = "max_parts" if action == "max" else "depth"
                setting = botchat.set_subagents(
                    bridge_dir(), message.channel.id, **{kwarg: n})
                actual = setting["max"] if action == "max" else setting["depth"]
                reply = self.subagents_confirm.get(action, "").format(n=actual)
                if reply and confirm:
                    self.append_reply_block(where, reply)
                    await self._send_text(message.channel, reply)
                return
            reply = ("Usage: /subagents on | /subagents off | /subagents max <1-9> | "
                     "/subagents depth <0-2> | /subagents status")
            if confirm:
                self.append_reply_block(where, reply)
                await self._send_text(message.channel, reply)
            return

        # /priority jarvis|otherbot|both|status (Ben only, per
        # channel). Sets which bot answers a general (neither-named)
        # message or bare command in this channel; the other bot holds
        # its reply, and steps in if the first bot doesn't answer
        # within 15 seconds. Named messages, DMs, and explicit "both
        # of you" are unchanged. A bare command is applied by BOTH
        # bots; only the first-priority bot confirms (for a change,
        # the NEW priority bot confirms). Group-only like /botchat.
        low = text.lower()
        if low == "/priority" or low.startswith("/priority "):
            if is_dm:
                self.relay_ben(str(message.author), author_id, where, text)
                reply = self.botchat_group_only_reply()
                self.append_reply_block(where, reply)
                await self._send_text(message.channel, reply)
                return
            action, _rest = parse_priority_command(
                strip_command_username(text, self.user.name if self.user else ""))
            confirm = self._settings_confirm(message.channel.id, via_general)
            if action in ("status", "show"):
                reply = botchat.priority_status_text(
                    botchat.priority_setting(bridge_dir(), message.channel.id))
                if confirm:
                    self.append_reply_block(where, reply)
                    await self._send_text(message.channel, reply)
                return
            if action in ("jarvis", "otherbot", "both"):
                self.relay_ben(str(message.author), author_id, where, text)
                setting = botchat.set_priority(bridge_dir(),
                                               message.channel.id, action)
                # The NEW priority bot confirms: the setting is the
                # same for both bots after applying (idempotent), so
                # there is no race over who confirms. An addressed
                # command is always confirmed by the addressed bot.
                if (not via_general) or setting == "both" \
                        or setting == self.bot_name:
                    reply = self.priority_confirm.get(setting, "")
                    if reply:
                        self.append_reply_block(where, reply)
                        await self._send_text(message.channel, reply)
                return
            reply = ("Usage: /priority jarvis | /priority otherbot | "
                     "/priority both | /priority status")
            if confirm:
                self.append_reply_block(where, reply)
                await self._send_text(message.channel, reply)
            return

        # /alone-timeout <seconds>|off|default|status (Ben only, per
        # channel, 8 Dec 2026): how long the bots wait with no human
        # left in the voice channel before leaving (default 30 s).
        # A bare command is applied by BOTH bots; only the
        # first-priority bot confirms. Group-only like /botchat. The
        # watchdog reads the setting on every tick, so a change takes
        # effect within one watchdog interval — no live session
        # notification is needed.
        low = text.lower()
        if low == "/alone-timeout" or low.startswith("/alone-timeout "):
            if is_dm:
                self.relay_ben(str(message.author), author_id, where, text)
                reply = self.botchat_group_only_reply()
                self.append_reply_block(where, reply)
                await self._send_text(message.channel, reply)
                return
            action, rest = parse_alone_timeout_command(
                strip_command_username(text, self.user.name if self.user else ""))
            confirm = self._settings_confirm(message.channel.id, via_general)
            if action in ("status", "show"):
                reply = botchat.alone_timeout_status_text(
                    botchat.alone_timeout_setting(bridge_dir(),
                                                  message.channel.id))
                if confirm:
                    self.append_reply_block(where, reply)
                    await self._send_text(message.channel, reply)
                return
            if action in ("off", "default"):
                self.relay_ben(str(message.author), author_id, where, text)
                setting = botchat.set_alone_timeout(
                    bridge_dir(), message.channel.id,
                    0 if action == "off" else None)
                reply = self.alone_timeout_confirm.get(action, "")
                if reply and confirm:
                    self.append_reply_block(where, reply)
                    await self._send_text(message.channel, reply)
                return
            if action == "seconds":
                self.relay_ben(str(message.author), author_id, where, text)
                try:
                    n = int((rest or "").strip())
                except ValueError:
                    n = None
                if n is None:
                    reply = "Usage: /alone-timeout <seconds> | /alone-timeout off | /alone-timeout default | /alone-timeout status"
                    if confirm:
                        self.append_reply_block(where, reply)
                        await self._send_text(message.channel, reply)
                    return
                setting = botchat.set_alone_timeout(
                    bridge_dir(), message.channel.id, n)
                reply = self.alone_timeout_confirm.get(
                    "seconds", "").format(n=setting)
                if reply and confirm:
                    self.append_reply_block(where, reply)
                    await self._send_text(message.channel, reply)
                return
            reply = ("Usage: /alone-timeout <seconds> | /alone-timeout off | "
                     "/alone-timeout default | /alone-timeout status")
            if confirm:
                self.append_reply_block(where, reply)
                await self._send_text(message.channel, reply)
            return

        # /help (Ben only). DMs always answer. In a server a BARE /help
        # is the "neither named" case — only the first-priority bot
        # answers it; /help addressed to the other bot gets silence
        # from this bot (the addressed path above already let
        # addressed-to-me /help through).
        low = text.lower()
        if low == "/help" or low.startswith("/help "):
            if not is_dm and await self._addressed_to_other(message, raw_text):
                self.log.info("Ignoring /help from Ben in server — addressed to %s",
                              self.other_display)
                return
            self.relay_ben(str(message.author), author_id, where, raw_text)
            await self._handle_help(message, where)
            return

        # Voice-chat stop in plain words — addressed, live session in
        # this channel (see the not-addressed branch above for the
        # same check when no name is given).
        if (not is_dm and detect_voicechat_off(text)
                and self._live_convai_in_channel(message.channel.id)):
            self.relay_ben(str(message.author), author_id, where, text)
            await self._handle_voicechat_control(message, text, where)
            return
        # Bot-chat control (plain words) — addressed, so this bot handles it.
        if not is_dm and (detect_botchat_off(text) or detect_botchat_on(text)):
            self.relay_ben(str(message.author), author_id, where, text)
            await self._handle_botchat_control(message, text, where)
            return
        # "Ask the other bot" — a one-off exchange, not a permanent switch.
        if not is_dm:
            ask = detect_ask_other(text, self.other_address_names)
            if ask is not None:
                self.relay_ben(str(message.author), author_id, where, text)
                await self._handle_ask_other(message, ask, where)
                return

        # Peer context (servers only — DMs stay private).
        peer_context = (None if is_dm
                        else self.peer_context(message.channel.id))

        # A reply quotes its parent for the answering LLM (6 Dec
        # 2026): without it a reply like "ignore that" is
        # unresolvable — the bots only ever saw the reply's own text.
        # The reply block goes to answers for THIS message only; a
        # pending fan-out confirmation answers the held text, so it
        # keeps plain peer context.
        reply_author, reply_text = await self._reply_parent(message)
        reply_context = (format_reply_context(reply_author, reply_text)
                         if reply_text else None)
        extra_context = combine_extra_context(reply_context, peer_context)

        # Pending live-voice confirmation (one per channel): Ben's next
        # conversational message confirms ("yes") or declines ("no")
        # starting a live session past the 75 included minutes.
        # Anything else drops it and the new message is handled
        # normally. A /voice command is not a conversational message —
        # it leaves the pending confirmation in place.
        pending_convai = (self.pending_convai.get(message.channel.id)
                          if not force_voice else None)
        if pending_convai is not None:
            answer = parse_confirmation(text)
            if answer in ("yes", "no"):
                del self.pending_convai[message.channel.id]
                self.relay_ben(str(message.author), author_id, where, text)
                if answer == "yes":
                    pending_convai.force = True
                    status, note = await pending_convai.start()
                    if status == "fallback":
                        # Live voice still can't start — join turn-based
                        # instead of leaving Ben with a fallback note
                        # and no session at all.
                        voice_state = getattr(message.author, "voice", None)
                        vchannel = voice_state.channel if voice_state else None
                        if vchannel is not None:
                            await self._join_turn_based(message, vchannel,
                                                        prefix=note + " ")
                        else:
                            await self._send_text(message.channel, note)
                    else:
                        await self._send_text(message.channel, note)
                else:
                    self.log.info("Live voice declined by Ben — no session started")
                    await self._send_text(
                        message.channel,
                        "Okay — no live voice session. Type !join again any time.")
                return
            del self.pending_convai[message.channel.id]
            self.log.info("Pending live-voice confirmation dropped — Ben moved on")

        # Pending fan-out confirmation (one per channel): Ben's next
        # conversational message confirms ("yes") or declines ("no")
        # it. Anything else drops the pending plan and the new message
        # is handled normally. A /voice command is not a conversational
        # message — it leaves the pending confirmation in place.
        pending = (self.pending_fanout.get(message.channel.id)
                   if not force_voice else None)
        if pending is not None:
            answer = parse_confirmation(text)
            if answer in ("yes", "no"):
                del self.pending_fanout[message.channel.id]
                self.relay_ben(str(message.author), author_id, where, text)
                ref_msg = pending.get("message")
                if pending.get("nested") is not None:
                    # Nested split: resume the held fan-out. The
                    # CURRENT /subagents setting applies (Ben may
                    # have changed it since the question was asked).
                    self.log.info("Nested fan-out %s by Ben — resuming",
                                  "confirmed" if answer == "yes" else "declined")
                    setting = self.subagents_setting(message.channel.id)
                    result = await resume_fan_out(self, pending,
                                                  answer == "yes",
                                                  peer_context=peer_context,
                                                  max_parts=setting["max"],
                                                  max_depth=setting["depth"])
                    if result["text"] is not None:
                        final = await self._fanout_final_text(result, where, prefix)
                        await self._deliver_text(message, final, ref_msg)
                        return
                    self.log.warning("Resumed fan-out produced nothing — "
                                     "single direct answer")
                    reply = await try_direct_reply(
                        self, pending["text"], model=pending["model"],
                        extra_context=peer_context)
                    if reply is not None:
                        if prefix:
                            reply = prefix + "\n" + reply
                        self.append_reply_block(where, reply)
                        await self._deliver_text(message, reply, ref_msg)
                    elif is_dm:
                        await message.channel.send(
                            self.bot_cfg.get("ack_dm", "Noted — passing that on."))
                    else:
                        await message.add_reaction("✅")
                    return
                if answer == "yes":
                    self.log.info("Fan-out confirmed by Ben — running %d parts",
                                  len(pending["parts"]))
                    if await self._run_fanout_reply(
                            message, pending["text"], where,
                            pending["parts"], sent=ref_msg,
                            peer_context=peer_context,
                            reply_prefix=prefix,
                            subagents=self.subagents_setting(message.channel.id)):
                        return
                    self.log.warning("Fan-out parts all failed — single direct answer")
                else:
                    self.log.info("Fan-out declined by Ben — single direct answer")
                reply = await try_direct_reply(self, pending["text"],
                                               model=pending["model"],
                                               extra_context=peer_context)
                if reply is not None:
                    if prefix:
                        reply = prefix + "\n" + reply
                    self.append_reply_block(where, reply)
                    await self._deliver_text(message, reply, ref_msg)
                elif is_dm:
                    try:
                        await message.channel.send(
                            self.bot_cfg.get("ack_dm", "Noted — passing that on."))
                    except discord.DiscordException as exc:
                        self.log.warning("Could not send DM ack: %s", exc)
                else:
                    try:
                        await message.add_reaction("✅")
                    except discord.DiscordException as exc:
                        self.log.warning("Could not add reaction: %s", exc)
                return
            del self.pending_fanout[message.channel.id]
            self.log.info("Pending fan-out dropped — Ben moved on to a new message")

        # Pending media: Ben's next message is the prompt for the open
        # request this bot asked about ("whatever you want" / "random"
        # means the bot invents one; "cancel" / "never mind" drops it
        # and the message is answered normally). Only the bot that
        # asked takes it — the other bot leaves it alone.
        pending_media = botchat.pending_media(bridge_dir(), message.channel.id)
        if pending_media is not None and pending_media.get("by") == self.bot_name:
            botchat.clear_pending_media(bridge_dir(), message.channel.id)
            if not is_cancel_prompt(text):
                prompt = (invent_media_prompt() if is_open_prompt(text)
                          else None)
                if await self._handle_media_request(
                        message, where, text,
                        kind=pending_media["kind"], prompt=prompt):
                    return
        # Media intent (deterministic, by meaning): a generation
        # request goes straight to generation — no triage, no Haiku
        # chat. This is what the exact-phrase triggers missed.
        intent = detect_media_intent(text)
        if intent is not None:
            if await self._handle_media_request(message, where, text,
                                                intent=intent):
                return

        # Presence/member questions are answered DETERMINISTICALLY from
        # live guild data, before the orchestrator — never let the
        # model guess about presence (6 Dec 2026). The priority gate
        # above already ran for a general message, so one bot answers.
        if await self._handle_server_question(message, where, text):
            return

        # Orchestrator: tier-1 classification (Haiku) + tier-2 planning
        # (strong model) for hard messages. The decided handler runs
        # first, then the rest in the original order.
        has_photo = any(
            (a.content_type or "").startswith("image/")
            or (a.filename or "").lower().endswith(
                (".png", ".jpg", ".jpeg", ".gif", ".webp"))
            for a in message.attachments)
        context = {"is_reply": await self._is_reply_to_me(message),
                   "reply_parent": reply_text,
                   "has_voice": has_audio, "has_photo": has_photo,
                   "command": None}
        decision = await orchestrate(
            self, text, context,
            subagents=self.subagents_setting(message.channel.id))
        route = decision["route"]
        if force_voice and decision["action"] in ("fan_out", "confirm_fan_out"):
            # /voice means a single spoken answer, not a fan-out.
            decision = {"action": "answer", "route": route,
                        "model": decision["model"]}
        if decision["action"] == "fan_out":
            self.relay_ben(str(message.author), author_id, where, text)
            if await self._run_fanout_reply(message, text, where,
                                            decision["parts"],
                                            peer_context=peer_context,
                                            reply_prefix=prefix,
                                            subagents=self.subagents_setting(
                                                message.channel.id)):
                return
            self.log.warning("Fan-out parts all failed — single direct answer")
            decision = {"action": "answer", "route": route,
                        "model": decision["model"]}
        elif decision["action"] == "confirm_fan_out":
            self.relay_ben(str(message.author), author_id, where, text)
            question = format_fanout_confirmation(
                self, decision["reason"], decision["parts"],
                decision.get("confirm_question", ""))
            self.pending_fanout[message.channel.id] = pending_fanout_entry(text, decision)
            try:
                sent = await message.reply(question)
                self.pending_fanout[message.channel.id]["message"] = sent
            except discord.DiscordException as exc:
                self.log.warning("Could not send fan-out question: %s", exc)
            self.append_reply_block(where, question)
            return
        if route == "forward_to_muse":
            # Triage caught a "tell Muse ..." the regex missed —
            # relayed here; ack only, no generated reply.
            self.relay_ben(str(message.author), author_id, where, text)
            ack = self.bot_cfg.get("ack_dm", "Noted — passing that on.")
            if prefix:
                ack = prefix + "\n" + ack
            await self._send_text(message.channel, ack)
            return
        # The smart voice trigger: triage thinks Ben wants a voice
        # reply to this typed message ("say hello", not "say what you
        # think about X"). An explicit /voicereply setting wins over
        # it (see the direct-reply block below).
        smart_voice = (route == "voice")

        if not force_voice and route in ("image", "video") \
                and not is_capability_question(text):
            # Triage or the strong-model media judgment routed this to
            # generation (a phrasing the deterministic check missed).
            # The prompt is built from the text, not passed raw.
            kind = decision.get("media_kind") or route
            if await self._handle_media_request(message, where, text,
                                                kind=kind, prompt=None):
                return

        if not force_voice and not smart_voice:
            if await self._handle_search(message, where, text):
                return

        # Attachments: voice notes -> STT, photos -> vision. The results
        # join the message text in the inbox block below.
        media_lines, problems = await self._process_attachments(message)
        # A transcribed voice note gets a voice reply as well as text.
        had_voice = any(line.startswith("[voice] ") for line in media_lines)
        inbox_text = text
        if media_lines:
            inbox_text = (inbox_text + "\n" if inbox_text else "") + "\n".join(media_lines)
        if problems:
            inbox_text = (inbox_text + "\n" if inbox_text else "") + "\n".join(problems)

        self.relay_ben(str(message.author), author_id, where, inbox_text)

        # A voice message with no text whose transcript names only the
        # other bot: stay silent instead of sending a deferral (6 Dec
        # 2026 — the caption case is already handled by addressing
        # above, since a captioned voice message carries its text).
        # Only for bare voice messages: a typed message naming this
        # bot wins over a transcript naming the other.
        voice_transcripts = [line[len("[voice] "):] for line in media_lines
                             if line.startswith("[voice] ")]
        if (not is_dm and not text and any(
                addresses_only_other(t, ADDRESS_NAMES[self.bot_name],
                                     self.other_address_names)
                for t in voice_transcripts)):
            self.log.info("Voice message transcript addresses only %s — ignoring",
                          self.other_display)
            return

        if audio_only and not is_dm:
            # Bare voice message: the "neither named" case — only the
            # first-priority bot answers it. A transcript naming this
            # bot, or "both of you", is addressed — both answer the
            # latter, this bot the former.
            if not (any(contains_bot_name(t, ADDRESS_NAMES[self.bot_name])
                        for t in voice_transcripts)
                    or any(contains_both_phrase(t)
                           for t in voice_transcripts)):
                if not await self._priority_gate_or_silent(
                        message.channel.id, message.id):
                    return

        # A voice note asking to forward something to Muse: relayed above;
        # ack only, no generated or spoken reply.
        if any(detect_tell_muse(t) for t in voice_transcripts):
            self.log.info("Tell-Muse request via voice note — relayed, ack only")
            await self._send_text(message.channel,
                                  self.bot_cfg.get("ack_dm", "Noted — passing that on."))
            return

        if not text and not media_lines:
            # Nothing usable came through — say plainly what is missing.
            reply = problems[0] if problems else "I couldn't read that message."
            self.append_reply_block(where, reply)
            await self._send_text(message.channel, reply)
            return

        # Text replies carry the model tag; voice replies (a /voice
        # command, a voice note, or the smart voice trigger) must not —
        # nothing annotated is spoken or shown in the voice output.
        # voice_delivery tells the model the reply will ALSO be spoken
        # (6 Dec 2026), so it never asks whether to send a voice note.
        setting = self.voicereply_setting(message.channel.id)
        speak = self._will_speak(message.channel.id,
                                 had_voice=had_voice,
                                 force_voice=force_voice,
                                 smart_voice=smart_voice)
        # An explicit "say ..." asks the bot to SPEAK the content,
        # not to chat about it: speak the script itself (6 Dec 2026).
        # Only on the smart-voice / /voice paths — a voice note still
        # gets the generated reply.
        if (smart_voice or force_voice) and not had_voice:
            script = extract_voice_script(text)
            if script is not None:
                self.append_reply_block(where, script)
                await self._send_voice_and_text(message, script,
                                                message.channel.id)
                return
        # One reply per addressed message per bot (7 Dec 2026,
        # item 8c): the Haiku fast path and the strong-model path
        # both land here, and a redelivered message re-enters here
        # too — claim BEFORE the LLM call, so a duplicate is never
        # generated or sent.
        if not self._claim_ben_reply(getattr(message, "id", None), message.content or ""):
            self.log.info("Already replied to message %s — skipping "
                          "duplicate", message.id)
            return
        reply = await try_direct_reply(
            self, inbox_text, model=decision["model"],
            annotate=not (force_voice or smart_voice or had_voice),
            extra_context=extra_context,
            voice_delivery=speak)
        if reply is not None:
            if prefix:
                reply = prefix + "\n" + reply
            self.append_reply_block(where, reply)
            if had_voice:
                self.log.info("Voice reply trigger: voice note (mode %s)",
                              self.voice_mode(message.channel.id))
                await self._send_voice_and_text(message, reply,
                                                message.channel.id)
            elif force_voice:
                self.log.info("Voice reply trigger: /voice command")
                await self._send_voice_and_text(message, reply,
                                                message.channel.id,
                                                force_both=True)
            elif smart_voice:
                if setting is not None:
                    self.log.info("Voice reply trigger: /voicereply setting (%s) "
                                  "for smart voice request", setting)
                else:
                    self.log.info("Voice reply trigger: smart voice request for %r",
                                  text[:60])
                await self._send_voice_and_text(message, reply,
                                                message.channel.id)
            elif setting in ("both", "voice"):
                # Explicit /voicereply setting: typed replies are
                # voice (+text) in this channel, even without the smart
                # trigger. "text" (or the unset smart default) stays
                # text-only here — the trigger decides the default.
                self.log.info("Voice reply trigger: /voicereply setting (%s) "
                              "for typed message", setting)
                await self._send_voice_and_text(message, reply,
                                                message.channel.id)
            else:
                await self._send_text(message.channel, reply)
            # While a live ConvAI session is running, text replies stay
            # text-only — the agent is already talking, and TTS would
            # talk over it.
            if not (getattr(self, "convai_session", None) is not None
                    and self.convai_session.live):
                await self._speak_reply(reply)
            return

        if is_dm:
            try:
                await message.channel.send(self.bot_cfg.get("ack_dm", "Noted — passing that on."))
            except discord.DiscordException as exc:
                self.log.warning("Could not send DM ack: %s", exc)
        else:
            try:
                await message.add_reaction("✅")
            except discord.DiscordException as exc:
                self.log.warning("Could not add reaction: %s", exc)
    async def _outbox_poller(self) -> None:
        await self.wait_until_ready()
        poll = float(self.cfg.get("poll_seconds", 2))
        self.log.info("Outbox poller started (every %ss, file %s)", poll, PATHS["outbox"])
        while not self.is_closed():
            try:
                await self._drain_outbox()
            except Exception as exc:  # noqa: BLE001 - poller must never die
                self.log.warning("Outbox poll error: %s", exc)
            await asyncio.sleep(poll)

    async def _drain_outbox(self) -> None:
        if not PATHS["outbox"].exists():
            return
        replies = parse_outbox_blocks(PATHS["outbox"].read_text(encoding="utf-8"))
        if not replies:
            return
        state = load_state()
        sent = set(state.get("sent_replies", []))
        for reply in replies:
            if reply["id"] in sent:
                continue
            try:
                await self._send_reply(reply)
            except Exception as exc:  # noqa: BLE001 - retry next poll
                self.log.warning("Could not send reply %s: %s", reply["id"], exc)
                continue
            mark_sent(reply["id"])
            sent.add(reply["id"])
            self.log.info("Sent reply %s (in reply to %s)", reply["id"], reply["in_reply_to"])

    async def _send_reply(self, reply: dict) -> None:
        dest = reply["to"].strip()
        if dest == "dm":
            if not self.ben_id:
                raise RuntimeError("BEN_DISCORD_ID not set, cannot DM Ben")
            user = await self.fetch_user(int(self.ben_id))
            await user.send(reply["text"])
        else:
            channel = self.get_channel(int(dest)) or await self.fetch_channel(int(dest))
            await channel.send(reply["text"])


# ---------------------------------------------------------------- checks

def run_check(cfg: dict, bot_name: str) -> int:
    init_paths(bot_name)
    bcfg = bot_config(cfg, bot_name)
    print(f"OtherBot/Jarvis Discord bot — setup check ({bcfg['name']})")
    print(f"  directory:      {BASE_DIR}")
    print(f"  config.json:    {'ok' if CONFIG_PATH.exists() else 'MISSING (defaults used)'}")
    print(f"  inbox file:     {'ok' if PATHS['inbox'].exists() else 'MISSING'} ({PATHS['inbox'].name})")
    print(f"  outbox file:    {'ok' if PATHS['outbox'].exists() else 'MISSING'} ({PATHS['outbox'].name})")
    print(f"  state file:     {'ok' if PATHS['state'].exists() else 'MISSING (will be created)'}")
    print(f"  discord.py:     {discord.__version__}")
    _proxy, _auth, _label = egress_proxy()
    print(f"  egress proxy:   {_label}{' (auth set)' if _auth else ''}")
    print(f"  BEN_DISCORD_ID: {'set' if cfg.get('ben_discord_id') else 'NOT SET — bot will log but reply to nobody'}")
    token_env = bcfg["token_env"]
    token = os.environ.get(token_env)
    print(f"  {token_env}: {'set (not shown)' if token else 'NOT SET — cannot connect to Discord yet'}")
    print(f"  GEMINI_API_KEY: {'set — Gemini is the fallback LLM' if gemini_api_key() else 'not set — no Gemini fallback'}")
    print(f"  GEMINI_MODEL: {gemini_model(cfg)}")
    print(f"  OPENCODE_API_KEY: {'set — OpenCode Go is the primary LLM' if opencode_api_key() else 'not set — Gemini is the primary LLM (if its key is set)'}")
    print(f"  OPENCODE_MODEL: {opencode_model(cfg)}")
    from routing import ARGON_MODEL, CHEAP_MODEL, strong_model
    print(f"  Model routing: cheap {CHEAP_MODEL}, strong {strong_model()} "
          f"(OPENCODE_STRONG_MODEL to change the strong tier); Fable "
          f"falls back to {ARGON_MODEL} via Go when Console credits are "
          f"absent, then Gemini, then the inbox relay")
    print("  presence intent:  on in code — enable Presence Intent in the portal too")
    print("  members intent:   on in code — enable Server Members Intent in the portal too")
    _status = bcfg.get("status_activity") or {}
    if _status.get("name"):
        print(f"  status line:      {_status.get('type', 'playing')} {_status['name']}")
    else:
        print("  status line:      (none configured)")
    # Phase 2: voice / image config. No network calls here.
    try:
        import nacl  # noqa: F401
        nacl_status = f"ok (PyNaCl {nacl.__version__})"
    except ImportError:
        nacl_status = "MISSING — !join will fail; pip install PyNaCl"
    print(f"  PyNaCl (voice):   {nacl_status}")
    ffmpeg = shutil.which("ffmpeg")
    print(f"  ffmpeg (voice):   {ffmpeg or 'MISSING — TTS playback needs ffmpeg at /usr/bin/ffmpeg'}")
    print(f"  ElevenLabs TTS/STT: via custom.elevenlabs surrogate (no network call in --check)")
    print("  Bot chat: /botchat on|off|status (default on, max 3 turns); "
          "voice replies: /voicereply voice|text|both|default|status "
          "(default smart); greetings: /greetings on|off|status (default off)")
    print(f"  voice ids:        otherbot -> {media.VOICE_IDS['otherbot']} (Chris), jarvis -> {media.VOICE_IDS['jarvis']}")
    print(f"  image generation: model {media.IMAGE_GEN_MODEL} — Pollinations free tier first (no key); Gemini fallback when billing is on (~$0.034/image)")
    print("  web search: Brave Search HTML, no key — live results fed to the direct LLM with sources")
    print("  video generation: Pollinations, needs a free API key (POLLINATIONS_API_KEY) — free signup at enter.pollinations.ai, free Quest credits, then ~$0.05/video")
    # Phase 2.3 live voice receive (voice.py, experimental, mocked-tested only).
    _v_ok, _v_reason = voice_mod.voice_available()
    print(f"  voice receive:    {'ok (discord-ext-voice-recv + opus; EXPERIMENTAL, never live-tested)' if _v_ok else 'UNAVAILABLE: ' + _v_reason}")
    problems = []
    if not PATHS["inbox"].exists():
        problems.append("inbox file missing")
    if not PATHS["outbox"].exists():
        problems.append("outbox file missing")
    if problems:
        print("CHECK FAILED: " + "; ".join(problems))
        return 1
    if not token:
        print("CHECK OK (dry run): everything except the token is ready. "
              "Set the token env var to connect.")
    else:
        print("CHECK OK: ready to connect.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OtherBot / Jarvis Discord bridge bot")
    parser.add_argument("bot", nargs="?", default="otherbot", choices=BOT_NAMES,
                        help="which bot to run (default: otherbot)")
    parser.add_argument("--check", action="store_true",
                        help="validate setup without connecting to Discord")
    args = parser.parse_args(argv)
    cfg = load_config()
    bcfg = bot_config(cfg, args.bot)
    init_paths(args.bot)
    log = logging.getLogger(args.bot)

    if args.check:
        return run_check(cfg, args.bot)

    token = os.environ.get(bcfg["token_env"])
    if not token:
        log.error(
            "%s cannot log in: %s is not set. Hand the token to Muse via "
            "the Secure Vault flow (see README) — never paste it in chat or "
            "write it into a file.", bcfg["name"], bcfg["token_env"]
        )
        return 2
    if not cfg.get("ben_discord_id"):
        log.warning("BEN_DISCORD_ID is not set — the bot will log messages but reply to nobody.")

    bot = BridgeBot(cfg, args.bot)
    try:
        bot.run(token, log_handler=None)
    except discord.LoginFailure:
        log.error("Discord login failed — the token is invalid or revoked. Check the token.")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
