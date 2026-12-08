# Discord bot — Jarvis

> **Status: LIVE.** The bot runs on the GCP VM (`telegram-bots`,
> service `discord-bot@jarvis`) and is logged in as JarvisBot#8151.
> Ben has been testing it in DMs and in the server. The Telegram
> pair (`telegram-bots` repo) is live too.

Talk to Jarvis on Discord. This bot has its own token and its own bridge files.

## The set — two Jarvis bots

There is a matching Jarvis bot on Telegram too:

| Bot | Platform | Code | Token env var |
| --- | --- | --- | --- |
| Jarvis | Discord | `~/workspace/discord-bot-jarvis/` (this project) | `DISCORD_TOKEN_JARVIS` |
| Jarvis | Telegram | `~/workspace/telegram-bot/` | `TELEGRAM_TOKEN_JARVIS` |

This README covers this Discord bot in full. The Telegram bot lives
in `~/workspace/telegram-bot/README.md` (same bridge design, tokens from
BotFather instead of the Developer Portal).

## What this Discord bot does

- **1:1 DMs with Ben** — DM the bot and it passes the message to Muse.
  In DMs it replies "Very good, sir — passing that on." so Ben knows the message landed.
- **Server channels, only when addressed** — add the bot to a server and
  address it by name ("Jarvis"), by @mention,
  or by replying to one of its messages, and it answers. Anything else
  gets silence — even from Ben, and even when the message names another
  bot. That is the fix for 6 Dec 2026, when both bots answered a
  question meant for Jarvis only. Exception: a message addressed to
  both bots ("both of you", "you two", "you guys", "you all", "you
  both", "both bots", "Hey bots", or naming both bots) is answered by both. It reacts ✅ to a message it picked
  up but could not answer directly, so Ben knows it was seen.
- **One bot answers general messages** — a message naming NEITHER bot
  is answered by the first-priority bot only (Jarvis first by
  default), not by both. `/priority jarvis|otherbot|both|status`
  sets it per channel; if the first bot does not answer within 15
  seconds the other steps in. A bare command in a server (/help,
  /image, /voice, …) is the same "neither named" case. Settings
  commands (/botchat, /voicereply, /greetings, /priority, /subagents,
  /voicechat, /alone-timeout)
  are applied by BOTH bots, but only the first-priority bot sends the
  confirmation.
- **Subagents** — the orchestrator can split a hard question across
  subagents. `/subagents on|off|status` enables/disables fan-out per
  channel (off = always a single direct answer); `/subagents max <n>`
  (1–9, default 3) and `/subagents depth <n>` (0–2, default 2) cap it.
- **Realtime voice** — `!join` (or "Jarvis, join voice") starts a live
  voice session via ElevenLabs ConvAI (live since 6 Dec 2026): the bot
  hears Ben and the other bot, answers out loud, and can search the
  web or fan a hard question out to the orchestrator mid-call and
  speak the answer back when it lands. A voice leave naming one bot
  ends only that bot's session; an unclear leave is confirmed in
  voice first ("did you want me to leave?"). Auto-leave: Ben gone
  60 s, nobody speaking for 10 min, no human left in the channel
  after 30 s (configurable via `/alone-timeout <seconds>|off|default|status`),
  60-minute session cap. See "Realtime voice (ElevenLabs ConvAI)" below.
- **Voice notes** — a voice note gets a voice reply + text by default.
  A voice note WITH a caption naming one bot is addressed to that bot
  only; a voice note naming the other bot aloud (no caption) gets
  silence from this bot instead of a deferral. A reply that will be
  spoken is composed as if already speaking — it never asks whether to
  send a voice note.
- **Tell Muse** — say "tell Muse ...", "ask Muse ...", "pass this on to
  Muse ..." (or the same with "main" / "the main one") and the bot
  forwards the message to main Muse through the inbox relay and only
  replies with its short acknowledgement — it does not generate a reply.
  "Tell Jarvis" with no "main" is just talking to the bot. Works in
  DMs and, when addressed to the bot, in server channels too.
- **Direct replies are short** — a few sentences unless the question
  genuinely needs more. When asked what it can do, the bot lists only
  its real capabilities: VR worlds and avatars (Unity, Blender, Udon),
  image and video generation, voice notes and voice replies, web search,
  general chat and coding help. No generic capability dumps.
- **Knows the other bot** — the bot knows OtherBot, Ben's other AI
  assistant. Both run on OpenCode Go, Haiku for quick answers, Fable
  for the hard stuff, with Argon as the fallback, and the bot will
  answer for both when Ben asks about "both of you" — it never
  pretends not to know OtherBot.
- **Server questions (phase 3)** — ask "how many people are on the
  server", "who's online", "is Gareth online" or "what is Gareth
  playing" and the bot answers from real guild data (Server Members
  intent), not a guess. "Am I online, what game am I on" is answered
  from live data too. "Who is on the server" gets a short summary
  (how many online, who is in voice, the humans online) — the full
  list only when Ben explicitly asks ("list everyone", "show all").
- **Presence greetings (phase 3)** — when Ben comes online or starts a
  game, the bot sends him one brief in-character DM about it (at most
  once an hour per game). Only Ben, never other members unprompted.
- **Status line** — Jarvis shows "Listening to sir" (from
  `status_activity` in `config.json`).
- **Group DMs are NOT supported.** Discord does not let bots join group
  DMs at all — that is a platform limit, not a bug in this bot. Use a
  server channel (above), a 1:1 DM, or the Telegram bots instead.

## How the bridge works

There is no API to chat with this Muse instance directly, so the bridge is
a pair of files per bot:

- `inbox-jarvis.md` — the bot appends Ben's incoming
  messages here, one block each (`## msg m-...`, with timestamp, author,
  where it came from, and the text). Muse reads these files.
- `outbox-jarvis.md` — Muse appends reply blocks
  here. The bot polls every 2 seconds and sends each reply once (sent ids
  are recorded in `state-<bot>.json`, so a reply is never sent twice).

A reply block looks like this (Muse writes it):

```
## reply r-001
in-reply-to: m-abc123
to: dm
text: |
Hello, Ben.
---
```

`to: dm` sends a DM to Ben; `to: <channel id>` posts in that server
channel. Anything outside a `## reply` block is ignored. Muse replies as
the right persona — Jarvis in character (polite,
dry-witted, calls Ben "sir").

## Setup — what Ben needs to do

The bot needs its own application and its own token.

### 1. Create the applications (Discord Developer Portal)

1. Go to https://discord.com/developers/applications and sign in.
2. **New Application** → name it `Jarvis` → Create.
3. In the application, go to **Bot** in the left menu → **Reset Token** →
   copy the token. (Tokens are secret — see "Handing
   over the tokens" below.)
4. On the same **Bot** page, under **Privileged Gateway Intents**, turn ON
   **Message Content Intent**, **Presence Intent** and **Server Members
   Intent**. The bot cannot read message text without Message Content
   Intent; the presence/member features (phase 3) need the other two.
5. Still on the **Bot** page, make sure **Public Bot** is OFF (just Ben
   for now — only the application owner can add a private bot to a
   server). If Discord refuses with "Private application cannot have a
   default authorization link", open the **Installation** tab, set
   **Install Link** to **None**, save, then turn Public Bot off again.
   Leave **Requires OAuth2 Code Grant** OFF — with it on, Discord
   refuses every invite with "Integration requires code grant". Only
   turn it on if a web app needing Discord login is built later.

### 2. Invite the bot to a server (optional, only for server mentions)

DMs work as soon as the bot exists — no invite needed. For server
channels, invite the bot with this URL (replace `APP_ID` with the
Application ID from the application's **General Information** page):

```
https://discord.com/oauth2/authorize?client_id=APP_ID&scope=bot&permissions=3247168
```

Permissions `3247168` = View Channel + Send Messages + Add Reactions + Read Message History + Attach Files + Connect + Speak. That is all the bot needs — no admin, no moderation, no
message deletion. Pick the server, authorise, done.

### 3. Ben's Discord user id

The bot only talks to Ben, matched by user id. To find it:

1. In Discord, **Settings → Advanced → turn on Developer Mode**.
2. Right-click Ben's own name anywhere → **Copy User ID**.
3. Give that number to Muse (it is not secret) so it can go in
   `config.json` as `ben_discord_id` — or set the `BEN_DISCORD_ID`
   environment variable. Until it is set, the bot logs incoming messages
   (including the sender's id) but replies to nobody.

### 4. Handing over the tokens (Secure Vault — never in chat)

Never paste a bot token in chat, and never write one into a file. Ben
hands the token to Muse through the **Secure Vault** capture flow, and
Muse places it in the service environment as `DISCORD_TOKEN_JARVIS`.
The code only ever reads tokens from the
environment (`os.environ`); there is no token anywhere on disk.

## Running the bots

```bash
cd ~/workspace/discord-bot-jarvis
./run.sh jarvis --check       # validate setup without connecting
./run.sh jarvis               # start Jarvis
./supervise.sh jarvis         # keep it running, restart on crash
```

`supervise.sh` refuses to loop if the token is missing — it logs why and
exits. Stop a supervised bot with `touch STOP-jarvis`.

### As a service

`discord-bot@.service` is a systemd template unit (one instance per bot).
Install it and enable it:

```bash
mkdir -p ~/.config/systemd/user
cp ~/workspace/discord-bot-jarvis/discord-bot@.service ~/.config/systemd/user/
systemctl --user set-environment DISCORD_TOKEN_JARVIS=... BEN_DISCORD_ID=...
systemctl --user enable --now discord-bot@jarvis.service
```

Note: the bots run as user services on the GCP VM
(`discord-bot@jarvis.service`, `discord-bot@otherbot.service`),
started with `systemctl --user` as the `hatch` user
(`XDG_RUNTIME_DIR=/run/user/1001`). The unit file is installed and
ready; `supervise.sh` is the fallback if the service is stopped.
(Do not put a token in the unit file itself.)

## Safety

- The bot only responds to Ben (by Discord user id). Everyone else is
  ignored and logged — the log line includes their user id, which is how
  Ben finds his own id if it is not set yet.
- No admin/mod powers, no message deletion, no reading channels it was
  not addressed in (it only acts on DMs and messages addressed to it by
  name, @mention, or reply).
- The bot never sends anything except Muse's outbox replies, direct-LLM
  replies, generated images, the short DM acknowledgement, presence
  greetings to Ben only (phase 3, DM, rate-limited), and (in a
  voice channel) spoken direct-LLM replies.

## Troubleshooting

- **Bot is online but ignores DMs**: `BEN_DISCORD_ID` is not set, or is
  wrong. Check `bot.log` — it logs every ignored message with the
  sender's id.
- **Bot cannot read message text**: Message Content Intent is off in the
  Developer Portal (step 1.4 above).
- **Server questions say "I don't see anyone" / presence greetings never
  arrive**: Presence Intent and/or Server Members Intent are off in the
  Developer Portal (step 1.4). Both must be on in the portal (they are
  already on in code); without them the member cache stays empty and no
  presence events arrive.
- **Login fails**: the token is wrong or was reset. Reset it in the
  portal and hand the new one over via the Secure Vault flow.
- **Replies never arrive on Discord**: check the outbox file has a valid
  `## reply` block and `bot-<bot>.log` for send errors. Replies are only
  sent once (tracked in `state-<bot>.json`).

## Direct-LLM mode (phase 2 — text, built 4 Dec 2026; OpenCode Go primary since 6 Dec 2026)

If `OPENCODE_API_KEY` is set in the bot's environment, the bot answers Ben
itself via the orchestrator (see below), which picks a model per
message — Haiku for simple chat, Fable for hard messages, Argon as
the fallback — instead of waiting for Muse to
reply through the outbox file. The incoming message AND the bot's own reply
are still appended to the inbox, so Muse keeps full visibility and can step
in. If the OpenCode call fails, or the key is not set, the bot falls back to
Gemini (see `gemini.py`); if that fails too, it falls back to the relay:
inbox + short ack (DM) or ✅ reaction (server channel), Muse replies via
the outbox as before.

- `OPENCODE_API_KEY` — Personal API key from the OpenCode Console
  (`oc_sk_...`, needs an active Go subscription on that workspace). Never
  hardcode it, never write it into a file; pass it in the environment. Go
  requires a stable session id per bot, sent as `x-opencode-session`
  (`ses_discord-<bot>`); the code sets it, no config needed. Note Go is
  built for coding agents and traffic is monitored — bot chat use is
  off-label and could be cut off; that is why Gemini stays as fallback.
- `OPENCODE_MODEL` — optional; honoured as a fallback for
  `OPENCODE_STRONG_MODEL` (the strong tier — see below). The
  per-message model is picked by the orchestrator, not this var.
- `GEMINI_API_KEY` — Gemini API key from Google AI Studio, now the fallback
  LLM. Never hardcode it, never write it into a file; pass it in the
  environment.
- `GEMINI_MODEL` — optional, default `gemini-2.5-flash` (free tier). A
  `gemini_model` key in `config.json` also works; the env var wins.
  `run.sh` and `discord-bot@.service` pin `gemini-3.5-flash-lite`
  (free tier, verified working live 4 Dec 2026), matching the Telegram
  launchers.
- `./run.sh <bot> --check` reports whether each key is set and which model
  will be used.

## Orchestrator + model routing (built 6 Dec 2026)

Every text message that passes the addressing check goes through the
orchestrator (`orchestrator.py`, `routing.py`), not a single direct LLM
call. Two tiers:

- **Tier 1, Claude Haiku 5.5 (`claude-haiku-5-5`) via OpenCode Go** —
  cheap ($0.10 in / $0.50 out per 1M) and fast. It only classifies the
  message (plain chat, code, image, video, voice, search, forward to
  Muse) and answers simple messages directly. It never decides fan-out,
  worker briefs, or whether a task is complex enough to split.
- **Tier 2, the strong model** — every judgment call: whether to fan
  out, how to split the work, what each worker is told to do, and which
  model each worker gets. Simple subtasks get Haiku; hard subtasks get
  the strong model. The confirmation question is composed by the strong
  model, not Haiku. If the strong model is Fable and credits are
  absent, tier 2 falls back to Argon, never to Haiku.

**Fast paths** (skip the triage call): explicit commands go straight to
their handler; "tell Muse ..." forwards; voice notes go to voice; very
short plain messages (<=60 chars, no code block) go straight to Haiku;
messages with a fenced code block or over 600 chars go straight to the
strong model. Only the ambiguous middle ground gets a triage call. If
triage is uncertain (confidence < 0.5) or the call fails, the strong
model answers.

**Strong model: Fable 5.2 (`claude-fable-5-2`, $8 in / $40 out per 1M),
pay-as-you-go only, NOT on Go.** Fable is called through the
pay-as-you-go endpoint `https://opencode.ai/inference/anthropic/v1/messages`
(the Go base is `https://opencode.ai/inference/go`; same Personal API
key, billing is workspace-level Console credits — verified against
OpenCode's official Harnesses doc, 6 Dec 2026). `OPENCODE_STRONG_MODEL`
overrides the strong model (default `claude-fable-5-2`;
`OPENCODE_MODEL` is honoured as a fallback for it; `gemini-4-argon`
also works, via Go). If a Fable call fails for lack of Console credits
(402/403/entitlement), the orchestrator falls back once to Argon via
Go, then to Gemini, then to the relay — never leaving a message
unanswered, never retrying Fable in a loop. A no-credits fallback
appends one short note to the reply, at most once per hour per bot:
Jarvis "A note, sir: Fable needs Console credits, so Argon answered instead." Ben has not bought Console credits yet, so Fable calls fail and
Argon answers until he does; do not buy credits here.

**Model indicator:** Argon replies carry no tag (it is the default).
A reply actually produced by Haiku or Fable ends with one short line:
"— via Haiku" / "— via Fable". Text replies only; voice replies are
untagged. A Fable→Argon fallback gets no tag, plus the no-credits note
above where it applies.

**`/model` command** (like `/voice`, one message only): `/model` alone
shows the current mode; `/model haiku <message>`, `/model argon
<message>`, `/model fable <message>` force that model for that one
message; `/model auto` (or no override) returns to automatic routing.
Explicit `/model fable` is strict: if Fable is unavailable the bot
replies "Fable needs Console credits first, so I can't use it yet."
and does NOT answer with another model.

**Multi-subagent fan-out:** when a task is large or has clearly
separable independent parts, tier 2 may split it (max 3 sub-agents per
message), run them in parallel, then combine into one reply. Only when
the parts are genuinely independent and the task is big enough; a
single straightforward question always gets a single direct answer.
**Confirmation gate:** when unsure whether fan-out is warranted, the
bot asks Ben first (a yes/no question; one pending confirmation per
chat) and holds the task; "no" means a single direct answer.
**Nested sub-agents:** a worker may itself spin up sub-agents, max
depth 2 below the orchestrator, max 3 children per parent, max 9
workers total per message. Only strong-model workers may propose a
split; Haiku workers always answer directly. The same confirmation
gate, fallback chain and tag rules apply at every level.
**Tree report:** the reply ends with a tree inside the same message —
"— combined from {N} workers:" then one line per worker, "• {title} —
{Model}", nested workers indented two spaces under their parent; every
worker shows its model, including Argon. The bot sends the reply with
the first level, then edits it as nested lines land; a failed edit
leaves the last good version, never a new message per level. Order at
the end of a fan-out reply: combined answer, no-credits note (if any),
tree, combiner tag (if Haiku/Fable).

Tests: `test_orchestrator.py` (58 tests: fast paths, triage/planner
parsing, confirmation, tree, nesting, caps, opencode fallback, tags),
`test_bridge.py` (§15 `/model`, §16 orchestrator wiring), `test_media_phase2.py`..

## Phase 2 — voice notes, photos, image generation, voice speak (built 4 Dec 2026)

Built in `media.py` (stdlib only) and wired into `bot.py` `on_message`.
All of it is Ben-only, DM + addressed in a server channel, and every incoming message
and every bot reply is still appended to the inbox, so Muse keeps full
visibility. The outbox poller and relay fallback are untouched.

- **Voice notes** — send a voice/audio attachment (ogg/mp3/wav/m4a, up to
  ~5 MB) and it is transcribed with ElevenLabs Scribe v2, then lands in
  the inbox as `[voice] <transcript>` and gets a direct-LLM reply if
  a key is set, else the usual ack/reaction fallback. If transcription
  fails, the bot says so plainly.
- **Photos** — send a photo (png/jpg/webp, up to ~5 MB) and OpenCode
  vision describes it (Gemini vision as fallback); the inbox gets
  `[photo] <description>`. Needs `OPENCODE_API_KEY` or `GEMINI_API_KEY`;
  without either the bot says image description is off.
- **Image generation** — `/image ...`, or a message containing "generate
  an image", "make an image of", "draw me", "create an image of", or the
  same with "a pic" / "a picture" (e.g. "generate a pic pls"), generates
  an image and sends it as a file attachment. Order: the free Pollinations
  tier first (no key, no signup); if it fails, Gemini
  (`gemini-nano-banana-2.1`) is the fallback — which needs billing enabled
  on the Google Cloud project (~$0.034/image at 1K), so with no billing
  the bot just uses the free tier. If both fail, the bot says so plainly.
- **Video generation** — `/video ...`, or "generate/make/create a video",
  renders a short clip and sends it as a file attachment, free first on
  Agnes AI (`AGNES_API_KEY`, free signup at platform.agnes-ai.com, no
  card), with Pollinations as the paid fallback (`POLLINATIONS_API_KEY`;
  video models spend paid balance only, ~$0.05 per 5 s clip).
- **Web search** — `/search ...`, or a time-sensitive question ("what's
  the latest on ..."), searches the live web and answers
  with sources, via the direct LLM when a key is set. Provider chain:
  Tavily first (`TAVILY_API_KEY`), then DuckDuckGo, then Brave HTML.
- **Voice replies** — a voice note gets a voice reply (MP3 attachment) as
  well as the text; a typed message gets text only; `/voice <message>`
  forces a voice reply too (e.g. `/voice tell me a joke`).
- **Voice-channel speak** — address the bot in a server channel and type
  `!join` (e.g. `Jarvis !join`) and the bot joins the voice channel
  Ben is currently in (stays until `!leave`). While joined, the live
  path is realtime ConvAI voice (see below); direct-LLM replies are
  ALSO spoken via ElevenLabs TTS
  (Jarvis as `wDsJlOXPqcvIUKdLXjDs`) in addition to being sent as text. Needs PyNaCl (in
  `requirements.txt`) and FFmpeg (`/usr/bin/ffmpeg`). Join/leave errors
  are logged and answered with a plain message.
- **Live voice receive — turn-based fallback** (`voice.py`,
  `test_voice.py`) — if the realtime ConvAI session is not live, a
  `discord-ext-voice-recv` sink captures Ben's speech, chunks it on
  silence, transcribes via ElevenLabs Scribe (`media.stt_text`),
  appends `[voice call] <transcript>` to the inbox, answers via the
  direct LLM and speaks the reply with ElevenLabs TTS. Ben-only; every failure
  mode degrades to the inbox/outbox relay and never kills the bot.
  Fragile: voice-recv is experimental upstream, and this VM needs the
  libopus `.so.0` workaround in `voice.ensure_opus_loaded()`.

STT choice: ElevenLabs Scribe, same key as the phone agent — no new
account, no model download. Local faster-whisper was rejected (needs a
~1GB download + CPU on this VM). See `media.py` for the full notes.

`./run.sh <bot> --check` now also reports the voice/image config status
(PyNaCl, ffmpeg, voice ids, image model + billing note). No network
calls in `--check`.

Tests: `test_media_phase2.py` (mocked attachments, stubbed media
functions, fake voice client) covers direct-reply, fallback, no-key,
STT-failure and billing-error paths. Run both suites with
`.venv/bin/python test_bridge.py` and `.venv/bin/python test_media_phase2.py`.

## Realtime voice (ElevenLabs ConvAI, live since 6 Dec 2026)

`!join` starts a realtime voice session (`convai_bridge.py`): the bot
joins the voice channel Ben is in and talks live via an ElevenLabs
ConvAI agent (Jarvis: agent `agent_1301m91dth8dfkx8nt82jwgrj0nh`,
voice `wDsJlOXPqcvIUKdLXjDs`, LLM `gemini-3.5-flash`), hearing Ben
and the other bot. Voice turns are shared with the text bridge, so
the bot remembers what was said in voice.

- **Voice web search** — the agent has a `web_search` client tool:
  encyclopaedic questions are answered from the live web (Tavily
  first, then DuckDuckGo, then Brave).
- **Orchestration-in-voice** — the agent has a
  `delegate_to_orchestration` tool: a hard question gets a fast spoken
  acknowledgement, fans out to sub-agents in the background, and the
  answer is spoken back into the live session when it lands.
- **Voice join/leave** — "Bots join" / "both join pls" join both bots;
  naming one bot joins/leaves only that bot; "both leave pls" leaves
  both. A leave naming one bot ends only that bot's session; an
  unclear or garbled leave is confirmed in voice first ("did you
  want me to leave?") and only leaves on a yes. The leave path
  checks Discord's real voice state, so a bot is never left dangling
  in a channel with no live session.
- **Auto-leave** — the session ends if Ben leaves the channel (60 s
  grace), if nobody speaks for 10 minutes, if no human is left in
  the channel (default 30 s, `/alone-timeout <seconds>|off|default|status`),
  or at the 60-minute session cap. The 30 s alone timer cancels if a
  human rejoins.
- **Bot-to-bot voice** — both bots in the same channel hear each other
  and can talk, gated by the same priority and voicechat rules as
  text (`/voicechat on|off|status`).

Tests: `test_convai_bridge.py`, `test_voice.py`, `test_voice_state.py`.

## Phase 3 — presence + server members (built 5 Dec 2026)

Built in `presence.py` (pure logic, no network except one guild-fetch
fallback) and wired into `bot.py` (`on_message`, `on_presence_update`).
Needs the **Presence Intent** and **Server Members Intent** on in the
Developer Portal (Bot tab) AND in code (`BridgeBot` sets both) — without
them the member cache stays empty and no presence events arrive.

- **Server questions** — "how many people are on the server", "who's
  online", "is Gareth online", "what is Gareth playing", "list the
  server members". Answers are built deterministically from
  `guild.members`, so counts and names are exact — never an LLM
  guess. Works in a server channel, or in a DM when the bot is in
  exactly one server. "me" / "am I" resolves to Ben. Unknown names get
  "I don't see anyone called X on the server." The question and the
  answer are both appended to the inbox like any other exchange.
- **Presence greetings** — `on_presence_update` watches for Ben (only
  Ben, matched by `ben_discord_id`) coming online or starting a
  game/activity, and sends one brief in-character DM about it:
  Jarvis dry and in character ("I see you've started playing Green Hell VR,
  sir. …"). Rate-limited to once per hour per game
  (`PresenceGreeter`, cooldown in `presence.py`), so a game session is
  greeted once and coming online at most hourly. If Ben's DMs are
  closed it falls back to the last channel he spoke in. Every greeting
  is logged in the inbox as `[presence] …`. Other members' presence
  changes are ignored entirely.
- **Status line** — on connect (`on_ready` → `change_presence`) the
  bot sets its own status from `status_activity` in `config.json`:
  Jarvis `{"type": "listening", "name": "sir"}` →
  "Listening to sir". Playing / listening / watching / streaming /
  competing / custom are supported; unknown type or empty name means
  no status is set. `./run.sh <bot> --check` prints the configured
  line.

Tests: `test_presence.py` (57 checks: activity descriptions, member
snapshots, question detection/answering, greeter cooldown rules,
intents on in code, `on_message`/`on_presence_update` wiring with fake
Discord objects, status mapping + `on_ready`). Run with
`.venv/bin/python test_presence.py`. Also fixed in this pass: the video
test in `test_media_phase2.py` stubbed `media.pollinations_generate_video`,
but the handler now calls the `media.generate_video` wrapper (Agnes
first) — the stub now targets the wrapper, so the suite passes again.
