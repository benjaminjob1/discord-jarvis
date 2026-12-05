# Discord bot — Jarvis

> **Status: not live yet.** The bot has not completed a successful
> login yet — see the main chat for the current state. The Telegram
> pair (`telegram-bots` repo) is live.

Talk to Jarvis on Discord. The NeonOtter bot is a separate
application in its own repo (`benjaminjob1/discord-neonotter`)
sharing this same engine code (`bot.py`); each bot has its own token
and its own bridge files so the two conversations never mix.

## The full set — four bots

Ben asked for bots on Discord **and** Telegram, two personas each:

| Bot | Platform | Code | Token env var |
| --- | --- | --- | --- |
| NeonOtter | Discord | `~/workspace/discord-neonotter/` (sibling repo) | `DISCORD_TOKEN_NEONOTTER` |
| Jarvis | Discord | `~/workspace/discord-jarvis/` (this project) | `DISCORD_TOKEN_JARVIS` |
| NeonOtter | Telegram | `~/workspace/telegram-bot/` | `TELEGRAM_TOKEN_NEONOTTER` |
| Jarvis | Telegram | `~/workspace/telegram-bot/` | `TELEGRAM_TOKEN_JARVIS` |

This README covers this Discord bot in full; the sibling bot's repo
covers the other one the same way. The Telegram pair lives
in `~/workspace/telegram-bot/README.md` (same bridge design, tokens from
BotFather instead of the Developer Portal).

## What the Discord bots do

- **1:1 DMs with Ben** — DM either bot and it passes the message to Muse.
  In DMs it replies "Noted — passing that on." (NeonOtter) or "Very good,
  sir — passing that on." (Jarvis) so Ben knows the message landed.
- **Server channels, on @mention** — add the bot to a server, @mention it
  in a channel, and it passes that message on too. It reacts ✅ to the
  message so Ben knows it was picked up. It ignores everything else.
- **Server questions (phase 3)** — ask "how many people are on the
  server", "who's online", "is Gareth online" or "what is Gareth
  playing" and the bot answers from real guild data (Server Members
  intent), not a guess.
- **Presence greetings (phase 3)** — when Ben comes online or starts a
  game, the bot sends him one brief in-character DM about it (at most
  once an hour per game). Only Ben, never other members unprompted.
- **Status line** — NeonOtter shows "Playing in VR worlds", Jarvis
  shows "Listening to sir" (per-bot, from `status_activity` in
  `config.json`).
- **Group DMs are NOT supported.** Discord does not let bots join group
  DMs at all — that is a platform limit, not a bug in this bot. Use a
  server channel (above), a 1:1 DM, or the Telegram bots instead.

## How the bridge works

There is no API to chat with this Muse instance directly, so the bridge is
a pair of files per bot:

- `inbox-neonotter.md` / `inbox-jarvis.md` — the bot appends Ben's incoming
  messages here, one block each (`## msg m-...`, with timestamp, author,
  where it came from, and the text). Muse reads these files.
- `outbox-neonotter.md` / `outbox-jarvis.md` — Muse appends reply blocks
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
the right persona — NeonOtter as Muse, Jarvis in character (polite,
dry-witted, calls Ben "sir").

## Setup — what Ben needs to do

Do these steps **twice**, once for NeonOtter and once for Jarvis. Each
needs its own application and its own token.

### 1. Create the applications (Discord Developer Portal)

1. Go to https://discord.com/developers/applications and sign in.
2. **New Application** → name it `NeonOtter` → Create. Repeat for a second
   application named `Jarvis`.
3. In each application, go to **Bot** in the left menu → **Reset Token** →
   copy the token. (Do this for both. Tokens are secret — see "Handing
   over the tokens" below.)
4. On the same **Bot** page, under **Privileged Gateway Intents**, turn ON
   **Message Content Intent**, **Presence Intent** and **Server Members
   Intent**. The bots cannot read message text without Message Content
   Intent; the presence/member features (phase 3) need the other two.
5. Still on the **Bot** page, make sure **Public Bot** is OFF (just Ben
   for now — only the application owner can add a private bot to a
   server). If Discord refuses with "Private application cannot have a
   default authorization link", open the **Installation** tab, set
   **Install Link** to **None**, save, then turn Public Bot off again.
   Leave **Requires OAuth2 Code Grant** OFF — with it on, Discord
   refuses every invite with "Integration requires code grant". Only
   turn it on if a web app needing Discord login is built later.

### 2. Invite each bot to a server (optional, only for server mentions)

DMs work as soon as the bot exists — no invite needed. For server
channels, invite each bot with this URL (replace `APP_ID` with the
Application ID from the application's **General Information** page):

```
https://discord.com/oauth2/authorize?client_id=APP_ID&scope=bot&permissions=3247168
```

Permissions `3247168` = View Channel + Send Messages + Add Reactions + Read Message History + Attach Files + Connect + Speak. That is all the bots need — no admin, no moderation, no
message deletion. Pick the server, authorise, done. Do it once per bot.

### 3. Ben's Discord user id

The bots only talk to Ben, matched by user id. To find it:

1. In Discord, **Settings → Advanced → turn on Developer Mode**.
2. Right-click Ben's own name anywhere → **Copy User ID**.
3. Give that number to Muse (it is not secret) so it can go in
   `config.json` as `ben_discord_id` — or set the `BEN_DISCORD_ID`
   environment variable. Until it is set, the bots log incoming messages
   (including the sender's id) but reply to nobody.

### 4. Handing over the tokens (Secure Vault — never in chat)

Never paste a bot token in chat, and never write one into a file. Ben
hands each token to Muse through the **Secure Vault** capture flow, and
Muse places it in the service environment as `DISCORD_TOKEN_NEONOTTER`
and `DISCORD_TOKEN_JARVIS`. The code only ever reads tokens from the
environment (`os.environ`); there is no token anywhere on disk.

## Running the bots

```bash
cd ~/workspace/discord-jarvis
./run.sh --check    # validate setup without connecting
./run.sh            # start Jarvis (needs its token set)
./supervise.sh      # keep it running, restart on crash
```

`supervise.sh` refuses to loop if the token is missing — it logs why and
exits. Stop a supervised bot with `touch STOP-<bot>` (e.g. `STOP-jarvis`).

### As a service

`discord-jarvis.service` is the systemd unit for this bot.
Install it and enable it:

```bash
mkdir -p ~/.config/systemd/user
cp ~/workspace/discord-jarvis/discord-jarvis.service ~/.config/systemd/user/
systemctl --user set-environment DISCORD_TOKEN_JARVIS=... BEN_DISCORD_ID=...
systemctl --user enable --now discord-jarvis.service
```

Note: the user systemd bus is not reachable from the shell on this VM
right now, so the `systemctl --user` commands above could not be run
during setup — the unit file is installed and ready, and the bots run
under `supervise.sh` until the service is enabled. (Do not put a token in
the unit file itself.)

## Safety

- Each bot only responds to Ben (by Discord user id). Everyone else is
  ignored and logged — the log line includes their user id, which is how
  Ben finds his own id if it is not set yet.
- No admin/mod powers, no message deletion, no reading channels it was
  not mentioned in (it only acts on DMs and messages that @mention it).
- The bots never send anything except Muse's outbox replies, direct-LLM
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

## Direct-LLM mode (phase 2 — text, built 4 Dec 2026)

If `GEMINI_API_KEY` is set in the bot's environment, the bot answers Ben
itself via the Gemini API (see `gemini.py`) instead of waiting for Muse to
reply through the outbox file. The incoming message AND the bot's own reply
are still appended to the inbox, so Muse keeps full visibility and can step
in. If no key is set, or the Gemini call fails for any reason, the bot falls
back to the relay: inbox + short ack (DM) or ✅ reaction (server channel),
Muse replies via the outbox as before.

- `GEMINI_API_KEY` — Gemini API key from Google AI Studio. Never hardcode
  it, never write it into a file; pass it in the environment.
- `GEMINI_MODEL` — optional, default `gemini-2.5-flash` (free tier). A
  `gemini_model` key in `config.json` also works; the env var wins.
  `run.sh` and `discord-jarvis.service` pin `gemini-3.5-flash-lite`
  (free tier, verified working live 4 Dec 2026), matching the Telegram
  launchers.
- `./run.sh <bot> --check` reports whether the key is set and which model
  will be used.

## Phase 2 — voice notes, photos, image generation, voice speak (built 4 Dec 2026)

Built in `media.py` (stdlib only) and wired into `bot.py` `on_message`.
All of it is Ben-only, DM + server @mention, and every incoming message
and every bot reply is still appended to the inbox, so Muse keeps full
visibility. The outbox poller and relay fallback are untouched.

- **Voice notes** — send a voice/audio attachment (ogg/mp3/wav/m4a, up to
  ~5 MB) and it is transcribed with ElevenLabs Scribe v2, then lands in
  the inbox as `[voice] <transcript>` and gets a direct Gemini reply if
  the key is set, else the usual ack/reaction fallback. If transcription
  fails, the bot says so plainly.
- **Photos** — send a photo (png/jpg/webp, up to ~5 MB) and Gemini vision
  describes it; the inbox gets `[photo] <description>`. Needs
  `GEMINI_API_KEY`; without it the bot says image description is off.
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
  the latest on ..."), searches the live web (Brave, no key) and answers
  with sources, via Gemini when the key is set.
- **Voice replies** — a voice note gets a voice reply (MP3 attachment) as
  well as the text; a typed message gets text only; `/voice <message>`
  forces a voice reply too (e.g. `/voice tell me a joke`).
- **Voice-channel speak** — type `!join` in a server channel and the bot
  joins the voice channel Ben is currently in (stays until `!leave`).
  While joined, direct-LLM replies are ALSO spoken via ElevenLabs TTS
  (voice `wDsJlOXPqcvIUKdLXjDs` for both bots, matching the NeonOtter
  phone agent) in addition to being sent as text. Needs PyNaCl (in
  `requirements.txt`) and FFmpeg (`/usr/bin/ffmpeg`). Join/leave errors
  are logged and answered with a plain message.
- **Live voice receive — BUILT, EXPERIMENTAL, never live-tested**
  (`voice.py`, `test_voice.py`, 4 Dec 2026) — while joined, a
  `discord-ext-voice-recv` sink captures Ben's speech, chunks it on
  silence, transcribes via ElevenLabs Scribe (`media.stt_text`),
  appends `[voice call] <transcript>` to the inbox, answers via Gemini
  and speaks the reply with ElevenLabs TTS. Ben-only; every failure
  mode degrades to the inbox/outbox relay and never kills the bot.
  Fragile: voice-recv is experimental upstream, and this VM needs the
  libopus `.so.0` workaround in `voice.ensure_opus_loaded()`. Test
  only in a private voice channel with Ben; see `voice.py` header.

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
No live Discord testing is possible until the bots have tokens.

## Phase 3 — presence + server members (built 5 Dec 2026)

Built in `presence.py` (pure logic, no network except one guild-fetch
fallback) and wired into `bot.py` (`on_message`, `on_presence_update`).
Needs the **Presence Intent** and **Server Members Intent** on in the
Developer Portal (Bot tab) AND in code (`BridgeBot` sets both) — without
them the member cache stays empty and no presence events arrive.

- **Server questions** — "how many people are on the server", "who's
  online", "is Gareth online", "what is Gareth playing", "list the
  server members". Answers are built deterministically from
  `guild.members`, so counts and names are exact — never a Gemini
  guess. Works in a server channel, or in a DM when the bot is in
  exactly one server. "me" / "am I" resolves to Ben. Unknown names get
  "I don't see anyone called X on the server." The question and the
  answer are both appended to the inbox like any other exchange.
- **Presence greetings** — `on_presence_update` watches for Ben (only
  Ben, matched by `ben_discord_id`) coming online or starting a
  game/activity, and sends one brief in-character DM about it:
  NeonOtter playful ("Oh nice — playing Green Hell VR! …"), Jarvis dry
  and in character ("I see you've started playing Green Hell VR,
  sir. …"). Rate-limited to once per hour per game
  (`PresenceGreeter`, cooldown in `presence.py`), so a game session is
  greeted once and coming online at most hourly. If Ben's DMs are
  closed it falls back to the last channel he spoke in. Every greeting
  is logged in the inbox as `[presence] …`. Other members' presence
  changes are ignored entirely.
- **Status line** — on connect (`on_ready` → `change_presence`) each
  bot sets its own status from `status_activity` in `config.json`:
  NeonOtter `{"type": "playing", "name": "in VR worlds"}` → "Playing
  in VR worlds"; Jarvis `{"type": "listening", "name": "sir"}` →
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
