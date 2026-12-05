#!/usr/bin/env bash
# Watchdog for one Discord bridge bot: ./supervise.sh neonotter|jarvis
# Restarts the bot if it crashes. If the bot's token is not set, it logs
# why and exits instead of restart-looping — the bot cannot log in without
# a token, and looping would just burn log space.
set -u
cd "$(dirname "$0")"
# NOTE: this VM's default NO_PROXY has bracketed IPv6 entries that break
# HTTP clients (httpx dies with "Invalid port: ':1]'"). Same sanitised
# value as the Telegram launchers.
export NO_PROXY="localhost,127.0.0.1,198.19.0.1,198.19.0.2"
export no_proxy="$NO_PROXY"
BOT="${1:-jarvis}"
LOG="supervise-$BOT.log"
TOKEN_VAR="DISCORD_TOKEN_${BOT^^}"
TOKEN="${!TOKEN_VAR:-}"

if [ -z "$TOKEN" ]; then
  echo "$(date -u +%FT%TZ) supervise[$BOT]: $TOKEN_VAR is not set — bot cannot log in. Hand the token to Muse via the Secure Vault flow (see README), then start me again." | tee -a "$LOG"
  exit 1
fi

export DISCORD_TOKEN_NEONOTTER DISCORD_TOKEN_JARVIS
echo "$(date -u +%FT%TZ) supervise[$BOT]: starting bot watchdog" | tee -a "$LOG"
while true; do
  if [ -f "STOP-$BOT" ]; then
    echo "$(date -u +%FT%TZ) supervise[$BOT]: STOP-$BOT file present, not restarting" | tee -a "$LOG"
    exit 0
  fi
  .venv/bin/python bot.py "$BOT" >> "bot-$BOT.log" 2>&1
  code=$?
  echo "$(date -u +%FT%TZ) supervise[$BOT]: bot exited with code $code, restarting in 5s" | tee -a "$LOG"
  sleep 5
done
