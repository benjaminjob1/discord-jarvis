#!/usr/bin/env bash
# Start one Discord bridge bot: ./run.sh neonotter | ./run.sh jarvis
# Pass --check to validate setup without connecting.
# Needs the bot's token in the environment (never in a file).
set -e
cd "$(dirname "$0")"
# NOTE: this VM's default NO_PROXY has bracketed IPv6 entries that break
# HTTP clients (httpx dies with "Invalid port: ':1]'"). Same sanitised
# value as the Telegram launchers.
export NO_PROXY="localhost,127.0.0.1,198.19.0.1,198.19.0.2"
export no_proxy="$NO_PROXY"
# Direct-LLM model pinned to gemini-3.5-flash-lite (free tier, verified
# working live 4 Dec 2026; gemini-3.8-flash returned 503 high-demand),
# matching the Telegram launchers.
export GEMINI_MODEL="gemini-3.5-flash-lite"
BOT="${1:-jarvis}"
if [[ "$BOT" == -* ]]; then
  exec .venv/bin/python bot.py jarvis "$@"
fi
shift || true
exec .venv/bin/python bot.py "$BOT" "$@"
