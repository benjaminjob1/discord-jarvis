#!/usr/bin/env python3
"""Offline tests for the Discord bridge file protocol.

Tests format/parse round-trips, sent-tracking, and the server @mention
rule (Ben needs no @mention in a server channel; anyone else still does)
without connecting to Discord. Run: .venv/bin/python test_bridge.py
"""

import asyncio
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bot  # noqa: E402


def main() -> int:
    failures = 0

    with tempfile.TemporaryDirectory() as tmp:
        bot.init_paths("neonotter")
        # Point the bridge files at the temp dir.
        bot.PATHS["inbox"] = Path(tmp) / "inbox-neonotter.md"
        bot.PATHS["outbox"] = Path(tmp) / "outbox-neonotter.md"
        bot.PATHS["state"] = Path(tmp) / "state-neonotter.json"

        # 1. Inbox block formats and parses back.
        block = bot.format_inbox_block("m-test123", "Ben (id 999)", "999", "dm",
                                       "Hello from a DM\nsecond line")
        bot.append_inbox(block)
        text = bot.PATHS["inbox"].read_text()
        assert "## msg m-test123" in text and "Hello from a DM" in text
        print("ok: inbox append/format")

        # 2. Outbox parsing: two replies, comments ignored, multi-line text.
        bot.PATHS["outbox"].write_text(
            "# a comment line\n"
            "## reply r-1\n"
            "in-reply-to: m-test123\n"
            "to: dm\n"
            "text: |\n"
            "Hi Ben.\n"
            "Second line here.\n"
            "---\n"
            "## reply r-2\n"
            "in-reply-to: m-other\n"
            "to: 123456789\n"
            "text: |\n"
            "Channel reply.\n"
            "---\n"
            "trailing note, ignored\n"
        )
        replies = bot.parse_outbox_blocks(bot.PATHS["outbox"].read_text())
        assert len(replies) == 2, replies
        assert replies[0]["id"] == "r-1" and replies[0]["to"] == "dm"
        assert replies[0]["text"] == "Hi Ben.\nSecond line here.", repr(replies[0]["text"])
        assert replies[1]["to"] == "123456789" and replies[1]["text"] == "Channel reply."
        print("ok: outbox parse (2 replies, comments ignored)")

        # 3. Sent-tracking: mark_sent persists and load_state reads it back.
        bot.mark_sent("r-1")
        state = bot.load_state()
        assert state["sent_replies"] == ["r-1"], state
        bot.mark_sent("r-1")  # duplicate must not double-record
        assert bot.load_state()["sent_replies"] == ["r-1"]
        print("ok: sent-tracking (no duplicates)")

        # 4. Malformed blocks are skipped, not fatal.
        bad = bot.parse_outbox_blocks("## reply \nto: dm\ntext: |\nno id\n---\n")
        assert bad == [], bad
        print("ok: malformed blocks skipped")

    # 5. Both bot configs load.
    cfg = bot.load_config()
    for name in bot.BOT_NAMES:
        bcfg = bot.bot_config(cfg, name)
        assert bcfg["token_env"] and bcfg["name"], name
    print("ok: both bot configs load (neonotter, jarvis)")

    # 6. Server @mention rule: Ben needs no @mention, others still do.
    # Handlers are exercised with fake messages; GEMINI_API_KEY is unset in
    # this process, so direct replies are None and nothing goes to the net.
    with tempfile.TemporaryDirectory() as tmp:
        bot.init_paths("neonotter")
        bot.PATHS["inbox"] = Path(tmp) / "inbox-neonotter.md"
        bot.PATHS["outbox"] = Path(tmp) / "outbox-neonotter.md"
        bot.PATHS["state"] = Path(tmp) / "state-neonotter.json"
        cfg = bot.load_config()
        cfg["ben_discord_id"] = "999"
        client = bot.BridgeBot(cfg, "neonotter")
        client.gemini_key = ""  # relay-only: no network in tests
        # Fake the logged-in bot user so @mentions can be detected.
        fake_self = SimpleNamespace(id=12345)
        client._connection.user = fake_self

        def inbox_text():
            p = bot.PATHS["inbox"]
            return p.read_text() if p.exists() else ""

        def server_message(author_id, content, mentions=None):
            sent = []
            reactions = []

            async def _send(text, _store=sent):
                _store.append(text)

            async def _react(emoji, _store=reactions):
                _store.append(emoji)

            channel = SimpleNamespace(name="general", id=123, send=_send)
            msg = SimpleNamespace(
                author=SimpleNamespace(bot=False, id=author_id, voice=None),
                guild=SimpleNamespace(name="TestServer"),
                channel=channel,
                content=content,
                mentions=mentions or [],
                attachments=[],
                add_reaction=_react,
            )
            return msg, sent, reactions

        # 6a. Ben, no @mention -> processed (relayed to inbox, ✅ fallback).
        msg, _, reactions = server_message(999, "hello bot")
        asyncio.run(client.on_message(msg))
        assert "hello bot" in inbox_text()
        assert reactions == ["✅"]
        print("ok: server message from Ben without @mention -> processed")

        # 6b. Non-Ben, no @mention -> ignored.
        before = inbox_text()
        msg, _, _ = server_message(111, "hello bot")
        asyncio.run(client.on_message(msg))
        assert inbox_text() == before
        print("ok: server message from non-Ben without @mention -> ignored")

        # 6c. Ben with @mention -> still processed (mention stripped).
        msg, _, _ = server_message(999, "<@12345> hello again", mentions=[fake_self])
        asyncio.run(client.on_message(msg))
        assert "hello again" in inbox_text()
        print("ok: server message from Ben with @mention -> processed")

        # 6d. Non-Ben with @mention -> still ignored.
        before = inbox_text()
        msg, _, _ = server_message(111, "<@12345> hello again", mentions=[fake_self])
        asyncio.run(client.on_message(msg))
        assert inbox_text() == before
        print("ok: server message from non-Ben with @mention -> ignored")

        # 6e. Ben DM without @mention -> still processed (unchanged).
        msg, sent, _ = server_message(999, "hello in dm")
        msg.guild = None
        asyncio.run(client.on_message(msg))
        assert "hello in dm" in inbox_text()
        assert sent == ["Noted — passing that on."]
        print("ok: DM from Ben without @mention -> processed")

    print(f"{'ALL TESTS PASSED' if failures == 0 else 'FAILURES: ' + str(failures)}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
