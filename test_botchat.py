#!/usr/bin/env python3
"""Unit tests for botchat.py (bot-to-bot visibility + talk control,
voice-reply mode, greetings / welcome-back). No network, no Telegram:
the shared context and state live in a temp dir. Run:
.venv/bin/python test_botchat.py
"""
import json
import tempfile
import time
import unittest
from pathlib import Path

import botchat


def _set_last_ben(tmp: Path, ago_seconds: float) -> None:
    state_file = botchat.state_path(tmp)
    state = json.loads(state_file.read_text())
    state.setdefault("bot", {"greetings": True, "last_ben_ts": 0.0})
    state["bot"]["last_ben_ts"] = time.time() - ago_seconds
    state_file.write_text(json.dumps(state))


def _set_one_off_at(tmp: Path, chat_id, for_bot: str, ago_seconds: float) -> None:
    state_file = botchat.state_path(tmp)
    state = json.loads(state_file.read_text())
    chat = state["chats"][str(chat_id)]
    chat["one_off"] = {"for": for_bot, "asked_by": "jarvis",
                       "at": time.time() - ago_seconds}
    state_file.write_text(json.dumps(state))


class ContextTests(unittest.TestCase):
    def test_peer_messages_only_the_other_bot(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            botchat.record_group_message(base, -100, "otherbot", "Hello Ben")
            botchat.record_group_message(base, -100, "jarvis", "Hi Ben")
            botchat.record_group_message(base, -100, "otherbot", "VR at 10:00")
            peers = botchat.read_peer_messages(base, -100, "jarvis")
            self.assertEqual([p["text"] for p in peers],
                             ["Hello Ben", "VR at 10:00"])
            self.assertTrue(all(p["bot"] == "otherbot" for p in peers))

    def test_peer_context_text_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            self.assertIsNone(botchat.peer_context_text(base, -100,
                                                        "jarvis", "OtherBot"))
            botchat.record_group_message(base, -100, "otherbot",
                                         "I like VR a lot")
            text = botchat.peer_context_text(base, -100, "jarvis",
                                             "OtherBot")
            self.assertIn("Recent messages from OtherBot", text)
            self.assertIn("- I like VR a lot", text)
            self.assertIn("Use these when Ben asks about OtherBot", text)

    def test_peer_context_keeps_last_ten(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            for i in range(12):
                botchat.record_group_message(base, -100, "otherbot", f"msg {i}")
            peers = botchat.read_peer_messages(base, -100, "jarvis")
            self.assertEqual(len(peers), 10)
            self.assertEqual(peers[0]["text"], "msg 2")
            self.assertEqual(peers[-1]["text"], "msg 11")

    def test_context_file_pruned_and_latest_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            for i in range(250):
                botchat.record_group_message(base, -100, "otherbot", f"m{i}")
            path = botchat.context_path(base, -100)
            lines = path.read_text().splitlines()
            self.assertLessEqual(len(lines), 200)
            self.assertIn("m249", lines[-1])

    def test_empty_text_not_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            botchat.record_group_message(base, -100, "otherbot", "")
            self.assertFalse(botchat.context_path(base, -100).exists())


class ControlTests(unittest.TestCase):
    def test_claim_control_on_off_and_dedup(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            self.assertFalse(botchat.botchat_on(base, -100))
            # First claim applies and confirms.
            self.assertTrue(botchat.claim_control(base, -100, "on",
                                                  "jarvis"))
            self.assertTrue(botchat.botchat_on(base, -100))
            # The other bot claiming the SAME action within 10s is deduped.
            self.assertFalse(botchat.claim_control(base, -100, "on",
                                                   "otherbot"))
            self.assertTrue(botchat.botchat_on(base, -100))
            # A different action still applies.
            self.assertTrue(botchat.claim_control(base, -100, "off",
                                                  "otherbot"))
            self.assertFalse(botchat.botchat_on(base, -100))
            # The same bot re-claiming is not deduped against itself.
            self.assertTrue(botchat.claim_control(base, -100, "off",
                                                  "otherbot"))

    def test_turns_and_loop_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            # Off: never replies to the other bot.
            self.assertFalse(botchat.claim_bot_turn(base, -100, "otherbot"))
            self.assertEqual(botchat.turns_since_ben(base, -100), 0)
            botchat.claim_control(base, -100, "on", "jarvis")
            # On: three turns, then the guard stops it.
            for _ in range(3):
                self.assertTrue(botchat.claim_bot_turn(base, -100,
                                                       "otherbot"))
            self.assertEqual(botchat.turns_since_ben(base, -100), 3)
            self.assertFalse(botchat.claim_bot_turn(base, -100, "otherbot"))
            # Ben speaking resets the count.
            botchat.note_ben_message(base, -100)
            self.assertEqual(botchat.turns_since_ben(base, -100), 0)
            self.assertTrue(botchat.claim_bot_turn(base, -100, "otherbot"))

    def test_one_off_permission(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            # Off, but a one-off for otherbot lets otherbot answer once.
            botchat.set_one_off(base, -100, "otherbot", "jarvis")
            self.assertTrue(botchat.claim_bot_turn(base, -100, "otherbot"))
            # Consumed: the next claim (still off) fails.
            self.assertFalse(botchat.claim_bot_turn(base, -100, "otherbot"))
            # A one-off for the other bot does not cover this bot.
            botchat.set_one_off(base, -100, "jarvis", "otherbot")
            self.assertFalse(botchat.claim_bot_turn(base, -100, "otherbot"))
            # A stale one-off (older than ten minutes) does not count.
            _set_one_off_at(base, -100, "otherbot", ago_seconds=601)
            self.assertFalse(botchat.claim_bot_turn(base, -100, "otherbot"))

    def test_note_ben_message_keeps_fresh_one_off(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            botchat.set_one_off(base, -100, "otherbot", "jarvis")
            # Ben's message arriving right after the ask was set must
            # NOT clear the fresh permission (both bots process Ben's
            # message at the same time as the ask is set).
            botchat.note_ben_message(base, -100)
            self.assertTrue(botchat.claim_bot_turn(base, -100, "otherbot"))
            # A stale one-off (older than a minute) IS cleared when
            # Ben speaks again.
            botchat.set_one_off(base, -100, "otherbot", "jarvis")
            _set_one_off_at(base, -100, "otherbot", ago_seconds=120)
            botchat.note_ben_message(base, -100)
            self.assertFalse(botchat.claim_bot_turn(base, -100, "otherbot"))


class ParserTests(unittest.TestCase):
    def test_botchat_command(self):
        self.assertEqual(botchat.parse_botchat_command("/botchat"),
                         ("show", ""))
        self.assertEqual(botchat.parse_botchat_command("/botchat on"),
                         ("on", ""))
        self.assertEqual(botchat.parse_botchat_command("/botchat off"),
                         ("off", ""))
        self.assertEqual(botchat.parse_botchat_command("/botchat status"),
                         ("status", ""))
        self.assertEqual(botchat.parse_botchat_command("/botchat maybe")[0],
                         "unknown")
        self.assertEqual(botchat.parse_botchat_command("hello")[0],
                         "not-a-command")

    def test_voicereply_command(self):
        self.assertEqual(botchat.parse_voicereply_command("/voicereply"),
                         ("show", ""))
        for verb in ("voice", "text", "both", "default", "status"):
            self.assertEqual(
                botchat.parse_voicereply_command(f"/voicereply {verb}"),
                (verb, ""))
        self.assertEqual(
            botchat.parse_voicereply_command("/voicereply loud")[0],
            "unknown")

    def test_greetings_command(self):
        self.assertEqual(botchat.parse_greetings_command("/greetings"),
                         ("show", ""))
        self.assertEqual(botchat.parse_greetings_command("/greetings on"),
                         ("on", ""))
        self.assertEqual(botchat.parse_greetings_command("/greetings off"),
                         ("off", ""))
        self.assertEqual(
            botchat.parse_greetings_command("/greetings status"),
            ("status", ""))


class DetectorTests(unittest.TestCase):
    def test_botchat_off_checked_before_on(self):
        # "don't talk to each other" contains the on phrase "talk to
        # each other" — callers check off first, so off wins. The on
        # detector alone also matches (the phrase is inside it); the
        # ordering lives in the caller, not the detector.
        text = "don't talk to each other"
        self.assertTrue(botchat.detect_botchat_off(text))
        self.assertTrue(botchat.detect_botchat_on(text))
        self.assertTrue(botchat.detect_botchat_on("talk to each other"))
        self.assertFalse(botchat.detect_botchat_off("talk to each other"))

    def test_botchat_phrases(self):
        for phrase in ("you two can talk", "chat amongst yourselves",
                       "discuss it together"):
            self.assertTrue(botchat.detect_botchat_on(phrase), phrase)
        for phrase in ("stop talking to each other", "only talk to me",
                       "don't chat amongst yourselves"):
            self.assertTrue(botchat.detect_botchat_off(phrase), phrase)
        self.assertFalse(botchat.detect_botchat_on("hello there"))
        self.assertFalse(botchat.detect_botchat_off("hello there"))

    def test_detect_ask_other(self):
        ask = botchat.detect_ask_other(
            "Jarvis, ask OtherBot what he thinks about VR", ("otherbot",))
        self.assertEqual(ask, {"other": "otherbot",
                               "question": "what do you think about VR?"})
        ask = botchat.detect_ask_other("ask OtherBot", ("otherbot",))
        self.assertEqual(ask["question"], "what do you think")
        ask = botchat.detect_ask_other("ask OtherBot to review my code",
                                       ("otherbot",))
        self.assertEqual(ask["question"], "could you review my code?")
        self.assertIsNotNone(botchat.detect_ask_other(
            "get OtherBot's take on this", ("otherbot",)))
        self.assertIsNotNone(botchat.detect_ask_other(
            "check with OtherBot about the poll", ("otherbot",)))
        # "What does OtherBot think?" (no "ask") is answered from
        # context, not an ask.
        self.assertIsNone(botchat.detect_ask_other(
            "what does OtherBot think?", ("otherbot",)))
        # Asking the wrong bot does not match.
        self.assertIsNone(botchat.detect_ask_other(
            "ask Jarvis about it", ("otherbot",)))
        self.assertIsNone(botchat.detect_ask_other("", ("otherbot",)))

    def test_format_ask_message(self):
        self.assertEqual(
            botchat.format_ask_message("OtherBot", "what do you think?"),
            "OtherBot, Ben asked me to ask you: what do you think?")


class VoicereplyTests(unittest.TestCase):
    def test_default_is_unset_smart_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            self.assertIsNone(botchat.voicereply_setting(base, -100))
            self.assertEqual(botchat.voicereply_mode(base, -100), "both")

    def test_set_get_and_clear(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            botchat.set_voicereply(base, -100, "text")
            self.assertEqual(botchat.voicereply_setting(base, -100), "text")
            self.assertEqual(botchat.voicereply_mode(base, -100), "text")
            botchat.set_voicereply(base, -100, "voice")
            self.assertEqual(botchat.voicereply_setting(base, -100), "voice")
            # Clearing goes back to the smart default.
            botchat.set_voicereply(base, -100, None)
            self.assertIsNone(botchat.voicereply_setting(base, -100))
            self.assertEqual(botchat.voicereply_mode(base, -100), "both")

    def test_status_texts(self):
        self.assertIn("smart default",
                      botchat.voicereply_status_text(None))
        self.assertIn("voice only",
                      botchat.voicereply_status_text("voice"))
        self.assertIn("text only",
                      botchat.voicereply_status_text("text"))
        self.assertIn("voice and text",
                      botchat.voicereply_status_text("both"))


class GreetingsTests(unittest.TestCase):
    def test_default_off(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            self.assertFalse(botchat.greetings_on(base))
            botchat.set_greetings(base, True)
            self.assertTrue(botchat.greetings_on(base))
            botchat.set_greetings(base, False)
            self.assertFalse(botchat.greetings_on(base))

    def test_welcome_back_gap(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            # Off: never.
            self.assertFalse(botchat.should_welcome_back(base))
            botchat.set_greetings(base, True)
            # On, but Ben never messaged: no gap to measure.
            self.assertFalse(botchat.should_welcome_back(base))
            # On, last message 7 hours ago: welcome back.
            _set_last_ben(base, ago_seconds=7 * 3600)
            self.assertTrue(botchat.should_welcome_back(base))
            # On, last message 1 hour ago: not yet.
            _set_last_ben(base, ago_seconds=3600)
            self.assertFalse(botchat.should_welcome_back(base))
            # note_ben_activity resets the gap to now.
            botchat.note_ben_activity(base)
            self.assertFalse(botchat.should_welcome_back(base))

    def test_status_texts(self):
        self.assertIn("ON", botchat.greetings_status_text(True))
        self.assertIn("OFF", botchat.greetings_status_text(False))
        self.assertIn("ON", botchat.botchat_status_text(True, 0))
        self.assertIn("OFF", botchat.botchat_status_text(False, 0))


class PendingMediaTests(unittest.TestCase):
    """Pending media: a bare media request is remembered per chat
    (kind + which bot asked), taken by that bot's next message, and
    expires after an hour."""

    def test_set_peek_clear(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            self.assertIsNone(botchat.pending_media(base, "123"))
            botchat.set_pending_media(base, "123", "both", "jarvis")
            entry = botchat.pending_media(base, "123")
            self.assertEqual(entry["kind"], "both")
            self.assertEqual(entry["by"], "jarvis")
            botchat.clear_pending_media(base, "123")
            self.assertIsNone(botchat.pending_media(base, "123"))

    def test_invalid_kind_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            botchat.set_pending_media(base, "123", "song", "jarvis")
            self.assertIsNone(botchat.pending_media(base, "123"))

    def test_expires_after_an_hour(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            botchat.set_pending_media(base, "123", "image", "otherbot")
            # Backdate the entry past the TTL.
            state = botchat._load_state(base)
            state["chats"]["123"]["pending_media"]["at"] = (
                time.time() - 3700)
            botchat._save_state(base, state)
            self.assertIsNone(botchat.pending_media(base, "123"))

    def test_per_chat_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            botchat.set_pending_media(base, "123", "video", "jarvis")
            self.assertIsNone(botchat.pending_media(base, "456"))
            self.assertEqual(
                botchat.pending_media(base, "123")["kind"], "video")


if __name__ == "__main__":
    unittest.main(verbosity=2)
