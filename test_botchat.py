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
    chat["one_off"] = {"for": for_bot, "asked_by": "otherbot",
                       "at": time.time() - ago_seconds}
    state_file.write_text(json.dumps(state))


class ContextTests(unittest.TestCase):
    def test_peer_messages_only_the_other_bot(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            botchat.record_group_message(base, -100, "jarvis", "Hello Ben")
            botchat.record_group_message(base, -100, "otherbot", "Hi Ben")
            botchat.record_group_message(base, -100, "jarvis", "VR at 10:00")
            peers = botchat.read_peer_messages(base, -100, "otherbot")
            self.assertEqual([p["text"] for p in peers],
                             ["Hello Ben", "VR at 10:00"])
            self.assertTrue(all(p["bot"] == "jarvis" for p in peers))

    def test_peer_context_text_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            self.assertIsNone(botchat.peer_context_text(base, -100,
                                                        "otherbot", "Jarvis"))
            botchat.record_group_message(base, -100, "jarvis",
                                         "I like VR a lot")
            text = botchat.peer_context_text(base, -100, "otherbot",
                                             "Jarvis")
            self.assertIn("Recent messages from Jarvis", text)
            self.assertIn("- I like VR a lot", text)
            self.assertIn("Use these when Ben asks about Jarvis", text)

    def test_peer_context_keeps_last_ten(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            for i in range(12):
                botchat.record_group_message(base, -100, "jarvis", f"msg {i}")
            peers = botchat.read_peer_messages(base, -100, "otherbot")
            self.assertEqual(len(peers), 10)
            self.assertEqual(peers[0]["text"], "msg 2")
            self.assertEqual(peers[-1]["text"], "msg 11")

    def test_context_file_pruned_and_latest_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            for i in range(250):
                botchat.record_group_message(base, -100, "jarvis", f"m{i}")
            path = botchat.context_path(base, -100)
            lines = path.read_text().splitlines()
            self.assertLessEqual(len(lines), 200)
            self.assertIn("m249", lines[-1])

    def test_empty_text_not_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            botchat.record_group_message(base, -100, "jarvis", "")
            self.assertFalse(botchat.context_path(base, -100).exists())


class ControlTests(unittest.TestCase):
    def test_claim_control_on_off_and_dedup(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            # Bot-chat is ON by default (6 Dec 2026).
            self.assertTrue(botchat.botchat_on(base, -100))
            # First claim applies and confirms.
            self.assertTrue(botchat.claim_control(base, -100, "on",
                                                  "otherbot"))
            self.assertTrue(botchat.botchat_on(base, -100))
            # The other bot claiming the SAME action within 10s is deduped.
            self.assertFalse(botchat.claim_control(base, -100, "on",
                                                   "jarvis"))
            self.assertTrue(botchat.botchat_on(base, -100))
            # A different action still applies.
            self.assertTrue(botchat.claim_control(base, -100, "off",
                                                  "jarvis"))
            self.assertFalse(botchat.botchat_on(base, -100))
            # The same bot re-claiming is not deduped against itself.
            self.assertTrue(botchat.claim_control(base, -100, "off",
                                                  "jarvis"))

    def test_turns_and_loop_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            # Off (explicit — the default is on): never replies to
            # the other bot.
            botchat.set_botchat(base, -100, False)
            self.assertFalse(botchat.claim_bot_turn(base, -100, "jarvis"))
            self.assertEqual(botchat.turns_since_ben(base, -100), 0)
            botchat.claim_control(base, -100, "on", "otherbot")
            # On: three turns, then the guard stops it.
            for _ in range(3):
                self.assertTrue(botchat.claim_bot_turn(base, -100,
                                                       "jarvis"))
            self.assertEqual(botchat.turns_since_ben(base, -100), 3)
            self.assertFalse(botchat.claim_bot_turn(base, -100, "jarvis"))
            # Ben speaking resets the count.
            botchat.note_ben_message(base, -100)
            self.assertEqual(botchat.turns_since_ben(base, -100), 0)
            self.assertTrue(botchat.claim_bot_turn(base, -100, "jarvis"))

    def test_one_off_permission(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            # Off (explicit — the default is on), but a one-off for
            # jarvis lets jarvis answer once.
            botchat.set_botchat(base, -100, False)
            botchat.set_one_off(base, -100, "jarvis", "otherbot")
            self.assertTrue(botchat.claim_bot_turn(base, -100, "jarvis"))
            # Consumed: the next claim (still off) fails.
            self.assertFalse(botchat.claim_bot_turn(base, -100, "jarvis"))
            # A one-off for the other bot does not cover this bot.
            botchat.set_one_off(base, -100, "otherbot", "jarvis")
            self.assertFalse(botchat.claim_bot_turn(base, -100, "jarvis"))
            # A stale one-off (older than ten minutes) does not count.
            _set_one_off_at(base, -100, "jarvis", ago_seconds=601)
            self.assertFalse(botchat.claim_bot_turn(base, -100, "jarvis"))

    def test_note_ben_message_keeps_fresh_one_off(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            # Off (explicit — the default is on): only a one-off can
            # allow a turn, so this tests the one-off lifecycle.
            botchat.set_botchat(base, -100, False)
            botchat.set_one_off(base, -100, "jarvis", "otherbot")
            # Ben's message arriving right after the ask was set must
            # NOT clear the fresh permission (both bots process Ben's
            # message at the same time as the ask is set).
            botchat.note_ben_message(base, -100)
            self.assertTrue(botchat.claim_bot_turn(base, -100, "jarvis"))
            # A stale one-off (older than a minute) IS cleared when
            # Ben speaks again.
            botchat.set_one_off(base, -100, "jarvis", "otherbot")
            _set_one_off_at(base, -100, "jarvis", ago_seconds=120)
            botchat.note_ben_message(base, -100)
            self.assertFalse(botchat.claim_bot_turn(base, -100, "jarvis"))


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

    def test_subagents_command(self):
        self.assertEqual(botchat.parse_subagents_command("/subagents"),
                         ("show", ""))
        self.assertEqual(botchat.parse_subagents_command("/subagents on"),
                         ("on", ""))
        self.assertEqual(botchat.parse_subagents_command("/subagents off"),
                         ("off", ""))
        self.assertEqual(
            botchat.parse_subagents_command("/subagents status"),
            ("status", ""))
        self.assertEqual(botchat.parse_subagents_command("/subagents max 5"),
                         ("max", "5"))
        self.assertEqual(
            botchat.parse_subagents_command("/subagents depth 1"),
            ("depth", "1"))
        self.assertEqual(
            botchat.parse_subagents_command("/subagents max")[0], "max")
        self.assertEqual(
            botchat.parse_subagents_command("/subagents maybe")[0],
            "unknown")
        self.assertEqual(botchat.parse_subagents_command("hello")[0],
                         "not-a-command")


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
            "OtherBot, ask Jarvis what he thinks about VR", ("jarvis",))
        self.assertEqual(ask, {"other": "jarvis",
                               "question": "what do you think about VR?"})
        ask = botchat.detect_ask_other("ask Jarvis", ("jarvis",))
        self.assertEqual(ask["question"], "what do you think")
        ask = botchat.detect_ask_other("ask Jarvis to review my code",
                                       ("jarvis",))
        self.assertEqual(ask["question"], "could you review my code?")
        self.assertIsNotNone(botchat.detect_ask_other(
            "get Jarvis's take on this", ("jarvis",)))
        self.assertIsNotNone(botchat.detect_ask_other(
            "check with Jarvis about the poll", ("jarvis",)))
        # "What does Jarvis think?" (no "ask") is answered from
        # context, not an ask.
        self.assertIsNone(botchat.detect_ask_other(
            "what does Jarvis think?", ("jarvis",)))
        # Asking the wrong bot does not match.
        self.assertIsNone(botchat.detect_ask_other(
            "ask OtherBot about it", ("jarvis",)))
        self.assertIsNone(botchat.detect_ask_other("", ("jarvis",)))

    def test_format_ask_message(self):
        self.assertEqual(
            botchat.format_ask_message("Jarvis", "what do you think?"),
            "Jarvis, Ben asked me to ask you: what do you think?")


class VoicechatTests(unittest.TestCase):
    """The /voicechat switch (6 Dec 2026, Ben: the bots would not
    stop talking to each other in voice). Per chat, persisted like
    botchat state; default ON; independent of text botchat."""

    def test_default_is_on(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            self.assertTrue(botchat.voicechat_on(base, -100))

    def test_set_get_persists(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            botchat.set_voicechat(base, -100, False)
            self.assertFalse(botchat.voicechat_on(base, -100))
            botchat.set_voicechat(base, -100, True)
            self.assertTrue(botchat.voicechat_on(base, -100))
            # Per chat: another chat is unaffected.
            self.assertTrue(botchat.voicechat_on(base, -200))

    def test_parse_voicechat_command(self):
        self.assertEqual(botchat.parse_voicechat_command("/voicechat"),
                         ("show", ""))
        self.assertEqual(botchat.parse_voicechat_command("/voicechat on"),
                         ("on", ""))
        self.assertEqual(botchat.parse_voicechat_command("/voicechat off"),
                         ("off", ""))
        self.assertEqual(
            botchat.parse_voicechat_command("/voicechat status"),
            ("status", ""))
        self.assertEqual(
            botchat.parse_voicechat_command("/voicechat maybe")[0],
            "unknown")
        self.assertEqual(botchat.parse_voicechat_command("hello")[0],
                         "not-a-command")

    def test_status_text(self):
        self.assertIn("ON", botchat.voicechat_status_text(True))
        self.assertIn("OFF", botchat.voicechat_status_text(False))
        self.assertIn("only talk",
                      botchat.voicechat_status_text(False))

    def test_detect_voicechat_off(self):
        for phrase in ("stop talking to each other",
                       "don't talk to each other",
                       "do not talk to each other",
                       "you two stop",
                       "stop chatting to each other"):
            self.assertTrue(botchat.detect_voicechat_off(phrase), phrase)
        # "talk to each other" alone is an ON phrase, not a stop.
        self.assertFalse(botchat.detect_voicechat_off("talk to each other"))
        self.assertFalse(botchat.detect_voicechat_off("hello there"))
        self.assertFalse(botchat.detect_voicechat_off(""))

    def test_claim_dedups_the_other_bot(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            self.assertTrue(botchat.claim_voicechat_control(
                base, -100, "off", "otherbot"))
            self.assertFalse(botchat.voicechat_on(base, -100))
            # The other bot claiming the same action stays silent.
            self.assertFalse(botchat.claim_voicechat_control(
                base, -100, "off", "jarvis"))
            # A different action claims fine.
            self.assertTrue(botchat.claim_voicechat_control(
                base, -100, "on", "jarvis"))
            self.assertTrue(botchat.voicechat_on(base, -100))

    def test_voicechat_independent_of_botchat(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            botchat.set_voicechat(base, -100, False)
            self.assertTrue(botchat.botchat_on(base, -100))
            botchat.set_voicechat(base, -100, True)
            botchat.set_botchat(base, -100, False)
            self.assertTrue(botchat.voicechat_on(base, -100))


class AloneTimeoutTests(unittest.TestCase):
    """The /alone-timeout setting (8 Dec 2026, Ben): leave a voice
    channel after this delay when no human is left in it. Default
    30 s; 0 = off; None clears back to the default."""

    def test_default_is_30_seconds(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            self.assertEqual(botchat.alone_timeout_setting(base, -100), 30)

    def test_set_get_persists_and_clamps(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            self.assertEqual(botchat.set_alone_timeout(base, -100, 90), 90)
            self.assertEqual(botchat.alone_timeout_setting(base, -100), 90)
            # Below the 5 s floor clamps up; above the 600 s cap
            # clamps down.
            self.assertEqual(botchat.set_alone_timeout(base, -100, 3), 5)
            self.assertEqual(botchat.set_alone_timeout(base, -100, 9999),
                             600)
            # Per chat: another chat is unaffected.
            self.assertEqual(botchat.alone_timeout_setting(base, -200), 30)

    def test_off_and_clear(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            self.assertIsNone(botchat.set_alone_timeout(base, -100, 0))
            self.assertIsNone(botchat.alone_timeout_setting(base, -100))
            self.assertEqual(botchat.set_alone_timeout(base, -100, None),
                             30)
            self.assertEqual(botchat.alone_timeout_setting(base, -100), 30)

    def test_parse_alone_timeout_command(self):
        self.assertEqual(botchat.parse_alone_timeout_command(
            "/alone-timeout"), ("show", ""))
        self.assertEqual(botchat.parse_alone_timeout_command(
            "/alone-timeout 45"), ("seconds", "45"))
        self.assertEqual(botchat.parse_alone_timeout_command(
            "/alone-timeout 45s"), ("seconds", "45"))
        self.assertEqual(botchat.parse_alone_timeout_command(
            "/alone-timeout off"), ("off", ""))
        self.assertEqual(botchat.parse_alone_timeout_command(
            "/alone-timeout default"), ("default", ""))
        self.assertEqual(botchat.parse_alone_timeout_command(
            "/alone-timeout status"), ("status", ""))
        self.assertEqual(botchat.parse_alone_timeout_command(
            "/alone-timeout banana")[0], "unknown")
        self.assertEqual(botchat.parse_alone_timeout_command("hello")[0],
                         "not-a-command")

    def test_status_text(self):
        self.assertIn("30 seconds",
                      botchat.alone_timeout_status_text(30))
        self.assertIn("OFF", botchat.alone_timeout_status_text(None))
        self.assertIn("no human",
                      botchat.alone_timeout_status_text(30))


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


class SubagentsTests(unittest.TestCase):
    """The /subagents setting (6 Dec 2026): on, up to 3 per message,
    up to depth 2 by default; max clamps to 1-9, depth to 0-2; off
    keeps the max/depth values so re-enabling restores them."""

    def test_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            self.assertEqual(botchat.subagents_setting(base, -100),
                             {"on": True, "max": 3, "depth": 2})

    def test_on_off_keeps_max_depth(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            botchat.set_subagents(base, -100, max_parts=5, depth=1)
            self.assertEqual(botchat.subagents_setting(base, -100),
                             {"on": True, "max": 5, "depth": 1})
            botchat.set_subagents(base, -100, on=False)
            self.assertEqual(botchat.subagents_setting(base, -100),
                             {"on": False, "max": 5, "depth": 1})
            botchat.set_subagents(base, -100, on=True)
            self.assertEqual(botchat.subagents_setting(base, -100),
                             {"on": True, "max": 5, "depth": 1})

    def test_max_clamps_to_1_9(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            botchat.set_subagents(base, -100, max_parts=0)
            self.assertEqual(botchat.subagents_setting(base, -100)["max"], 1)
            botchat.set_subagents(base, -100, max_parts=99)
            self.assertEqual(botchat.subagents_setting(base, -100)["max"], 9)
            botchat.set_subagents(base, -100, max_parts=9)
            self.assertEqual(botchat.subagents_setting(base, -100)["max"], 9)

    def test_depth_clamps_to_0_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            botchat.set_subagents(base, -100, depth=-1)
            self.assertEqual(
                botchat.subagents_setting(base, -100)["depth"], 0)
            botchat.set_subagents(base, -100, depth=5)
            self.assertEqual(
                botchat.subagents_setting(base, -100)["depth"], 2)
            botchat.set_subagents(base, -100, depth=0)
            self.assertEqual(
                botchat.subagents_setting(base, -100)["depth"], 0)

    def test_old_state_backfills_defaults(self):
        # A state file written before /subagents existed has no
        # "subagents" field: the setting is the default.
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            state_file = botchat.state_path(base)
            state_file.write_text(json.dumps(
                {"chats": {"-100": {"on": False, "turns": 0}},
                 "bot": {"greetings": False, "last_ben_ts": 0.0}}))
            self.assertEqual(botchat.subagents_setting(base, -100),
                             {"on": True, "max": 3, "depth": 2})

    def test_status_texts(self):
        self.assertEqual(
            botchat.subagents_status_text({"on": True, "max": 3, "depth": 2}),
            "Subagents are ON for this chat — up to 3 per message, "
            "up to depth 2.")
        self.assertEqual(
            botchat.subagents_status_text({"on": True, "max": 1, "depth": 0}),
            "Subagents are ON for this chat — up to 1 per message, "
            "up to depth 0.")
        self.assertEqual(
            botchat.subagents_status_text({"on": False, "max": 3, "depth": 2}),
            "Subagents are OFF for this chat — I always answer directly.")


class PriorityTests(unittest.TestCase):
    """The /priority setting (6 Dec 2026): Jarvis answers general
    (neither-named) messages first by default; the other bot holds
    while the first bot's claim is live, and steps in when the claim
    is stale (15s) with no reply from the first bot. Both bots apply
    a bare settings command; only the first-priority bot confirms."""

    def test_defaults_and_old_state_backfill(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            self.assertEqual(botchat.priority_setting(base, -100), "jarvis")
            state_file = botchat.state_path(base)
            state_file.write_text(json.dumps(
                {"chats": {"-100": {"on": False, "turns": 0}},
                 "bot": {"greetings": False, "last_ben_ts": 0.0}}))
            self.assertEqual(botchat.priority_setting(base, -100), "jarvis")

    def test_set_and_status_texts(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            self.assertEqual(botchat.set_priority(base, -100, "otherbot"),
                             "otherbot")
            self.assertIn("OtherBot",
                          botchat.priority_status_text(
                              botchat.priority_setting(base, -100)))
            self.assertIn("15 seconds",
                          botchat.priority_status_text("otherbot"))
            self.assertEqual(botchat.set_priority(base, -100, "both"), "both")
            self.assertIn("both",
                          botchat.priority_status_text(
                              botchat.priority_setting(base, -100)))
            # Unknown values are ignored (setting stays "both").
            self.assertEqual(botchat.set_priority(base, -100, "muse"), "both")

    def test_parse(self):
        self.assertEqual(botchat.parse_priority_command("/priority"),
                         ("show", ""))
        self.assertEqual(botchat.parse_priority_command("/priority status"),
                         ("status", ""))
        self.assertEqual(botchat.parse_priority_command("/priority jarvis"),
                         ("jarvis", ""))
        self.assertEqual(botchat.parse_priority_command("/priority otherbot"),
                         ("otherbot", ""))
        self.assertEqual(botchat.parse_priority_command("/priority both"),
                         ("both", ""))
        self.assertEqual(botchat.parse_priority_command("/priority muse"),
                         ("unknown", "muse"))

    def test_gate_priority_bot_claims_other_holds(self):
        # Default priority is Jarvis: Jarvis claims and answers;
        # OtherBot sees the live claim and stays silent.
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            self.assertEqual(botchat.priority_gate(base, -100, 42, "jarvis"),
                             "answer")
            self.assertEqual(botchat.priority_gate(base, -100, 42, "otherbot"),
                             "silent")

    def test_gate_both_answers(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            botchat.set_priority(base, -100, "both")
            self.assertEqual(botchat.priority_gate(base, -100, 42, "jarvis"),
                             "answer")
            self.assertEqual(botchat.priority_gate(base, -100, 42, "otherbot"),
                             "answer")

    def test_gate_no_claim_yet(self):
        # Priority OtherBot, and OtherBot has not claimed yet: the
        # caller (Jarvis) gets "no_claim" so it waits briefly before
        # falling back; OtherBot claims and answers.
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            botchat.set_priority(base, -100, "otherbot")
            self.assertEqual(botchat.priority_gate(base, -100, 42, "jarvis"),
                             "no_claim")
            self.assertEqual(botchat.priority_gate(base, -100, 42, "otherbot"),
                             "answer")
            self.assertEqual(botchat.priority_gate(base, -100, 42, "jarvis"),
                             "silent")

    def test_gate_stale_claim_no_reply_falls_back(self):
        # Jarvis claimed 20s ago and never replied: OtherBot answers.
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            botchat.claim_reply(base, -100, 42, "jarvis")
            state = botchat._load_state(base)
            state["chats"]["-100"]["claims"]["42"]["at"] = time.time() - 20
            botchat._save_state(base, state)
            self.assertEqual(botchat.priority_gate(base, -100, 42, "otherbot"),
                             "answer")

    def test_gate_stale_claim_with_reply_stays_silent(self):
        # Jarvis claimed 20s ago and DID reply (in the group context
        # since the claim): OtherBot stays silent.
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            botchat.claim_reply(base, -100, 42, "jarvis")
            state = botchat._load_state(base)
            state["chats"]["-100"]["claims"]["42"]["at"] = time.time() - 20
            botchat._save_state(base, state)
            botchat.record_group_message(base, -100, "jarvis",
                                         "Here is the answer.")
            self.assertEqual(botchat.priority_gate(base, -100, 42, "otherbot"),
                             "silent")

    def test_gate_no_claim_but_peer_replied_stays_silent(self):
        # Regression (6 Dec 2026, bare /help): Jarvis answered, yet
        # OtherBot saw no claim for the full 2s wait and
        # double-replied. No claim exists here, but Jarvis's reply
        # IS in the group context since Ben's message — so the
        # non-priority bot must stay silent, not fall back.
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            # Receipt time first (as in production), then the first
            # bot's reply lands in the group context.
            since_ts = time.time()
            botchat.record_group_message(base, -100, "jarvis",
                                         "I'm Jarvis, sir — here is "
                                         "what I can do:")
            self.assertEqual(botchat.priority_gate(
                base, -100, 42, "otherbot", since_ts), "silent")

    def test_gate_no_claim_no_peer_reply_still_no_claim(self):
        # Same setup, but the first bot never replied: the
        # non-priority bot still gets "no_claim" so the genuine-down
        # fallback (answer after the wait) keeps working.
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            since_ts = time.time()
            self.assertEqual(botchat.priority_gate(
                base, -100, 42, "otherbot", since_ts), "no_claim")

    def test_gate_no_claim_peer_reply_before_message_answers(self):
        # A peer reply from BEFORE Ben's message does not count: the
        # first bot has not answered this message.
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            botchat.record_group_message(base, -100, "jarvis",
                                         "An old reply.")
            state = botchat._load_state(base)
            # Backdate the context entry by rewriting the file.
            path = botchat.context_path(base, -100)
            lines = path.read_text(encoding="utf-8").splitlines()
            entry = json.loads(lines[-1])
            entry["ts"] = time.time() - 30
            path.write_text(json.dumps(entry) + "\n", encoding="utf-8")
            since_ts = time.time()
            self.assertEqual(botchat.priority_gate(
                base, -100, 42, "otherbot", since_ts), "no_claim")

    def test_should_confirm_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            # Default Jarvis: only Jarvis confirms a bare settings command.
            self.assertTrue(botchat.should_confirm_settings(base, -100, "jarvis"))
            self.assertFalse(botchat.should_confirm_settings(base, -100, "otherbot"))
            botchat.set_priority(base, -100, "otherbot")
            self.assertFalse(botchat.should_confirm_settings(base, -100, "jarvis"))
            self.assertTrue(botchat.should_confirm_settings(base, -100, "otherbot"))
            botchat.set_priority(base, -100, "both")
            self.assertTrue(botchat.should_confirm_settings(base, -100, "jarvis"))
            self.assertTrue(botchat.should_confirm_settings(base, -100, "otherbot"))

    def test_claims_pruned(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            botchat.claim_reply(base, -100, 1, "jarvis")
            state = botchat._load_state(base)
            state["chats"]["-100"]["claims"]["1"]["at"] = time.time() - 120
            botchat._save_state(base, state)
            botchat.claim_reply(base, -100, 2, "jarvis")
            state = botchat._load_state(base)
            self.assertNotIn("1", state["chats"]["-100"]["claims"])
            self.assertIn("2", state["chats"]["-100"]["claims"])


class PendingMediaTests(unittest.TestCase):
    """Pending media: a bare media request is remembered per chat
    (kind + which bot asked), taken by that bot's next message, and
    expires after an hour."""

    def test_set_peek_clear(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            self.assertIsNone(botchat.pending_media(base, "123"))
            botchat.set_pending_media(base, "123", "both", "otherbot")
            entry = botchat.pending_media(base, "123")
            self.assertEqual(entry["kind"], "both")
            self.assertEqual(entry["by"], "otherbot")
            botchat.clear_pending_media(base, "123")
            self.assertIsNone(botchat.pending_media(base, "123"))

    def test_invalid_kind_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            botchat.set_pending_media(base, "123", "song", "otherbot")
            self.assertIsNone(botchat.pending_media(base, "123"))

    def test_expires_after_an_hour(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            botchat.set_pending_media(base, "123", "image", "jarvis")
            # Backdate the entry past the TTL.
            state = botchat._load_state(base)
            state["chats"]["123"]["pending_media"]["at"] = (
                time.time() - 3700)
            botchat._save_state(base, state)
            self.assertIsNone(botchat.pending_media(base, "123"))

    def test_per_chat_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            botchat.set_pending_media(base, "123", "video", "otherbot")
            self.assertIsNone(botchat.pending_media(base, "456"))
            self.assertEqual(
                botchat.pending_media(base, "123")["kind"], "video")


class VoiceContextTests(unittest.TestCase):
    """Voice <-> text sharing (6 Dec 2026): voice turns in the shared
    context file, Ben's recorded text messages, and the thread block
    handed to the voice agent at session start."""

    def test_voice_turns_round_trip_with_speakers(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            botchat.record_voice_turn(base, -100, "otherbot", "Ben",
                                      "say hello in the channel")
            botchat.record_voice_turn(base, -100, "otherbot", "OtherBot",
                                      "Hello Ben, will do")
            turns = botchat.read_voice_turns(base, -100)
            self.assertEqual([(t["speaker"], t["text"]) for t in turns],
                             [("Ben", "say hello in the channel"),
                              ("OtherBot", "Hello Ben, will do")])

    def test_voice_context_text_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            self.assertIsNone(botchat.voice_context_text(base, -100))
            botchat.record_voice_turn(base, -100, "otherbot", "Ben",
                                      "what did I say in voice")
            text = botchat.voice_context_text(base, -100)
            self.assertIn("Recent live voice conversation", text)
            self.assertIn("- Ben (voice): what did I say in voice", text)
            self.assertIn("what was actually said there", text)

    def test_peer_context_skips_voice_turns_and_ben_messages(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            botchat.record_group_message(base, -100, "jarvis", "peer line")
            botchat.record_group_message(base, -100, "Ben",
                                         "Ben's text line")
            botchat.record_voice_turn(base, -100, "jarvis", "Ben",
                                      "Ben's voice line")
            botchat.record_voice_turn(base, -100, "jarvis", "Jarvis",
                                      "Jarvis voice reply")
            peers = botchat.read_peer_messages(base, -100, "otherbot")
            self.assertEqual([p["text"] for p in peers], ["peer line"])
            text = botchat.peer_context_text(base, -100, "otherbot",
                                             "Jarvis")
            self.assertNotIn("Ben's text line", text)
            self.assertNotIn("Ben's voice line", text)
            self.assertNotIn("Jarvis voice reply", text)

    def test_thread_context_includes_all_three_kinds(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            botchat.record_group_message(base, -100, "Ben",
                                         "the poll closes at midday")
            botchat.record_group_message(base, -100, "otherbot",
                                         "Yes, Sunday 12:00 UK")
            botchat.record_voice_turn(base, -100, "otherbot", "Ben",
                                      "and remind me about it")
            text = botchat.thread_context_text(
                base, -100,
                display_names={"otherbot": "OtherBot"})
            self.assertIn("- Ben: the poll closes at midday", text)
            self.assertIn("- OtherBot: Yes, Sunday 12:00 UK", text)
            self.assertIn("- Ben (voice): and remind me about it", text)
            self.assertIn("don't bring it up unprompted", text)

    def test_thread_context_keeps_last_ten(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            for i in range(12):
                botchat.record_group_message(base, -100, "Ben", f"line {i}")
            text = botchat.thread_context_text(base, -100)
            self.assertNotIn("- Ben: line 0\n", text)
            self.assertNotIn("- Ben: line 1\n", text)
            self.assertIn("- Ben: line 11", text)

    def test_thread_context_empty_file_is_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            self.assertIsNone(botchat.thread_context_text(base, -100))

    def test_fit_turn_lines_drops_oldest(self):
        lines = botchat._fit_turn_lines(["a", "b", "c"], "H", "F", 9)
        self.assertEqual(lines, ["b", "c"])
        lines = botchat._fit_turn_lines(["a", "b", "c"], "H", "F", 5)
        self.assertEqual(lines, ["c"])

    def test_empty_voice_text_not_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            botchat.record_voice_turn(base, -100, "otherbot", "Ben", "")
            self.assertFalse(botchat.context_path(base, -100).exists())

    def test_correct_voice_turn_replaces_not_appends(self):
        # A (corrected) line REPLACES the garbled line it corrects
        # (6 Dec 2026, repeat-cap fix) — the old code appended a
        # second near-duplicate line, so the peer saw both versions.
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            botchat.record_voice_turn(
                base, -100, "otherbot", "OtherBot",
                "We're, we're ready, ready when you are")
            botchat.record_voice_turn(base, -100, "otherbot", "Ben",
                                      "hello there")
            replaced = botchat.correct_voice_turn(
                base, -100, "OtherBot",
                "We're, we're ready, ready when you are",
                "(corrected) We're ready when you are")
            self.assertTrue(replaced)
            turns = botchat.read_voice_turns(base, -100)
            self.assertEqual(
                [(t["speaker"], t["text"]) for t in turns],
                [("OtherBot", "(corrected) We're ready when you are"),
                 ("Ben", "hello there")])

    def test_correct_voice_turn_falls_back_to_last_by_speaker(self):
        # No exact text match (punctuation differs): the speaker's
        # most recent voice turn is still the line being corrected.
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            botchat.record_voice_turn(
                base, -100, "otherbot", "OtherBot",
                "We're ready when you are, Ben.")
            replaced = botchat.correct_voice_turn(
                base, -100, "OtherBot",
                "We're ready when you are, Ben",
                "(corrected) We're ready when you are, Ben.")
            self.assertTrue(replaced)
            turns = botchat.read_voice_turns(base, -100)
            self.assertEqual(len(turns), 1)
            self.assertEqual(
                turns[0]["text"],
                "(corrected) We're ready when you are, Ben.")

    def test_correct_voice_turn_no_match_returns_false(self):
        # Nothing recorded to correct: the caller appends the
        # corrected line instead (it is the only record of what the
        # agent said) — correct_voice_turn itself changes nothing.
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            replaced = botchat.correct_voice_turn(
                base, -100, "OtherBot",
                "trunc", "(corrected) fixed line")
            self.assertFalse(replaced)
            self.assertFalse(botchat.context_path(base, -100).exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
