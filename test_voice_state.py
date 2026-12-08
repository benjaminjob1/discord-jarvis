#!/usr/bin/env python3
"""Tests for the two-bot voice state file (voice_state.py): the
session registry, the shared voice floor, the peer-exchange loop
guard, and decide_voice_turn — the voice parity of the text
addressing rules (named addressing, both-address, continuity).

Stdlib unittest only (same convention as the other suites).
Run: .venv/bin/python test_voice_state.py
"""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import voice_state as vs


class TestIdentityKeys(unittest.TestCase):
    # scrub-protect-start
    # These assertions use the real identity keys ("neonotter" /
    # "jarvis"): they are shared through voice-state.json by both
    # bots on the VM, so the scrub must not rename them here (see
    # voice_state.py). The "Neon" alias is a voice-only alias for
    # NeonOtter — Ben says "Neon" aloud, and whole-word matching
    # means it never matches "neonotter".
    def test_other_bot_name(self):
        self.assertEqual(vs.other_bot_name("neonotter"), "jarvis")
        self.assertEqual(vs.other_bot_name("jarvis"), "neonotter")
        self.assertEqual(vs.other_bot_name("someone-else"), "")

    def test_voice_names_neon_alias(self):
        self.assertEqual(
            vs.voice_names("neonotter", ("neonotter", "neon otter")),
            ("neonotter", "neon otter", "neon"))
        self.assertEqual(vs.voice_names("jarvis", ("jarvis",)), ("jarvis",))

    def test_voice_names_fallback_from_base_names(self):
        # A renamed per-bot copy passes an unknown key ("") with the
        # real name in the base names: the alias still resolves.
        self.assertEqual(
            vs.voice_names("", ("neonotter", "neon otter")),
            ("neonotter", "neon otter", "neon"))
        self.assertEqual(vs.voice_names("", ("jarvis",)), ("jarvis",))
    # scrub-protect-end


class TestDecideVoiceTurn(unittest.TestCase):
    """decide_voice_turn: the voice parity of the text addressing
    rules. The bot names here are just parameters — the function
    echoes them back as the partner, so the scrub's rename of the
    other bot keeps these tests green in both per-bot repos."""

    def setUp(self):
        self.my = ("otherbot", "neon otter", "neon")
        self.other = ("jarvis",)
        self.priority = "jarvis"

    def _decide(self, text, partner=None):
        return vs.decide_voice_turn(
            text, self.my, self.other, partner,
            self.priority, "otherbot", "jarvis")

    def test_name_one_only(self):
        # Ben names the other bot: only it answers, this one is silent.
        self.assertEqual(
            self._decide("Jarvis, tell me a joke"), ("silent", "jarvis"))
        # Ben names this bot: this one answers, the other is silent.
        self.assertEqual(
            self._decide("Neon, tell me a joke"), ("answer", "otherbot"))
        # The "Neon" alias addresses this bot (not "otherbot" alone).
        self.assertEqual(
            self._decide("Neon, are you there?"), ("answer", "otherbot"))

    def test_both_addressed(self):
        for text in ("you two, what do you think?",
                     "both of you, say hello",
                     "Neon and Jarvis, what is this?",
                     "Jarvis and Neon, what is this?"):
            self.assertEqual(self._decide(text), ("answer_both", "both"),
                             text)

    def test_one_of_you_goes_to_priority(self):
        # "one of you" is answered by the priority bot only — and this
        # bot (otherbot) is not the priority bot, so it stays silent.
        self.assertEqual(
            self._decide("one of you, answer me"), ("silent", "jarvis"))
        # The priority bot itself answers a "one of you".
        disp, partner = vs.decide_voice_turn(
            "one of you, answer me", ("jarvis",), self.my, None,
            "jarvis", "jarvis", "otherbot")
        self.assertEqual((disp, partner), ("answer", "jarvis"))

    def test_continuity(self):
        # No name, no active partner: the priority bot answers, so
        # this bot (otherbot, not the priority bot) stays silent.
        self.assertEqual(
            self._decide("what is the weather?"), ("silent", "jarvis"))
        # No name, active partner is this bot: it keeps answering
        # (partner unchanged, so new_partner is None).
        self.assertEqual(
            self._decide("and what about tomorrow?", partner="otherbot"),
            ("answer", None))
        # No name, active partner is the other bot: this one stays silent.
        self.assertEqual(
            self._decide("and what about tomorrow?", partner="jarvis"),
            ("silent", None))
        # No name, both addressed earlier: both keep answering.
        self.assertEqual(
            self._decide("tell me more", partner="both"),
            ("answer_both", None))

    def test_invite_in(self):
        # Ben is talking to the other bot, then invites this one in.
        self.assertEqual(
            self._decide("Neon, can you join in?", partner="jarvis"),
            ("answer", "otherbot"))
        self.assertEqual(
            self._decide("Neon, what do you think?", partner="jarvis"),
            ("answer", "otherbot"))
        # The invite only works when it names THIS bot — naming the
        # other bot means this bot stays silent (the other answers).
        self.assertEqual(
            self._decide("Jarvis, can you join in?", partner="otherbot"),
            ("silent", "jarvis"))

    def test_naming_switches_partner(self):
        # A name always wins over continuity, even mid-conversation.
        self.assertEqual(
            self._decide("Jarvis, your turn", partner="otherbot"),
            ("silent", "jarvis"))
        self.assertEqual(
            self._decide("Neon, your turn", partner="jarvis"),
            ("answer", "otherbot"))


class TestRegistryAndFloor(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.base = Path(self.tmpdir.name)
        self.channel = 808501366619504670

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_register_and_peer_live(self):
        self.assertFalse(vs.peer_voice_live(self.base, self.channel,
                                            "otherbot"))
        vs.register_voice_session(self.base, self.channel, "otherbot")
        self.assertFalse(vs.peer_voice_live(self.base, self.channel,
                                            "otherbot"))
        vs.register_voice_session(self.base, self.channel, "jarvis")
        self.assertTrue(vs.peer_voice_live(self.base, self.channel,
                                           "otherbot"))
        self.assertTrue(vs.peer_voice_live(self.base, self.channel,
                                           "jarvis"))
        vs.unregister_voice_session(self.base, self.channel, "jarvis")
        self.assertFalse(vs.peer_voice_live(self.base, self.channel,
                                            "otherbot"))

    def test_heartbeat_keeps_session_live(self):
        vs.register_voice_session(self.base, self.channel, "otherbot")
        vs.register_voice_session(self.base, self.channel, "jarvis")
        # Age the peer's heartbeat past the stale window by hand, then
        # confirm it is no longer live — and that a fresh heartbeat
        # brings it back.
        state = vs._load_voice_state(self.base)
        channel = state["channels"][str(self.channel)]
        channel["sessions"]["jarvis"]["heartbeat"] -= 60.0
        vs._save_voice_state(self.base, state)
        self.assertFalse(vs.peer_voice_live(self.base, self.channel,
                                            "otherbot"))
        vs.heartbeat_voice_session(self.base, self.channel, "jarvis")
        self.assertTrue(vs.peer_voice_live(self.base, self.channel,
                                           "otherbot"))

    def test_floor_claim_prevents_overlap(self):
        # Both sessions live, so the holder is live and its claim
        # stands (a claim by a dead holder is stale and can be taken).
        vs.register_voice_session(self.base, self.channel, "otherbot")
        vs.register_voice_session(self.base, self.channel, "jarvis")
        self.assertTrue(vs.claim_voice_floor(self.base, self.channel,
                                             "otherbot"))
        # The peer cannot claim while this bot holds the floor.
        self.assertFalse(vs.claim_voice_floor(self.base, self.channel,
                                              "jarvis"))
        self.assertEqual(vs.voice_floor_holder(self.base, self.channel),
                         "otherbot")
        # Re-claiming by the holder is a no-op success.
        self.assertTrue(vs.claim_voice_floor(self.base, self.channel,
                                             "otherbot"))
        vs.release_voice_floor(self.base, self.channel, "otherbot")
        self.assertIsNone(vs.voice_floor_holder(self.base, self.channel))
        self.assertTrue(vs.claim_voice_floor(self.base, self.channel,
                                             "jarvis"))

    def test_floor_stale_takeover(self):
        vs.register_voice_session(self.base, self.channel, "otherbot")
        vs.register_voice_session(self.base, self.channel, "jarvis")
        vs.claim_voice_floor(self.base, self.channel, "otherbot")
        state = vs._load_voice_state(self.base)
        channel = state["channels"][str(self.channel)]
        channel["floor"]["since"] -= 60.0
        vs._save_voice_state(self.base, state)
        self.assertTrue(vs.claim_voice_floor(self.base, self.channel,
                                             "jarvis"))
        self.assertEqual(vs.voice_floor_holder(self.base, self.channel),
                         "jarvis")

    def test_active_partner_round_trip(self):
        self.assertIsNone(vs.get_active_partner(self.base, self.channel))
        vs.set_active_partner(self.base, self.channel, "jarvis")
        self.assertEqual(vs.get_active_partner(self.base, self.channel),
                         "jarvis")
        vs.set_active_partner(self.base, self.channel, "both")
        self.assertEqual(vs.get_active_partner(self.base, self.channel),
                         "both")

    def test_peer_exchange_cap_and_reset(self):
        self.assertEqual(vs.peer_exchange_count(self.base, self.channel), 0)
        for _ in range(vs.MAX_PEER_EXCHANGES):
            self.assertTrue(vs.try_peer_exchange(self.base, self.channel))
        self.assertEqual(vs.peer_exchange_count(self.base, self.channel),
                         vs.MAX_PEER_EXCHANGES)
        # One more peer-triggered response is refused — the loop guard.
        self.assertFalse(vs.try_peer_exchange(self.base, self.channel))
        # Ben speaking resets the count.
        vs.reset_peer_exchanges(self.base, self.channel)
        self.assertEqual(vs.peer_exchange_count(self.base, self.channel), 0)
        self.assertTrue(vs.try_peer_exchange(self.base, self.channel))

    def test_register_resets_cap(self):
        # A session that ended capped must not hand its cap to the
        # next session (6 Dec 2026, loop-guard fix): registering a
        # new session resets the count to 0.
        for _ in range(vs.MAX_PEER_EXCHANGES):
            self.assertTrue(vs.try_peer_exchange(self.base, self.channel))
        self.assertFalse(vs.try_peer_exchange(self.base, self.channel))
        vs.register_voice_session(self.base, self.channel, "otherbot")
        self.assertEqual(vs.peer_exchange_count(self.base, self.channel), 0)
        self.assertTrue(vs.try_peer_exchange(self.base, self.channel))

    def test_unregister_resets_cap(self):
        # A session that ends leaves no tripped cap behind for the
        # next one (6 Dec 2026, loop-guard fix).
        vs.register_voice_session(self.base, self.channel, "otherbot")
        for _ in range(vs.MAX_PEER_EXCHANGES):
            self.assertTrue(vs.try_peer_exchange(self.base, self.channel))
        self.assertFalse(vs.try_peer_exchange(self.base, self.channel))
        vs.unregister_voice_session(self.base, self.channel, "otherbot")
        self.assertEqual(vs.peer_exchange_count(self.base, self.channel), 0)
        self.assertTrue(vs.try_peer_exchange(self.base, self.channel))

    def test_rolling_window_recovers(self):
        # The cap counts only exchanges inside the rolling window
        # (6 Dec 2026, loop-guard fix): once the window moves on,
        # the bots may exchange again without Ben speaking.
        for _ in range(vs.MAX_PEER_EXCHANGES):
            self.assertTrue(vs.try_peer_exchange(self.base, self.channel))
        self.assertFalse(vs.try_peer_exchange(self.base, self.channel))
        # Age every exchange past the window by hand.
        state = vs._load_voice_state(self.base)
        channel = state["channels"][str(self.channel)]
        channel["peer_exchange_times"] = [
            t - (vs.PEER_EXCHANGE_WINDOW_SECONDS + 1.0)
            for t in channel["peer_exchange_times"]]
        vs._save_voice_state(self.base, state)
        self.assertEqual(vs.peer_exchange_count(self.base, self.channel), 0)
        self.assertTrue(vs.try_peer_exchange(self.base, self.channel))
        self.assertEqual(vs.peer_exchange_count(self.base, self.channel), 1)

    def test_rolling_window_partial(self):
        # Only the exchanges inside the window count: three aged out
        # of four leaves one, so two more may go before the cap.
        for _ in range(vs.MAX_PEER_EXCHANGES):
            self.assertTrue(vs.try_peer_exchange(self.base, self.channel))
        state = vs._load_voice_state(self.base)
        channel = state["channels"][str(self.channel)]
        times = channel["peer_exchange_times"]
        channel["peer_exchange_times"] = [
            t - (vs.PEER_EXCHANGE_WINDOW_SECONDS + 1.0)
            for t in times[:3]] + times[3:]
        vs._save_voice_state(self.base, state)
        self.assertEqual(vs.peer_exchange_count(self.base, self.channel), 1)
        self.assertTrue(vs.try_peer_exchange(self.base, self.channel))
        self.assertTrue(vs.try_peer_exchange(self.base, self.channel))
        self.assertTrue(vs.try_peer_exchange(self.base, self.channel))
        self.assertFalse(vs.try_peer_exchange(self.base, self.channel))


class TestRepeatCap(unittest.TestCase):
    """Same-content repeat cap (6 Dec 2026, repeat-cap fix — Ben's
    rule: the back-and-forth should CONTINUE, but the same line must
    not repeat more than 2-3 times)."""

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.base = Path(self.tmpdir.name)
        self.channel = 808501366619504670

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_normalize_collapses_stutter(self):
        # The doubled line from the 6 Dec garbled session normalizes
        # to the clean line, so it counts as the same repeat.
        stuttered = ("We're, we're ready, ready when you, when you are, "
                     "Ben, Ben. Just, just tell, tell us what's on, on "
                     "your, on your mind, mind.")
        self.assertEqual(
            vs.normalize_peer_text(stuttered),
            "we're ready when you are ben just tell us what's on "
            "your mind")
        self.assertEqual(
            vs.normalize_peer_text("We're ready when you are, Ben. "
                                   "Just tell us what's on your mind."),
            "we're ready when you are ben just tell us what's on "
            "your mind")

    def test_normalize_plain_text(self):
        self.assertEqual(
            vs.normalize_peer_text("Indeed, sir. We are at your disposal."),
            "indeed sir we are at your disposal")
        self.assertEqual(vs.normalize_peer_text(""), "")
        self.assertEqual(vs.normalize_peer_text("..."), "")

    def test_same_line_suppressed_on_third_occurrence(self):
        line = "We're ready when you are, Ben."
        self.assertTrue(vs.try_peer_response(self.base, self.channel,
                                             line))
        self.assertTrue(vs.try_peer_response(self.base, self.channel,
                                             line))
        # The 3rd occurrence is suppressed — and stays suppressed.
        self.assertFalse(vs.try_peer_response(self.base, self.channel,
                                              line))
        self.assertFalse(vs.try_peer_response(self.base, self.channel,
                                              line))

    def test_different_lines_all_allowed(self):
        lines = ["We're ready when you are, Ben.",
                 "Indeed, sir. We are at your disposal.",
                 "Are you still there, Ben?",
                 "Whenever you are ready to proceed, sir."]
        for line in lines:
            self.assertTrue(vs.try_peer_response(self.base, self.channel,
                                                 line))
        # And the first line again is only its 2nd occurrence.
        self.assertTrue(vs.try_peer_response(self.base, self.channel,
                                             lines[0]))

    def test_stutter_variant_counts_as_same(self):
        clean = "We're ready when you are, Ben."
        stuttered = "We're, we're ready, ready when you, when you are, Ben, Ben."
        self.assertTrue(vs.try_peer_response(self.base, self.channel,
                                             clean))
        self.assertTrue(vs.try_peer_response(self.base, self.channel,
                                             stuttered))
        self.assertFalse(vs.try_peer_response(self.base, self.channel,
                                              clean))

    def test_near_duplicate_counts_as_same(self):
        # Same line plus one word: difflib ratio above the threshold.
        self.assertTrue(vs.try_peer_response(
            self.base, self.channel,
            "We're ready when you are, Ben. Just tell us what's on "
            "your mind."))
        self.assertTrue(vs.try_peer_response(
            self.base, self.channel,
            "We're ready when you are, Ben. Just tell us what's on "
            "your mind today."))
        self.assertFalse(vs.try_peer_response(
            self.base, self.channel,
            "We're ready when you are, Ben. Just tell us what's on "
            "your mind."))

    def test_repeat_history_resets_on_register(self):
        line = "We're ready when you are, Ben."
        for _ in range(3):
            vs.try_peer_response(self.base, self.channel, line)
        self.assertFalse(vs.try_peer_response(self.base, self.channel,
                                              line))
        vs.register_voice_session(self.base, self.channel, "otherbot")
        self.assertTrue(vs.try_peer_response(self.base, self.channel,
                                             line))

    def test_register_sets_partner_both_when_peer_live(self):
        # Join-order race (6 Dec 2026, 17:54 failure mode): the
        # second session to register finds the peer live and sets
        # the partner to "both" here, not only at join.
        self.assertIsNone(vs.get_active_partner(self.base, self.channel))
        vs.register_voice_session(self.base, self.channel, "otherbot")
        self.assertIsNone(vs.get_active_partner(self.base, self.channel))
        vs.register_voice_session(self.base, self.channel, "jarvis")
        self.assertEqual(vs.get_active_partner(self.base, self.channel),
                         "both")


class TestFragmentTranscript(unittest.TestCase):
    def test_fragments(self):
        # Garbled peer audio transcribes as fragments — noise must
        # not burn the loop-guard cap (6 Dec 2026, loop-guard fix).
        self.assertTrue(vs.is_fragment_transcript(""))
        self.assertTrue(vs.is_fragment_transcript("..."))
        self.assertTrue(vs.is_fragment_transcript("Yeah"))
        self.assertTrue(vs.is_fragment_transcript("Hey, Dave."))
        self.assertTrue(vs.is_fragment_transcript("Um, so."))

    def test_real_turns_are_not_fragments(self):
        self.assertFalse(
            vs.is_fragment_transcript("What do you think of VR?"))
        self.assertFalse(vs.is_fragment_transcript("I agree with you"))
        self.assertFalse(
            vs.is_fragment_transcript("Tell me a joke, please"))


class TestVoiceLeaveIntent(unittest.TestCase):
    """detect_voice_leave_intent (7 Dec 2026, item 3): a Ben voice
    turn asking to leave ends the session deterministically. Only
    the Ben branch calls it — a peer turn (the agent's own "take my
    leave" lines) never reaches it — so the detector only has to
    recognise the request and its negations."""

    def test_ben_leave_requests(self):
        for text in ("both of you leave please", "leave",
                     "leave the voice channel", "please leave",
                     "step out", "disconnect", "hang up", "drop out",
                     "goodbye", "goodbye guys", "bye",
                     "end the call", "end this call", "both leave"):
            self.assertTrue(vs.detect_voice_leave_intent(text), text)

    def test_negations_do_not_leave(self):
        for text in ("don't leave", "do not leave", "not leave",
                     "never leave", "don't step out",
                     "do not end the call", "don't end this call"):
            self.assertFalse(vs.detect_voice_leave_intent(text), text)

    def test_other_objects_do_not_leave(self):
        for text in ("leave it", "leave that", "leave me alone",
                     "leave the poll alone", "leave the game for now"):
            self.assertFalse(vs.detect_voice_leave_intent(text), text)

    def test_goodbye_in_passing_does_not_leave(self):
        self.assertFalse(vs.detect_voice_leave_intent(
            "I said goodbye to Gareth yesterday"))
        self.assertFalse(vs.detect_voice_leave_intent(
            "goodbye to everyone at the party last night was nice"))
        self.assertFalse(vs.detect_voice_leave_intent("hello there"))
        self.assertFalse(vs.detect_voice_leave_intent(""))
        self.assertFalse(vs.detect_voice_leave_intent("  "))

    def test_agent_take_my_leave_line_is_a_leave_request(self):
        # "I shall take my leave" IS a leave request when BEN says
        # it — the peer-turn guard is the call site (only the Ben
        # branch of _on_user_transcript calls the detector), not
        # this function.
        self.assertTrue(vs.detect_voice_leave_intent(
            "I shall take my leave"))


class TestVoiceLeaveTargetAndStrength(unittest.TestCase):
    """Named voice leave + confirmation gate (8 Dec 2026): a leave
    naming one bot ends ONLY that bot's session; a weak/ambiguous
    leave asks Ben to confirm first instead of leaving at once."""

    NEO = ("otherbot", "neon otter", "neon")
    JAR = ("jarvis",)

    def test_garbled_name_matches(self):
        # Stuttered "Ne-NeonOtherBot" still names OtherBot.
        self.assertTrue(vs.contains_bot_name_garbled(
            "Ne-NeonOtherBot, uh, le-leave, please, please.", self.NEO))
        self.assertTrue(vs.contains_bot_name_garbled(
            "J-j-jarvis, leave please", self.JAR))
        self.assertTrue(vs.contains_bot_name_garbled(
            "Neon, leave please", self.NEO))

    def test_garbled_name_no_false_positives(self):
        # "Officer" matches neither name (8 Dec 2026 evidence).
        self.assertFalse(vs.contains_bot_name_garbled(
            "Officer, can you leave please?", self.NEO))
        self.assertFalse(vs.contains_bot_name_garbled(
            "Officer, can you leave please?", self.JAR))
        # "phone on" / "someone on" must NOT match the "neon" alias.
        self.assertFalse(vs.contains_bot_name_garbled(
            "leave the phone on silent", self.NEO))
        self.assertFalse(vs.contains_bot_name_garbled(
            "can someone on the call leave", self.NEO))
        self.assertFalse(vs.contains_bot_name_garbled(
            "hello there", self.NEO))

    def test_leave_target_named(self):
        self.assertEqual(vs.classify_voice_leave_target(
            "OtherBot, leave please", self.NEO, self.JAR), "me")
        self.assertEqual(vs.classify_voice_leave_target(
            "Jarvis, leave please", self.NEO, self.JAR), "other")
        # From Jarvis's side the same turn targets the other way.
        self.assertEqual(vs.classify_voice_leave_target(
            "OtherBot, leave please", self.JAR, self.NEO), "other")
        self.assertEqual(vs.classify_voice_leave_target(
            "Jarvis, leave please", self.JAR, self.NEO), "me")

    def test_leave_target_garbled_name(self):
        self.assertEqual(vs.classify_voice_leave_target(
            "Ne-NeonOtherBot, uh, le-leave, please, please.",
            self.NEO, self.JAR), "me")
        self.assertEqual(vs.classify_voice_leave_target(
            "Ne-NeonOtherBot, uh, le-leave, please, please.",
            self.JAR, self.NEO), "other")
        # Garbled "Officer" names nobody: unnamed, so both leave.
        self.assertEqual(vs.classify_voice_leave_target(
            "Officer, can you leave please?", self.NEO, self.JAR),
            "neither")

    def test_leave_target_both_and_unnamed(self):
        for text in ("both of you leave please", "both bots leave",
                     "OtherBot and Jarvis, leave please"):
            self.assertEqual(vs.classify_voice_leave_target(
                text, self.NEO, self.JAR), "both", text)
        for text in ("leave please", "leave", "both leave please",
                     "Say that can you leave, please"):
            self.assertEqual(vs.classify_voice_leave_target(
                text, self.NEO, self.JAR), "neither", text)

    def test_leave_strength_clear(self):
        for text in ("OtherBot, leave please", "both leave please",
                     "leave", "bye", "leave please",
                     "Jarvis, can you leave please",
                     "Say that can you leave, please",
                     "Ne-OtherBot, leave please"):
            self.assertEqual(vs.classify_voice_leave_strength(text),
                             "clear", text)

    def test_leave_strength_weak(self):
        # Stuttered verb, or heavy garbling (8 Dec 2026 evidence).
        for text in ("Ne-NeonOtherBot, uh, le-leave, please, please.",
                     "N-n-no, no, no. T-take a c-c-new l-leave, p-please",
                     "b-b-bye"):
            self.assertEqual(vs.classify_voice_leave_strength(text),
                             "weak", text)

    def test_count_humans_in_channel(self):
        class Member:
            def __init__(self, bot=None):
                if bot is not None:
                    self.bot = bot

        self.assertEqual(vs.count_humans_in_channel([]), 0)
        self.assertEqual(vs.count_humans_in_channel(None), 0)
        # Two bots only: no humans.
        self.assertEqual(vs.count_humans_in_channel(
            [Member(True), Member(True)]), 0)
        # A member without the .bot attribute counts as human.
        self.assertEqual(vs.count_humans_in_channel(
            [Member(True), Member()]), 1)
        self.assertEqual(vs.count_humans_in_channel(
            [Member(True), Member(False), Member(True)]), 1)


class TestRepeatCapTokenSetGate(unittest.TestCase):
    """Repeat-cap second gate (7 Dec 2026, item 7): token-set
    Jaccard / containment catches concatenated re-transcriptions
    that score below the difflib gate."""

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.base = Path(self.tmpdir.name)
        self.channel = 808501366619504670

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_concatenated_retranscription_counts_as_duplicate(self):
        line = ("as you wish sir i shall remain silent while you "
                "speak")
        doubled = line + " " + line
        self.assertTrue(vs.try_peer_response(self.base, self.channel,
                                             line))
        self.assertTrue(vs.try_peer_response(self.base, self.channel,
                                             doubled))
        self.assertFalse(vs.try_peer_response(self.base, self.channel,
                                              line))

    def test_genuinely_different_lines_still_allowed(self):
        self.assertTrue(vs.try_peer_response(
            self.base, self.channel,
            "the weather in marseille is sunny and warm today"))
        self.assertTrue(vs.try_peer_response(
            self.base, self.channel,
            "the meeting starts at nine in the morning tomorrow"))
        self.assertTrue(vs.try_peer_response(
            self.base, self.channel,
            "the weather in marseille is sunny and warm today"))

    def test_reply_numbers_still_not_duplicates(self):
        # The min-length gate still protects short lines.
        self.assertTrue(vs.try_peer_response(self.base, self.channel,
                                             "reply 0"))
        self.assertTrue(vs.try_peer_response(self.base, self.channel,
                                             "reply 1"))
        self.assertTrue(vs.try_peer_response(self.base, self.channel,
                                             "reply 0"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
