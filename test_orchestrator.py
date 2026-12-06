#!/usr/bin/env python3
"""Unit tests for the orchestrator (routing.py / orchestrator.py /
opencode.py): fast paths, tier-1 triage, tier-2 planning, fan-out
(including nesting and caps), the confirmation gate, the Fable
fallback, the no-credits note and the model tag. No network: the
OpenCode calls are stubbed. Run: .venv/bin/python test_orchestrator.py
"""
import asyncio
import json
import logging
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import gemini
import opencode
import orchestrator
from orchestrator import (
    INTERIM_SUFFIX, MAX_FANOUT_DEPTH, MAX_WORKERS_TOTAL,
    apply_media_intent, apply_voice_intent, detect_media_intent,
    format_fanout_confirmation, format_fanout_tree, invent_media_prompt,
    is_cancel_prompt, is_capability_question, is_open_prompt,
    judge_addressed, judge_media_intent, judge_voice_intent,
    looks_like_media_request, looks_like_voice_request, orchestrate,
    parse_confirmation, parse_judgment_response, parse_media_response,
    parse_planner_response, parse_triage_response, parse_voice_response,
    parse_worker_reply, plan_fan_out, run_fan_out, resume_fan_out,
)
from routing import (ARGON_MODEL, CHEAP_MODEL, FABLE_MODEL, strong_model)

log = logging.getLogger("test_orchestrator")


def make_bridge(**overrides):
    bridge = SimpleNamespace(
        opencode_key="oc_sk_test",
        opencode_session="ses_test",
        system_prompt="You are a test bot.",
        log=log,
        bot_name="otherbot",
        fable_note=None,
        fanout_confirm_template=None,
    )
    for key, value in overrides.items():
        setattr(bridge, key, value)
    return bridge


def fake_triage(route, confidence=0.9):
    async def _fn(bridge, text, context):
        return {"route": route, "confidence": confidence}
    return _fn


def fake_plan(warranted, certain=True, parts=None, reason="Splitting helps.",
              confirm_question=""):
    async def _fn(bridge, text):
        if not warranted:
            return {"warranted": False, "certain": False, "reason": "",
                    "confirm_question": "", "parts": []}
        return {"warranted": True, "certain": certain, "reason": reason,
                "confirm_question": confirm_question,
                "parts": parts or []}
    return _fn


class FastPathTests(unittest.TestCase):
    def test_short_plain_goes_to_haiku(self):
        d = orchestrator.fast_path("hi there", {})
        self.assertEqual((d["action"], d["route"], d["model"]),
                         ("answer", "chat_simple", CHEAP_MODEL))

    def test_code_block_goes_to_strong(self):
        d = orchestrator.fast_path("fix this:\n```python\nx = 1\n```", {})
        self.assertEqual((d["route"], d["model"]),
                         ("code", strong_model()))

    def test_long_goes_to_strong(self):
        d = orchestrator.fast_path("x" * 601, {})
        self.assertEqual((d["route"], d["model"]),
                         ("chat_hard", strong_model()))

    def test_command_goes_to_handler(self):
        for cmd, route in (("image", "image"), ("video", "video"),
                           ("search", "search"), ("voice", "voice")):
            d = orchestrator.fast_path("anything", {"command": cmd})
            self.assertEqual((d["action"], d["route"]), ("answer", route))

    def test_tell_muse_goes_to_forward(self):
        d = orchestrator.fast_path("tell Muse to check the poll", {})
        self.assertEqual(d["route"], "forward_to_muse")

    def test_voice_note_goes_to_voice(self):
        d = orchestrator.fast_path("", {"has_voice": True})
        self.assertEqual(d["route"], "voice")

    def test_middle_ground_needs_triage(self):
        self.assertIsNone(orchestrator.fast_path(
            "What do you think about the new VR headset that came out "
            "this week? I am curious whether it is worth it.", {}))


class TriageParseTests(unittest.TestCase):
    def test_valid_json(self):
        d = parse_triage_response('{"route": "chat_hard", "confidence": 0.8}')
        self.assertEqual((d["route"], d["confidence"]), ("chat_hard", 0.8))

    def test_fenced_json(self):
        d = parse_triage_response(
            '```json\n{"route": "search", "confidence": 0.7}\n```')
        self.assertEqual(d["route"], "search")

    def test_fan_out_and_model_keys_ignored(self):
        # Tier 1 only classifies — Haiku never decides fan-out/model.
        d = parse_triage_response(
            '{"route": "chat_hard", "confidence": 0.9, "model": "x", '
            '"fan_out": {"warranted": true}}')
        self.assertEqual(set(d.keys()), {"route", "confidence"})

    def test_invalid(self):
        self.assertIsNone(parse_triage_response("not json at all"))
        self.assertIsNone(parse_triage_response(
            '{"route": "teleport", "confidence": 0.9}'))
        self.assertIsNone(parse_triage_response(""))

    def test_confidence_defaults_and_clamps(self):
        self.assertEqual(parse_triage_response('{"route": "code"}')["confidence"], 0.5)
        self.assertEqual(parse_triage_response(
            '{"route": "code", "confidence": 2}')["confidence"], 1.0)


class PlannerParseTests(unittest.TestCase):
    def test_warranted_certain(self):
        d = parse_planner_response(json.dumps({
            "fan_out": {"warranted": True, "certain": True,
                        "reason": "Three angles.",
                        "confirm_question": "",
                        "parts": [
                            {"title": "lore", "prompt": "Write the lore.",
                             "model": "claude-haiku-5-5"},
                            {"title": "mechanics", "prompt": "Design mechanics.",
                             "model": FABLE_MODEL}]}}))
        self.assertTrue(d["warranted"] and d["certain"])
        self.assertEqual([p["title"] for p in d["parts"]],
                         ["lore", "mechanics"])
        self.assertEqual(d["parts"][1]["model"], strong_model())

    def test_parts_capped_at_three(self):
        d = parse_planner_response(json.dumps({
            "fan_out": {"warranted": True, "certain": True, "reason": "r",
                        "parts": [{"title": f"p{i}", "prompt": "do it",
                                   "model": CHEAP_MODEL}
                                  for i in range(5)]}}))
        self.assertEqual(len(d["parts"]), 3)

    def test_unknown_model_defaults_to_strong(self):
        d = parse_planner_response(json.dumps({
            "fan_out": {"warranted": True, "certain": True, "reason": "r",
                        "parts": [{"title": "x", "prompt": "do it",
                                   "model": "claude-opus-5-5"}]}}))
        self.assertEqual(d["parts"][0]["model"], strong_model())

    def test_not_warranted(self):
        d = parse_planner_response(
            '{"fan_out": {"warranted": false, "parts": []}}')
        self.assertFalse(d["warranted"])
        self.assertEqual(d["parts"], [])

    def test_invalid(self):
        self.assertIsNone(parse_planner_response("nope"))
        self.assertIsNone(parse_planner_response('{"route": "chat_hard"}'))


class WorkerReplyParseTests(unittest.TestCase):
    def test_plain_answer(self):
        self.assertEqual(parse_worker_reply("Here is the lore."),
                         ("answer", None))

    def test_split_json(self):
        kind, prop = parse_worker_reply(json.dumps({
            "split": True, "certain": False, "reason": "Two angles.",
            "confirm_question": "Split into a and b?",
            "parts": [{"title": "a", "prompt": "do a", "model": CHEAP_MODEL},
                      {"title": "b", "prompt": "do b",
                       "model": FABLE_MODEL}]}))
        self.assertEqual(kind, "split")
        self.assertFalse(prop["certain"])
        self.assertEqual(prop["confirm_question"], "Split into a and b?")
        self.assertEqual(len(prop["parts"]), 2)

    def test_split_without_parts_is_an_answer(self):
        self.assertEqual(
            parse_worker_reply('{"split": true, "parts": []}'),
            ("answer", None))

    def test_code_answer_with_braces_is_an_answer(self):
        self.assertEqual(
            parse_worker_reply('{"key": "value"} is not a split plan.'),
            ("answer", None))


class ConfirmationParseTests(unittest.TestCase):
    def test_yes(self):
        for text in ("yes", "yeah", "yep", "sure", "ok", "go ahead",
                     "Yes please", "do it", "let's do it"):
            self.assertEqual(parse_confirmation(text), "yes", text)

    def test_no(self):
        for text in ("no", "nope", "nah", "don't", "just answer it",
                     "answer directly", "No thanks"):
            self.assertEqual(parse_confirmation(text), "no", text)

    def test_neither(self):
        for text in ("", "maybe later", "what are the parts?",
                     "tell Muse about it", "yesterday was fun"):
            self.assertIsNone(parse_confirmation(text), text)


class OrchestrateTests(unittest.TestCase):
    def run_async(self, coro):
        return asyncio.run(coro)

    def test_override_skips_everything(self):
        d = self.run_async(orchestrate(
            make_bridge(), "anything", {},
            model_override=CHEAP_MODEL))
        self.assertEqual((d["action"], d["route"], d["model"], d["via"]),
                         ("answer", "chat_simple", CHEAP_MODEL, "override"))

    def test_fast_path_never_calls_triage(self):
        async def bad_triage(*args):
            raise AssertionError("triage must not run on a fast path")
        d = self.run_async(orchestrate(
            make_bridge(), "hi", {}, triage_fn=bad_triage))
        self.assertEqual(d["via"], "fast_path")

    def test_tier1_simple_answers_directly_no_planning(self):
        async def bad_plan(*args):
            raise AssertionError("tier 2 must not run for chat_simple")
        d = self.run_async(orchestrate(
            make_bridge(), "What do you think about the new VR headset "
            "that came out this week? I am curious whether it is worth "
            "it, and what you would pick.",
            {}, triage_fn=fake_triage("chat_simple"), plan_fn=bad_plan))
        self.assertEqual((d["action"], d["route"], d["model"], d["via"]),
                         ("answer", "chat_simple", CHEAP_MODEL, "tier1"))

    def test_tier1_handler_route(self):
        d = self.run_async(orchestrate(
            make_bridge(), "search for the Green Hell VR co-op release date and whether it supports cross-play",
            {}, triage_fn=fake_triage("search")))
        self.assertEqual((d["action"], d["route"], d["model"]),
                         ("answer", "search", None))

    def test_tier2_fan_out_certain(self):
        parts = [{"title": "lore", "prompt": "Write the lore.",
                  "model": CHEAP_MODEL}]
        d = self.run_async(orchestrate(
            make_bridge(), "Design a VR world with separate lore, mechanics "
            "and an asset list, for a multiplayer game.",
            {}, triage_fn=fake_triage("chat_hard"),
            plan_fn=fake_plan(True, certain=True, parts=parts)))
        self.assertEqual(d["action"], "fan_out")
        self.assertEqual(d["parts"], parts)
        self.assertEqual(d["via"], "tier2")

    def test_tier2_fan_out_uncertain_asks_first(self):
        parts = [{"title": "lore", "prompt": "Write the lore.",
                  "model": CHEAP_MODEL}]
        d = self.run_async(orchestrate(
            make_bridge(), "Design a VR world with separate lore, mechanics "
            "and an asset list, for a multiplayer game.",
            {}, triage_fn=fake_triage("chat_hard"),
            plan_fn=fake_plan(True, certain=False, parts=parts,
                              reason="It might be simple.",
                              confirm_question="Split into lore? (yes / no)")))
        self.assertEqual(d["action"], "confirm_fan_out")
        self.assertEqual(d["confirm_question"], "Split into lore? (yes / no)")

    def test_tier2_no_fan_out_is_single_strong(self):
        d = self.run_async(orchestrate(
            make_bridge(), "Explain how Udon networking works in VRChat, "
            "with an example of synced variables.",
            {}, triage_fn=fake_triage("chat_hard"),
            plan_fn=fake_plan(False)))
        self.assertEqual((d["action"], d["route"], d["model"]),
                         ("answer", "chat_hard", strong_model()))

    def test_triage_failure_defaults_to_strong(self):
        async def failing_triage(*args):
            raise RuntimeError("boom")
        d = self.run_async(orchestrate(
            make_bridge(), "A medium-length question about VR worlds "
            "and avatars that needs a real answer.",
            {}, triage_fn=failing_triage))
        self.assertEqual((d["action"], d["route"], d["model"], d["via"]),
                         ("answer", "chat_hard", strong_model(), "default"))

    def test_triage_uncertain_defaults_to_strong(self):
        d = self.run_async(orchestrate(
            make_bridge(), "A medium-length question about VR worlds "
            "and avatars that needs a real answer.",
            {}, triage_fn=fake_triage("chat_hard", confidence=0.3)))
        self.assertEqual(d["via"], "default")
        self.assertEqual(d["model"], strong_model())

    def test_planning_failure_is_single_strong(self):
        async def failing_plan(*args):
            raise RuntimeError("boom")
        d = self.run_async(orchestrate(
            make_bridge(), "Design a VR world with separate lore, mechanics "
            "and an asset list, for a multiplayer game.",
            {}, triage_fn=fake_triage("chat_hard"),
            plan_fn=failing_plan))
        self.assertEqual((d["action"], d["model"]),
                         ("answer", strong_model()))


class SubagentsTests(unittest.TestCase):
    """The /subagents setting (6 Dec 2026): off disables fan-out
    entirely (no planner call, no confirmation question), max caps
    the parts per message, depth caps nesting."""

    def run_async(self, coro):
        return asyncio.run(coro)

    def _hard_text(self):
        return ("Design a VR world with separate lore, mechanics "
                "and an asset list, for a multiplayer game.")

    def test_off_skips_planner_entirely(self):
        async def bad_plan(*args):
            raise AssertionError("planner must not run when subagents are off")
        d = self.run_async(orchestrate(
            make_bridge(), self._hard_text(), {},
            triage_fn=fake_triage("chat_hard"), plan_fn=bad_plan,
            subagents={"on": False, "max": 3, "depth": 2}))
        self.assertEqual((d["action"], d["route"], d["model"], d["via"]),
                         ("answer", "chat_hard", strong_model(), "tier2"))

    def test_off_never_asks_to_confirm(self):
        # Even a plan that would ask Ben first cannot produce a
        # confirmation question when subagents are off.
        parts = [{"title": "lore", "prompt": "Write the lore.",
                  "model": CHEAP_MODEL}]
        d = self.run_async(orchestrate(
            make_bridge(), self._hard_text(), {},
            triage_fn=fake_triage("chat_hard"),
            plan_fn=fake_plan(True, certain=False, parts=parts),
            subagents={"on": False, "max": 3, "depth": 2}))
        self.assertEqual(d["action"], "answer")

    def test_on_restores_fan_out(self):
        parts = [{"title": "lore", "prompt": "Write the lore.",
                  "model": CHEAP_MODEL}]
        d = self.run_async(orchestrate(
            make_bridge(), self._hard_text(), {},
            triage_fn=fake_triage("chat_hard"),
            plan_fn=fake_plan(True, certain=True, parts=parts),
            subagents={"on": True, "max": 3, "depth": 2}))
        self.assertEqual(d["action"], "fan_out")

    def test_max_clamps_plan_parts(self):
        parts = [{"title": f"p{i}", "prompt": "do it",
                  "model": CHEAP_MODEL} for i in range(5)]
        d = self.run_async(orchestrate(
            make_bridge(), self._hard_text(), {},
            triage_fn=fake_triage("chat_hard"),
            plan_fn=fake_plan(True, certain=True, parts=parts),
            subagents={"on": True, "max": 2, "depth": 2}))
        self.assertEqual(len(d["parts"]), 2)
        self.assertEqual([p["title"] for p in d["parts"]], ["p0", "p1"])

    def test_planner_response_max_parts(self):
        raw = json.dumps({"fan_out": {"warranted": True, "certain": True,
                                      "reason": "r",
                                      "parts": [{"title": f"p{i}",
                                                 "prompt": "do it",
                                                 "model": CHEAP_MODEL}
                                                for i in range(5)]}})
        self.assertEqual(
            len(parse_planner_response(raw, max_parts=2)["parts"]), 2)
        self.assertEqual(
            len(parse_planner_response(raw, max_parts=1)["parts"]), 1)

    def test_worker_reply_max_parts(self):
        raw = json.dumps({"split": True, "certain": True, "reason": "r",
                          "confirm_question": "",
                          "parts": [{"title": f"p{i}", "prompt": "do it",
                                     "model": CHEAP_MODEL} for i in range(4)]})
        kind, prop = parse_worker_reply(raw, max_parts=2)
        self.assertEqual(kind, "split")
        self.assertEqual(len(prop["parts"]), 2)

    def test_plan_fan_out_prompt_carries_max(self):
        bridge = make_bridge()
        seen = {}

        async def fake_chat(api_key, model, system_prompt, user_text,
                            session_id, strict=False):
            seen["prompt"] = user_text
            return (json.dumps({"fan_out": {"warranted": True,
                                            "certain": True, "reason": "r",
                                            "confirm_question": "",
                                            "parts": [{"title": "a",
                                                       "prompt": "do a",
                                                       "model": CHEAP_MODEL}]}}),
                    None, model)
        with mock.patch.object(orchestrator, "opencode_chat", fake_chat):
            plan = self.run_async(plan_fan_out(bridge, "Design a world.",
                                              max_parts=2))
        self.assertTrue(plan["warranted"])
        self.assertIn("at most 2 parts", seen["prompt"])

    def test_run_fan_out_max_parts_caps_workers(self):
        bridge = make_bridge()
        parts = [{"title": f"p{i}", "prompt": f"Do part {i}.",
                  "model": CHEAP_MODEL} for i in range(3)]
        replies = {
            (CHEAP_MODEL, "Do part 0."): ("Part 0.", None, CHEAP_MODEL),
            (strong_model(), "Combine the results"):
                ("Combined.", None, strong_model()),
        }
        with mock.patch.object(orchestrator, "opencode_chat",
                               _stub_chat(replies)):
            result = self.run_async(run_fan_out(bridge, "Do it.", parts,
                                                max_parts=1))
        self.assertEqual(result["workers_used"], 1)
        self.assertEqual([n["title"] for n in result["nodes"]], ["p0"])

    def test_run_fan_out_depth_zero_never_splits(self):
        bridge = make_bridge()
        parts = [{"title": "lore", "prompt": "Write the lore.",
                  "model": strong_model()}]
        split_json = json.dumps({"split": True, "certain": True,
                                 "reason": "Two angles.",
                                 "confirm_question": "",
                                 "parts": [{"title": "a", "prompt": "do a",
                                            "model": CHEAP_MODEL}]})
        # The worker's reply IS the split JSON — but at depth 0 it
        # never got the split prompt, so the JSON is its answer.
        replies = {
            (strong_model(), "Write the lore."):
                (split_json, None, strong_model()),
            (strong_model(), "Combine the results"):
                ("Combined.", None, strong_model()),
        }
        with mock.patch.object(orchestrator, "opencode_chat",
                               _stub_chat(replies)):
            result = self.run_async(run_fan_out(bridge, "Write it.", parts,
                                                max_depth=0))
        self.assertEqual(result["text"], "Combined.")
        self.assertEqual(len(result["nodes"]), 1)
        self.assertEqual(result["nodes"][0]["children"], [])


class TreeTests(unittest.TestCase):
    def test_flat_tree(self):
        nodes = [{"title": "lore", "model": CHEAP_MODEL, "children": []},
                 {"title": "mechanics", "model": FABLE_MODEL, "children": []},
                 {"title": "assets", "model": ARGON_MODEL, "children": []}]
        self.assertEqual(
            format_fanout_tree(nodes),
            "— combined from 3 workers:\n"
            "• lore — Haiku\n"
            "• mechanics — Fable\n"
            "• assets — Argon")

    def test_nested_tree_indents_and_counts_all(self):
        nodes = [{"title": "lore", "model": CHEAP_MODEL, "children": [
                     {"title": "sources", "model": CHEAP_MODEL,
                      "children": []},
                     {"title": "timeline", "model": ARGON_MODEL,
                      "children": []}]},
                 {"title": "mechanics", "model": FABLE_MODEL,
                  "children": []}]
        self.assertEqual(
            format_fanout_tree(nodes),
            "— combined from 4 workers:\n"
            "• lore — Haiku\n"
            "  • sources — Haiku\n"
            "  • timeline — Argon\n"
            "• mechanics — Fable")

    def test_confirmation_uses_strong_question_first(self):
        bridge = make_bridge()
        q = format_fanout_confirmation(
            bridge, "Reason.", [{"title": "lore"}],
            "Split into lore? (yes / no)")
        self.assertEqual(q, "Split into lore? (yes / no)")
        q2 = format_fanout_confirmation(bridge, "Reason.",
                                         [{"title": "lore"}])
        self.assertIn("Reason.", q2)
        self.assertIn("lore", q2)
        self.assertIn("(yes / no)", q2)


def _anthropic_payload(text):
    return {"content": [{"type": "text", "text": text}]}


def _google_payload(text):
    return {"candidates": [{"content": {"parts": [{"text": text}]}}]}


class OpencodeFallbackTests(unittest.TestCase):
    def run_async(self, coro):
        return asyncio.run(coro)

    def _post_go(self, mapping):
        """Stub _post_go: mapping maps a URL substring to
        (payload, error). Records calls."""
        calls = []

        def fake(path, api_key, session_id, body, extra_headers=None,
                 base=opencode.GO_BASE):
            url = base + path
            calls.append(url)
            for needle, result in mapping:
                if needle in url:
                    return result
            raise AssertionError("unexpected url " + url)
        return fake, calls

    def test_fable_no_credits_falls_back_to_argon(self):
        fake, calls = self._post_go([
            ("inference/anthropic", (None, {"status": 402, "body": "credits"})),
            ("generateContent", (_google_payload("Argon here"), None)),
        ])
        with mock.patch.object(opencode, "_post_go", fake):
            reply, flag, actual = self.run_async(opencode.opencode_chat(
                "oc_sk_test", FABLE_MODEL, "sys", "hard question", "ses"))
        self.assertEqual(reply, "Argon here")
        self.assertEqual(flag, "no_credits")
        self.assertEqual(actual, ARGON_MODEL)
        self.assertTrue(any("inference/anthropic" in u for u in calls))
        self.assertTrue(any("generateContent" in u for u in calls))

    def test_fable_transient_falls_back_without_note(self):
        fake, _ = self._post_go([
            ("inference/anthropic", (None, {"status": 500, "body": "oops"})),
            ("generateContent", (_google_payload("Argon here"), None)),
        ])
        with mock.patch.object(opencode, "_post_go", fake):
            reply, flag, actual = self.run_async(opencode.opencode_chat(
                "oc_sk_test", FABLE_MODEL, "sys", "hard question", "ses"))
        self.assertEqual((reply, flag, actual),
                         ("Argon here", None, ARGON_MODEL))

    def test_strict_fable_never_falls_back(self):
        fake, calls = self._post_go([
            ("inference/anthropic", (None, {"status": 402, "body": "credits"})),
        ])
        with mock.patch.object(opencode, "_post_go", fake):
            reply, flag, actual = self.run_async(opencode.opencode_chat(
                "oc_sk_test", FABLE_MODEL, "sys", "hard question", "ses",
                strict=True))
        self.assertEqual((reply, flag, actual), (None, None, None))
        self.assertEqual(len(calls), 1)  # one Fable attempt only

    def test_haiku_goes_to_go_anthropic(self):
        fake, calls = self._post_go([
            ("inference/go/anthropic", (_anthropic_payload("Haiku here"), None)),
        ])
        with mock.patch.object(opencode, "_post_go", fake):
            reply, flag, actual = self.run_async(opencode.opencode_chat(
                "oc_sk_test", CHEAP_MODEL, "sys", "hi", "ses"))
        self.assertEqual((reply, flag, actual),
                         ("Haiku here", None, CHEAP_MODEL))

    def test_argon_goes_to_go_google(self):
        fake, calls = self._post_go([
            ("generateContent", (_google_payload("Argon here"), None)),
        ])
        with mock.patch.object(opencode, "_post_go", fake):
            reply, flag, actual = self.run_async(opencode.opencode_chat(
                "oc_sk_test", ARGON_MODEL, "sys", "hard", "ses"))
        self.assertEqual((reply, flag, actual),
                         ("Argon here", None, ARGON_MODEL))


class DirectReplyAnnotationTests(unittest.TestCase):
    def run_async(self, coro):
        return asyncio.run(coro)

    def test_haiku_reply_gets_tag(self):
        bridge = make_bridge()
        fake = mock.AsyncMock(return_value=("Hi there.", None, CHEAP_MODEL))
        with mock.patch.object(opencode, "opencode_chat", fake):
            reply = self.run_async(opencode.try_direct_reply(bridge, "hi"))
        self.assertEqual(reply, "Hi there.\n— via Haiku")

    def test_fable_reply_gets_tag(self):
        bridge = make_bridge()
        fake = mock.AsyncMock(return_value=("Hard answer.", None, FABLE_MODEL))
        with mock.patch.object(opencode, "opencode_chat", fake):
            reply = self.run_async(opencode.try_direct_reply(
                bridge, "a very hard question"))
        self.assertEqual(reply, "Hard answer.\n— via Fable")

    def test_argon_reply_has_no_tag(self):
        bridge = make_bridge()
        fake = mock.AsyncMock(return_value=("Answer.", None, ARGON_MODEL))
        with mock.patch.object(opencode, "opencode_chat", fake):
            reply = self.run_async(opencode.try_direct_reply(bridge, "hard?"))
        self.assertEqual(reply, "Answer.")

    def test_no_credits_note_once_per_hour(self):
        bridge = make_bridge()
        fake = mock.AsyncMock(return_value=("Answer.", "no_credits", ARGON_MODEL))
        with mock.patch.object(opencode, "opencode_chat", fake):
            first = self.run_async(opencode.try_direct_reply(bridge, "hard?"))
            second = self.run_async(opencode.try_direct_reply(bridge, "hard?"))
        self.assertIn("Fable needs Console credits", first)
        self.assertNotIn("Fable needs Console credits", second)
        self.assertEqual(second, "Answer.")

    def test_annotate_false_suppresses_note_and_tag(self):
        bridge = make_bridge()
        fake = mock.AsyncMock(return_value=("Answer.", "no_credits", ARGON_MODEL))
        with mock.patch.object(opencode, "opencode_chat", fake):
            reply = self.run_async(opencode.try_direct_reply(
                bridge, "hard?", annotate=False))
        self.assertEqual(reply, "Answer.")

    def test_suffix_goes_before_tag(self):
        bridge = make_bridge()
        fake = mock.AsyncMock(return_value=("Answer.", None, CHEAP_MODEL))
        with mock.patch.object(opencode, "opencode_chat", fake):
            reply = self.run_async(opencode.try_direct_reply(
                bridge, "search this", suffix="\n\nSources:\n- example.com"))
        self.assertEqual(reply, "Answer.\n\nSources:\n- example.com\n— via Haiku")


class VoiceDeliveryTests(unittest.TestCase):
    """The voice-delivery flag (6 Dec 2026): when a reply will ALSO be
    spoken as a voice note, the model is told so in the prompt — or it
    composes "Want me to reply with a voice note?" while the voice
    note is already being sent."""

    # The exact failing reply (VM logs 2026-12-06 02:11:19-02:11:25 UTC):
    # Ben typed "Hey can you speak now", the smart voice trigger fired,
    # and Haiku composed this 101-char reply — sent as BOTH a voice
    # note and a text. The question is nonsense when the voice note
    # already exists.
    FAILING_REPLY = ("Hey Ben! Yes, I can send voice replies, so I can talk "
                    "to you now. Want me to reply with a voice note?")

    def run_async(self, coro):
        return asyncio.run(coro)

    def test_opencode_voice_delivery_adds_instruction(self):
        bridge = make_bridge()
        seen = {}

        async def fake_chat(api_key, model, system_prompt, user_text,
                            session_id, strict=False):
            seen["user_text"] = user_text
            return ("Spoken answer.", None, CHEAP_MODEL)
        with mock.patch.object(opencode, "opencode_chat", fake_chat):
            reply = self.run_async(opencode.try_direct_reply(
                bridge, "Hey can you speak now", voice_delivery=True))
        self.assertEqual(reply, "Spoken answer.\n— via Haiku")
        self.assertIn("do not ask whether to send a voice note",
                      seen["user_text"])
        self.assertIn("write as if already speaking", seen["user_text"])

    def test_opencode_text_delivery_adds_nothing(self):
        bridge = make_bridge()
        seen = {}

        async def fake_chat(api_key, model, system_prompt, user_text,
                            session_id, strict=False):
            seen["user_text"] = user_text
            return ("Text answer.", None, CHEAP_MODEL)
        with mock.patch.object(opencode, "opencode_chat", fake_chat):
            self.run_async(opencode.try_direct_reply(
                bridge, "Hey can you speak now"))
        self.assertNotIn("voice note", seen["user_text"])

    def test_gemini_voice_delivery_adds_instruction(self):
        bridge = make_bridge(gemini_key="g_test",
                             gemini_model="gemini-2.5-flash")
        seen = {}

        async def fake_reply(api_key, model, system_prompt, user_text):
            seen["user_text"] = user_text
            return "Spoken answer."
        with mock.patch.object(gemini, "gemini_reply", fake_reply):
            reply = self.run_async(gemini.try_direct_reply(
                bridge, "Hey can you speak now", voice_delivery=True))
        self.assertEqual(reply, "Spoken answer.")
        self.assertIn("do not ask whether to send a voice note",
                      seen["user_text"])

    def test_fallback_carries_voice_delivery_to_gemini(self):
        # OpenCode fails -> the Gemini fallback still gets the flag.
        bridge = make_bridge(gemini_key="g_test",
                             gemini_model="gemini-2.5-flash")
        seen = {}

        async def fake_chat(*args, **kwargs):
            return (None, None, None)

        async def fake_reply(api_key, model, system_prompt, user_text):
            seen["user_text"] = user_text
            return "Spoken answer."
        with mock.patch.object(opencode, "opencode_chat", fake_chat), \
                mock.patch.object(gemini, "gemini_reply", fake_reply):
            reply = self.run_async(opencode.try_direct_reply(
                bridge, "Hey can you speak now", voice_delivery=True))
        self.assertEqual(reply, "Spoken answer.")
        self.assertIn("do not ask whether to send a voice note",
                      seen["user_text"])

    def test_regression_failing_reply_text(self):
        # The failing reply asks "Want me to reply with a voice note?"
        # — the voice-delivery instruction forbids exactly that
        # question, so a voice-delivered reply can never contain it.
        self.assertIn("Want me to reply with a voice note?",
                      self.FAILING_REPLY)
        self.assertIn("do not ask whether to send a voice note",
                      gemini.VOICE_DELIVERY_INSTRUCTION)
        self.assertIn("do not offer to speak",
                      gemini.VOICE_DELIVERY_INSTRUCTION)


def _stub_chat(replies):
    """An opencode_chat stub: replies maps (model, prompt-substring) to
    (reply, flag, actual). Unmatched calls return (None, None, None)."""
    async def fake(api_key, model, system_prompt, user_text, session_id,
                   strict=False):
        for (want_model, needle), result in replies.items():
            if (want_model is None or want_model == model) \
                    and needle in user_text:
                return result
        return (None, None, None)
    return fake


class FanOutTests(unittest.TestCase):
    def run_async(self, coro):
        return asyncio.run(coro)

    def test_flat_fan_out_combines(self):
        bridge = make_bridge()
        parts = [{"title": "lore", "prompt": "Write the lore.",
                  "model": CHEAP_MODEL},
                 {"title": "mechanics", "prompt": "Design mechanics.",
                  "model": FABLE_MODEL}]
        replies = {
            (CHEAP_MODEL, "Write the lore."): ("Lore text.", None, CHEAP_MODEL),
            (FABLE_MODEL, "Design mechanics."): ("Mechanics text.", None, FABLE_MODEL),
            (strong_model(), "Combine the results"): ("Combined.", None, strong_model()),
        }
        with mock.patch.object(orchestrator, "opencode_chat",
                               _stub_chat(replies)):
            result = self.run_async(run_fan_out(bridge, "Design a world.",
                                                parts))
        self.assertEqual(result["text"], "Combined.")
        self.assertIsNone(result["needs_confirmation"])
        self.assertEqual([n["title"] for n in result["nodes"]],
                         ["lore", "mechanics"])
        self.assertEqual(result["workers_used"], 2)

    def test_nested_certain_split_runs_sub_workers(self):
        bridge = make_bridge()
        parts = [{"title": "lore", "prompt": "Write the lore.",
                  "model": strong_model()},
                 {"title": "assets", "prompt": "List assets.",
                  "model": CHEAP_MODEL}]
        split_json = json.dumps({
            "split": True, "certain": True, "reason": "Two angles.",
            "confirm_question": "",
            "parts": [{"title": "sources", "prompt": "Find sources.",
                       "model": CHEAP_MODEL},
                      {"title": "timeline", "prompt": "Make a timeline.",
                       "model": FABLE_MODEL}]})
        progress = []
        replies = {
            (strong_model(), "Write the lore."): (split_json, None, strong_model()),
            (CHEAP_MODEL, "List assets."): ("Assets text.", None, CHEAP_MODEL),
            (CHEAP_MODEL, "Find sources."): ("Sources text.", None, CHEAP_MODEL),
            (FABLE_MODEL, "Make a timeline."): ("Timeline text.", None, FABLE_MODEL),
            (strong_model(), "Combine the results"): ("Combined.", None, strong_model()),
        }

        async def on_progress(nodes):
            progress.append(format_fanout_tree(nodes))

        with mock.patch.object(orchestrator, "opencode_chat",
                               _stub_chat(replies)):
            result = self.run_async(run_fan_out(
                bridge, "Research the topic.", parts,
                on_progress=on_progress))
        self.assertEqual(result["text"], "Combined.")
        self.assertIsNone(result["needs_confirmation"])
        self.assertEqual(result["workers_used"], 4)
        self.assertEqual(len(result["nodes"][0]["children"]), 2)
        self.assertIn("sources — Haiku", progress[-1])
        self.assertIn("timeline — Fable", progress[-1])
        self.assertTrue(any("lore — Fable" in p for p in progress))

    def test_nested_uncertain_split_holds_for_confirmation(self):
        bridge = make_bridge()
        parts = [{"title": "lore", "prompt": "Write the lore.",
                  "model": strong_model()},
                 {"title": "assets", "prompt": "List assets.",
                  "model": CHEAP_MODEL}]
        split_json = json.dumps({
            "split": True, "certain": False, "reason": "Might be overkill.",
            "confirm_question": "Split lore into sources and timeline? (yes / no)",
            "parts": [{"title": "sources", "prompt": "Find sources.",
                       "model": CHEAP_MODEL},
                      {"title": "timeline", "prompt": "Make a timeline.",
                       "model": FABLE_MODEL}]})
        replies = {
            (strong_model(), "Write the lore."): (split_json, None, strong_model()),
            (CHEAP_MODEL, "List assets."): ("Assets text.", None, CHEAP_MODEL),
        }
        with mock.patch.object(orchestrator, "opencode_chat",
                               _stub_chat(replies)):
            result = self.run_async(run_fan_out(
                bridge, "Research the topic.", parts))
        self.assertIsNone(result["text"])
        nc = result["needs_confirmation"]
        self.assertIsNotNone(nc)
        self.assertEqual(nc["proposal"]["reason"], "Might be overkill.")
        self.assertEqual(
            nc["proposal"]["confirm_question"],
            "Split lore into sources and timeline? (yes / no)")
        # The sibling that already answered is kept for the resume.
        self.assertEqual([p["title"] for p in nc["completed_leaves"]],
                         ["assets"])

    def test_resume_yes_runs_sub_workers(self):
        bridge = make_bridge()
        pending = {
            "text": "Research the topic.",
            "nested": {
                "parent": {"title": "lore", "prompt": "Write the lore.",
                           "model": strong_model()},
                "proposal": {"certain": False, "reason": "Might be overkill.",
                             "confirm_question": "",
                             "parts": [{"title": "sources",
                                        "prompt": "Find sources.",
                                        "model": CHEAP_MODEL}]},
                "completed_leaves": [{"title": "assets",
                                      "model": CHEAP_MODEL,
                                      "text": "Assets text."}],
                "completed_nodes": [{"title": "assets", "model": CHEAP_MODEL,
                                     "children": []}],
                "depth": 1, "workers_used": 2, "no_credits": False,
            },
        }
        replies = {
            (CHEAP_MODEL, "Find sources."): ("Sources text.", None, CHEAP_MODEL),
            (strong_model(), "Combine the results"): ("Combined.", None, strong_model()),
        }
        with mock.patch.object(orchestrator, "opencode_chat",
                               _stub_chat(replies)):
            result = self.run_async(resume_fan_out(bridge, pending, True))
        self.assertEqual(result["text"], "Combined.")
        self.assertEqual(len(result["nodes"]), 2)
        self.assertEqual(result["nodes"][1]["title"], "lore")
        self.assertEqual(len(result["nodes"][1]["children"]), 1)

    def test_resume_no_answers_parent_directly(self):
        bridge = make_bridge()
        pending = {
            "text": "Research the topic.",
            "nested": {
                "parent": {"title": "lore", "prompt": "Write the lore.",
                           "model": strong_model()},
                "proposal": {"certain": False, "reason": "r",
                             "confirm_question": "",
                             "parts": [{"title": "sources",
                                        "prompt": "Find sources.",
                                        "model": CHEAP_MODEL}]},
                "completed_leaves": [{"title": "assets",
                                      "model": CHEAP_MODEL,
                                      "text": "Assets text."}],
                "completed_nodes": [{"title": "assets", "model": CHEAP_MODEL,
                                     "children": []}],
                "depth": 1, "workers_used": 2, "no_credits": False,
            },
        }
        replies = {
            (strong_model(), "Write the lore."): ("Lore text.", None, strong_model()),
            (strong_model(), "Combine the results"): ("Combined.", None, strong_model()),
        }
        with mock.patch.object(orchestrator, "opencode_chat",
                               _stub_chat(replies)):
            result = self.run_async(resume_fan_out(bridge, pending, False))
        self.assertEqual(result["text"], "Combined.")
        self.assertEqual([n["title"] for n in result["nodes"]],
                         ["assets", "lore"])
        self.assertEqual(result["nodes"][1]["children"], [])

    def test_worker_cap_refuses_extra_split(self):
        bridge = make_bridge()
        parts = [{"title": "lore", "prompt": "Write the lore.",
                  "model": strong_model()}]
        split_json = json.dumps({
            "split": True, "certain": True, "reason": "Two angles.",
            "confirm_question": "",
            "parts": [{"title": "a", "prompt": "Do a.", "model": CHEAP_MODEL},
                      {"title": "b", "prompt": "Do b.", "model": CHEAP_MODEL}]})
        # workers_used already 8: one more worker is fine, but a
        # 2-part split would take it to 11 > 9, so the split is
        # refused and the worker answers directly. The stub returns
        # the split JSON for the lore prompt, so the direct re-answer
        # would return the same JSON — instead the test asserts the
        # split did not run by checking workers_used stays 1... but
        # the re-answer call hits the same stub. Use a dedicated stub:
        calls = {"n": 0}

        async def counting_chat(api_key, model, system_prompt, user_text,
                                session_id, strict=False):
            if "Write the lore." in user_text and calls["n"] == 0:
                calls["n"] += 1
                return (split_json, None, strong_model())
            if "Write the lore." in user_text:
                return ("Lore text.", None, strong_model())
            if "Combine the results" in user_text:
                return ("Combined.", None, strong_model())
            return (None, None, None)

        with mock.patch.object(orchestrator, "opencode_chat", counting_chat):
            result = self.run_async(run_fan_out(
                bridge, "Research.", parts, workers_used=8))
        self.assertEqual(result["text"], "Combined.")
        self.assertEqual(result["nodes"][0]["children"], [])
        self.assertEqual(result["nodes"][0]["title"], "lore")

    def test_max_depth_worker_answers_directly(self):
        bridge = make_bridge()
        parts = [{"title": "lore", "prompt": "Write the lore.",
                  "model": strong_model()}]
        split_json = json.dumps({
            "split": True, "certain": True, "reason": "Two angles.",
            "confirm_question": "",
            "parts": [{"title": "a", "prompt": "Do a.", "model": CHEAP_MODEL}]})
        replies = {
            (strong_model(), "Write the lore."): (split_json, None, strong_model()),
            (strong_model(), "Combine the results"): ("Combined.", None, strong_model()),
        }
        with mock.patch.object(orchestrator, "opencode_chat",
                               _stub_chat(replies)):
            result = self.run_async(run_fan_out(
                bridge, "Research.", parts, depth=MAX_FANOUT_DEPTH))
        # At max depth the split JSON is treated as the answer text.
        self.assertEqual(result["text"], "Combined.")
        self.assertEqual(result["nodes"][0]["children"], [])

    def test_haiku_worker_never_splits(self):
        bridge = make_bridge()
        parts = [{"title": "lore", "prompt": "Write the lore.",
                  "model": CHEAP_MODEL}]
        split_json = json.dumps({
            "split": True, "certain": True, "reason": "Two angles.",
            "confirm_question": "",
            "parts": [{"title": "a", "prompt": "Do a.", "model": CHEAP_MODEL}]})
        replies = {
            (CHEAP_MODEL, "Write the lore."): (split_json, None, CHEAP_MODEL),
            (strong_model(), "Combine the results"): ("Combined.", None, strong_model()),
        }
        with mock.patch.object(orchestrator, "opencode_chat",
                               _stub_chat(replies)):
            result = self.run_async(run_fan_out(bridge, "Research.", parts))
        self.assertEqual(result["text"], "Combined.")
        self.assertEqual(result["nodes"][0]["children"], [])

    def test_all_parts_fail_returns_none(self):
        bridge = make_bridge()
        parts = [{"title": "lore", "prompt": "Write the lore.",
                  "model": CHEAP_MODEL}]
        with mock.patch.object(orchestrator, "opencode_chat",
                               _stub_chat({})):
            result = self.run_async(run_fan_out(bridge, "Research.", parts))
        self.assertIsNone(result["text"])
        self.assertIsNone(result["needs_confirmation"])

    def test_interim_suffix_constant(self):
        self.assertIn("update", INTERIM_SUFFIX)


class JudgeTests(unittest.TestCase):
    """Smart addressing: the strong model judges whether an unnamed
    Ben group message is directed at the bots."""

    def run_async(self, coro):
        return asyncio.run(coro)

    def test_parse_judgment_response(self):
        self.assertEqual(
            parse_judgment_response('{"directed": true, "confidence": 0.9}'),
            {"directed": True, "confidence": 0.9})
        self.assertEqual(
            parse_judgment_response(
                'prefix {"directed": false, "confidence": 0.2} suffix'),
            {"directed": False, "confidence": 0.2})
        self.assertEqual(
            parse_judgment_response('{"directed": true, "confidence": 2}'),
            {"directed": True, "confidence": 1.0})
        self.assertIsNone(parse_judgment_response("no json here"))
        self.assertIsNone(parse_judgment_response(""))

    def test_judge_addressed_uses_argon_and_parses(self):
        bridge = make_bridge()
        replies = {(ARGON_MODEL, "Ben's message:"): (
            '{"directed": true, "confidence": 0.8}', None, ARGON_MODEL)}
        with mock.patch.object(orchestrator, "opencode_chat",
                               _stub_chat(replies)):
            verdict = self.run_async(
                judge_addressed(bridge, "what are your usage btw"))
        self.assertEqual(verdict, {"directed": True, "confidence": 0.8})

    def test_judge_addressed_no_key_returns_none(self):
        bridge = make_bridge(opencode_key="")
        self.assertIsNone(self.run_async(judge_addressed(bridge, "hello")))

    def test_judge_addressed_unparsable_returns_fallback(self):
        # An unparsable judgment is a failure, not "not directed":
        # the caller answers anyway rather than dropping the message.
        bridge = make_bridge()
        replies = {(ARGON_MODEL, "Ben's message:"): (
            "not json", None, ARGON_MODEL)}
        with mock.patch.object(orchestrator, "opencode_chat",
                               _stub_chat(replies)):
            self.assertEqual(self.run_async(
                judge_addressed(bridge, "hello")),
                {"directed": True, "confidence": 0.0, "fallback": True})


class VoiceIntentTests(unittest.TestCase):
    """Smart voice trigger: a typed message asking the bot to speak
    gets voice+text; asking for an opinion stays text-only. The
    judgment is the strong model (Argon via Go), never Haiku and
    never the keyword pre-screen alone."""

    def run_async(self, coro):
        return asyncio.run(coro)

    def test_parse_voice_response(self):
        self.assertEqual(
            parse_voice_response('{"wants_voice": true, "confidence": 0.9}'),
            {"wants_voice": True, "confidence": 0.9})
        self.assertIsNone(parse_voice_response('{"directed": true}'))
        self.assertIsNone(parse_voice_response("nope"))

    def test_looks_like_voice_request(self):
        self.assertTrue(looks_like_voice_request("say hello"))
        self.assertTrue(looks_like_voice_request("talk to me"))
        self.assertTrue(looks_like_voice_request("say what you think about VR"))
        self.assertFalse(looks_like_voice_request("tell me about the poll"))
        self.assertFalse(looks_like_voice_request("what time is VR?"))

    def test_judge_voice_intent(self):
        bridge = make_bridge()
        replies = {(ARGON_MODEL, "Ben's message:"): (
            '{"wants_voice": true, "confidence": 0.95}', None, ARGON_MODEL)}
        with mock.patch.object(orchestrator, "opencode_chat",
                               _stub_chat(replies)):
            verdict = self.run_async(judge_voice_intent(bridge, "say hello"))
        self.assertEqual(verdict, {"wants_voice": True, "confidence": 0.95})

    def test_apply_voice_intent_flips_to_voice(self):
        bridge = make_bridge()
        decision = {"action": "answer", "route": "chat_simple",
                    "model": CHEAP_MODEL, "via": "fast_path"}
        replies = {(ARGON_MODEL, "Ben's message:"): (
            '{"wants_voice": true, "confidence": 0.9}', None, ARGON_MODEL)}
        with mock.patch.object(orchestrator, "opencode_chat",
                               _stub_chat(replies)):
            out = self.run_async(
                apply_voice_intent(bridge, "say hello", decision))
        self.assertEqual(out["route"], "voice")
        self.assertEqual(out["model"], CHEAP_MODEL)  # cheap answer, spoken

    def test_apply_voice_intent_opinion_stays_text(self):
        bridge = make_bridge()
        decision = {"action": "answer", "route": "chat_simple",
                    "model": CHEAP_MODEL, "via": "fast_path"}
        replies = {(ARGON_MODEL, "Ben's message:"): (
            '{"wants_voice": false, "confidence": 0.9}', None, ARGON_MODEL)}
        with mock.patch.object(orchestrator, "opencode_chat",
                               _stub_chat(replies)):
            out = self.run_async(
                apply_voice_intent(bridge, "say what you think about VR",
                                   decision))
        self.assertEqual(out["route"], "chat_simple")

    def test_apply_voice_intent_no_prescreen_no_call(self):
        bridge = make_bridge()
        decision = {"action": "answer", "route": "chat_simple",
                    "model": CHEAP_MODEL, "via": "fast_path"}
        calls = []

        async def counting(*a, **k):
            calls.append(a)
            return (None, None, None)

        with mock.patch.object(orchestrator, "opencode_chat", counting):
            out = self.run_async(
                apply_voice_intent(bridge, "tell me about the poll",
                                   decision))
        self.assertEqual(out["route"], "chat_simple")
        self.assertEqual(calls, [])

    def test_apply_voice_intent_triage_voice_declined_falls_back_strong(self):
        bridge = make_bridge()
        decision = {"action": "answer", "route": "voice", "model": None,
                    "via": "tier1"}
        replies = {(ARGON_MODEL, "Ben's message:"): (
            '{"wants_voice": false, "confidence": 0.9}', None, ARGON_MODEL)}
        with mock.patch.object(orchestrator, "opencode_chat",
                               _stub_chat(replies)):
            out = self.run_async(
                apply_voice_intent(bridge, "say what you think about VR",
                                   decision))
        self.assertEqual(out["route"], "chat_hard")
        self.assertEqual(out["model"], strong_model())

    def test_orchestrate_say_hello_goes_voice(self):
        bridge = make_bridge()
        replies = {(ARGON_MODEL, "Ben's message:"): (
            '{"wants_voice": true, "confidence": 0.9}', None, ARGON_MODEL)}
        with mock.patch.object(orchestrator, "opencode_chat",
                               _stub_chat(replies)):
            d = self.run_async(orchestrate(bridge, "say hello", {}))
        self.assertEqual(d["route"], "voice")

    def test_orchestrate_say_what_you_think_stays_text(self):
        bridge = make_bridge()
        replies = {(ARGON_MODEL, "Ben's message:"): (
            '{"wants_voice": false, "confidence": 0.9}', None, ARGON_MODEL)}
        with mock.patch.object(orchestrator, "opencode_chat",
                               _stub_chat(replies)):
            d = self.run_async(
                orchestrate(bridge, "say what you think about VR", {}))
        self.assertEqual(d["route"], "chat_simple")


class MediaIntentTests(unittest.TestCase):
    """Media intent (6 Dec 2026 fix): generation requests are detected
    by meaning, not exact phrases — the exact-phrase triggers missed
    "Image and video generation pls" entirely and Haiku chatted
    instead. The strong model (Argon via Go) is the safety net for
    phrasings the deterministic check misses; Haiku never judges."""

    def run_async(self, coro):
        return asyncio.run(coro)

    def test_detect_media_intent_failing_messages(self):
        # The exact messages Ben sent that got Haiku chat instead.
        self.assertEqual(
            detect_media_intent("Image and video generation pls"),
            {"kind": "both", "prompt": None, "bare": True, "random": False})
        self.assertEqual(
            detect_media_intent("Video and image generation"),
            {"kind": "both", "prompt": None, "bare": True, "random": False})
        self.assertEqual(
            detect_media_intent("Image and video generation"),
            {"kind": "both", "prompt": None, "bare": True, "random": False})

    def test_detect_media_intent_requests(self):
        self.assertEqual(
            detect_media_intent("generate a random image"),
            {"kind": "image", "prompt": None, "bare": False, "random": True})
        self.assertEqual(
            detect_media_intent("generate a random video"),
            {"kind": "video", "prompt": None, "bare": False, "random": True})
        intent = detect_media_intent(
            "make me a video of a cyber-otter surfing")
        self.assertEqual(intent["kind"], "video")
        self.assertFalse(intent["bare"])
        self.assertEqual(intent["prompt"],
                         "make me a video of a cyber-otter surfing")
        self.assertEqual(
            detect_media_intent("generate an image or video"),
            {"kind": "both", "prompt": None, "bare": True, "random": False})
        self.assertEqual(
            detect_media_intent("an image please"),
            {"kind": "image", "prompt": None, "bare": True, "random": False})
        self.assertEqual(
            detect_media_intent("a video please"),
            {"kind": "video", "prompt": None, "bare": True, "random": False})
        self.assertEqual(
            detect_media_intent("make an image"),
            {"kind": "image", "prompt": None, "bare": True, "random": False})
        self.assertEqual(
            detect_media_intent("draw me a cat")["kind"], "image")
        self.assertEqual(
            detect_media_intent("/image a cyber-otter"),
            {"kind": "image", "prompt": "a cyber-otter", "bare": False,
             "random": False})
        self.assertEqual(
            detect_media_intent("/image"),
            {"kind": "image", "prompt": None, "bare": True, "random": False})
        self.assertEqual(
            detect_media_intent("/video"),
            {"kind": "video", "prompt": None, "bare": True, "random": False})

    def test_detect_media_intent_not_requests(self):
        # Capability questions get a chat answer, not a generation.
        self.assertIsNone(detect_media_intent("can you generate images?"))
        self.assertIsNone(detect_media_intent("can you generate images and videos?"))
        self.assertIsNone(detect_media_intent("hello, how are you?"))
        self.assertIsNone(detect_media_intent("send me that image"))
        self.assertIsNone(detect_media_intent("what time is VR?"))
        # A capability question WITH a subject is a request.
        self.assertEqual(
            detect_media_intent("can you generate an image of a cat?")["kind"],
            "image")

    def test_is_open_prompt(self):
        for text in ("Whatever you want, random even", "random",
                     "anything", "whatever", "you pick", "surprise me",
                     "up to you", "random even"):
            self.assertTrue(is_open_prompt(text), text)
        for text in ("a random cat", "a cyber-otter", "make me a video"):
            self.assertFalse(is_open_prompt(text), text)

    def test_is_cancel_prompt(self):
        for text in ("never mind", "cancel", "forget it", "no thanks"):
            self.assertTrue(is_cancel_prompt(text), text)
        self.assertFalse(is_cancel_prompt("a cyber-otter"))

    def test_is_capability_question(self):
        self.assertTrue(is_capability_question("can you generate images?"))
        self.assertFalse(is_capability_question("generate an image?"))
        self.assertFalse(
            is_capability_question("can you generate an image of a cat?"))

    def test_invent_media_prompt(self):
        prompt = invent_media_prompt()
        self.assertIn(prompt, orchestrator.INVENTED_MEDIA_PROMPTS)
        self.assertIn("cyber-otter", prompt)

    def test_parse_media_response(self):
        self.assertEqual(
            parse_media_response('{"kind": "both", "confidence": 0.8}'),
            {"kind": "both", "confidence": 0.8})
        self.assertEqual(
            parse_media_response('{"kind": "image", "confidence": 2}'),
            {"kind": "image", "confidence": 1.0})
        self.assertIsNone(parse_media_response('{"kind": "song"}'))
        self.assertIsNone(parse_media_response("no json"))

    def test_judge_media_intent_uses_argon(self):
        bridge = make_bridge()
        replies = {(ARGON_MODEL, "Ben's message:"): (
            '{"kind": "image", "confidence": 0.85}', None, ARGON_MODEL)}
        with mock.patch.object(orchestrator, "opencode_chat",
                               _stub_chat(replies)):
            verdict = self.run_async(
                judge_media_intent(bridge, "paint me a cyber-otter"))
        self.assertEqual(verdict, {"kind": "image", "confidence": 0.85})

    def test_apply_media_intent_flips_to_image(self):
        bridge = make_bridge()
        decision = {"action": "answer", "route": "chat_simple",
                    "model": CHEAP_MODEL, "via": "tier1"}
        replies = {(ARGON_MODEL, "Ben's message:"): (
            '{"kind": "image", "confidence": 0.9}', None, ARGON_MODEL)}
        with mock.patch.object(orchestrator, "opencode_chat",
                               _stub_chat(replies)):
            out = self.run_async(
                apply_media_intent(bridge, "paint me a cyber-otter", decision))
        self.assertEqual(out["route"], "image")
        self.assertIsNone(out["model"])

    def test_apply_media_intent_both_sets_media_kind(self):
        bridge = make_bridge()
        decision = {"action": "answer", "route": "chat_simple",
                    "model": CHEAP_MODEL, "via": "tier1"}
        replies = {(ARGON_MODEL, "Ben's message:"): (
            '{"kind": "both", "confidence": 0.9}', None, ARGON_MODEL)}
        with mock.patch.object(orchestrator, "opencode_chat",
                               _stub_chat(replies)):
            out = self.run_async(
                apply_media_intent(bridge, "make something visual, image and video",
                                   decision))
        self.assertEqual(out["route"], "image")
        self.assertEqual(out.get("media_kind"), "both")

    def test_apply_media_intent_none_stays_chat(self):
        bridge = make_bridge()
        decision = {"action": "answer", "route": "chat_simple",
                    "model": CHEAP_MODEL, "via": "tier1"}
        replies = {(ARGON_MODEL, "Ben's message:"): (
            '{"kind": "none", "confidence": 0.9}', None, ARGON_MODEL)}
        with mock.patch.object(orchestrator, "opencode_chat",
                               _stub_chat(replies)):
            out = self.run_async(
                apply_media_intent(bridge, "can you generate images?",
                                   decision))
        self.assertEqual(out["route"], "chat_simple")

    def test_apply_media_intent_no_prescreen_no_call(self):
        bridge = make_bridge()
        decision = {"action": "answer", "route": "chat_simple",
                    "model": CHEAP_MODEL, "via": "tier1"}
        calls = []

        async def counting(*a, **k):
            calls.append(a)
            return (None, None, None)

        with mock.patch.object(orchestrator, "opencode_chat", counting):
            out = self.run_async(
                apply_media_intent(bridge, "tell me about the poll",
                                   decision))
        self.assertEqual(out["route"], "chat_simple")
        self.assertEqual(calls, [])

    def test_orchestrate_short_media_request_routes_image(self):
        # Short messages hit the fast path (Haiku chat_simple) — the
        # media safety net must still catch them.
        bridge = make_bridge()
        replies = {(ARGON_MODEL, "Ben's message:"): (
            '{"kind": "image", "confidence": 0.9}', None, ARGON_MODEL)}
        with mock.patch.object(orchestrator, "opencode_chat",
                               _stub_chat(replies)):
            d = self.run_async(
                orchestrate(bridge, "paint me a cyber-otter", {}))
        self.assertEqual(d["route"], "image")

    def test_orchestrate_capability_question_stays_chat(self):
        bridge = make_bridge()
        replies = {(ARGON_MODEL, "Ben's message:"): (
            '{"kind": "none", "confidence": 0.9}', None, ARGON_MODEL)}
        with mock.patch.object(orchestrator, "opencode_chat",
                               _stub_chat(replies)):
            d = self.run_async(
                orchestrate(bridge, "can you generate images?", {}))
        self.assertEqual(d["route"], "chat_simple")


if __name__ == "__main__":
    unittest.main(verbosity=2)
