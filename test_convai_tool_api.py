#!/usr/bin/env python3
"""Tests for convai_tool_api.py — the Jarvis page-voice client-tool
backend. Stdlib unittest only (no pytest on the VM).

Run from this directory:
    python3 -m unittest test_convai_tool_api -v

The live token check and the live search / OpenCode calls are stubbed:
token verification is monkeypatched, search.web_search and the
orchestrator/opencode calls are replaced with canned fakes. What is
tested for real: HTTP routing, auth rejection, unknown-tool rejection,
rate limiting, the web_search formatting path, the full delegate
job lifecycle (start -> poll running -> poll done), and the chat
tool (direct answer, image/video routes, search-then-answer,
confirm / force-direct, CORS for both page origins).
"""
from __future__ import annotations

import base64
import http.client
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
BOT_DIR = Path(os.environ.get("CONVAI_TOOL_TEST_BOT_DIR",
                              "/home/hatch/workspace/discord-bot"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(BOT_DIR))

os.environ.setdefault("CONVAI_TOOL_BOT_DIR", str(BOT_DIR))

import convai_tool_api as api  # noqa: E402
import search as search_mod  # noqa: E402

TOKEN = "test-token-abc"
OTHER_TOKEN = "test-token-xyz"


def _fake_verify(token: str) -> bool:
    return token in (TOKEN, OTHER_TOKEN)


class _FakeOrchestrator:
    """Stand-in for orchestrator.orchestrate / run_fan_out."""

    def __init__(self, decision):
        self.decision = decision
        self.ran_fan_out = False

    async def orchestrate(self, bot, text, context, subagents=None):
        return self.decision

    async def run_fan_out(self, bot, text, parts, max_parts=3,
                          max_depth=2):
        self.ran_fan_out = True
        return {"text": "fanned-out answer"}


class ConvaiToolApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._orig_verify = api._verify_token_remote
        api._verify_token_remote = _fake_verify
        # Canned live search: 3 results, one with a long snippet.
        cls._orig_search = search_mod.web_search
        search_mod.web_search = staticmethod(
            lambda query, max_results=3: [
                {"title": "Marseille weather",
                 "url": "https://example.com/marseille",
                 "snippet": "Sunny, 18C today."},
                {"title": "Second result",
                 "url": "https://example.org/two",
                 "snippet": "x" * 250},
                {"title": "Third",
                 "url": "https://example.net/three",
                 "snippet": ""},
            ])
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), api.Handler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever,
                                      daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        api._verify_token_remote = cls._orig_verify
        search_mod.web_search = cls._orig_search

    def setUp(self):
        # Fresh rate-limit / job state per test (tokens differ per test
        # where isolation matters). Usage counting gets a temp store.
        self._usage_tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._usage_tmp.cleanup)
        orig_usage = api.USAGE_PATH
        api.USAGE_PATH = Path(self._usage_tmp.name) / "usage.json"
        self.addCleanup(lambda: setattr(api, "USAGE_PATH", orig_usage))
        api._rate_calls.clear()
        api._token_check_cache.clear()
        api._user_token_cache.clear()
        with api._jobs_lock:
            api._jobs.clear()

    # -- helpers ------------------------------------------------------
    def _conn(self):
        return http.client.HTTPConnection("127.0.0.1", self.port,
                                         timeout=10)

    def _post(self, payload, token=TOKEN):
        body = dict(payload)
        if token is not None:
            body.setdefault("token", token)
        conn = self._conn()
        conn.request("POST", "/api/convai-tool", json.dumps(body),
                     {"Content-Type": "application/json"})
        resp = conn.getresponse()
        data = json.loads(resp.read().decode("utf-8"))
        conn.close()
        return resp.status, data

    def _get_job(self, job_id, token=TOKEN):
        conn = self._conn()
        headers = {}
        if token is not None:
            headers["Authorization"] = f"Bearer {token}"
        conn.request("GET", f"/api/convai-tool?job={job_id}", None, headers)
        resp = conn.getresponse()
        data = json.loads(resp.read().decode("utf-8"))
        conn.close()
        return resp.status, data

    def _poll_until_done(self, job_id, timeout=10, token=TOKEN):
        deadline = time.time() + timeout
        while time.time() < deadline:
            status, data = self._get_job(job_id, token=token)
            self.assertEqual(status, 200, data)
            if data["status"] == "done":
                return data
            time.sleep(0.2)
        self.fail(f"job {job_id} did not finish within {timeout}s")

    # -- web_search ---------------------------------------------------
    def test_search_returns_formatted_results(self):
        status, data = self._post(
            {"tool": "web_search", "params": {"query": "weather Marseille today"}})
        self.assertEqual(status, 200, data)
        result = data["result"]
        self.assertIn("Web results for 'weather Marseille today':", result)
        self.assertIn("1. Marseille weather — Sunny, 18C today. (example.com)",
                      result)
        self.assertIn("2. Second result", result)
        self.assertIn("…", result)  # long snippet truncated
        self.assertIn("Answer in your own words, briefly, and name the source.",
                      result)

    def test_search_empty_query_is_plain_language(self):
        status, data = self._post(
            {"tool": "web_search", "params": {"query": "  "}})
        self.assertEqual(status, 200, data)
        self.assertIn("No search query was given", data["result"])

    def test_search_no_results_is_plain_language(self):
        orig = search_mod.web_search
        search_mod.web_search = staticmethod(lambda q, max_results=3: [])
        try:
            status, data = self._post(
                {"tool": "web_search", "params": {"query": "zzzzqqq"}})
        finally:
            search_mod.web_search = orig
        self.assertEqual(status, 200, data)
        self.assertIn("No web results found", data["result"])

    def test_search_module_missing_is_plain_language(self):
        orig = api._search
        api._search = None
        try:
            status, data = self._post(
                {"tool": "web_search", "params": {"query": "weather"}})
        finally:
            api._search = orig
        self.assertEqual(status, 200, data)
        self.assertIn("not available right now", data["result"])

    # -- auth / validation ---------------------------------------------
    def test_missing_token_rejected(self):
        status, data = self._post(
            {"tool": "web_search", "params": {"query": "x"}}, token=None)
        self.assertEqual(status, 401, data)
        self.assertEqual(data["error"], "unauthorised")

    def test_bad_token_rejected(self):
        status, data = self._post(
            {"tool": "web_search", "params": {"query": "x"}},
            token="nope")
        self.assertEqual(status, 401, data)

    def test_unknown_tool_rejected(self):
        status, data = self._post(
            {"tool": "weather_service", "params": {}})
        self.assertEqual(status, 400, data)
        self.assertEqual(data["error"], "unknown-tool")

    def test_bad_json_rejected(self):
        conn = self._conn()
        conn.request("POST", "/api/convai-tool", "{not json",
                     {"Content-Type": "application/json"})
        resp = conn.getresponse()
        data = json.loads(resp.read().decode("utf-8"))
        conn.close()
        self.assertEqual(resp.status, 400)
        self.assertEqual(data["error"], "bad-json")

    def test_unknown_path_404(self):
        conn = self._conn()
        conn.request("GET", "/nope", None, {})
        resp = conn.getresponse()
        resp.read()
        conn.close()
        self.assertEqual(resp.status, 404)

    # -- rate limiting --------------------------------------------------
    def test_rate_limit_blocks_after_limit(self):
        orig = api.RATE_LIMIT_MAX_CALLS
        api.RATE_LIMIT_MAX_CALLS = 3
        try:
            for _ in range(3):
                status, _ = self._post(
                    {"tool": "web_search", "params": {"query": "x"}})
                self.assertEqual(status, 200)
            status, data = self._post(
                {"tool": "web_search", "params": {"query": "x"}})
            self.assertEqual(status, 429, data)
            self.assertEqual(data["error"], "rate-limited")
        finally:
            api.RATE_LIMIT_MAX_CALLS = orig

    # -- delegate lifecycle ---------------------------------------------
    def _patch_delegate(self, decision, direct_reply="canned direct answer",
                        seen=None):
        """Patch the delegate worker's imports to canned fakes.
        Returns the fake orchestrator for assertions. When `seen`
        is a list, every prompt passed to opencode_chat is appended
        to it (used by the chat search test)."""
        import orchestrator as orch_mod
        import opencode as opencode_mod
        fake = _FakeOrchestrator(decision)

        async def fake_chat(api_key, model, system_prompt, user_text,
                            session_id, strict=False):
            if seen is not None:
                seen.append(user_text)
            return direct_reply, None, model

        self._orig_orchestrate = orch_mod.orchestrate
        self._orig_run_fan_out = orch_mod.run_fan_out
        self._orig_chat = opencode_mod.opencode_chat
        orch_mod.orchestrate = fake.orchestrate
        orch_mod.run_fan_out = fake.run_fan_out
        opencode_mod.opencode_chat = fake_chat
        self.addCleanup(self._unpatch_delegate)
        return fake

    def _unpatch_delegate(self):
        import orchestrator as orch_mod
        import opencode as opencode_mod
        orch_mod.orchestrate = self._orig_orchestrate
        orch_mod.run_fan_out = self._orig_run_fan_out
        opencode_mod.opencode_chat = self._orig_chat

    def test_delegate_direct_answer_lifecycle(self):
        self._patch_delegate({"action": "answer", "route": "chat_simple",
                              "model": "claude-haiku-5-5"})
        status, data = self._post(
            {"tool": "delegate_to_orchestration",
             "params": {"question": "What is 2+2?", "confirmed": False}})
        self.assertEqual(status, 200, data)
        self.assertIn("job_id", data)
        self.assertIn("ack", data)
        self.assertIn("page", data["ack"])
        done = self._poll_until_done(data["job_id"])
        self.assertEqual(done["status"], "done")
        self.assertEqual(done["kind"], "answer")
        self.assertEqual(done["result"], "canned direct answer")

    def test_delegate_fan_out_lifecycle(self):
        fake = self._patch_delegate(
            {"action": "fan_out", "route": "chat_hard",
             "parts": [{"title": "a", "prompt": "p1",
                        "model": "claude-haiku-5-5"}]})
        status, data = self._post(
            {"tool": "delegate_to_orchestration",
             "params": {"question": "Big research question"}})
        self.assertEqual(status, 200, data)
        done = self._poll_until_done(data["job_id"])
        self.assertEqual(done["result"], "fanned-out answer")
        self.assertTrue(fake.ran_fan_out)

    def test_delegate_confirm_returns_question(self):
        self._patch_delegate(
            {"action": "confirm_fan_out", "route": "chat_hard",
             "reason": "could split",
             "confirm_question": "Shall I split this into parts?",
             "parts": [{"title": "a", "prompt": "p1",
                        "model": "claude-haiku-5-5"}]})
        status, data = self._post(
            {"tool": "delegate_to_orchestration",
             "params": {"question": "Big question", "confirmed": False}})
        done = self._poll_until_done(data["job_id"])
        self.assertEqual(done["kind"], "confirm")
        self.assertEqual(done["result"], "Shall I split this into parts?")

    def test_delegate_empty_question_is_plain_language(self):
        status, data = self._post(
            {"tool": "delegate_to_orchestration",
             "params": {"question": "  "}})
        self.assertEqual(status, 200, data)
        self.assertIn("No question was given", data["result"])
        self.assertNotIn("job_id", data)

    def test_delegate_busy_reuses_running_job(self):
        # A job that never finishes (orchestrate hangs) keeps the
        # second call from starting another one.
        import orchestrator as orch_mod

        async def hanging(bot, text, context, subagents=None):
            await asyncio_sleep_forever()

        async def asyncio_sleep_forever():
            import asyncio
            await asyncio.sleep(60)

        orig = orch_mod.orchestrate
        orch_mod.orchestrate = hanging
        self.addCleanup(lambda: setattr(orch_mod, "orchestrate", orig))
        status, first = self._post(
            {"tool": "delegate_to_orchestration",
             "params": {"question": "slow one"}})
        self.assertEqual(status, 200, first)
        status, second = self._post(
            {"tool": "delegate_to_orchestration",
             "params": {"question": "second one"}})
        self.assertEqual(status, 200, second)
        self.assertEqual(second["job_id"], first["job_id"])
        self.assertIn("already running", second["ack"])

    # -- chat ---------------------------------------------------------
    def test_chat_direct_answer_lifecycle(self):
        self._patch_delegate({"action": "answer", "route": "chat_simple",
                              "model": "claude-haiku-5-5"})
        status, data = self._post(
            {"tool": "chat", "params": {"message": "What is 2+2?"}})
        self.assertEqual(status, 200, data)
        self.assertIn("job_id", data)
        self.assertIn("ack", data)
        done = self._poll_until_done(data["job_id"])
        self.assertEqual(done["status"], "done")
        self.assertEqual(done["kind"], "answer")
        self.assertEqual(done["result"], "canned direct answer")
        self.assertNotIn("media", done)

    def test_chat_image_route_returns_media(self):
        import base64
        import media as media_mod
        self._patch_delegate({"action": "answer", "route": "image"})
        orig = media_mod.pollinations_generate_image
        media_mod.pollinations_generate_image = (
            lambda prompt: b"\xff\xd8fake-jpeg")
        self.addCleanup(lambda: setattr(
            media_mod, "pollinations_generate_image", orig))
        status, data = self._post(
            {"tool": "chat",
             "params": {"message": "paint me a cyber-otter"}})
        self.assertEqual(status, 200, data)
        done = self._poll_until_done(data["job_id"])
        self.assertEqual(done["kind"], "image")
        self.assertEqual(len(done["media"]), 1)
        item = done["media"][0]
        self.assertEqual(item["kind"], "image")
        self.assertTrue(item["data"].startswith(
            "data:image/jpeg;base64,"))
        self.assertEqual(base64.b64decode(
            item["data"].split(",", 1)[1]), b"\xff\xd8fake-jpeg")

    def test_chat_video_route_no_key_is_plain_language(self):
        import media as media_mod
        self._patch_delegate({"action": "answer", "route": "video"})
        orig_gen = media_mod.generate_video
        orig_err = media_mod.last_error
        media_mod.generate_video = lambda prompt: None
        media_mod.last_error = (
            "Video needs a free API key — sign up at "
            "platform.agnes-ai.com and create one")
        self.addCleanup(lambda: setattr(
            media_mod, "generate_video", orig_gen))
        self.addCleanup(lambda: setattr(
            media_mod, "last_error", orig_err))
        status, data = self._post(
            {"tool": "chat",
             "params": {"message": "make a video of a cyber-otter"}})
        self.assertEqual(status, 200, data)
        done = self._poll_until_done(data["job_id"])
        self.assertEqual(done["kind"], "failed")
        self.assertIn("Agnes", done["result"])
        self.assertIn("AGNES_API_KEY", done["result"])

    def test_chat_search_route_uses_live_results(self):
        seen = []
        self._patch_delegate({"action": "answer", "route": "chat_simple",
                              "model": "claude-haiku-5-5"}, seen=seen)
        status, data = self._post(
            {"tool": "chat", "params": {
                "message": "What's the weather in Marseille today?"}})
        self.assertEqual(status, 200, data)
        done = self._poll_until_done(data["job_id"])
        self.assertEqual(done["kind"], "answer")
        self.assertEqual(done["result"], "canned direct answer")
        self.assertEqual(len(seen), 1)
        self.assertIn("Live web search results", seen[0])
        self.assertIn("Marseille weather", seen[0])

    def test_chat_confirm_and_force_direct(self):
        self._patch_delegate(
            {"action": "confirm_fan_out", "route": "chat_hard",
             "reason": "could split",
             "confirm_question": "Shall I split this into parts?",
             "parts": [{"title": "a", "prompt": "p1",
                        "model": "claude-haiku-5-5"}]})
        status, data = self._post(
            {"tool": "chat", "params": {"message": "Big question",
                                        "confirmed": False}})
        done = self._poll_until_done(data["job_id"])
        self.assertEqual(done["kind"], "confirm")
        self.assertEqual(done["result"], "Shall I split this into parts?")
        # "No, just answer" skips orchestration and answers directly.
        status, data = self._post(
            {"tool": "chat", "params": {"message": "Big question",
                                        "confirmed": False,
                                        "force_direct": True}})
        self.assertEqual(status, 200, data)
        done = self._poll_until_done(data["job_id"])
        self.assertEqual(done["kind"], "answer")
        self.assertEqual(done["result"], "canned direct answer")

    def test_chat_empty_message_is_plain_language(self):
        status, data = self._post(
            {"tool": "chat", "params": {"message": "  "}})
        self.assertEqual(status, 200, data)
        self.assertIn("No message was given", data["result"])
        self.assertNotIn("job_id", data)

    def test_chat_busy_reuses_running_job(self):
        import orchestrator as orch_mod

        async def hanging(bot, text, context, subagents=None):
            import asyncio
            await asyncio.sleep(60)

        orig = orch_mod.orchestrate
        orch_mod.orchestrate = hanging
        self.addCleanup(lambda: setattr(orch_mod, "orchestrate", orig))
        status, first = self._post(
            {"tool": "chat", "params": {"message": "slow one"}})
        self.assertEqual(status, 200, first)
        status, second = self._post(
            {"tool": "chat", "params": {"message": "second one"}})
        self.assertEqual(status, 200, second)
        self.assertEqual(second["job_id"], first["job_id"])
        self.assertIn("already being worked on", second["ack"])

    def test_chat_cors_allows_both_origins(self):
        for origin in ("https://jarvis.benjob.me",
                       "https://preview.jarvis.benjob.me",
                       "https://jarvis-status-dusky.vercel.app"):
            conn = self._conn()
            conn.request("OPTIONS", "/api/convai-tool", None,
                         {"Origin": origin,
                          "Access-Control-Request-Method": "POST"})
            resp = conn.getresponse()
            resp.read()
            conn.close()
            self.assertEqual(resp.status, 204)
            self.assertEqual(
                resp.getheader("Access-Control-Allow-Origin"), origin)
        conn = self._conn()
        conn.request("OPTIONS", "/api/convai-tool", None,
                     {"Origin": "https://evil.example"})
        resp = conn.getresponse()
        resp.read()
        conn.close()
        self.assertEqual(resp.status, 204)
        self.assertIsNone(resp.getheader("Access-Control-Allow-Origin"))

    def test_job_poll_requires_token(self):
        self._patch_delegate({"action": "answer", "route": "chat_simple",
                              "model": "claude-haiku-5-5"})
        _, data = self._post(
            {"tool": "delegate_to_orchestration",
             "params": {"question": "q"}})
        status, body = self._get_job(data["job_id"], token=None)
        self.assertEqual(status, 401, body)

    def test_job_poll_wrong_token_404(self):
        self._patch_delegate({"action": "answer", "route": "chat_simple",
                              "model": "claude-haiku-5-5"})
        _, data = self._post(
            {"tool": "delegate_to_orchestration",
             "params": {"question": "q"}})
        status, body = self._get_job(data["job_id"], token=OTHER_TOKEN)
        self.assertEqual(status, 404, body)
        self.assertEqual(body["error"], "unknown-job")

    def test_job_poll_unknown_job_404(self):
        status, body = self._get_job("job-doesnotexist")
        self.assertEqual(status, 404, body)

    def test_job_poll_missing_job_param(self):
        conn = self._conn()
        conn.request("GET", "/api/convai-tool", None,
                     {"Authorization": f"Bearer {TOKEN}"})
        resp = conn.getresponse()
        data = json.loads(resp.read().decode("utf-8"))
        conn.close()
        self.assertEqual(resp.status, 400)
        self.assertEqual(data["error"], "missing-job")

    # -- per-user tokens (preview login) --------------------------------
    def _user_token(self, user_id="user-1"):
        raw = f"{user_id}:9999999999999.{'ab' * 32}".encode("utf-8")
        return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")

    def _user_with(self, text_ai, voice_ai, muse=True, role="user",
                   orchestration=True):
        perms = {"previewAccess": True,
                 "voiceAI": voice_ai, "textAI": text_ai,
                 "userManagement": False, "invite": False,
                 "manageRoles": False}
        if muse is not None:
            perms["museIntegration"] = muse
        if orchestration is not None:
            perms["orchestration"] = orchestration
        return {"id": "user-1", "email": "test@example.com",
                "role": role, "permissions": perms}

    def _patch_user_check(self, user):
        orig = api._check_user_token_remote
        api._check_user_token_remote = lambda token: user
        self.addCleanup(
            lambda: setattr(api, "_check_user_token_remote", orig))
        api._user_token_cache.clear()

    def test_user_token_shape_detection(self):
        self.assertTrue(api._looks_like_user_token(self._user_token()))
        self.assertFalse(api._looks_like_user_token(TOKEN))
        voice_raw = f"9999999999999.{'ab' * 32}".encode("utf-8")
        voice = base64.urlsafe_b64encode(voice_raw).decode(
            "ascii").rstrip("=")
        self.assertFalse(api._looks_like_user_token(voice))

    def test_address_name_resolution(self):
        # Display name wins; username/email are identifiers, not names.
        self.assertEqual(api._address_name("voice", None), "Ben")
        self.assertEqual(api._address_name(
            "user", {"role": "admin", "username": "benjamin.job"}),
            "Ben")
        self.assertEqual(api._address_name(
            "user", {"role": "user", "username": "testuser",
                     "displayName": "Alex"}), "Alex")
        self.assertEqual(api._address_name(
            "user", {"role": "user", "username": "testuser",
                     "addressName": "Alex"}), "Alex")
        self.assertEqual(api._address_name(
            "user", {"role": "user", "username": "testuser"}),
            "testuser")
        # Email-only: neutral, never the email local part.
        self.assertIsNone(api._address_name(
            "user", {"role": "user", "username": None,
                     "email": "someone@example.com"}))
        self.assertTrue(api._is_owner("voice", None))
        self.assertTrue(api._is_owner(
            "user", {"role": "admin", "username": "x"}))
        self.assertFalse(api._is_owner(
            "user", {"role": "user", "username": "testuser"}))

    def test_identity_note_distinguishes_owner(self):
        note = api._identity_note("Alex", False)
        self.assertIn("Alex", note)
        self.assertIn("NOT the person", note)
        self.assertIn("never call them Ben", note)
        neutral = api._identity_note(None, False)
        self.assertIn("neutrally", neutral)
        self.assertIn("no 'sir' assumption", neutral)
        owner = api._identity_note("Ben", True)
        self.assertIn("Ben, your owner", owner)
        self.assertIn("Alex", api._delegate_ack("Alex"))
        self.assertNotIn("tell Ben", api._delegate_ack("Alex"))
        self.assertIn("the user", api._delegate_busy(None))

    def test_user_auth_url_defaults_to_preview(self):
        # Regression: the default pointed at the main site, which has
        # no /api/user-auth (404), so every preview user token was
        # rejected as expired. User accounts live on preview only.
        if "CONVAI_TOOL_USER_AUTH_URL" in os.environ:
            self.skipTest("env override set")
        self.assertEqual(
            api.USER_AUTH_URL,
            "https://preview.jarvis.benjob.me/api/user-auth")

    def test_user_token_text_only_can_chat_but_not_voice_tools(self):
        self._patch_user_check(self._user_with(text_ai=True,
                                               voice_ai=False))
        self._patch_delegate({"action": "answer", "route": "chat_simple",
                              "model": "claude-haiku-5-5"})
        user_token = self._user_token()
        status, data = self._post(
            {"tool": "chat", "params": {"message": "hello"}},
            token=user_token)
        self.assertEqual(status, 200, data)
        self.assertIn("job_id", data)
        deadline = time.time() + 10
        while time.time() < deadline:
            status, done = self._get_job(data["job_id"],
                                         token=user_token)
            self.assertEqual(status, 200, done)
            if done["status"] == "done":
                break
            time.sleep(0.2)
        else:
            self.fail("chat job did not finish within 10s")
        self.assertEqual(done["result"], "canned direct answer")
        status, data = self._post(
            {"tool": "web_search", "params": {"query": "x"}},
            token=user_token)
        self.assertEqual(status, 403, data)
        self.assertEqual(data["error"], "voice-ai-not-allowed")
        status, data = self._post(
            {"tool": "delegate_to_orchestration",
             "params": {"question": "q"}},
            token=user_token)
        self.assertEqual(status, 403, data)
        self.assertEqual(data["error"], "voice-ai-not-allowed")

    def test_user_token_with_voice_ai_can_use_voice_tools(self):
        self._patch_user_check(self._user_with(text_ai=False,
                                               voice_ai=True))
        user_token = self._user_token()
        status, data = self._post(
            {"tool": "web_search", "params": {"query": "x"}},
            token=user_token)
        self.assertEqual(status, 200, data)
        status, data = self._post(
            {"tool": "chat", "params": {"message": "hello"}},
            token=user_token)
        self.assertEqual(status, 403, data)
        self.assertEqual(data["error"], "text-ai-not-allowed")

    def test_admin_role_bypasses_missing_permission_keys(self):
        admin = {"id": "a", "role": "admin", "permissions": {}}
        for tool in ("chat", "web_search", "delegate_to_orchestration"):
            allowed, _, _ = api._tool_allowed("user", admin, tool)
            self.assertTrue(allowed, tool)

    def test_user_token_check_failure_is_unauthorised(self):
        self._patch_user_check(None)
        status, data = self._post(
            {"tool": "web_search", "params": {"query": "x"}},
            token=self._user_token())
        self.assertEqual(status, 401, data)
        self.assertEqual(data["error"], "unauthorised")

    def test_user_token_poll_rechecks_permission(self):
        self._patch_user_check(self._user_with(text_ai=False,
                                               voice_ai=True))
        self._patch_delegate({"action": "answer", "route": "chat_simple",
                              "model": "claude-haiku-5-5"})
        user_token = self._user_token()
        _, data = self._post(
            {"tool": "delegate_to_orchestration",
             "params": {"question": "q"}},
            token=user_token)
        self.assertIn("job_id", data)
        # Role revoked after the job started: polling must now refuse.
        self._patch_user_check(self._user_with(text_ai=True,
                                               voice_ai=False))
        status, body = self._get_job(data["job_id"], token=user_token)
        self.assertEqual(status, 403, body)
        self.assertEqual(body["error"], "voice-ai-not-allowed")

    # -- orchestration + museIntegration matrix ---------------------
    def test_delegate_refused_without_orchestration(self):
        # Orchestration off refuses delegate whatever Muse says;
        # the client hint flags must not override the server check.
        for muse in (True, False):
            self._patch_user_check(self._user_with(
                text_ai=True, voice_ai=True, muse=muse,
                orchestration=False))
            status, data = self._post(
                {"tool": "delegate_to_orchestration",
                 "params": {"question": "q", "muse_integration": True,
                            "orchestration": True}},
                token=self._user_token())
            self.assertEqual(status, 403, data)
            self.assertEqual(data["error"],
                             "orchestration-not-allowed")
        # web_search stays available.
        status, data = self._post(
            {"tool": "web_search", "params": {"query": "x"}},
            token=self._user_token())
        self.assertEqual(status, 200, data)

    def test_delegate_refused_when_orchestration_key_missing(self):
        self._patch_user_check(self._user_with(
            text_ai=False, voice_ai=True, muse=True,
            orchestration=None))
        status, data = self._post(
            {"tool": "delegate_to_orchestration",
             "params": {"question": "q"}},
            token=self._user_token())
        self.assertEqual(status, 403, data)
        self.assertEqual(data["error"], "orchestration-not-allowed")

    def test_delegate_orchestration_on_muse_off_cloud_only(self):
        # Orchestration on + Muse off: delegate runs, but a
        # forward_to_muse decision never relays.
        self._patch_user_check(self._user_with(
            text_ai=True, voice_ai=True, muse=False,
            orchestration=True))
        self._patch_delegate({"action": "answer",
                              "route": "forward_to_muse"})
        relayed = []
        orig_relay = api._WebBot.relay_ben
        api._WebBot.relay_ben = (
            lambda self, *a, **k: relayed.append(a) or "m-test")
        self.addCleanup(
            lambda: setattr(api._WebBot, "relay_ben", orig_relay))
        status, data = self._post(
            {"tool": "delegate_to_orchestration",
             "params": {"question": "tell Muse hello"}},
            token=self._user_token())
        self.assertEqual(status, 200, data)
        done = self._poll_until_done(data["job_id"],
                                     token=self._user_token())
        self.assertEqual(relayed, [])
        self.assertIn("Muse integration is not enabled",
                      done["result"])
        self.assertIn("canned direct answer", done["result"])

    def test_delegate_both_on_relays_to_muse(self):
        self._patch_user_check(self._user_with(
            text_ai=True, voice_ai=True, muse=True,
            orchestration=True))
        self._patch_delegate({"action": "answer",
                              "route": "forward_to_muse"})
        relayed = []
        orig_relay = api._WebBot.relay_ben
        api._WebBot.relay_ben = (
            lambda self, *a, **k: relayed.append(a) or "m-test")
        self.addCleanup(
            lambda: setattr(api._WebBot, "relay_ben", orig_relay))
        status, data = self._post(
            {"tool": "delegate_to_orchestration",
             "params": {"question": "tell Muse hello"}},
            token=self._user_token())
        self.assertEqual(status, 200, data)
        done = self._poll_until_done(data["job_id"],
                                     token=self._user_token())
        self.assertEqual(len(relayed), 1)
        self.assertIn("passed that on to Muse", done["result"])

    def test_admin_delegate_allowed_without_permission_keys(self):
        self._patch_user_check(self._user_with(
            text_ai=True, voice_ai=True, muse=None, role="admin",
            orchestration=None))
        self._patch_delegate({"action": "answer",
                              "route": "chat_simple",
                              "model": "claude-haiku-5-5"})
        status, data = self._post(
            {"tool": "delegate_to_orchestration",
             "params": {"question": "q"}},
            token=self._user_token())
        self.assertEqual(status, 200, data)
        self.assertIn("job_id", data)

    def test_chat_orchestration_off_answers_direct(self):
        # Even a fan-out/forward decision is never reached: chat
        # answers direct from the cloud model, no relay.
        self._patch_user_check(self._user_with(
            text_ai=True, voice_ai=False, muse=True,
            orchestration=False))
        fake = self._patch_delegate(
            {"action": "fan_out", "route": "chat_hard",
             "parts": [{"title": "a", "prompt": "p1",
                        "model": "claude-haiku-5-5"}]})
        status, data = self._post(
            {"tool": "chat", "params": {"message": "Big question"}},
            token=self._user_token())
        self.assertEqual(status, 200, data)
        done = self._poll_until_done(data["job_id"],
                                     token=self._user_token())
        self.assertEqual(done["result"], "canned direct answer")
        self.assertFalse(fake.ran_fan_out)

    def test_chat_forward_to_muse_blocked_without_permission(self):
        # Chat still answers (cloud model) but never relays to Muse.
        self._patch_user_check(self._user_with(text_ai=True,
                                               voice_ai=False,
                                               muse=False))
        self._patch_delegate({"action": "answer",
                              "route": "forward_to_muse"})
        relayed = []
        orig_relay = api._WebBot.relay_ben
        api._WebBot.relay_ben = (
            lambda self, *a, **k: relayed.append(a) or "m-test")
        self.addCleanup(
            lambda: setattr(api._WebBot, "relay_ben", orig_relay))
        status, data = self._post(
            {"tool": "chat",
             "params": {"message": "tell Muse hello",
                        "muse_integration": True}},
            token=self._user_token())
        self.assertEqual(status, 200, data)
        deadline = time.time() + 10
        while time.time() < deadline:
            status, done = self._get_job(data["job_id"],
                                         token=self._user_token())
            self.assertEqual(status, 200, done)
            if done["status"] == "done":
                break
            time.sleep(0.2)
        else:
            self.fail("chat job did not finish within 10s")
        self.assertEqual(relayed, [])
        self.assertIn("Muse integration is not enabled",
                      done["result"])
        self.assertIn("canned direct answer", done["result"])

    def test_muse_allowed_helper(self):
        self.assertTrue(api._muse_allowed("voice", None))
        self.assertTrue(api._muse_allowed(
            "user", self._user_with(True, True, muse=True)))
        self.assertFalse(api._muse_allowed(
            "user", self._user_with(True, True, muse=False)))
        self.assertFalse(api._muse_allowed(
            "user", self._user_with(True, True, muse=None)))
        self.assertTrue(api._muse_allowed(
            "user", self._user_with(True, True, muse=None,
                                    role="admin")))
        self.assertFalse(api._muse_allowed(None, None))
        self.assertTrue(api._orchestration_allowed("voice", None))
        self.assertTrue(api._orchestration_allowed(
            "user", self._user_with(True, True, orchestration=True)))
        self.assertFalse(api._orchestration_allowed(
            "user", self._user_with(True, True,
                                    orchestration=False)))
        self.assertFalse(api._orchestration_allowed(
            "user", self._user_with(True, True,
                                    orchestration=None)))
        self.assertTrue(api._orchestration_allowed(
            "user", self._user_with(True, True, role="admin",
                                    orchestration=None)))

    # -- voice / text limits -------------------------------------------
    def _limited_user(self, voice_limits=None, text_limits=None,
                      role="user"):
        user = self._user_with(True, True, role=role)
        user["limits"] = {
            "voiceAI": voice_limits or {
                "maxMinutesPerDay": None,
                "maxMinutesPerSession": None, "expiresOn": None},
            "textAI": text_limits or {
                "maxMessagesPerDay": None, "expiresOn": None},
        }
        return user

    def test_text_daily_limit_counts_and_refuses(self):
        self._patch_delegate({"action": "answer", "route": "chat_simple",
                              "model": "claude-haiku-5-5"})
        user = self._limited_user(text_limits={
            "maxMessagesPerDay": 2, "expiresOn": None})
        self._patch_user_check(user)
        token = self._user_token()
        for i in range(2):
            status, data = self._post(
                {"tool": "chat", "params": {"message": f"hi {i}"}},
                token=token)
            self.assertEqual(status, 200, data)
            self._poll_until_done(data["job_id"], token=token)
        status, data = self._post(
            {"tool": "chat", "params": {"message": "one too many"}},
            token=token)
        self.assertEqual(status, 403, data)
        self.assertEqual(data["error"], "text-limit-reached")
        self.assertIn("2 chat messages per day", data["message"])
        self.assertIn("midnight", data["message"])

    def test_text_continuation_not_counted(self):
        user = self._limited_user(text_limits={
            "maxMessagesPerDay": 1, "expiresOn": None})
        ok, _, _ = api._check_and_count_text_message("user", user)
        self.assertTrue(ok)
        ok, _, err = api._check_and_count_text_message("user", user)
        self.assertFalse(ok)
        self.assertEqual(err, "text-limit-reached")

    def test_expired_permissions_refused(self):
        user = self._limited_user(
            voice_limits={"maxMinutesPerDay": None,
                          "maxMinutesPerSession": None,
                          "expiresOn": "2020-01-01"},
            text_limits={"maxMessagesPerDay": None,
                         "expiresOn": "2020-01-01"})
        self._patch_user_check(user)
        token = self._user_token()
        status, data = self._post(
            {"tool": "chat", "params": {"message": "hi"}}, token=token)
        self.assertEqual(status, 403, data)
        self.assertEqual(data["error"], "text-ai-expired")
        self.assertIn("2020-01-01", data["message"])
        status, data = self._post(
            {"tool": "voice_session_start", "params": {}}, token=token)
        self.assertEqual(status, 403, data)
        self.assertEqual(data["error"], "voice-ai-expired")

    def test_voice_session_caps_and_daily_refusal(self):
        user = self._limited_user(voice_limits={
            "maxMinutesPerDay": 10, "maxMinutesPerSession": 3,
            "expiresOn": None})
        self._patch_user_check(user)
        token = self._user_token()
        status, data = self._post(
            {"tool": "voice_session_start", "params": {}}, token=token)
        self.assertEqual(status, 200, data)
        self.assertEqual(data["max_seconds"], 180)
        session_id = data["session_id"]
        # Simulate 4 minutes elapsed: heartbeat ends the call and
        # finalises capped at 3 minutes.
        store = api._load_usage()
        store["sessions"][session_id]["started_ts"] -= 240
        api._save_usage(store)
        status, data = self._post(
            {"tool": "voice_session_heartbeat",
             "params": {"session_id": session_id}}, token=token)
        self.assertEqual(status, 200, data)
        self.assertTrue(data["should_end"])
        store = api._load_usage()
        used = store["days"][api._paris_today()]["user-1"]["voice_seconds"]
        self.assertEqual(used, 180)
        # Burn the rest of the day; next start is refused.
        store["days"][api._paris_today()]["user-1"]["voice_seconds"] = 600
        api._save_usage(store)
        status, data = self._post(
            {"tool": "voice_session_start", "params": {}}, token=token)
        self.assertEqual(status, 403, data)
        self.assertEqual(data["error"], "voice-limit-reached")
        self.assertIn("10 minutes of voice per day", data["message"])

    def test_voice_session_end_counts_elapsed(self):
        user = self._limited_user(voice_limits={
            "maxMinutesPerDay": 30, "maxMinutesPerSession": None,
            "expiresOn": None})
        self._patch_user_check(user)
        token = self._user_token()
        status, data = self._post(
            {"tool": "voice_session_start", "params": {}}, token=token)
        self.assertEqual(status, 200, data)
        self.assertEqual(data["max_seconds"], 1800)
        store = api._load_usage()
        store["sessions"][data["session_id"]]["started_ts"] -= 120
        store["sessions"][data["session_id"]]["last_seen_ts"] -= 0
        api._save_usage(store)
        status, data = self._post(
            {"tool": "voice_session_end",
             "params": {"session_id": data["session_id"]}}, token=token)
        self.assertEqual(status, 200, data)
        store = api._load_usage()
        used = store["days"][api._paris_today()]["user-1"]["voice_seconds"]
        self.assertGreaterEqual(used, 120)
        self.assertLess(used, 130)

    def test_admin_and_voice_token_unlimited(self):
        admin = self._limited_user(
            voice_limits={"maxMinutesPerDay": 1,
                          "maxMinutesPerSession": 1,
                          "expiresOn": "2020-01-01"},
            text_limits={"maxMessagesPerDay": 1,
                         "expiresOn": "2020-01-01"},
            role="admin")
        self.assertEqual(api._role_limits("user", admin, "voiceAI"), {})
        self.assertIsNone(api._permission_expired("user", admin, "textAI"))
        ok, _, _ = api._check_and_count_text_message("user", admin)
        self.assertTrue(ok)
        status, data = api._voice_session_start("voice", None)
        self.assertEqual(status, 200)
        self.assertIsNone(data["max_seconds"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
