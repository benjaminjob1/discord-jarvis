#!/usr/bin/env python3
"""Tests for search.py (web search providers: Tavily, DDG, Brave).

Mocked throughout: no network. Stdlib unittest only (same convention
as the other suites). Run: .venv/bin/python test_search.py
"""
import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import search  # noqa: E402

TAVILY_PAYLOAD = {
    "query": "Green Hell VR co-op",
    "results": [
        {"title": "Green Hell VR co-op lands",
         "url": "https://store.steampowered.com/news/app/1782330",
         "content": "Four-player co-op arrives on Steam.",
         "score": 0.9},
        {"title": "VR Games Showcase",
         "url": "https://example.com/showcase",
         "content": "The show starts at 8pm.",
         "score": 0.8},
    ],
    "response_time": "1.2",
}

DDG_PAYLOAD = {
    "AbstractText": "Paris is the capital of France.",
    "AbstractURL": "https://en.wikipedia.org/wiki/Paris",
    "Heading": "Paris",
    "RelatedTopics": [],
}

BRAVE_HTML = (
    '<div><cite class="snippet-url">https://example.com/page</cite>'
    '<a class="search-snippet-title" title="Example Title">x</a>'
    '<div class="generic-snippet"><div>Some snippet text here.</div>'
    "</div></div>"
)


class FakeResponse:
    """Minimal urlopen response: context manager + read + status."""

    def __init__(self, body: bytes, status: int = 200):
        self._body = body
        self.status = status

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class TestTavilyProvider(unittest.TestCase):
    def setUp(self):
        # Every test controls TAVILY_API_KEY explicitly.
        self._env = mock.patch.dict(os.environ, {})
        self._env.start()
        os.environ.pop("TAVILY_API_KEY", None)

    def tearDown(self):
        self._env.stop()

    def test_tavily_first_when_key_set(self):
        os.environ["TAVILY_API_KEY"] = "tvly-test-key"
        with mock.patch.object(search, "_post_json",
                               return_value=TAVILY_PAYLOAD) as post, \
                mock.patch.object(search, "_fetch") as fetch:
            results = search.web_search("Green Hell VR co-op",
                                        max_results=3)
        post.assert_called_once()
        url, payload, headers = post.call_args.args
        self.assertEqual(url, search.TAVILY_SEARCH_URL)
        self.assertEqual(payload["query"], "Green Hell VR co-op")
        self.assertEqual(payload["search_depth"], "basic")
        self.assertEqual(payload["max_results"], 3)
        self.assertEqual(headers["Authorization"], "Bearer tvly-test-key")
        fetch.assert_not_called()  # DDG and Brave never tried
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["title"], "Green Hell VR co-op lands")
        self.assertEqual(results[0]["url"],
                         "https://store.steampowered.com/news/app/1782330")
        self.assertEqual(results[0]["snippet"],
                         "Four-player co-op arrives on Steam.")

    def test_tavily_error_falls_back_to_ddg(self):
        os.environ["TAVILY_API_KEY"] = "tvly-test-key"

        def fetch(url):
            if url.startswith(search.DDG_API_URL):
                return json.dumps(DDG_PAYLOAD).encode()
            raise AssertionError(f"unexpected fetch: {url}")

        with mock.patch.object(search, "_post_json",
                               return_value=None), \
                mock.patch.object(search, "_fetch", side_effect=fetch):
            results = search.web_search("Paris", max_results=3)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["title"], "Paris")
        self.assertIn("capital of France", results[0]["snippet"])

    def test_tavily_empty_results_fall_back_to_ddg(self):
        os.environ["TAVILY_API_KEY"] = "tvly-test-key"

        def fetch(url):
            if url.startswith(search.DDG_API_URL):
                return json.dumps(DDG_PAYLOAD).encode()
            raise AssertionError(f"unexpected fetch: {url}")

        with mock.patch.object(search, "_post_json",
                               return_value={"results": []}), \
                mock.patch.object(search, "_fetch", side_effect=fetch):
            results = search.web_search("Paris", max_results=3)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["title"], "Paris")

    def test_tavily_and_ddg_empty_fall_back_to_brave(self):
        os.environ["TAVILY_API_KEY"] = "tvly-test-key"
        calls = []

        def fetch(url):
            calls.append(url)
            if url.startswith(search.DDG_API_URL):
                return json.dumps({"AbstractText": "",
                                   "RelatedTopics": []}).encode()
            if url.startswith(search.BRAVE_SEARCH_URL):
                return BRAVE_HTML.encode()
            raise AssertionError(f"unexpected fetch: {url}")

        with mock.patch.object(search, "_post_json",
                               return_value={"results": []}), \
                mock.patch.object(search, "_fetch", side_effect=fetch):
            results = search.web_search("Example", max_results=3)
        # Chain order with the key: Tavily -> DDG -> Brave.
        self.assertTrue(calls[0].startswith(search.DDG_API_URL))
        self.assertTrue(calls[1].startswith(search.BRAVE_SEARCH_URL))
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["title"], "Example Title")
        self.assertEqual(results[0]["url"], "https://example.com/page")
        self.assertIn("Some snippet text", results[0]["snippet"])

    def test_missing_key_skips_tavily_and_keeps_old_order(self):
        calls = []

        def fetch(url):
            calls.append(url)
            if url.startswith(search.BRAVE_SEARCH_URL):
                return BRAVE_HTML.encode()
            raise AssertionError(f"unexpected fetch: {url}")

        with mock.patch.object(search, "_post_json") as post, \
                mock.patch.object(search, "_fetch", side_effect=fetch):
            results = search.web_search("Example", max_results=3)
        post.assert_not_called()  # Tavily never attempted
        # Without the key the order is exactly as before: Brave first.
        self.assertTrue(calls[0].startswith(search.BRAVE_SEARCH_URL))
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["title"], "Example Title")

    def test_missing_key_ddg_still_the_fallback(self):
        def fetch(url):
            if url.startswith(search.BRAVE_SEARCH_URL):
                return None  # Brave fails (429 block)
            if url.startswith(search.DDG_API_URL):
                return json.dumps(DDG_PAYLOAD).encode()
            raise AssertionError(f"unexpected fetch: {url}")

        with mock.patch.object(search, "_post_json") as post, \
                mock.patch.object(search, "_fetch", side_effect=fetch):
            results = search.web_search("Paris", max_results=3)
        post.assert_not_called()
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["title"], "Paris")

    def test_parse_tavily_truncates_and_skips_bad_rows(self):
        payload = {"results": [
            {"title": "Good", "url": "https://example.com/a",
             "content": "x" * 500},
            {"title": "", "url": "https://example.com/b",
             "content": "no title"},
            {"title": "No URL", "url": "", "content": "no url"},
            "not a dict",
            {"title": "Second", "url": "https://example.com/c",
             "content": "ok"},
        ]}
        results = search._parse_tavily(payload, max_results=5)
        self.assertEqual([r["title"] for r in results], ["Good", "Second"])
        self.assertEqual(len(results[0]["snippet"]), 300)

    def test_parse_tavily_respects_max_results(self):
        payload = {"results": [
            {"title": f"T{i}", "url": f"https://example.com/{i}",
             "content": "c"} for i in range(5)]}
        self.assertEqual(len(search._parse_tavily(payload, 3)), 3)

    def test_post_json_posts_bearer_and_body(self):
        seen = {}

        def fake_urlopen(req, timeout=None):
            seen["method"] = req.get_method()
            seen["auth"] = req.get_header("Authorization")
            seen["content_type"] = req.get_header("Content-type")
            seen["data"] = json.loads(req.data.decode())
            return FakeResponse(json.dumps({"results": []}).encode())

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            out = search._post_json(
                search.TAVILY_SEARCH_URL,
                {"query": "q", "search_depth": "basic", "max_results": 3},
                {"Authorization": "Bearer tvly-test-key"})
        self.assertEqual(out, {"results": []})
        self.assertEqual(seen["method"], "POST")
        self.assertEqual(seen["auth"], "Bearer tvly-test-key")
        self.assertEqual(seen["content_type"], "application/json")
        self.assertEqual(seen["data"]["query"], "q")
        self.assertEqual(seen["data"]["search_depth"], "basic")

    def test_post_json_http_error_returns_none(self):
        import urllib.error
        err = urllib.error.HTTPError(
            "https://api.tavily.com/search", 401, "Unauthorized", {}, None)
        with mock.patch("urllib.request.urlopen", side_effect=err):
            out = search._post_json(
                search.TAVILY_SEARCH_URL, {"query": "q"},
                {"Authorization": "Bearer bad-key"})
        self.assertIsNone(out)

    def test_web_search_empty_query(self):
        with mock.patch.object(search, "_post_json") as post, \
                mock.patch.object(search, "_fetch") as fetch:
            self.assertEqual(search.web_search(""), [])
            self.assertEqual(search.web_search("   "), [])
        post.assert_not_called()
        fetch.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
