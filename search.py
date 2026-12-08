#!/usr/bin/env python3
"""Web search for the OtherBot / Jarvis bots.

The bots have no web search, and Gemini search grounding is blocked on
the free Gemini key (verified 4 Dec 2026). This module fills the gap:

- Primary (when TAVILY_API_KEY is set): Tavily Search
  (POST https://api.tavily.com/search, Bearer key, search_depth
  "basic" = 1 credit, max_results passed through). Tavily Researcher
  is genuinely free — 1,000 searches/month, no card (verified 8 Dec
  2026; Brave's old free plan ended Feb 2026 and now needs a card for
  $5/month credit, so Tavily replaces it as the keyed provider). The
  key comes from env TAVILY_API_KEY (tokens.env on the VM, picked up
  on a service restart). Live state 8 Dec 2026: the key is not set
  yet, so Tavily is skipped silently until Ben adds it.
- Fallback: DuckDuckGo's instant-answer API
  (https://api.duckduckgo.com/?q=...&format=json) — also no key, but
  it only returns Wikipedia-style abstracts, so it is weak for news.
  DuckDuckGo's HTML endpoints were tried too and only returned the
  DDG homepage from this network, so they are not used. Live state
  8 Dec 2026: the HTML endpoints now serve a bot-challenge page from
  the VM IP, and the API returns 200 with an empty abstract for news
  queries — so the fallback is alive but rarely useful for news.
  Kept as the fallback at Ben's explicit request (8 Dec 2026).
- Last resort: Brave Search's public HTML results page
  (https://search.brave.com/search?q=...), plain GET, no key. Parsed
  with stdlib regex only — titles from the search-snippet-title divs,
  URLs from the snippet-url cites, snippets from the generic-snippet
  blocks. Svelte class hashes drift, so matching anchors on the stable
  substrings "search-snippet-title", "snippet-url" and
  "generic-snippet". Verified live 4 Dec 2026: real results for a
  current-events query (Green Hell VR co-op date) with titles, URLs
  and snippets. Live state 8 Dec 2026: Brave returns HTTP 429 from
  the VM's IP on every request (plain and Chrome UAs, and after a
  30 s wait — a persistent IP block, not a burst limit). _fetch
  retries a 429 once after 5 s; when the block lifts, Brave works
  again with no code change.

Provider order: with the Tavily key set, Tavily -> DDG -> Brave.
Without the key, Tavily is skipped silently and the order is exactly
as before (Brave -> DDG).

Bing HTML was probed 8 Dec 2026 as a third option and rejected:
reachable (200) but it serves wrong results from this IP (a
"Green Hell VR" query returns pages about the colour green), so
it would answer confidently with the wrong facts. Mojeek and
Ecosia return 403 from the VM IP; Google HTML returns 200 with no
usable results.

Every function never raises: on any failure it logs and returns an
empty result, so the caller falls back to the normal direct-LLM reply
or the inbox relay. Stdlib only, same pattern as gemini.py / media.py.
"""

from __future__ import annotations

import html
import json
import logging
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request

log = logging.getLogger("search")

BRAVE_SEARCH_URL = "https://search.brave.com/search"
DDG_API_URL = "https://api.duckduckgo.com/"
TAVILY_SEARCH_URL = "https://api.tavily.com/search"
TAVILY_ENV_VAR = "TAVILY_API_KEY"
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"
TIMEOUT_SECONDS = 20
MAX_RESULTS = 5

# Plain-English phrases that mean "search the web for this".
SEARCH_PHRASES = (
    "search for",
    "search the web for",
    "search up",
    "look up",
    "google ",
)

# Words that mark a question as time-sensitive — worth a live search
# rather than Gemini's training knowledge. Kept tight on purpose so
# ordinary questions still go straight to Gemini.
TIME_MARKERS = (
    "latest", "news", "today", "right now", "current", "price of",
    "release date", "when is", "when will", "who won", "score",
    "weather", "how much is", "how much does",
)


def _clean_text(raw: str) -> str:
    """Strip HTML comments/tags from a snippet fragment and unescape."""
    text = re.sub(r"<!--.*?-->", "", raw, flags=re.S)
    text = re.sub(r"<[^>]+>", "", text)
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def _clean_cite(raw: str) -> str:
    """Turn a Brave snippet-url cite into a full URL.

    Cites look like "https://store.steampowered.com › news › app › 1782330"
    or "vrdb.app/steamvr/games&apps/greenhellvr" — breadcrumb separators
    become slashes, and a missing scheme gets https://.
    """
    url = _clean_text(raw).replace(" › ", "/").replace(" ", "")
    if url and not url.startswith("http"):
        url = "https://" + url
    return url


def _parse_brave(page: str, max_results: int) -> list[dict]:
    """Parse Brave Search HTML into [{title, url, snippet}]."""
    results: list[dict] = []
    for match in re.finditer(r'search-snippet-title[^>]*title="([^"]+)"', page):
        title = html.unescape(match.group(1)).strip()
        # Nearest cite before this title (within the same result block).
        window = page[max(0, match.start() - 3000):match.start()]
        cites = re.findall(r'<cite class="snippet-url[^"]*">(.*?)</cite>', window, flags=re.S)
        url = _clean_cite(cites[-1]) if cites else ""
        # Snippet text just after the title.
        snippet = ""
        seg = page[match.end():match.end() + 3000]
        sm = re.search(r'generic-snippet[^>]*><div[^>]*>(.*?)</div>', seg, flags=re.S)
        if sm:
            snippet = _clean_text(sm.group(1))[:300]
        if title and url:
            results.append({"title": title, "url": url, "snippet": snippet})
        if len(results) >= max_results:
            break
    return results


def _parse_ddg(payload: dict, max_results: int) -> list[dict]:
    """Parse a DuckDuckGo instant-answer payload into results."""
    results: list[dict] = []
    abstract = str(payload.get("AbstractText") or payload.get("Abstract") or "").strip()
    if abstract:
        results.append({
            "title": str(payload.get("Heading") or "DuckDuckGo"),
            "url": str(payload.get("AbstractURL") or ""),
            "snippet": abstract[:300],
        })
    for topic in payload.get("RelatedTopics") or []:
        if not isinstance(topic, dict):
            continue
        text = str(topic.get("Text") or "").strip()
        url = str(topic.get("FirstURL") or "")
        if text and url:
            results.append({"title": text.split(" - ")[0][:100],
                            "url": url, "snippet": text[:300]})
        if len(results) >= max_results:
            break
    return results[:max_results]


def _parse_tavily(payload: dict, max_results: int) -> list[dict]:
    """Parse a Tavily /search payload into [{title, url, snippet}].
    Response shape (Tavily docs): {"results": [{"title", "url",
    "content", "score", ...}]}. The content field is the snippet."""
    results: list[dict] = []
    for item in payload.get("results") or []:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "").strip()
        url = str(item.get("url") or "").strip()
        content = str(item.get("content") or "").strip()
        if title and url:
            results.append({"title": title, "url": url,
                            "snippet": content[:300]})
        if len(results) >= max_results:
            break
    return results


def _post_json(url: str, payload: dict, headers: dict) -> dict | None:
    """POST a JSON body, parse the JSON response, or None on any
    failure. No 429 retry: a Tavily 429 means quota/rate-limit, and
    the caller falls through to the next provider instead. Never
    raises."""
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, method="POST",
        headers={"Content-Type": "application/json",
                 "User-Agent": USER_AGENT, **headers})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_SECONDS) as resp:
            if resp.status != 200:
                log.warning("Search POST %s -> HTTP %s", url[:80], resp.status)
                return None
            return json.loads(resp.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as exc:
        log.warning("Search POST failed (%s): HTTP %s", url[:80], exc.code)
        return None
    except Exception as exc:  # noqa: BLE001 - never raise
        log.warning("Search POST failed (%s): %s", url[:80], exc)
        return None


def _tavily_search(query: str, max_results: int) -> list[dict]:
    """Tavily search — first provider when TAVILY_API_KEY is set.
    Basic depth (1 credit), max_results passed through. Returns []
    when the key is absent, the call fails, or no results come back —
    the caller falls through to the next provider. Never raises."""
    key = os.environ.get(TAVILY_ENV_VAR, "").strip()
    if not key:
        return []
    payload = _post_json(
        TAVILY_SEARCH_URL,
        {"query": query, "search_depth": "basic",
         "max_results": max_results, "topic": "general"},
        {"Authorization": f"Bearer {key}"})
    if not payload:
        return []
    try:
        results = _parse_tavily(payload, max_results)
    except Exception as exc:  # noqa: BLE001 - never raise
        log.warning("Tavily parse failed: %s", exc)
        return []
    if results:
        log.info("Search ok (Tavily): %r -> %d results",
                 query[:60], len(results))
    return results


def _fetch(url: str, _retry_429: bool = True) -> bytes | None:
    """GET a URL, or None on any failure. A 429 is retried once after
    5 s (Brave rate-limits in bursts; a persistent IP block still
    fails, and the caller falls through to the next provider)."""
    req = urllib.request.Request(url, method="GET",
                                 headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_SECONDS) as resp:
            if resp.status != 200:
                log.warning("Search %s -> HTTP %s", url[:80], resp.status)
                return None
            return resp.read()
    except urllib.error.HTTPError as exc:
        if exc.code == 429 and _retry_429:
            log.warning("Search %s -> HTTP 429, one retry after 5 s",
                        url[:80])
            time.sleep(5)
            return _fetch(url, _retry_429=False)
        log.warning("Search fetch failed (%s): HTTP %s", url[:80], exc.code)
        return None
    except Exception as exc:  # noqa: BLE001 - never raise
        log.warning("Search fetch failed (%s): %s", url[:80], exc)
        return None


def _search_brave(query: str, max_results: int) -> list[dict]:
    """One Brave HTML attempt. Returns [] on any failure or no
    results — the caller moves to the next provider."""
    raw = _fetch(BRAVE_SEARCH_URL + "?" + urllib.parse.urlencode({"q": query}))
    if not raw:
        return []
    try:
        results = _parse_brave(raw.decode("utf-8", "replace"), max_results)
    except Exception as exc:  # noqa: BLE001 - never raise
        log.warning("Brave parse failed: %s", exc)
        return []
    if results:
        log.info("Search ok (Brave): %r -> %d results", query[:60], len(results))
    return results


def _search_ddg(query: str, max_results: int) -> list[dict]:
    """One DuckDuckGo instant-answer attempt. Returns [] on any
    failure or no results — the caller moves to the next provider."""
    raw = _fetch(DDG_API_URL + "?" + urllib.parse.urlencode(
        {"q": query, "format": "json", "no_html": "1", "skip_disambig": "1"}))
    if not raw:
        return []
    try:
        results = _parse_ddg(json.loads(raw.decode("utf-8", "replace")), max_results)
    except Exception as exc:  # noqa: BLE001 - never raise
        log.warning("DDG parse failed: %s", exc)
        return []
    if results:
        log.info("Search ok (DDG fallback): %r -> %d results", query[:60], len(results))
    return results


def web_search(query: str, max_results: int = MAX_RESULTS) -> list[dict]:
    """Live web search. Returns [{title, url, snippet}], or [].

    With TAVILY_API_KEY set: Tavily first, DuckDuckGo second, Brave
    HTML last. Without the key: Tavily is skipped silently and the
    order is exactly as before (Brave first, DDG second). Never
    raises.
    """
    if not query or not query.strip():
        return []
    query = query.strip()
    if os.environ.get(TAVILY_ENV_VAR, "").strip():
        for provider in (_tavily_search, _search_ddg, _search_brave):
            results = provider(query, max_results)
            if results:
                return results
    else:
        for provider in (_search_brave, _search_ddg):
            results = provider(query, max_results)
            if results:
                return results
    log.warning("Search found nothing for %r", query[:60])
    return []


def search_intent(text: str) -> str | None:
    """Return the search query if Ben's text asks for a web search, else None.

    Triggers: /search <query>, "search for ...", "look up ...", "google ...",
    or a question carrying a time-sensitive marker (latest, news, today,
    release date, price, ...). Returns "" for a bare /search with no query
    so the caller can ask what to search for.
    """
    if not text:
        return None
    stripped = text.strip()
    low = stripped.lower()
    if low.startswith("/search"):
        return stripped[len("/search"):].strip()
    for phrase in SEARCH_PHRASES:
        idx = low.find(phrase)
        if idx >= 0:
            return stripped[idx + len(phrase):].strip()
    question = low.endswith("?") or low.startswith(
        ("what", "when", "who", "how", "why", "is ", "are ", "can ", "does ", "did ", "will "))
    if question and any(marker in low for marker in TIME_MARKERS):
        return stripped
    return None


def format_search_context(query: str, results: list[dict]) -> str:
    """Build the context block fed to Gemini so it answers from live results."""
    lines = [f'Live web search results for "{query}" (fetched just now):']
    for i, item in enumerate(results, 1):
        snippet = f" — {item['snippet']}" if item.get("snippet") else ""
        lines.append(f"{i}. {item['title']}{snippet} ({item['url']})")
    lines.append(
        "Answer Ben's question using these results. If something is not "
        "covered by them, say so plainly instead of guessing.")
    return "\n".join(lines)


def format_sources(results: list[dict]) -> str:
    """Short source list to append to a reply."""
    lines = ["Sources:"]
    for item in results:
        lines.append(f"- {item['title']}: {item['url']}")
    return "\n".join(lines)
