"""Topics and facts from Wikipedia, so a script is written from a source and not from an AI's memory."""
from __future__ import annotations

import os
import random
import re
import time
from typing import Any, Callable

from runtime import AutomationError, log, request

AGENT = {"User-Agent": "AutoFlow-automation/1.0 (https://autoflow-marketplace.vercel.app; one article per video)"}
# Not for light videos made without a person checking first
SKIP = re.compile(r"\b(murder|killing|massacre|rape|suicide|genocide|shooting|bombing|execution|terroris|lynching|abuse|porn|holocaust|election)", re.I)


def _query(api: str, tries: int, params: dict[str, Any]) -> dict[str, Any]:
    """One answer. Wikimedia reports a busy server inside a normal answer, so that is tried again."""
    for attempt in range(tries):
        data = request("GET", api, params={"action": "query", "format": "json", "formatversion": 2, **params}, headers=AGENT, what="Wikipedia").json()
        if "error" not in data:
            return data
        log(f"Wikipedia is busy ({data['error'].get('code')}), try {attempt + 1} of {tries}")
        if attempt + 1 < tries:
            time.sleep(float(os.environ.get("AUTOMATION_BACKOFF", "5")) * (attempt + 1))
    raise AutomationError("Wikipedia is too busy now. Run the automation again later.")


def ask(api: str, tries: int = 6, **params: Any) -> list[dict[str, Any]]:
    """The pages of an answer."""
    return (_query(api, tries, params).get("query") or {}).get("pages") or []


def ask_list(api: str, **params: Any) -> list[dict[str, Any]]:
    return (_query(api, 6, params).get("query") or {}).get(params["list"]) or []


def ask_more(api: str, more: dict[str, Any], **params: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The pages, and what to send for the next part. That is empty after the last part."""
    data = _query(api, 6, {**params, **more})
    return (data.get("query") or {}).get("pages") or [], data.get("continue") or {}


def _ask(**params: Any) -> list[dict[str, Any]]:
    return ask(os.environ.get("WIKIPEDIA_API", "https://en.wikipedia.org/w/api.php"), **params)


def article(title: str) -> dict[str, str] | None:
    """The article's text, or None when it does not exist, is too short, or is about a living person."""
    pages = _ask(titles=title, redirects=1, prop="extracts|categories|info", inprop="url", explaintext=1, exsectionformat="plain", cllimit=500)
    page = pages[0] if pages else {}
    text = re.sub(r"\s*\n\s*", "\n", page.get("extract") or "").strip()
    groups = " ".join(c["title"] for c in page.get("categories") or [])
    if len(text) < 900 or "Living people" in groups or "isambiguation" in groups or SKIP.search(page["title"]) or page["title"].startswith("List of"):
        return None
    return {"title": page["title"], "url": page["fullurl"], "text": text[:3200].rsplit(". ", 1)[0] + "."}


def find(query: str) -> list[str]:
    """Titles for a search. 'morelike:Title' finds related articles."""
    return [p["title"] for p in sorted(_ask(generator="search", gsrsearch=query, gsrnamespace=0, gsrlimit=30, prop="info"), key=lambda p: p.get("index", 0))]


def linked(title: str) -> list[str]:
    """Longer articles that an article links to. Wikimedia's search is often too busy for shared computers such as GitHub's, and this needs no search."""
    pages = _ask(generator="links", titles=title, redirects=1, gplnamespace=0, gpllimit=200, prop="info")
    out = [p["title"] for p in pages if (p.get("length") or 0) > 12000 and not re.search(r"^\d|identifier|ISBN|Wayback|^List of", p["title"])]
    random.shuffle(out)
    return out


def _like(seeds: list[str], niche: str) -> list[str]:
    base = random.sample(seeds, min(3, len(seeds))) if seeds else [niche]
    try:
        found = [t for b in base for t in find(f"morelike:{b}" if seeds else b)]
    except AutomationError:
        found = []
    return found + [t for b in base for t in linked(b)[:15]]


def next_article(own: list[str], seeds: list[str], niche: str, seen: Callable[[str], bool]) -> tuple[dict[str, str], str] | None:
    """The owner's topics first, then known good ones, then articles like them. Returns the article and the topic it came from."""
    for topic in own:
        if seen(topic):
            continue
        if found := article(topic):
            return found, topic
        for title in find(topic)[:3]:
            if not seen(title) and (found := article(title)):
                return found, topic
    left = [s for s in seeds if not seen(s)]
    random.shuffle(left)
    for titles in (lambda: left[:8], lambda: _like(seeds, niche)):
        for title in [t for t in titles() if not seen(t) and not SKIP.search(t)][:12]:
            if (found := article(title)) and not seen(found["title"]):
                return found, title
    return None
