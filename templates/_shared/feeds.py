"""Read RSS and Atom feeds. defusedxml blocks malicious XML."""
from __future__ import annotations

import html
import re
from typing import Any
from xml.etree.ElementTree import Element, ParseError

from defusedxml import DefusedXmlException
from defusedxml.ElementTree import fromstring

from runtime import AutomationError, request

ATOM = "{http://www.w3.org/2005/Atom}"


def _text(node: Element, *names: str) -> str:
    for name in names:
        found = node.find(name)
        if found is not None and "".join(found.itertext()).strip():
            text = re.sub(r"<[^>]+>", " ", html.unescape("".join(found.itertext())))
            return " ".join(text.split())
    return ""


def read_feed(url: str, params: dict[str, Any] | None = None) -> list[dict[str, str]]:
    """Return items, newest first as published, each with id, title, link, text and source."""
    res = request("GET", url, params=params, headers={"User-Agent": "Mozilla/5.0 (feed reader)"})
    try:
        root = fromstring(res.content)
    except (ParseError, DefusedXmlException) as exc:
        raise AutomationError(f"{url} is not a valid RSS or Atom feed") from exc
    channel = root.find("channel")
    source = _text(root if channel is None else channel, "title", ATOM + "title")
    items = []
    for node in [*root.iter("item"), *root.iter(ATOM + "entry")]:
        links = node.findall(ATOM + "link")
        link = _text(node, "link") or next((x.get("href", "") for x in links if x.get("rel", "alternate") == "alternate"), "")
        if link and not link.startswith(("http://", "https://")):
            link = ""
        title = _text(node, "title", ATOM + "title") or link
        items.append({"id": _text(node, "guid", ATOM + "id") or link or title, "title": title, "link": link,
                      "text": _text(node, "description", ATOM + "summary", ATOM + "content"), "source": source})
    return items
