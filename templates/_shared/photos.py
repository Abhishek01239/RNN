"""Free photos from Wikimedia Commons, the library behind Wikipedia. No key.

Only photos that anyone may use and change, also to earn money: public domain, CC0 and CC BY. The photographer is always credited.
"""
from __future__ import annotations

import html
import os
import re
import time
from pathlib import Path
from typing import Any

from runtime import AutomationError, log, request
from wiki import AGENT, ask

FREE = re.compile(r"^(cc0|public domain|pd\b|cc[ -]by[ -]\d)", re.I)
# Drawings and signs look poor in a video, and some photos do not belong in one
SKIP = re.compile(r"\b(map|diagram|chart|graph|logo|icon|flag|coat of arms|seal of|signature|poster|book|page|plate|screenshot|stamp|text|document|scan|nude|nudity|naked|topless|erotic|sex|sexual|genital\w*|penis|vulva|vagina|breasts?|porn\w*|corpse|dead body|gore|autopsy|swastika|nazi)\b", re.I)


def search(words: str) -> list[dict[str, str]]:
    """Large free photos for these words, the best match first."""
    words = re.sub(r"[^\w' ]", " ", words).strip()
    if not words:
        return []
    pages = ask(os.environ.get("COMMONS_API", "https://commons.wikimedia.org/w/api.php"), generator="search", gsrsearch=f"{words} filetype:bitmap haslicense:unrestricted|attribution filew:>1000 fileh:>1000", gsrnamespace=6, gsrlimit=40,
                prop="imageinfo", iiprop="url|size|mime|extmetadata", iiurlwidth=1920, iiextmetadatafilter="LicenseShortName|Artist|Restrictions|Categories")
    out = []
    for p in sorted(pages, key=lambda p: p.get("index", 0)):
        info = (p.get("imageinfo") or [{}])[0]
        meta = {k: html.unescape(re.sub(r"<[^>]+>", "", str(v.get("value") or ""))).strip() for k, v in (info.get("extmetadata") or {}).items()}
        licence, width, height = meta.get("LicenseShortName", ""), info.get("width") or 0, info.get("height") or 0
        if info.get("mime") not in ("image/jpeg", "image/png", "image/webp") or min(width, height) < 1000 or not 0.45 <= width / height <= 2.3:
            continue
        if not FREE.match(licence) or meta.get("Restrictions") or SKIP.search(re.sub(r"[_|-]", " ", f"{p['title']} {meta.get('Categories', '')}")):
            continue
        out.append({"id": str(p["pageid"]), "link": info.get("thumburl") or info["url"], "by": " ".join(meta.get("Artist", "").split())[:60] or "Unknown", "licence": licence, "page": f"https://commons.wikimedia.org/?curid={p['pageid']}"})
    return out


class Photos:
    """Chooses photos for one video: of its subject, and of what each line talks about."""

    def __init__(self, subject: str, niche: str, used: list[str]) -> None:
        self.found: dict[str, list[dict[str, str]]] = {}
        self.subject, self.niche, self.used, self.now = re.sub(r"\(.*?\)", "", subject).strip(), niche, used, set()

    def _from(self, words: str, again: bool = False) -> dict[str, str] | None:
        if words not in self.found:
            self.found[words] = search(words)
        return next((p for p in self.found[words] if p["id"] not in self.now and (again or p["id"] not in self.used)), None)

    def pick(self, line: int, words: str) -> dict[str, str]:
        mine, its = [self.subject], [words, f"{self.subject} {words}"]
        order = [*(mine + its if line % 2 == 0 else its + mine), *words.split()[-1:], self.niche]  # the subject and the line take turns
        for again in (False, True):
            for query in order:
                if query and (photo := self._from(query, again)):
                    self.now.add(photo["id"])
                    return photo
        raise AutomationError("No free photos were found for this topic.")


def save(photo: dict[str, str], path: Path) -> Path:
    res = request("GET", photo["link"], headers=AGENT, timeout=120, what="Wikimedia Commons")
    path.write_bytes(res.content)
    time.sleep(0.3 if os.environ.get("AUTOMATION_BACKOFF") != "0" else 0)  # one at a time, as Wikimedia asks
    return path


def credits(photos: list[dict[str, str]]) -> str:
    log(f"{len(photos)} photos from Wikimedia Commons")
    return "Photos from Wikimedia Commons, cropped:\n" + "\n".join(f"{p['by']}, {p['licence']}: {p['page']}" for p in {p["id"]: p for p in photos}.values())
