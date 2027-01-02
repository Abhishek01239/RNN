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
from wiki import AGENT, ask, ask_list, ask_more

FREE = re.compile(r"^(cc0|public domain|pd\b|cc[ -]by[ -]\d)", re.I)
# Drawings and signs look poor in a video, and some photos do not belong in one
SKIP = re.compile(r"\b(map|diagram|chart|graph|logo|icon|flag|coat of arms|seal of|signature|poster|book|page|plate|screenshot|stamp|text|document|scan|nude|nudity|naked|topless|erotic|sex|sexual|genital\w*|penis|vulva|vagina|breasts?|porn\w*|corpse|dead body|gore|autopsy|swastika|nazi)(?:s|es)?\b", re.I)


INFO = {"prop": "imageinfo", "iiprop": "url|size|mime|extmetadata", "iiurlwidth": 1920, "iiextmetadatafilter": "LicenseShortName|Artist|Restrictions|Categories"}


def _api() -> str:
    return os.environ.get("COMMONS_API", "https://commons.wikimedia.org/w/api.php")


def _free(pages: list[dict[str, Any]], about: dict[str, str] | None = None) -> list[dict[str, str]]:
    """The pages that are large, free photos. `about` adds what a photo shows."""
    out = []
    for p in pages:
        info = (p.get("imageinfo") or [{}])[0]
        meta = {k: html.unescape(re.sub(r"<[^>]+>", "", str(v.get("value") or ""))).strip() for k, v in (info.get("extmetadata") or {}).items()}
        licence, width, height = meta.get("LicenseShortName", ""), info.get("width") or 0, info.get("height") or 0
        if info.get("mime") not in ("image/jpeg", "image/png", "image/webp") or min(width, height) < 900 or not 0.45 <= width / height <= 2.3:
            continue
        name = re.sub(r"[_|-]", " ", p["title"].split(":", 1)[-1].rsplit(".", 1)[0])
        if not FREE.match(licence) or meta.get("Restrictions") or SKIP.search(f"{name} {re.sub(r'[_|-]', ' ', meta.get('Categories', ''))}"):
            continue
        out.append({"id": p["title"], "link": info.get("thumburl") or info["url"], "by": " ".join(meta.get("Artist", "").split())[:60] or "Unknown", "licence": licence, "page": info.get("descriptionurl") or "", "about": f"{name} {(about or {}).get(name, '')}"})
    return out


def _nasa(words: str) -> list[dict[str, str]]:
    """NASA's own photos, which are in the public domain."""
    items = request("GET", os.environ.get("NASA_API", "https://images-api.nasa.gov") + "/search", params={"q": words, "media_type": "image", "page_size": 40}, headers=AGENT, what="NASA images").json()["collection"]["items"]
    out = []
    for item in items:
        data, files = item["data"][0], [f for f in item.get("links") or [] if f.get("render") == "image" and min(f.get("width") or 0, f.get("height") or 0) >= 900]
        if files and not re.search(r"©|copyright|courtesy", str(data.get("description")), re.I) and not SKIP.search(str(data.get("title"))):
            best = min(files, key=lambda f: abs(f["height"] - 1920))
            out.append({"id": f"nasa:{data['nasa_id']}", "link": best["href"], "by": "NASA", "licence": "Public domain", "page": f"https://images.nasa.gov/details/{data['nasa_id']}", "about": str(data.get("title"))})
    return out


def _stems(text: str) -> set[str]:
    return {w[:6] for w in re.findall(r"[a-z]{4,}", text.lower())}


class Photos:
    """The photos for one video. They come from the article, from its category, and from the articles it links to.

    None of this needs Wikimedia's search, which is often too busy for shared computers such as GitHub's.
    """

    def __init__(self, source: dict[str, str], niche: str, used: list[str]) -> None:
        self.used, self.now, self.last = set(used), [], ""
        title, own = source["title"], {}
        wiki = os.environ.get("WIKIPEDIA_API", "https://en.wikipedia.org/w/api.php")

        def add(where: dict, photos: list[dict[str, str]]) -> None:
            for p in photos:
                where.setdefault(p["id"], p)
        add(own, _free(ask(wiki, generator="images", titles=title, redirects=1, gimlimit=50, **INFO)))
        for name in dict.fromkeys((title, re.sub(r" \(.*?\)", "", title), title + "s")):
            add(own, self._category(f"Category:{name[0].upper()}{name[1:]}"))
        near: dict[str, dict[str, str]] = {}
        add(near, self._links(wiki, title, source["text"]))
        if len(own) + len(near) < 12 and niche == "space":
            add(own, _nasa(re.sub(r" \(.*?\)", "", title)))
        if len(own) + len(near) < 8:
            try:  # only now, and only once
                add(own, _free(ask(_api(), 1, generator="search", gsrsearch=f"{title} filetype:bitmap haslicense:unrestricted|attribution", gsrnamespace=6, gsrlimit=30, **INFO)))
            except AutomationError:
                pass
        self.own, self.near = list(own.values()), [p for p in near.values() if p["id"] not in own]
        log(f"Found {len(self.own)} free photos of the topic and {len(self.near)} of related things")

    def _category(self, name: str) -> list[dict[str, str]]:
        files = lambda c, n: _free(ask(_api(), generator="categorymembers", gcmtitle=c, gcmtype="file", gcmlimit=n, **INFO))
        out = files(name, 100)
        if len(out) < 10:
            inside = ask_list(_api(), list="categorymembers", cmtitle=name, cmtype="subcat", cmlimit=30)
            for c in [c["title"] for c in inside if not SKIP.search(c["title"])][:5]:
                out += files(c, 30)
        return out

    def _links(self, wiki: str, title: str, text: str) -> list[dict[str, str]]:
        """The main photo of each linked article that the text itself mentions."""
        names, more, low = {}, {}, text.lower()
        for _ in range(6):
            pages, more = ask_more(wiki, more, generator="links", titles=title, redirects=1, gplnamespace=0, gpllimit=50, prop="pageimages", piprop="name", pilicense="free", pilimit=50)
            for p in pages:
                short = re.sub(r" \(.*?\)", "", p["title"])
                if p.get("pageimage") and short.lower() in low:
                    names[re.sub(r"[_|-]", " ", p["pageimage"].rsplit(".", 1)[0])] = (p["pageimage"], short)
            if not more:
                break
        about, files = {k: v[1] for k, v in names.items()}, [f"File:{v[0]}" for v in names.values()]
        return [p for i in range(0, len(files), 50) for p in _free(ask(_api(), titles="|".join(files[i:i + 50]), **INFO), about)]

    def enough(self, lines: int) -> bool:
        return len(self.own) + len(self.near) >= max(5, lines // 2)

    def pick(self, line: int, words: str) -> dict[str, str]:
        """The photo that fits the line best. New photos win over ones that were shown before."""
        want, ids = _stems(words), {p["id"] for p in self.own}

        def score(p: dict[str, str]) -> float:
            return 2 * len(want & _stems(p["about"])) + (1.5 if p["id"] in ids and line % 2 == 0 else 0) - (4 if p["id"] in self.used else 0) - 9 * self.now.count(p["id"]) - (50 if p["id"] == self.last else 0)
        best = max(self.own + self.near, key=score)
        self.now.append(best["id"])
        self.last = best["id"]
        return best


def save(photo: dict[str, str], path: Path) -> Path:
    res = request("GET", photo["link"], headers=AGENT, timeout=120, what="Wikimedia Commons")
    path.write_bytes(res.content)
    time.sleep(0.3 if os.environ.get("AUTOMATION_BACKOFF") != "0" else 0)  # one at a time, as Wikimedia asks
    return path


def credits(photos: list[dict[str, str]]) -> str:
    log(f"{len(photos)} photos in the video")
    return "Photos, cropped:\n" + "\n".join(f"{p['by']}, {p['licence']}: {p['page']}" for p in {p["id"]: p for p in photos}.values())
