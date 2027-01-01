"""Free stock videos from Pexels. The site lends its own search to deployed automations, so their owners need no key."""
from __future__ import annotations

import os
import random
from typing import Any

from runtime import AutomationError, config, log, request, run_identity, secret


def search(query: str) -> list[dict[str, Any]]:
    if config().get("use_login"):
        site, signed = run_identity()
        res = request("GET", f"{site}/api/stock", params={"query": query}, headers={"Authorization": f"Bearer {signed}"}, ok=(401, 403, 503), what="The stock video search")
        if not res.ok:
            raise AutomationError(str(res.json().get("error", "The stock video search failed")))
    else:
        root = os.environ.get("PEXELS_API", "https://api.pexels.com")
        res = request("GET", f"{root}/v1/videos/search", params={"query": query, "orientation": "portrait", "per_page": 30}, headers={"Authorization": secret("pexels_api_key")}, what="Pexels")
    return res.json().get("videos") or []


def best_file(video: dict[str, Any]) -> str:
    """The upright file closest to Full HD, or ""."""
    files = [f for f in video.get("video_files") or [] if f.get("file_type") == "video/mp4" and (f.get("height") or 0) >= 1200 and (f.get("width") or 0) < (f.get("height") or 0)]
    return min(files, key=lambda f: abs(f["height"] - 1920))["link"] if files else ""


def pick(queries: list[str], used: list[str]) -> dict[str, str]:
    """A clip for the first search that finds one. `used` holds clips that earlier videos showed."""
    again = None
    for query in dict.fromkeys(q for q in queries if q):
        found = [v for v in search(query) if (v.get("duration") or 0) >= 3 and best_file(v)]
        fresh = [v for v in found if str(v["id"]) not in used][:6]
        if fresh:
            v = random.choice(fresh)
            return {"id": str(v["id"]), "link": best_file(v), "by": str((v.get("user") or {}).get("name") or "Pexels"), "page": str(v.get("url") or "")}
        again = again or (found[0] if found else None)
        log(f"No new stock video for '{query}'")
    if again:
        return {"id": str(again["id"]), "link": best_file(again), "by": str((again.get("user") or {}).get("name") or "Pexels"), "page": str(again.get("url") or "")}
    raise AutomationError("No stock video was found for this script.")
