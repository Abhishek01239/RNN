"""Learns which editing makes people keep watching, from the channel's own YouTube Analytics.

Each Short is edited with one option per choice below. When it has been public for three days, its share
watched, views and new subscribers become a score from 0 to 1 for the options it used. Thompson sampling
then picks well-scored options more often and still tries the others (a multi-armed bandit).
"""
from __future__ import annotations

import os
import random
import statistics
from datetime import datetime, timedelta, timezone
from typing import Any

from runtime import AutomationError, log, request

CHOICES = {"layout": ["auto", "blur", "crop"], "punch_ins": ["on", "off"], "headline_font": ["luckiest", "anton", "bangers", "bebas"], "caption_font": ["luckiest", "anton", "bangers", "bebas"],
           "clip_length": ["short", "medium", "long"], "moment_style": ["balanced", "audio", "speech", "action"]}
LENGTHS = {"short": (15.0, 20.0, 25.0), "medium": (25.0, 30.0, 35.0), "long": (35.0, 40.0, 45.0)}
WEIGHTS = {"balanced": (0.45, 0.25, 0.30), "audio": (0.60, 0.15, 0.25), "speech": (0.30, 0.15, 0.55), "action": (0.35, 0.45, 0.20)}  # sound, movement, speech
EXPLORE, FADE = 0.1, 0.995


def memory(data: dict[str, Any]) -> dict[str, Any]:
    mind = data.setdefault("learning", {"arms": {}, "views": [], "waiting": [], "scored": 0})
    for name, options in CHOICES.items():
        for option in options:
            mind["arms"].setdefault(name, {}).setdefault(option, [1.0, 1.0, 0])  # good, bad, times used
    return mind


def choose(mind: dict[str, Any]) -> dict[str, str]:
    out = {}
    for name, options in CHOICES.items():
        arms = mind["arms"][name]
        out[name] = random.choice(options) if random.random() < EXPLORE else max(options, key=lambda o: random.betavariate(arms[o][0], arms[o][1]))
    return out


def remember(mind: dict[str, Any], video: str, public_at: datetime, choices: dict[str, str]) -> None:
    mind["waiting"] = [*mind["waiting"], {"video": video, "at": public_at.isoformat(), "choices": choices}][-300:]


def score(m: dict[str, float], median: float) -> float:
    views = max(0.0, m["views"])
    if not views:
        return 0.0
    watched = min(1.0, max(0.0, (m["averageViewPercentage"] - 25) / 75))
    return 0.60 * watched + 0.25 * views / (views + max(1.0, median)) + 0.15 * min(1.0, m["subscribersGained"] / views * 1000 / 5)


def learn(mind: dict[str, Any], token: str) -> None:
    now = datetime.now(timezone.utc)
    age = lambda w: now - datetime.fromisoformat(w["at"])
    mind["waiting"] = [w for w in mind["waiting"] if age(w) < timedelta(days=28)]
    ready = [w for w in mind["waiting"] if age(w) >= timedelta(hours=72)]
    if not ready:
        return
    try:
        root = os.environ.get("YOUTUBE_ANALYTICS_API", "https://youtubeanalytics.googleapis.com")
        res = request("GET", f"{root}/v2/reports", what="YouTube Analytics", headers={"Authorization": f"Bearer {token}"}, ok=(401, 403), params={
            "ids": "channel==MINE", "startDate": min(w["at"] for w in ready)[:10], "endDate": f"{now:%Y-%m-%d}", "dimensions": "video", "maxResults": 200,
            "metrics": "views,engagedViews,averageViewPercentage,averageViewDuration,subscribersGained,likes", "filters": "video==" + ",".join(w["video"] for w in ready[:200])})
        if not res.ok:
            log("Learning is waiting: YouTube Analytics did not allow access. Log in to YouTube again on the site and tick the analytics permission.")
            return
        data = res.json()
        names = [h["name"] for h in data.get("columnHeaders", [])]
        rows = {r["video"]: r for r in (dict(zip(names, row)) for row in data.get("rows") or [])}
    except (AutomationError, ValueError) as exc:
        log(f"Learning is waiting: {exc}")
        return
    mind["views"] = [*mind["views"], *(r["views"] for r in rows.values())][-60:]
    median = statistics.median(mind["views"]) if mind["views"] else 1.0
    for w in ready:
        if w["video"] not in rows:
            continue  # no numbers yet: asked again next time
        good = score(rows[w["video"]], median)
        for name, arms in mind["arms"].items():
            for arm in arms.values():  # old results fade slowly, so it can follow a trend
                arm[0], arm[1] = 1 + (arm[0] - 1) * FADE, 1 + (arm[1] - 1) * FADE
            if (arm := arms.get(w["choices"].get(name, ""))) is not None:
                arm[0], arm[1], arm[2] = arm[0] + good, arm[1] + 1 - good, arm[2] + 1
        mind["waiting"].remove(w)
        mind["scored"] += 1
        log(f"Learned from {w['video']}: score {good:.2f}, {rows[w['video']]['views']:.0f} views, {rows[w['video']]['averageViewPercentage']:.0f}% watched")


def report(mind: dict[str, Any]) -> str:
    best = {n: max(a, key=lambda o: a[o][0] / (a[o][0] + a[o][1])) for n, a in mind["arms"].items()}
    return f"Learned from {mind['scored']} Shorts. Works best so far: " + ", ".join(f"{n.replace('_', ' ')} {o}" for n, o in best.items()) if mind["scored"] else ""
