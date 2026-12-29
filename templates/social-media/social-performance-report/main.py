"""Report YouTube channel statistics and their change since the last run."""
import csv
import io
import os
from datetime import date

from notify import send
from runtime import AutomationError, State, config, need, request, run, secret, summary, write_output

FIELDS = (("Subscribers", "subscriberCount"), ("Views", "viewCount"), ("Videos", "videoCount"))


def main() -> None:
    cfg = config()
    api = os.environ.get("YOUTUBE_API", "https://www.googleapis.com") + "/youtube/v3"
    headers = {"X-goog-api-key": secret("youtube_api_key")}

    def get(path: str, **params) -> list:
        return request("GET", f"{api}/{path}", headers=headers, params=params, what="YouTube").json().get("items", [])

    name = str(need(cfg, "channel_handle")).strip()
    who = {"id": name} if name.startswith("UC") and len(name) == 24 else {"forHandle": name}
    found = get("channels", part="snippet,statistics,contentDetails", **who)
    if not found:
        raise AutomationError(f"No YouTube channel found for {name}")
    channel, state = found[0], State()
    now = {key: int(channel["statistics"].get(key, 0)) for _, key in FIELDS}
    last = state.data.get("last", {})
    text = [f"{channel['snippet']['title']}, {date.today().isoformat()}"]
    for label, key in FIELDS:
        change = f" ({now[key] - last[key]:+,} since last report)" if key in last else ""
        text.append(f"{label}: {now[key]:,}{change}")
    uploads = channel["contentDetails"]["relatedPlaylists"]["uploads"]
    items = get("playlistItems", part="contentDetails", playlistId=uploads, maxResults=int(cfg.get("video_count") or 10)) if now["videoCount"] else []
    videos = get("videos", part="snippet,statistics", id=",".join(i["contentDetails"]["videoId"] for i in items)) if items else []
    out = io.StringIO()
    table = csv.writer(out)
    table.writerow(["video_id", "title", "published", "views", "likes", "comments"])
    text.append("Recent videos:")
    for video in videos:
        stats = video["statistics"]
        views, likes, comments = (int(stats.get(k, 0)) for k in ("viewCount", "likeCount", "commentCount"))
        table.writerow([video["id"], video["snippet"]["title"], video["snippet"]["publishedAt"], views, likes, comments])
        text.append(f"- {video['snippet']['title']}: {views:,} views, {likes:,} likes, {comments:,} comments")
    write_output("videos.csv", out.getvalue())
    history = state.data.setdefault("history", [])
    history.append([date.today().isoformat(), *now.values()])
    del history[:-1000]
    rows = io.StringIO()
    csv.writer(rows).writerows([["date", "subscribers", "views", "videos"], *history])
    write_output("history.csv", rows.getvalue())
    summary("\n".join(text))
    if (cfg.get("channel") or "none") != "none":
        send(cfg["channel"], "\n".join(text), str(cfg.get("telegram_chat_id") or ""))
    state.data["last"] = now
    state.save()


if __name__ == "__main__":
    run(main)
