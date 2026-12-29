"""Publish due pins from a CSV list to Pinterest."""
import csv
import io
import os
from datetime import datetime, timezone

from runtime import AutomationError, State, config, download, login_token, need, request, run, secret, summary

NEEDED = {"id", "image_url", "title", "publish_at"}


def when(row: dict) -> datetime:
    try:
        value = datetime.fromisoformat((row["publish_at"] or "").strip().replace("Z", "+00:00"))
    except ValueError as exc:
        raise AutomationError(f"Row {row['id']}: write publish_at like 2027-01-31T18:00:00+05:30") from exc
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def main() -> None:
    cfg = config()
    api = os.environ.get("PINTEREST_API", "https://api.pinterest.com/v5")
    rows = list(csv.DictReader(io.StringIO(download(need(cfg, "queue_url"), 5).decode("utf-8-sig"))))
    if rows and not NEEDED <= set(rows[0]):
        raise AutomationError(f"The list needs these columns: {', '.join(sorted(NEEDED))}")
    state, now = State(), datetime.now(timezone.utc)
    due = sorted((r for r in rows if r["id"] and not state.seen(r["id"]) and when(r) <= now), key=when)
    due = due[: int(cfg.get("max_per_run") or 1)]
    if not due:
        return summary("No pins are due.")
    token = login_token() or request("POST", f"{api}/oauth/token", what="Pinterest sign-in",
                    auth=(secret("pinterest_app_id"), secret("pinterest_app_secret")),
                    data={"grant_type": "refresh_token", "refresh_token": secret("pinterest_refresh_token")}).json()["access_token"]
    for row in due:
        body = {"board_id": str(need(cfg, "board_id")), "title": row["title"][:100],
                "media_source": {"source_type": "image_url", "url": row["image_url"]}}
        for column, limit in (("description", 800), ("link", 2048), ("alt_text", 500)):
            if row.get(column):
                body[column] = row[column][:limit]
        pin = request("POST", f"{api}/pins", what="Pinterest", headers={"Authorization": f"Bearer {token}"}, json=body).json()
        state.mark(row["id"])
        summary(f"- Published {row['title']}: https://www.pinterest.com/pin/{pin['id']}/")


if __name__ == "__main__":
    run(main)
