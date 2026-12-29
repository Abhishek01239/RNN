"""Upload videos from a CSV list and schedule them on YouTube."""
import csv
import io
from datetime import datetime, timedelta, timezone

from runtime import AutomationError, State, config, download, need, run, summary
from youtube import access_token, upload

NEEDED = {"id", "video_url", "title", "publish_at"}


def when(text: str, row_id: str) -> datetime:
    try:
        value = datetime.fromisoformat(text.strip().replace("Z", "+00:00"))
    except ValueError as exc:
        raise AutomationError(f"Row {row_id}: write publish_at like 2027-01-31T18:00:00+05:30") from exc
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def main() -> None:
    cfg = config()
    rows = list(csv.DictReader(io.StringIO(download(need(cfg, "queue_url"), 5).decode("utf-8-sig"))))
    if rows and not NEEDED <= set(rows[0]):
        raise AutomationError(f"The list needs these columns: {', '.join(sorted(NEEDED))}")
    state, token, done, late = State(), "", [], []
    soon = datetime.now(timezone.utc) + timedelta(minutes=15)
    for row in rows:
        if len(done) >= int(cfg.get("max_per_run") or 1):
            break
        key = (row["id"] or "").strip()
        if not key or state.seen(key):
            continue
        publish = when(row["publish_at"] or "", key)
        if publish < soon:  # publishing late without asking could surprise the owner
            late.append(key)
            continue
        token = token or access_token()
        video = upload(token, row["video_url"], title=row["title"], description=row.get("description") or "",
                       tags=[t.strip() for t in (row.get("tags") or "").split(",") if t.strip()],
                       publish_at=publish.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                       made_for_kids=bool(cfg.get("made_for_kids")))
        state.mark(key)
        done.append(f"- {row['title']}: https://youtu.be/{video} goes public {publish.isoformat()}")
    summary("\n".join(done) or "Nothing new to upload.")
    if late:
        summary(f"Skipped because publish_at has passed: {', '.join(late)}. Set a new time to upload them.")


if __name__ == "__main__":
    run(main)
