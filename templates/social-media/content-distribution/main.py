"""Post new RSS items to a chat channel."""
from feeds import read_feed
from notify import send
from runtime import AutomationError, State, config, lines, log, need, run, summary


def main() -> None:
    cfg = config()
    state = State()
    words = [w.casefold() for w in lines(cfg.get("keywords"))]
    known_feeds = state.data.setdefault("feeds", [])
    fresh, failed, urls = [], [], lines(need(cfg, "feeds"))
    for url in urls:
        try:
            items = read_feed(url)
        except AutomationError as exc:
            log(f"Skipped a feed: {exc}")
            failed.append(url)
            continue
        if url not in known_feeds:
            for item in items:
                state.mark(item["id"])
            known_feeds.append(url)
            state.save()
            log(f"Now following {url} ({len(items)} existing items skipped)")
            continue
        for item in reversed(items):  # oldest first
            text = f"{item['title']} {item['text']}".casefold()
            if not state.seen(item["id"]) and (not words or any(w in text for w in words)):
                fresh.append(item)
    sent = fresh[: int(cfg.get("max_per_run") or 5)]
    for item in sent:
        message = str(need(cfg, "template"))
        for key in ("title", "link", "source"):
            message = message.replace("{" + key + "}", item[key])
        send(need(cfg, "channel"), message, str(cfg.get("telegram_chat_id") or ""))
        state.mark(item["id"])
    summary(f"Shared {len(sent)} new item(s). {len(fresh) - len(sent)} left for the next run.")
    if failed and len(failed) == len(urls):
        raise AutomationError("None of the feeds could be read. Check the addresses.")


if __name__ == "__main__":
    run(main)
