"""Send a chat message for new emails."""
from mailbox_tools import Inbox, body_text
from notify import send
from runtime import State, config, need, run, summary


def main() -> None:
    cfg = config()
    state = State()
    first_run, inbox, found = state.is_new, Inbox(cfg), []
    try:
        for key, _, msg in inbox.messages(days=1, sender=cfg.get("sender_filter") or "",
                                          subject=cfg.get("subject_filter") or "", skip=state.seen):
            text = f"{msg['From']}\n{msg['Subject'] or '(no subject)'}"
            if cfg.get("include_preview"):
                text += "\n" + " ".join(body_text(msg).split())[:300]
            found.append((key, text))
    finally:
        inbox.close()
    if found and not first_run:
        shown = [text for _, text in found[:10]]
        more = f"\n\nand {len(found) - 10} more" if len(found) > 10 else ""
        send(need(cfg, "channel"), f"{len(found)} new email(s)\n\n" + "\n\n".join(shown) + more,
             str(cfg.get("telegram_chat_id") or ""))
    for key, _ in found:
        state.mark(key)
    state.save()
    summary(f"First run: remembered {len(found)} existing email(s)." if first_run else f"{len(found)} new email(s).")


if __name__ == "__main__":
    run(main)
