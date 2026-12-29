"""Save attachments from recent emails."""
from mailbox_tools import Inbox
from runtime import State, config, run, safe_name, summary, write_output


def main() -> None:
    cfg = config()
    types = {t.lower() for t in cfg.get("file_types") or []}
    state, inbox, saved, done = State(), Inbox(cfg), [], []
    try:
        for key, uid, msg in inbox.messages(days=int(cfg.get("days") or 2), sender=cfg.get("sender_filter") or "",
                                            subject=cfg.get("subject_filter") or "", skip=state.seen):
            for number, part in enumerate(msg.iter_attachments(), start=1):
                name = safe_name(part.get_filename() or "", f"attachment-{number}")
                data = part.get_payload(decode=True)
                if not data or (types and name.rsplit(".", 1)[-1].lower() not in types):
                    continue
                # the message number in front keeps files with the same name apart
                write_output(f"{uid}-{number}-{name}", data)
                saved.append(f"- {name} ({len(data) // 1024 + 1} KB)")
            done.append(key)
    finally:
        inbox.close()
    for key in done:
        state.mark(key)
    summary(f"Checked {len(done)} new email(s) and saved {len(saved)} attachment(s).\n" + "\n".join(saved))


if __name__ == "__main__":
    run(main)
