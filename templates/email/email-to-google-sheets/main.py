"""Log emails to Google Sheets."""
import re
from email.utils import parseaddr

from mailbox_tools import Inbox, body_text
from runtime import AutomationError, State, config, lines, run, summary
from sheets import Sheet

BASE_COLUMNS = ["Date", "From", "Subject", "Message"]


def pick(label: str, text: str) -> str:
    match = re.search(rf"(?im)^[ \t>*]*{re.escape(label)}[ \t]*[:=][ \t]*(.+?)[ \t]*$", text)
    return match.group(1)[:500] if match else ""


def main() -> None:
    cfg = config()
    labels = lines(cfg.get("labels"))
    state, inbox, rows, keys = State(), Inbox(cfg), [], []
    try:
        for key, _, msg in inbox.messages(days=int(cfg.get("days") or 2), sender=cfg.get("sender_filter") or "",
                                          subject=cfg.get("subject_filter") or "", skip=state.seen):
            text = body_text(msg)
            values = {"Date": str(msg["Date"] or ""), "From": parseaddr(str(msg["From"] or ""))[1],
                      "Subject": str(msg["Subject"] or ""), "Message": text[:5000]}
            rows.append(values | {label: pick(label, text) for label in labels})
            keys.append(key)
    finally:
        inbox.close()
    if rows:
        sheet = Sheet(cfg)
        columns = BASE_COLUMNS + labels
        header = sheet.ensure_header(columns)
        missing = [c for c in columns if c not in header]
        if missing:
            raise AutomationError(f"Add these headings to the first row of the sheet: {', '.join(missing)}")
        sheet.append([[row.get(h, "") for h in header] for row in rows])
        for key in keys:
            state.mark(key)
    summary(f"Added {len(rows)} email(s) to the sheet.")


if __name__ == "__main__":
    run(main)
