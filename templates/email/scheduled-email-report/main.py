"""Email a summary of a CSV file."""
import csv
import html
import io
import re

from mailbox_tools import send_mail
from runtime import AutomationError, config, download, lines, need, run, summary


def number(text: str) -> float | None:
    clean = re.sub(r"[,\s$€£₹%]", "", text or "")
    try:
        value = float(clean)
        return value if abs(value) != float("inf") and value == value else None
    except ValueError:
        return None


def totals(header: list, rows: list) -> list:
    out = []
    for i, name in enumerate(header):
        cells = [r[i] for r in rows if i < len(r) and r[i].strip()]
        values = [number(c) for c in cells]
        if cells and None not in values and name.strip().lower() not in {"id", "year", "phone", "zip"}:
            out.append((name, sum(values), sum(values) / len(values)))
    return out


def main() -> None:
    cfg = config()
    to = lines(need(cfg, "recipients"))
    bad = [a for a in to if not re.fullmatch(r"[^@\s,]+@[^@\s,]+\.[^@\s,]+", a)]
    if bad:
        raise AutomationError(f"Not a valid email address: {bad[0]}")
    raw = download(need(cfg, "csv_url"), 10)
    table = list(csv.reader(io.StringIO(raw.decode("utf-8-sig"))))
    if not table or raw.lstrip()[:1] == b"<":
        raise AutomationError("The data link did not return a CSV file")
    header, rows = table[0], [r for r in table[1:] if any(c.strip() for c in r)]
    title, limit = str(need(cfg, "report_title")), int(cfg.get("row_limit") or 0)
    sums = totals(header, rows)
    text = [title, "", f"{len(rows)} rows", *[f"{n}: total {t:,.2f}, average {a:,.2f}" for n, t, a in sums]]
    esc, cell = html.escape, "padding:6px 10px;border-bottom:1px solid #ddd;text-align:left"
    line = lambda tag, cells: "<tr>" + "".join(f'<{tag} style="{cell}">{esc(str(c))}</{tag}>' for c in cells) + "</tr>"
    body = f"<h2>{esc(title)}</h2><p>{len(rows)} rows</p>"
    if sums:
        body += "<table>" + line("th", ["Column", "Total", "Average"]) + "".join(
            line("td", [n, f"{t:,.2f}", f"{a:,.2f}"]) for n, t, a in sums) + "</table>"
    if limit and rows:
        body += f"<h3>First {min(limit, len(rows))} rows</h3><table>" + line("th", header) + "".join(
            line("td", r) for r in rows[:limit]) + "</table>"
    send_mail(cfg, to, title, "\n".join(text), body, [("data.csv", raw)])
    summary(f"Sent the report to {len(to)} recipient(s).")


if __name__ == "__main__":
    run(main)
