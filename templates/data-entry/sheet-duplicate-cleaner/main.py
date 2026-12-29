"""Remove duplicate rows from a Google Sheet."""
import csv
import io

from runtime import AutomationError, config, lines, need, run, summary, write_output
from sheets import Sheet


def find_duplicates(rows: list, columns: list, keep: str) -> list:
    header = [str(h).strip() for h in rows[0]]
    missing = [c for c in columns if c not in header]
    if missing:
        raise AutomationError(f"The sheet has no column named: {', '.join(missing)}")
    positions = [header.index(c) for c in columns]
    kept, extra = {}, []
    for index, row in enumerate(rows[1:], start=1):
        key = tuple(" ".join(str(row[p] if p < len(row) else "").split()).casefold() for p in positions)
        if not any(key):  # rows with nothing to compare are left alone
            continue
        if key in kept:
            extra.append(kept[key] if keep == "last" else index)
            if keep == "last":
                kept[key] = index
        else:
            kept[key] = index
    return sorted(extra)


def main() -> None:
    cfg = config()
    sheet = Sheet(cfg)
    rows = sheet.rows()
    if len(rows) < 2:
        return summary("The sheet has no records to compare.")
    extra = find_duplicates(rows, lines(need(cfg, "match_columns")), cfg.get("keep") or "first")
    if not extra:
        return summary(f"No duplicates among {len(rows) - 1} records.")
    if not cfg.get("delete_rows"):
        return summary(f"Preview: {len(extra)} duplicate row(s) found: {', '.join(str(i + 1) for i in extra[:50])}. "
                       "Nothing was deleted.")
    backup = io.StringIO()
    csv.writer(backup).writerows([rows[0], *[rows[i] for i in extra]])
    write_output("removed-rows.csv", backup.getvalue())
    sheet.delete_rows(extra)
    summary(f"Deleted {len(extra)} duplicate row(s). A copy is in removed-rows.csv.")


if __name__ == "__main__":
    run(main)
