"""Convert each sheet of an Excel workbook to CSV."""
import csv
import datetime as dt
import io
import zipfile

from openpyxl import load_workbook

from runtime import AutomationError, config, lines, run, safe_name, source_bytes, summary, write_output


def cell(value: object) -> object:
    if isinstance(value, dt.datetime):
        return value.date().isoformat() if value.time() == dt.time() else value.isoformat(sep=" ")
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return "" if value is None else value


def main() -> None:
    cfg = config()
    raw, name = source_bytes(cfg, "excel_file", "excel_url")
    try:
        book = load_workbook(io.BytesIO(raw), read_only=True, data_only=True)
    except (zipfile.BadZipFile, KeyError, ValueError) as exc:
        raise AutomationError(f"{name} is not an .xlsx workbook. Open older .xls files in Excel and save as .xlsx.") from exc
    wanted = lines(cfg.get("sheets")) or book.sheetnames
    missing = [s for s in wanted if s not in book.sheetnames]
    if missing:
        raise AutomationError(f"No sheet named {', '.join(missing)}. The workbook has: {', '.join(book.sheetnames)}")
    delimiter = "\t" if cfg.get("delimiter") == "tab" else cfg.get("delimiter") or ","
    report, used = ["| Sheet | Rows |", "| --- | --- |"], set()
    for sheet_name in wanted:
        if not hasattr(book[sheet_name], "iter_rows"):
            continue  # a chart sheet has no cells
        out, count = io.StringIO(), 0
        writer = csv.writer(out, delimiter=delimiter)
        for row in book[sheet_name].iter_rows(values_only=True):
            if any(v is not None for v in row):
                writer.writerow([cell(v) for v in row])
                count += 1
        file_name = base = safe_name(sheet_name, "sheet")
        while file_name.lower() in used:
            file_name = f"{base}-{len(used)}"
        used.add(file_name.lower())
        write_output(file_name + ".csv", out.getvalue())
        report.append(f"| {sheet_name} | {count} |")
    summary("\n".join(report))


if __name__ == "__main__":
    run(main)
