"""Import a CSV file into a Postgres table with an upsert."""
import csv
import io

import psycopg
from psycopg import sql

from runtime import AutomationError, config, need, run, secret, source_bytes, summary


def main() -> None:
    cfg = config()
    raw, name = source_bytes(cfg, "csv_file", "csv_url")
    delimiter = "\t" if cfg.get("delimiter") == "tab" else cfg.get("delimiter") or ","
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")), delimiter=delimiter)
    columns = [c.strip() for c in reader.fieldnames or []]
    reader.fieldnames = columns
    key = str(need(cfg, "key_column"))
    if key not in columns:
        raise AutomationError(f"{name} has no column named '{key}'. It has: {', '.join(columns)}")
    if len(set(columns)) != len(columns) or "" in columns:
        raise AutomationError(f"{name} has an empty or repeated column heading")
    rows = []
    for number, row in enumerate(reader, start=2):
        if None in row or None in row.values():
            raise AutomationError(f"Line {number} of {name} does not have {len(columns)} values")
        rows.append([row[c] if row[c] != "" else None for c in columns])

    schema, _, table = str(need(cfg, "table")).rpartition(".")
    schema = schema or "public"
    others = [c for c in columns if c != key]
    query = sql.SQL("insert into {t} ({c}) values ({v}) on conflict ({k}) do {a}").format(
        t=sql.Identifier(schema, table), c=sql.SQL(",").join(map(sql.Identifier, columns)),
        v=sql.SQL(",").join(sql.Placeholder() * len(columns)), k=sql.Identifier(key),
        a=sql.SQL("update set ") + sql.SQL(",").join(
            sql.SQL("{0}=excluded.{0}").format(sql.Identifier(c)) for c in others) if others else sql.SQL("nothing"))
    try:
        with psycopg.connect(secret("database_url"), connect_timeout=20) as conn, conn.cursor() as cur:
            cur.execute("select column_name from information_schema.columns where table_schema=%s and table_name=%s",
                        (schema, table))
            existing = {r[0] for r in cur.fetchall()}
            if not existing:
                raise AutomationError(f"The table {schema}.{table} does not exist")
            unknown = [c for c in columns if c not in existing]
            if unknown:
                raise AutomationError(f"The table has no column for: {', '.join(unknown)}")
            if rows:
                cur.executemany(query, rows)
    except psycopg.OperationalError as exc:
        raise AutomationError("Could not connect to the database. Check the connection string.") from exc
    except psycopg.Error as exc:
        raise AutomationError(f"Nothing was imported: {exc.diag.message_primary or type(exc).__name__}") from exc
    summary(f"Imported {len(rows)} row(s) from {name} into {schema}.{table}.")


if __name__ == "__main__":
    run(main)
