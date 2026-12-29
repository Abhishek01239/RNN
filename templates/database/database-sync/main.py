"""Copy rows from one Postgres database to another."""
import psycopg
from psycopg import sql

from runtime import AutomationError, State, config, lines, need, run, secret, summary

COLUMNS = """select column_name from information_schema.columns where table_schema=%s and table_name=%s
             and is_generated='NEVER' order by ordinal_position"""
KEYS = """select a.attname from pg_index i join pg_class c on c.oid=i.indrelid join pg_namespace n on n.oid=c.relnamespace
          join pg_attribute a on a.attrelid=c.oid and a.attnum=any(i.indkey) where i.indisprimary and n.nspname=%s and c.relname=%s"""


def copy_table(src, dst, name: str, updated: str, since: str | None) -> tuple:
    schema, _, table = name.rpartition(".")
    schema = schema or "public"
    left = [r[0] for r in src.execute(COLUMNS, (schema, table))]
    right = [r[0] for r in dst.execute(COLUMNS, (schema, table))]
    columns = [c for c in left if c in right]
    keys = [r[0] for r in dst.execute(KEYS, (schema, table))]
    if not left or not right:
        raise AutomationError(f"The table {name} must exist in both databases")
    if not keys or not set(keys) <= set(columns):
        raise AutomationError(f"The table {name} needs the same primary key in both databases")
    target, ids = sql.Identifier(schema, table), sql.SQL(",").join(map(sql.Identifier, columns))
    changes = [c for c in columns if c not in keys]
    action = sql.SQL("nothing") if not changes else sql.SQL("update set ") + sql.SQL(",").join(
        sql.SQL("{0}=excluded.{0}").format(sql.Identifier(c)) for c in changes)
    insert = sql.SQL("insert into {} ({}) overriding system value values ({}) on conflict ({}) do {}").format(
        target, ids, sql.SQL(",").join(sql.Placeholder() * len(columns)), sql.SQL(",").join(map(sql.Identifier, keys)), action)
    # ::text keeps every type exactly as Postgres writes it, including json and arrays
    select = sql.SQL("select {} from {}").format(sql.SQL(",").join(sql.SQL("{}::text").format(sql.Identifier(c)) for c in columns), target)
    latest, args = since, ()
    if updated in columns:
        latest = src.execute(sql.SQL("select max({})::text from {}").format(sql.Identifier(updated), target)).fetchone()[0] or since
        if since:
            select, args = select + sql.SQL(" where {} >= {}").format(sql.Identifier(updated), sql.Placeholder()), (since,)
    count = 0
    with src.cursor(name="sync") as reader:
        reader.itersize = 1000
        reader.execute(select, args)
        while batch := reader.fetchmany(1000):
            dst.cursor().executemany(insert, batch)
            count += len(batch)
    return count, latest


def main() -> None:
    cfg = config()
    tables = lines(need(cfg, "tables"))
    updated, state = str(cfg.get("updated_column") or ""), State()
    marks = state.data.setdefault("since", {})
    report = ["| Table | Rows copied |", "| --- | --- |"]
    try:
        with psycopg.connect(secret("source_url"), connect_timeout=20, options="-c default_transaction_read_only=on") as src, \
                psycopg.connect(secret("destination_url"), connect_timeout=20) as dst:
            for name in tables:
                try:
                    count, latest = copy_table(src, dst, name, updated, marks.get(name))
                except psycopg.OperationalError:
                    raise
                except psycopg.Error as exc:
                    raise AutomationError(f"{name} was not copied: {exc.diag.message_primary or type(exc).__name__}") from exc
                dst.commit()
                if latest:
                    marks[name] = latest
                    state.save()
                report.append(f"| {name} | {count} |")
    except psycopg.OperationalError as exc:
        raise AutomationError("Could not connect to one of the databases. Check both connection strings.") from exc
    summary("\n".join(report))


if __name__ == "__main__":
    run(main)
