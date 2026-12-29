# Automatic Database Synchronization

Keeps tables in a second Postgres database up to date. The source is only read. Rows deleted in the source stay in the destination.

## What it does

- Copies several tables in one run
- Updates changed rows and adds new ones
- Copies only recent changes when a table has an updated-at column

## How it works

1. Matching columns are found in both databases.
2. Rows are read in batches from a read-only connection.
3. Each table is written in one transaction.

## Before you start

- Two Postgres databases that accept connections from the internet.
- The same tables, with primary keys, in both.

## Settings

| Key | Setting | Type | Required |
| --- | --- | --- | --- |
| `source_url` | Source connection string | secret | Yes |
| `destination_url` | Destination connection string | secret | Yes |
| `tables` | Tables to copy | textarea | Yes |
| `updated_column` | Last-changed column | text | No |

Secrets are never written to `config.json`. The code reads them from environment variables: `SECRET_SOURCE_URL`, `SECRET_DESTINATION_URL`.

## Run it yourself

```sh
pip install -r requirements.txt
python main.py
```

Fill in `config.json` first and set the environment variables above.

## Permissions

- Source: read only
- Destination: insert and update

## Security

- Use a read-only database user for the source.

## Troubleshooting

**Could not connect to one of the databases**

On Supabase, use the session pooler connection string, because GitHub runners use IPv4.

## Versions

- 1.0.0 (2026-12-29): First release.

License: MIT
