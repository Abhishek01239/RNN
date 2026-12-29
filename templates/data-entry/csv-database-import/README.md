# CSV to Database Import

Imports a CSV from an upload or a link into Postgres or Supabase. The whole import succeeds or nothing changes.

## What it does

- Adds new rows and updates existing ones
- Checks that every CSV column exists in the table
- Undoes everything if one row fails

## How it works

1. The CSV is read from your upload or link.
2. Column names are compared with the table.
3. Rows are written in one transaction using your unique column.

## Before you start

- A Postgres database that accepts connections from the internet.
- A table with a unique index on the key column.

## Settings

| Key | Setting | Type | Required |
| --- | --- | --- | --- |
| `database_url` | Database connection string | secret | Yes |
| `table` | Table name | text | Yes |
| `key_column` | Unique column | text | Yes |
| `csv_file` | CSV file | file | No |
| `csv_url` | Or a link to the CSV | text | No |
| `delimiter` | Separator | select | No |

Secrets are never written to `config.json`. The code reads them from environment variables: `SECRET_DATABASE_URL`.

## Run it yourself

```sh
pip install -r requirements.txt
python main.py
```

Fill in `config.json` first and set the environment variables above.

## Permissions

- Database: insert and update on one table. Use a database user limited to it.

## Security

- The connection string is stored only as a secret in your own repository.

## Troubleshooting

**There is no unique constraint matching the ON CONFLICT specification**

Add a unique index on the unique column.

**Could not connect to the database**

On Supabase, use the session pooler connection string, because GitHub runners use IPv4.

## Versions

- 1.0.0 (2026-12-29): First release.

License: MIT
