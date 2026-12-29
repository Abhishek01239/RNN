# Duplicate Spreadsheet Record Cleaner

Finds rows that repeat in the columns you choose. It starts in preview mode, so nothing is deleted until you allow it.

## What it does

- Compares the columns you choose, ignoring capitals and extra spaces
- Keeps the first or the last copy
- Previews before deleting anything

## How it works

1. The tab is read, using row 1 as headings.
2. Rows with the same values are grouped.
3. In delete mode, extra copies are removed and saved to a CSV file.

## Before you start

- A Google account to log in with, or a service account key from your own Google Cloud project.

## Settings

| Key | Setting | Type | Required |
| --- | --- | --- | --- |
| `use_login` | Google account | oauth | No |
| `google_service_account` | Google service account key | secret | Yes, if shown |
| `spreadsheet_id` | Spreadsheet link or ID | text | Yes |
| `worksheet_name` | Tab name | text | Yes |
| `match_columns` | Columns that identify a record | textarea | Yes |
| `keep` | Which copy to keep | radio | No |
| `delete_rows` | Delete duplicates | checkbox | No |

Secrets are never written to `config.json`. The code reads them from environment variables: `SECRET_GOOGLE_SERVICE_ACCOUNT`.

## Run it yourself

```sh
pip install -r requirements.txt
python main.py
```

Fill in `config.json` first and set the environment variables above.

## Permissions

- Google Sheets: read and write spreadsheets. The automation opens only the one you enter. A service account can reach only sheets you share with it.

## Security

- Deleted rows are saved as a run artifact for 14 days. Anyone who can read the repository can download it.

## Troubleshooting

**The login has ended**

Open Integrations on the site and log in to the account again. You do not have to redeploy.

**Google Sheets answered with HTTP 403**

With a login, open the spreadsheet with the same Google account and check that you can edit it. With a service account, share the spreadsheet with its client_email as an Editor, and enable the Google Sheets API in its project.

**Google Sheets answered with HTTP 400**

The tab name does not match. Copy it exactly from the bottom of the spreadsheet.

## Versions

- 1.1.0 (2026-12-29): You can log in to the account instead of creating your own key.
- 1.0.0 (2026-12-29): First release.

License: MIT
