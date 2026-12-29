# Website Form to Google Sheets

Adds each new form submission as a spreadsheet row. It can read submissions from your form service's JSON API on a schedule, or receive them one at a time from your own server.

## What it does

- Adds one row per submission
- Matches fields to your column headings
- Skips submissions it has already saved

## How it works

1. Submissions come from a JSON API, or from a GitHub repository_dispatch event with type form-submission.
2. Each one is matched to the headings in the first row.
3. New rows are added as plain text, and their IDs are remembered.

## Before you start

- A Google Cloud service account with the Sheets API enabled. It is free for normal use.
- A form service with a JSON API, or a server that can call the GitHub API.

## Settings

| Key | Setting | Type | Required |
| --- | --- | --- | --- |
| `google_service_account` | Google service account key | secret | Yes |
| `spreadsheet_id` | Spreadsheet link or ID | text | Yes |
| `worksheet_name` | Tab name | text | Yes |
| `source` | Where submissions come from | radio | Yes |
| `api_url` | Submissions API address | text | Yes, if shown |
| `api_token` | API token | secret | No |
| `items_path` | Where the list is in the response | text | No |
| `id_field` | Unique ID field | text | Yes |
| `columns` | Fields to save | textarea | Yes |

Secrets are never written to `config.json`. The code reads them from environment variables: `SECRET_GOOGLE_SERVICE_ACCOUNT`, `SECRET_API_TOKEN`.

## Run it yourself

```sh
pip install -r requirements.txt
python main.py
```

Fill in `config.json` first and set the environment variables above.

## Permissions

- Google Sheets: read and write only the sheets you share with the service account

## Security

- Submissions are written as plain text, so a visitor cannot plant a formula in your sheet.
- Never call the GitHub API from browser code: that would publish your token. Send events from a server.

## Troubleshooting

**Google Sheets answered with HTTP 403**

Share the spreadsheet with the service account's client_email as an Editor, and enable the Google Sheets API in its project.

**Google Sheets answered with HTTP 400**

The tab name does not match. Copy it exactly from the bottom of the spreadsheet.

## Versions

- 1.0.0 (2026-12-29): First release.

License: MIT
