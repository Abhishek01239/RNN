# Scheduled Email Reports

Reads a CSV link, adds up the numbers and emails a clear table to the people you choose, with the full file attached.

## What it does

- Totals and averages every number column
- Shows the first rows in a table
- Attaches the full CSV

## How it works

1. The CSV is downloaded.
2. Number columns are found and summarized.
3. The report is sent through your own email account.

## Before you start

- An email account with SMTP and an app password.
- A CSV link the runner can open.

## Settings

| Key | Setting | Type | Required |
| --- | --- | --- | --- |
| `report_title` | Report title | text | Yes |
| `csv_url` | Link to the data (CSV) | text | Yes |
| `recipients` | Send to | textarea | Yes |
| `row_limit` | Rows to show in the email | number | No |
| `smtp_host` | Outgoing mail server (SMTP) | text | Yes |
| `smtp_port` | SMTP port | number | Yes |
| `email_address` | Your email address | email | Yes |
| `email_password` | App password | secret | Yes |

Secrets are never written to `config.json`. The code reads them from environment variables: `SECRET_EMAIL_PASSWORD`.

## Run it yourself

```sh
pip install -r requirements.txt
python main.py
```

Fill in `config.json` first and set the environment variables above.

## Permissions

- Email: send messages from your address

## Security

- Send only to people who agreed to receive the report.

## Costs

Your email provider limits how many messages you can send per day.

## Troubleshooting

**The mail server refused the login**

Use an app password, and check that IMAP access is on in your mail settings.

## Versions

- 1.0.0 (2026-12-29): First release.

License: MIT
