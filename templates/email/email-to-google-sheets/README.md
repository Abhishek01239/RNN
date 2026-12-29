# Email to Google Sheets

Adds the date, sender, subject and text of each matching email to a Google Sheet. You can also pick out values, such as an order number.

## What it does

- Logs date, sender, subject and message
- Pulls out values that follow a label, such as Order:
- Adds each email once

## How it works

1. New emails that match your filters are read.
2. Values after your labels are picked out.
3. Rows are added as plain text.

## Before you start

- A Google account to log in with, or a service account key from your own Google Cloud project.
- An email account with IMAP and an app password.

## Settings

| Key | Setting | Type | Required |
| --- | --- | --- | --- |
| `use_login` | Google account | oauth | No |
| `google_service_account` | Google service account key | secret | Yes, if shown |
| `spreadsheet_id` | Spreadsheet link or ID | text | Yes |
| `worksheet_name` | Tab name | text | Yes |
| `imap_host` | Incoming mail server (IMAP) | text | Yes |
| `imap_port` | IMAP port | number | Yes |
| `email_address` | Email address | email | Yes |
| `email_password` | App password | secret | Yes |
| `folder` | Mail folder | text | No |
| `sender_filter` | Only from this sender | text | No |
| `subject_filter` | Only when the subject contains | text | No |
| `labels` | Values to pick out | textarea | No |
| `days` | Look back this many days | number | No |

Secrets are never written to `config.json`. The code reads them from environment variables: `SECRET_GOOGLE_SERVICE_ACCOUNT`, `SECRET_EMAIL_PASSWORD`.

## Run it yourself

```sh
pip install -r requirements.txt
python main.py
```

Fill in `config.json` first and set the environment variables above.

## Permissions

- Email: read messages in one folder
- Google Sheets: read and write spreadsheets. The automation opens only the one you enter. A service account can reach only sheets you share with it.

## Security

- Emails are written as plain text, so a sender cannot plant a formula in your sheet.

## Troubleshooting

**The login has ended**

Open Integrations on the site and log in to the account again. You do not have to redeploy.

**The mail server refused the login**

Use an app password, and check that IMAP access is on in your mail settings.

**Google Sheets answered with HTTP 403**

With a login, open the spreadsheet with the same Google account and check that you can edit it. With a service account, share the spreadsheet with its client_email as an Editor, and enable the Google Sheets API in its project.

**Google Sheets answered with HTTP 400**

The tab name does not match. Copy it exactly from the bottom of the spreadsheet.

## Versions

- 1.1.0 (2026-12-29): You can log in to the account instead of creating your own key.
- 1.0.0 (2026-12-29): First release.

License: MIT
