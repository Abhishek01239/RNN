# Email Attachment Downloader

Finds recent emails that match your filters and saves their attachments as a download on each run.

## What it does

- Filters by sender, subject and file type
- Skips emails already handled
- Leaves your emails unread and unchanged

## How it works

1. The mailbox is opened as read-only.
2. Attachments of the chosen types are saved.
3. Files are attached to the run for 14 days.

## Before you start

- An email account with IMAP and an app password.

## Settings

| Key | Setting | Type | Required |
| --- | --- | --- | --- |
| `imap_host` | Incoming mail server (IMAP) | text | Yes |
| `imap_port` | IMAP port | number | Yes |
| `email_address` | Email address | email | Yes |
| `email_password` | App password | secret | Yes |
| `folder` | Mail folder | text | No |
| `sender_filter` | Only from this sender | text | No |
| `subject_filter` | Only when the subject contains | text | No |
| `file_types` | File types to save | multiselect | No |
| `days` | Look back this many days | number | No |

Secrets are never written to `config.json`. The code reads them from environment variables: `SECRET_EMAIL_PASSWORD`.

## Run it yourself

```sh
pip install -r requirements.txt
python main.py
```

Fill in `config.json` first and set the environment variables above.

## Permissions

- Email: read messages in one folder

## Security

- Use a private repository: anyone who can read it can download the saved files.
- Open attachments with the same care as in your inbox. They are not scanned.

## Troubleshooting

**The mail server refused the login**

Use an app password, and check that IMAP access is on in your mail settings.

## Versions

- 1.0.0 (2026-12-29): First release.

License: MIT
