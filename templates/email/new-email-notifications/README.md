# New Email Notifications

Watches a mailbox and sends the sender and subject of new matching emails to Telegram, Discord or Slack.

## What it does

- Filters by sender and subject
- Sends one short message per run
- Leaves emails unread

## How it works

1. The first run only remembers existing emails.
2. Later runs find new emails that match your filters.
3. Their sender and subject are sent to your channel.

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
| `include_preview` | Include the first lines of the email | checkbox | No |
| `channel` | Send messages to | select | Yes |
| `telegram_bot_token` | Telegram bot token | secret | Yes, if shown |
| `telegram_chat_id` | Telegram chat ID | text | Yes, if shown |
| `discord_webhook_url` | Discord webhook URL | secret | Yes, if shown |
| `slack_webhook_url` | Slack webhook URL | secret | Yes, if shown |

Secrets are never written to `config.json`. The code reads them from environment variables: `SECRET_EMAIL_PASSWORD`, `SECRET_TELEGRAM_BOT_TOKEN`, `SECRET_DISCORD_WEBHOOK_URL`, `SECRET_SLACK_WEBHOOK_URL`.

## Run it yourself

```sh
pip install -r requirements.txt
python main.py
```

Fill in `config.json` first and set the environment variables above.

## Permissions

- Email: read messages in one folder
- Your channel: send messages

## Security

- Senders and subjects are sent to the chat service you choose.

## Troubleshooting

**The mail server refused the login**

Use an app password, and check that IMAP access is on in your mail settings.

**Telegram answered with HTTP 400 or 403**

Send your bot a message first, or add it to the group, then check the chat ID.

**Discord or Slack answered with HTTP 404**

The webhook was deleted. Create a new one and update the automation.

## Versions

- 1.0.0 (2026-12-29): First release.

License: MIT
