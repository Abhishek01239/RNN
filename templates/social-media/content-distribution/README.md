# Automatic Content Distribution

Watches RSS feeds and posts every new item to your channel. Works with blogs, podcasts, YouTube channels and news sites.

## What it does

- Follows several feeds at once
- Filters by keyword if you want
- Posts each item once

## How it works

1. Each feed is read and compared with items already shared.
2. The first run only remembers existing items, so your channel is not flooded.
3. New items are posted with your message format.

## Settings

| Key | Setting | Type | Required |
| --- | --- | --- | --- |
| `feeds` | RSS feed addresses | textarea | Yes |
| `keywords` | Only share items with these words | textarea | No |
| `template` | Message format | textarea | Yes |
| `max_per_run` | Most posts per run | number | No |
| `channel` | Send messages to | select | Yes |
| `telegram_bot_token` | Telegram bot token | secret | Yes, if shown |
| `telegram_chat_id` | Telegram chat ID | text | Yes, if shown |
| `discord_webhook_url` | Discord webhook URL | secret | Yes, if shown |
| `slack_webhook_url` | Slack webhook URL | secret | Yes, if shown |

Secrets are never written to `config.json`. The code reads them from environment variables: `SECRET_TELEGRAM_BOT_TOKEN`, `SECRET_DISCORD_WEBHOOK_URL`, `SECRET_SLACK_WEBHOOK_URL`.

## Run it yourself

```sh
pip install -r requirements.txt
python main.py
```

Fill in `config.json` first and set the environment variables above.

## Troubleshooting

**Telegram answered with HTTP 400 or 403**

Send your bot a message first, or add it to the group, then check the chat ID.

**Discord or Slack answered with HTTP 404**

The webhook was deleted. Create a new one and update the automation.

**Nothing was posted on the first run**

This is expected. The first run remembers existing items, and later runs share new ones.

## Versions

- 1.0.0 (2026-12-29): First release.

License: MIT
