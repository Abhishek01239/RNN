# Social Media Performance Report

Reads public channel statistics and recent videos, then shows what changed since the last report. Supports YouTube.

## What it does

- Shows subscribers, views and videos with the change since last time
- Lists views, likes and comments for recent videos
- Keeps a CSV history you can chart

## How it works

1. Public statistics are read with your API key.
2. Numbers are compared with the previous run.
3. A report is created and, if you like, sent as a message.

## Before you start

- A free YouTube Data API key from Google Cloud.

## Settings

| Key | Setting | Type | Required |
| --- | --- | --- | --- |
| `youtube_api_key` | YouTube Data API key | secret | Yes |
| `channel_handle` | Channel handle or ID | text | Yes |
| `video_count` | Recent videos to include | number | No |
| `channel` | Send messages to | select | Yes |
| `telegram_bot_token` | Telegram bot token | secret | Yes, if shown |
| `telegram_chat_id` | Telegram chat ID | text | Yes, if shown |
| `discord_webhook_url` | Discord webhook URL | secret | Yes, if shown |
| `slack_webhook_url` | Slack webhook URL | secret | Yes, if shown |

Secrets are never written to `config.json`. The code reads them from environment variables: `SECRET_YOUTUBE_API_KEY`, `SECRET_TELEGRAM_BOT_TOKEN`, `SECRET_DISCORD_WEBHOOK_URL`, `SECRET_SLACK_WEBHOOK_URL`.

## Run it yourself

```sh
pip install -r requirements.txt
python main.py
```

Fill in `config.json` first and set the environment variables above.

## Permissions

- YouTube: read public statistics only

## Costs

Each report uses a few units of your free daily YouTube API quota.

## Troubleshooting

**YouTube answered with HTTP 403**

Enable the YouTube Data API v3 in the Google Cloud project that owns the key.

**Telegram answered with HTTP 400 or 403**

Send your bot a message first, or add it to the group, then check the chat ID.

**Discord or Slack answered with HTTP 404**

The webhook was deleted. Create a new one and update the automation.

## Versions

- 1.0.0 (2026-12-29): First release.

License: MIT
