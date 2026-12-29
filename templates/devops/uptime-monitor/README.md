# Website Uptime Monitor

Checks a list of web addresses on a schedule. It alerts you only when something changes, so one outage means one message, not fifty. Needs no accounts if you only want the report in your run history.

## What it does

- Checks up to 50 web addresses
- Measures response time
- Alerts when a site goes down, and again when it recovers

## How it works

1. Each run requests every address with a time limit.
2. The result is compared with the last run, stored in state.json.
3. A message goes out only for sites whose status changed.

## Settings

| Key | Setting | Type | Required |
| --- | --- | --- | --- |
| `urls` | Websites to check | textarea | Yes |
| `timeout_seconds` | Seconds to wait before a site counts as down | number | No |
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

## Security

- Website addresses are saved in config.json in your repository. Use a private repository if they are not public.

## Troubleshooting

**Telegram answered with HTTP 400 or 403**

Send your bot a message first, or add it to the group, then check the chat ID.

**Discord or Slack answered with HTTP 404**

The webhook was deleted. Create a new one and update the automation.

## Versions

- 1.0.0 (2026-12-29): First release.

License: MIT
