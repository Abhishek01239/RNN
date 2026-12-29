# Pinterest Scheduled Publishing

Reads a CSV list of pins and publishes the ones that are due to your Pinterest board.

## What it does

- Publishes pins when they are due
- Adds title, description, link and alt text
- Never publishes the same pin twice

## How it works

1. The list needs the columns id, image_url, title and publish_at. description, link and alt_text are optional.
2. Pins whose time has passed are published, oldest first.
3. Published IDs are remembered.

## Before you start

- A Pinterest account to log in with, or your own Pinterest developer app and a refresh token.
- A public CSV link with your pins.

## Settings

| Key | Setting | Type | Required |
| --- | --- | --- | --- |
| `use_login` | Pinterest account | oauth | No |
| `pinterest_app_id` | Pinterest app ID | secret | Yes, if shown |
| `pinterest_app_secret` | Pinterest app secret | secret | Yes, if shown |
| `pinterest_refresh_token` | Pinterest refresh token | secret | Yes, if shown |
| `board_id` | Board ID | text | Yes |
| `queue_url` | Link to the pin list (CSV) | text | Yes |
| `max_per_run` | Pins per run | number | No |

Secrets are never written to `config.json`. The code reads them from environment variables: `SECRET_PINTEREST_APP_ID`, `SECRET_PINTEREST_APP_SECRET`, `SECRET_PINTEREST_REFRESH_TOKEN`.

## Run it yourself

```sh
pip install -r requirements.txt
python main.py
```

Fill in `config.json` first and set the environment variables above.

## Permissions

- Pinterest: read boards and create pins

## Troubleshooting

**The login has ended**

Open Integrations on the site and log in to the account again. You do not have to redeploy.

**Pinterest answered with HTTP 403**

Apps with Trial access cannot publish public pins. Request Standard access from Pinterest.

**Pinterest sign-in answered with HTTP 401**

The refresh token expired. Create a new one.

## Versions

- 1.1.0 (2026-12-29): You can log in to the account instead of creating your own key.
- 1.0.0 (2026-12-29): First release.

License: MIT
