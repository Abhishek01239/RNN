# YouTube Scheduled Publishing

Reads a CSV list of videos, uploads each as private and lets YouTube publish it at the time you set.

## What it does

- Uploads the next videos in your list
- Lets YouTube publish at the exact time
- Remembers what is already uploaded

## How it works

1. The list needs the columns id, video_url, title and publish_at. description and tags are optional.
2. Videos are uploaded in list order, up to your limit per run.
3. YouTube makes each one public at its publish_at time.

## Before you start

- A YouTube channel to log in with, or your own Google Cloud project with the YouTube Data API enabled.
- Only for your own project: an OAuth client and a refresh token with the youtube.upload scope.
- A public CSV link with your video list.

## Settings

| Key | Setting | Type | Required |
| --- | --- | --- | --- |
| `use_login` | YouTube account | oauth | No |
| `youtube_client_id` | Google OAuth client ID | secret | Yes, if shown |
| `youtube_client_secret` | Google OAuth client secret | secret | Yes, if shown |
| `youtube_refresh_token` | YouTube refresh token | secret | Yes, if shown |
| `queue_url` | Link to the video list (CSV) | text | Yes |
| `max_per_run` | Videos per run | number | No |
| `made_for_kids` | My channel is for small children | checkbox | No |

Secrets are never written to `config.json`. The code reads them from environment variables: `SECRET_YOUTUBE_CLIENT_ID`, `SECRET_YOUTUBE_CLIENT_SECRET`, `SECRET_YOUTUBE_REFRESH_TOKEN`.

## Run it yourself

```sh
pip install -r requirements.txt
python main.py
```

Fill in `config.json` first and set the environment variables above.

## Permissions

- YouTube: upload videos (youtube.upload)

## Security

- Anyone with the CSV link can read your video list.

## Costs

Uploads count toward your Google project's daily YouTube API quota.

## Troubleshooting

**The login has ended**

Open Integrations on the site and log in to the account again. You do not have to redeploy.

**Google sign-in answered with HTTP 400**

The refresh token expired. Tokens from a Google project in Testing mode last 7 days; publish the consent screen and create a new one.

**The video stays private**

YouTube locks uploads from unverified API projects as private. Request an API audit from Google.

## Versions

- 1.1.0 (2026-12-29): You can log in to the account instead of creating your own key.
- 1.0.0 (2026-12-29): First release.

License: MIT
