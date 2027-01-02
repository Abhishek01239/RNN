# YouTube Video Upload

Uploads one video from a direct link with its title, description and tags. Each link is uploaded once, even if you run it again.

## What it does

- Uploads large files in a stream
- Sets title, description, tags and visibility
- Refuses to upload the same link twice

## How it works

1. A short-lived token is created from your refresh token.
2. The video is downloaded, then sent to YouTube.
3. The video link is shown in the run summary.

## Before you start

- A YouTube channel to log in with, or your own Google Cloud project with the YouTube Data API enabled.
- Only for your own project: an OAuth client and a refresh token with the youtube.upload scope.

## Settings

| Key | Setting | Type | Required |
| --- | --- | --- | --- |
| `use_login` | YouTube account | oauth | No |
| `youtube_client_id` | Google OAuth client ID | secret | Yes, if shown |
| `youtube_client_secret` | Google OAuth client secret | secret | Yes, if shown |
| `youtube_refresh_token` | YouTube refresh token | secret | Yes, if shown |
| `video_url` | Direct video link | text | Yes |
| `title` | Title | text | Yes |
| `description` | Description | textarea | No |
| `tags` | Tags | textarea | No |
| `privacy` | Visibility | select | No |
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

- Only upload videos you have the rights to.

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
