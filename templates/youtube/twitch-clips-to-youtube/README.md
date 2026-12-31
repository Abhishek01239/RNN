# Twitch Clips to YouTube Shorts

Finds the most watched new clips of the channels and games you choose, makes vertical Shorts or one longer video from them, credits the streamer and uploads to your YouTube channel.

## What it does

- Picks the most watched new clips by channel and game
- Keeps the loudest part of a long clip
- Makes a 1080 x 1920 Short with a title and the streamer's name
- Can join several clips into one longer video
- Uploads the number you choose per day, with hours between them
- Never uploads a clip twice

## How it works

1. Twitch lists the clips of each channel from the last days.
2. Clips are filtered by game and views, and sorted by views.
3. Twitch's official download gives the video, if you own the channel or are its Editor.
4. ffmpeg cuts, reframes and evens out the sound.
5. The result goes to YouTube with a link to the clip and the streamer.

## Before you start

- A Twitch account that owns the channel, or that the streamer added as an Editor.
- A YouTube channel to log in with.
- Clips on the Twitch channel. This automation uses existing clips and does not record streams.

## Settings

| Key | Setting | Type | Required |
| --- | --- | --- | --- |
| `use_twitch_login` | Twitch account | oauth | No |
| `twitch_client_id` | Twitch client ID | secret | Yes, if shown |
| `twitch_client_secret` | Twitch client secret | secret | Yes, if shown |
| `twitch_refresh_token` | Twitch refresh token | secret | Yes, if shown |
| `use_login` | YouTube account | oauth | No |
| `youtube_client_id` | Google OAuth client ID | secret | Yes, if shown |
| `youtube_client_secret` | Google OAuth client secret | secret | Yes, if shown |
| `youtube_refresh_token` | YouTube refresh token | secret | Yes, if shown |
| `streamers` | Twitch channels | textarea | No |
| `games` | Games | textarea | No |
| `shorts_per_day` | Shorts per day | number | Yes |
| `videos_per_day` | Longer videos per day | number | Yes |
| `clips_per_video` | Clips in each longer video | number | No |
| `short_seconds` | Longest Short, in seconds | number | No |
| `layout` | Vertical layout | select | No |
| `show_title` | Write the title on the Short | checkbox | No |
| `days_back` | Use clips from the last days | number | No |
| `min_views` | Fewest views a clip needs | number | No |
| `use_ai` | Write better titles with AI | checkbox | No |
| `ai_base_url` | AI provider address | text | Yes, if shown |
| `ai_model` | AI model | text | Yes, if shown |
| `ai_api_key` | AI API key | secret | Yes, if shown |
| `captions` | Add captions of what is said | checkbox | No |
| `speech_model` | Speech model | text | Yes, if shown |
| `visibility` | Visibility | select | No |
| `hours_between` | Hours between videos | number | No |
| `made_for_kids` | These videos are made for kids | checkbox | No |
| `have_permission` | I own these clips or have the streamer's permission to upload them | checkbox | Yes |

Secrets are never written to `config.json`. The code reads them from environment variables: `SECRET_TWITCH_CLIENT_ID`, `SECRET_TWITCH_CLIENT_SECRET`, `SECRET_TWITCH_REFRESH_TOKEN`, `SECRET_YOUTUBE_CLIENT_ID`, `SECRET_YOUTUBE_CLIENT_SECRET`, `SECRET_YOUTUBE_REFRESH_TOKEN`, `SECRET_AI_API_KEY`.

## Run it yourself

```sh
pip install -r requirements.txt
python main.py
```

Fill in `config.json` first and set the environment variables above.

## Permissions

- Twitch: manage clips on your channel and on channels where you are an Editor. It only lists and downloads.
- YouTube: upload videos (youtube.upload)

## Security

- If you turn on AI, the clip's title and, for captions, its sound are sent to your AI provider.
- Clips can contain music that YouTube blocks or claims.

## Costs

Editing takes about 2 minutes of GitHub time per Short. Three Shorts a day fit in the free minutes of a private repository. AI titles and captions use your own AI key.

## Troubleshooting

**Twitch did not allow these downloads**

Twitch gives files only to the channel's owner and its Editors. Ask the streamer to add you under Roles in their Creator Dashboard, or use your own channel.

**Twitch has no game with this name**

Open the game's page on Twitch and copy its name exactly, for example Grand Theft Auto V.

**No new clips match your settings**

Use more days, fewer views or more games. Someone also has to make clips on the channel.

**The login has ended**

Open Integrations on the site and log in to the account again. You do not have to redeploy.

**The video stays private**

YouTube locks uploads from unverified API projects as private. Request an API audit from Google.

## Versions

- 1.0.0 (2026-12-31): First release.

License: MIT
