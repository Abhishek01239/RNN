# Twitch Clips to YouTube Shorts

Picks the best new clips of the channels and games you choose, finds the best moment, edits it with facecam, captions, zooms and a headline, uploads it to your YouTube channel, and learns from how your Shorts perform.

## What it does

- Finds the best 15 to 45 seconds from sound, movement and speech
- Puts the facecam on top of the gameplay
- Adds coloured captions, a headline and the streamer's name
- Zooms in on loud moments and plays at 1.2x speed
- Joins clips into long videos of 20 to 40 minutes, or shorter if you want
- Learns from YouTube Analytics which editing keeps people watching
- Uploads the number you choose per day, and never the same clip twice

## How it works

1. Twitch lists the clips made since you deployed. The most watched ones come first. Older clips are used only if you choose that.
2. Twitch's official download gives the video, if you own the channel or are its Editor.
3. Speech is turned into text, and AI can score the clip if you turn that on.
4. ffmpeg makes a 1080 x 1920 Short with even sound at -14 LUFS.
5. YouTube publishes the videos with hours between them.
6. After three days, views, share watched and new subscribers become a score for the editing that was used.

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
| `long_minutes` | Shortest length of a longer video, in minutes | number | No |
| `captions` | Add captions | checkbox | No |
| `show_title` | Write the headline on the Short | checkbox | No |
| `learn` | Learn from my YouTube results | checkbox | No |
| `layout` | Layout when there is no facecam | select | No |
| `punch_ins` | Zoom in on loud moments | checkbox | No |
| `headline_font` | Headline font | select | No |
| `caption_font` | Caption font | select | No |
| `start_from` | Which clips to use | select | No |
| `days_back` | Use clips from the last days | number | No |
| `min_views` | Fewest views a clip needs | number | No |
| `use_ai` | Use AI to pick clips and write titles | checkbox | No |
| `ai_base_url` | AI provider address | text | Yes, if shown |
| `ai_model` | AI model | text | Yes, if shown |
| `ai_api_key` | AI API key | secret | Yes, if shown |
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
- YouTube: upload videos (youtube.upload) and read your channel's analytics (yt-analytics.readonly)

## Security

- If you turn on AI, the clip's title and speech are sent to your AI provider as text.
- Clips can contain music that YouTube blocks or claims.

## Costs

Plan about 5 minutes of GitHub time per Short, and 20 or more for a long video. Three Shorts a day use about 450 of the 2,000 free minutes of a private repository.

## Troubleshooting

**Twitch did not allow these downloads**

Twitch gives files only to the channel's owner and its Editors. Ask the streamer to add you under Roles in their Creator Dashboard, or use your own channel.

**Twitch has no game with this name**

Open the game's page on Twitch and copy its name exactly, for example Grand Theft Auto V.

**No new clips match your settings**

By default only clips made after you deployed are used, so someone has to make a clip on the channel first. You can also choose older clips, fewer views or more games.

**Learning is waiting**

Shorts must be public for three days first. If analytics is not allowed, log in to YouTube again on Integrations and tick every box.

**No long video today**

There were not enough new clips yet. They add up from day to day. You can also use more channels or a shorter length.

**The login has ended**

Open Integrations on the site and log in to the account again. You do not have to redeploy.

**The video stays private**

YouTube locks uploads from unverified API projects as private. Request an API audit from Google.

## Versions

- 2.1.0 (2026-12-31): Uses only clips made after you deploy, unless you choose older ones. Deploying uploads nothing by itself.
- 2.0.0 (2026-12-31): Facecam layout, best-moment finder, captions without a key, zooms, long videos of 20 to 40 minutes, and learning from YouTube Analytics.
- 1.0.0 (2026-12-31): First release.

License: MIT
