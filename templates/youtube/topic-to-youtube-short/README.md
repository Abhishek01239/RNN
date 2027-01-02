# Topic to YouTube Short

Picks a topic, writes a script from its Wikipedia article, checks the facts, speaks it, adds real photos and captions, and uploads it to your YouTube channel. You need no keys and no camera.

## What it does

- Writes a new script every day about the subject you choose
- Uses only facts from a Wikipedia article, and checks each line against it
- Speaks with a natural voice
- Adds moving photos of the real thing, captions and a headline
- Uploads the Short and keeps a copy of the file
- Never uses the same topic twice

## How it works

1. Wikipedia gives an article your channel has not used yet.
2. An open AI model writes the script on GitHub's computer. No AI account is needed.
3. The same model checks each line against the article. Lines without proof are changed or left out.
4. An open voice model speaks the script.
5. Wikimedia Commons gives free photos of the topic and of what each line talks about. The photographers are credited.
6. ffmpeg joins them into a 1080 x 1920 Short, and YouTube receives it.

## Before you start

- A YouTube channel to log in with.

## Settings

| Key | Setting | Type | Required |
| --- | --- | --- | --- |
| `niche` | What your channel is about | select | Yes |
| `custom_niche` | Your own subject | text | Yes, if shown |
| `topics` | Topics to make first | textarea | No |
| `use_login` | YouTube account | oauth | No |
| `youtube_client_id` | Google OAuth client ID | secret | Yes, if shown |
| `youtube_client_secret` | Google OAuth client secret | secret | Yes, if shown |
| `youtube_refresh_token` | YouTube refresh token | secret | Yes, if shown |
| `shorts_per_day` | Shorts per day | number | Yes |
| `length` | Length | select | No |
| `voice` | Voice | select | No |
| `captions` | Add captions | checkbox | No |
| `style` | Wishes for the script | textarea | No |
| `learn` | Learn from my YouTube results | checkbox | No |
| `use_ai` | Use my own AI key for better scripts | checkbox | No |
| `ai_base_url` | AI provider address | text | Yes, if shown |
| `ai_model` | AI model | text | Yes, if shown |
| `ai_api_key` | AI API key | secret | Yes, if shown |
| `visibility` | Visibility | select | No |
| `hours_between` | Hours between videos | number | No |
| `made_for_kids` | My channel is for small children | checkbox | No |

Secrets are never written to `config.json`. The code reads them from environment variables: `SECRET_YOUTUBE_CLIENT_ID`, `SECRET_YOUTUBE_CLIENT_SECRET`, `SECRET_YOUTUBE_REFRESH_TOKEN`, `SECRET_AI_API_KEY`.

## Run it yourself

```sh
pip install -r requirements.txt
python main.py
```

Fill in `config.json` first and set the environment variables above.

## Permissions

- YouTube: upload videos (youtube.upload) and read your channel's analytics (yt-analytics.readonly)

## Security

- The fact check lowers mistakes but cannot rule them out. Watch each Short before you make it public.
- YouTube does not pay for mass-produced or repetitive videos. Add your own ideas under Topics and Wishes.

## Costs

Everything it uses is free. One Short takes about 15 minutes of GitHub time, so one a day uses about 450 of the 2,000 free minutes of a private repository.

## Troubleshooting

**The video stays private**

YouTube locks uploads from unverified API projects as private. Until the site is approved, download the file from the run on GitHub and upload it yourself.

**Wikipedia is too busy now**

Its servers were busy. Run it again later.

**The free models could not be downloaded**

The download servers were busy. Run it again later.

**Too little of this script could be proven**

The article did not fit. The next run tries another topic.

**The login has ended**

Open Integrations on the site and log in to YouTube again. You do not have to redeploy.

## Versions

- 1.2.0 (2027-01-02): Finds photos without Wikimedia's search, which was too busy for GitHub's computers. Checks for photos before it writes the script.
- 1.1.0 (2027-01-01): Real photos from Wikimedia Commons instead of stock videos, so no key is needed anywhere.
- 1.0.0 (2027-01-01): First release.

License: MIT
