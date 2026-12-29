# AI Article Generator

Takes the next topic from your list and writes a structured draft for you to review. It does not publish anything.

## What it does

- Works through your topics one by one
- Plans an outline before writing
- Marks facts to check

## How it works

1. The next unused topic is picked.
2. AI writes an outline, then the draft.
3. The draft is saved as a Markdown file on the run.

## Before you start

- An API key from an AI provider.

## Settings

| Key | Setting | Type | Required |
| --- | --- | --- | --- |
| `topics` | Topics | textarea | Yes |
| `audience` | Who it is for | text | Yes |
| `tone` | Tone | select | No |
| `word_count` | Words | number | No |
| `instructions` | Extra instructions | textarea | No |
| `ai_base_url` | AI provider address | text | Yes |
| `ai_model` | AI model | text | Yes |
| `ai_api_key` | AI API key | secret | Yes |

Secrets are never written to `config.json`. The code reads them from environment variables: `SECRET_AI_API_KEY`.

## Run it yourself

```sh
pip install -r requirements.txt
python main.py
```

Fill in `config.json` first and set the environment variables above.

## Security

- Review every draft before you publish it. AI can state wrong facts.

## Costs

The AI provider may charge you per request. Check its free tier and prices first.

## Troubleshooting

**The AI provider answered with HTTP 401 or 403**

The API key is wrong or has no access to that model. Create a new key and update the automation.

**The AI provider answered with HTTP 429**

You reached a rate limit or free quota. Run it less often or use another model.

## Versions

- 1.0.0 (2026-12-29): First release.

License: MIT
