# Automated Research Report Generator

Finds recent arXiv papers and items from feeds you trust, then writes a short report. Each claim points to a numbered source.

## What it does

- Searches arXiv and your own feeds
- Links every claim to a source
- Flags citations that do not exist

## How it works

1. Recent items that match your topic are collected.
2. AI writes a report using only those items.
3. Source numbers are checked, and the list of links is added.

## Before you start

- An API key from an AI provider.

## Settings

| Key | Setting | Type | Required |
| --- | --- | --- | --- |
| `topic` | Topic | text | Yes |
| `feeds` | RSS feeds to include | textarea | No |
| `use_arxiv` | Search arXiv papers | checkbox | No |
| `max_sources` | Most sources | number | No |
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

- Open the sources before you rely on a claim. AI can misread them.

## Costs

The AI provider may charge you per request. Check its free tier and prices first.

## Troubleshooting

**The AI provider answered with HTTP 401 or 403**

The API key is wrong or has no access to that model. Create a new key and update the automation.

**The AI provider answered with HTTP 429**

You reached a rate limit or free quota. Run it less often or use another model.

**No sources matched**

Use fewer or broader words in the topic, or add RSS feeds.

## Versions

- 1.0.0 (2026-12-29): First release.

License: MIT
