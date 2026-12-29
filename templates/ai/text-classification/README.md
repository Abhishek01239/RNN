# Text Classification

Adds a category to each row of a CSV, such as the topic of a review or the urgency of a support message.

## What it does

- Labels rows in batches to save requests
- Accepts only labels from your list
- Counts the rows per label

## How it works

1. Rows are sent to the AI in groups of 20.
2. Every answer is checked against your label list.
3. A copy of the CSV with a label column is saved.

## Before you start

- An API key from an AI provider.

## Settings

| Key | Setting | Type | Required |
| --- | --- | --- | --- |
| `csv_file` | CSV file | file | No |
| `csv_url` | Or a link to the CSV | text | No |
| `text_column` | Column with the text | text | Yes |
| `labels` | Labels | textarea | Yes |
| `max_rows` | Most rows to label | number | No |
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

- The text column is sent to your AI provider. Remove personal data you do not want to share.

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
