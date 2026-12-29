# Document Summarizer

Summarizes a PDF, text or Markdown document. Long documents are read in parts, so nothing at the end is ignored.

## What it does

- Reads PDF, TXT and Markdown
- Handles long documents in parts
- Writes in the language you choose

## How it works

1. Text is taken from the document.
2. Long text is summarized in parts, then combined.
3. The summary is shown in the run and saved as a file.

## Before you start

- An API key from an AI provider.

## Settings

| Key | Setting | Type | Required |
| --- | --- | --- | --- |
| `document_file` | Document | file | No |
| `document_url` | Or a link to the document | text | No |
| `length` | Length | select | No |
| `language` | Language of the summary | text | No |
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

- The document's text is sent to your AI provider.
- An uploaded document is committed to your repository. Use a private repository for private files.

## Costs

The AI provider may charge you per request. Check its free tier and prices first.

## Troubleshooting

**The AI provider answered with HTTP 401 or 403**

The API key is wrong or has no access to that model. Create a new key and update the automation.

**The AI provider answered with HTTP 429**

You reached a rate limit or free quota. Run it less often or use another model.

**The document has almost no text**

It is probably a scan. Run text recognition on it first.

## Versions

- 1.0.0 (2026-12-29): First release.

License: MIT
