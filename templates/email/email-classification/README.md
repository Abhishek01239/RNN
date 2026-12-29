# Automatic Email Classification

Puts each new email into a category folder. Start with keyword rules, and add AI for messages that no rule matches.

## What it does

- Applies your keyword rules first
- Uses AI only if you turn it on
- Copies messages, so the original stays in your inbox

## How it works

1. The first matching rule decides the category.
2. With AI on, unmatched emails are classified by sender, subject and the first lines.
3. In preview mode, you see the result without any change.

## Before you start

- An email account with IMAP and an app password.

## Settings

| Key | Setting | Type | Required |
| --- | --- | --- | --- |
| `imap_host` | Incoming mail server (IMAP) | text | Yes |
| `imap_port` | IMAP port | number | Yes |
| `email_address` | Email address | email | Yes |
| `email_password` | App password | secret | Yes |
| `folder` | Mail folder | text | No |
| `rules` | Rules | textarea | Yes |
| `apply` | Copy emails into folders | checkbox | No |
| `use_ai` | Use AI when no rule matches | checkbox | No |
| `ai_base_url` | AI provider address | text | Yes, if shown |
| `ai_model` | AI model | text | Yes, if shown |
| `ai_api_key` | AI API key | secret | Yes, if shown |
| `days` | Look back this many days | number | No |

Secrets are never written to `config.json`. The code reads them from environment variables: `SECRET_EMAIL_PASSWORD`, `SECRET_AI_API_KEY`.

## Run it yourself

```sh
pip install -r requirements.txt
python main.py
```

Fill in `config.json` first and set the environment variables above.

## Permissions

- Email: read messages, and copy them to folders when you allow it

## Security

- With AI on, the sender, subject and first 1,500 characters go to your AI provider.

## Costs

The AI provider may charge you per request. Check its free tier and prices first.

## Troubleshooting

**The mail server refused the login**

Use an app password, and check that IMAP access is on in your mail settings.

**The AI provider answered with HTTP 401 or 403**

The API key is wrong or has no access to that model. Create a new key and update the automation.

**The AI provider answered with HTTP 429**

You reached a rate limit or free quota. Run it less often or use another model.

## Versions

- 1.0.0 (2026-12-29): First release.

License: MIT
