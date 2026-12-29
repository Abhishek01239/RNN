# AI Image Generation Workflow

Creates an image for each prompt in your list and saves them on the run. Works with providers that offer an OpenAI-compatible image API.

## What it does

- Works through prompts in order
- Adds your house style to each prompt
- Limits images per run to control cost

## How it works

1. Unused prompts are picked, up to your limit.
2. Each is sent to the image API with your style.
3. Images are attached to the run.

## Before you start

- An API key from a provider with an image model.

## Settings

| Key | Setting | Type | Required |
| --- | --- | --- | --- |
| `prompts` | Image prompts | textarea | Yes |
| `style` | Style for every image | text | No |
| `size` | Size | select | No |
| `max_images` | Images per run | number | No |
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

## Costs

Image models are often paid. Check the price per image first.

## Troubleshooting

**The AI provider answered with HTTP 401 or 403**

The API key is wrong or has no access to that model. Create a new key and update the automation.

**The AI provider answered with HTTP 429**

You reached a rate limit or free quota. Run it less often or use another model.

## Versions

- 1.0.0 (2026-12-29): First release.

License: MIT
