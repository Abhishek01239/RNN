# Connecting external tools

<!-- account -->
There are three ways to give an automation access to a tool.

**Log in.** Where you see **Connect**, log in at the service and approve. There is no key to create. The renewal code stays with us, encrypted, and each run on GitHub borrows a short-lived token for the one service it uses. Your repository holds no password. This works for automations that {{brand}} deploys to GitHub.

**Saved connection.** On [Integrations](/integrations), paste a key for Google Sheets, Telegram or Discord once and reuse it. We test it first, then store it encrypted.

**In the automation.** Enter the key while you deploy. It goes to your repository's secrets, and we keep no copy.

<!-- /account -->
## Telegram

1. Message [@BotFather](https://t.me/BotFather), send `/newbot` and copy the token.
2. Send your new bot any message. Bots cannot write to you first.
3. Find your chat ID with [@userinfobot](https://t.me/userinfobot).

## Google Sheets with your own key

1. In [Google Cloud](https://console.cloud.google.com/), create a project and enable the **Google Sheets API**.
2. Create a **service account**, then a **JSON key** for it.
3. Copy the `client_email` from the file and share your spreadsheet with it as an Editor.
4. Paste the whole file into the form.

The account sees only the sheets you share with it.

## Email

Use an **app password**, not your normal one. In Gmail, turn on 2-Step Verification, then open [App passwords](https://myaccount.google.com/apppasswords). Some providers, including Microsoft for many accounts, no longer allow password access to mail. Those accounts do not work with the email automations.

## AI providers

Any OpenAI-compatible API works. You need its address, a model name and a key, all from your provider's console.

## Your own server

The [Website Form to Google Sheets](/automations/website-form-to-google-sheets) automation can start when your server sends an event:

```sh
curl -X POST https://api.github.com/repos/OWNER/REPO/dispatches \
  -H "Authorization: Bearer $GITHUB_TOKEN" \
  -H "Accept: application/vnd.github+json" \
  -d '{"event_type":"form-submission","client_payload":{"name":"Asha","email":"asha@example.com"}}'
```

Send this from a server, never from a web page. A token in a web page is public.
