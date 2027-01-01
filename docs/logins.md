# Logins

People connect an account by logging in at the service. The site owner registers **one app per service**, once.

Every app uses the same redirect address: `{APP_URL}/api/connect/callback`

After adding keys to the hosting settings, redeploy. `/admin` shows which logins have keys. A service without keys keeps its paste-a-key form, or stays hidden.

| Service | Where to register | Keys | Permissions to add |
| --- | --- | --- | --- |
| Google Sheets, Drive, YouTube | console.cloud.google.com | `GOOGLE_*` | `spreadsheets`, `youtube.upload`, `yt-analytics.readonly`, `openid`, `email`. Drive asks for `drive.readonly`. Enable the Google Sheets API, the Google Drive API, the YouTube Data API v3 and the YouTube Analytics API. |
| Twitch | dev.twitch.tv/console | `TWITCH_*` | None in advance. Client type Confidential. |
| Slack | api.slack.com/apps | `SLACK_*` | `incoming-webhook`. Turn on Incoming Webhooks and public distribution. |
| Discord | discord.com/developers | `DISCORD_*` | None in advance |
| Pinterest | developers.pinterest.com | `PINTEREST_*` (app ID and secret) | `boards:read`, `boards:write`, `pins:read`, `pins:write`, `user_accounts:read` |
| Notion | app.notion.com/developers | `NOTION_*` | A public integration for any workspace |
| Airtable | airtable.com/create/oauth | `AIRTABLE_*` | `data.records:read`, `data.records:write`, `schema.bases:read`, `user.email:read` |
| Dropbox | dropbox.com/developers/apps | `DROPBOX_*` | `account_info.read`, `files.content.read`, `files.content.write` |

## How a run gets access

1. A deployed workflow with `use_login` has `id-token: write` and `LOGIN_URL`. It has no secret for the account.
2. `login_token()` in `runtime.py` asks GitHub for a signed statement about the run, made out to this site.
3. `GET /api/connections/token` checks the signature, issuer, audience and time, then matches the repository's number, branch and workflow file to one automation, and the service to `automation_configurations.logins`.
4. It renews the login if little time is left and returns only the short-lived token.

Slack and Discord logins return a lasting webhook address instead. It is deployed as an ordinary encrypted secret.

## Limits to know

- A Google project in **Testing** ends every login after seven days. Publish it.
- `spreadsheets` and `youtube.upload` are sensitive permissions: until Google has verified the app, people see a warning and at most 100 of them can connect.
- `drive.readonly` is a restricted permission. Before a public launch Google can ask for a yearly security assessment, and it allows only some kinds of apps. The narrower way is `drive.file` with the Google Picker, where people choose each file.
- YouTube keeps uploads private until the project passes its API audit, and one project can upload 100 videos per day for all users together.
- Pinterest apps start with trial access: pins are visible only to their creator.
- If the site's address changes, deployed automations with a login must be redeployed.

## Adding a service

Add an entry to `lib/connect/apps.ts` and one to `lib/integrations/catalog.ts`, then a stand-in to `tests/support/logins.mjs`.

## Stock videos without a key

`GET /api/stock` checks a run the same way, then searches Pexels with `PEXELS_API_KEY`. Pexels allows 200 searches an hour and 20,000 a month, so about 1,500 Shorts a month for all users together. It raises the limit for free when you show that videos are credited. Results are kept for a day.
