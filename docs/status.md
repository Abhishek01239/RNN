# Status

## Known limitations

- **Not yet tested with a live Supabase project or GitHub account.** Tests use a real Postgres and strict stand-ins. Do one real deployment before launch.
- **The Docker folder was not built in a container** while developing, because no Docker service was available. Its files and scheduler are tested.
- **GitHub's `repo` permission is broad.** OAuth apps have nothing narrower for private repositories. A GitHub App would limit access to chosen repositories. The token code already supports its expiring tokens.
- **Google tools use a service account or the user's own OAuth client.** One-click Google login needs Google's app verification for these permissions.
- **Run states refresh when someone opens a page**, not in the background. There are no push updates or failure emails from the website.
- **Saved connections** exist for GitHub, Google Sheets, Telegram, Discord, Notion and Airtable. The last two have no official automation yet.
- **Google Drive, Google Calendar, Dropbox and WordPress** are marked as coming soon.
- **Ten of the 20 categories have no automation yet** and say so.
- **The social media report** covers YouTube only. Content distribution posts to Telegram, Discord and Slack.
- **Email automations need password access (IMAP and SMTP).** Accounts that allow only OAuth do not work.
- **Database automations support Postgres**, including Supabase.
- **Guides are edited as files**, not in the admin area.
- **Automatic checks of community code** help the reviewer and cannot prove that code is safe. There is no sandboxed test run yet.

## Roadmap

1. First live deployment, then a GitHub App in place of the OAuth app
2. Background refresh of run states with signed webhooks, and failure alerts
3. Local agent, following `docs/local-agent.md`
4. Google OAuth, then Drive, Calendar and Gmail without app passwords
5. Sandboxed test runs for community templates in a separate GitHub repository
6. More automations for the empty categories
