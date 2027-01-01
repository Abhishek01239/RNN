# Status

## Known limitations

- **Little use with real accounts yet.** Sign-up, GitHub deployment, runs, and the Twitch, YouTube and GitHub logins work on the live site. A real YouTube upload and the other logins were tested only against strict stand-ins.
- **The Docker folder was not built in a container** while developing, because no Docker service was available. Its files and scheduler are tested.
- **GitHub's `repo` permission is broad.** OAuth apps have nothing narrower for private repositories. A GitHub App would limit access to chosen repositories. The token code already supports its expiring tokens.
- **Logins need one app per service.** See `docs/logins.md` for the setup and for the limits before Google, YouTube and Pinterest approve an app.
- **Run states refresh when someone opens a page**, not in the background. There are no push updates or failure emails from the website.
- **Notion, Airtable and Dropbox** can be connected, but no official automation uses them yet.
- **Google Calendar and WordPress** are marked as coming soon.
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
4. Calendar and Gmail logins, each with an automation that needs it
5. Sandboxed test runs for community templates in a separate GitHub repository
6. More automations for the empty categories
