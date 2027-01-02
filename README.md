# Automation marketplace (working name: AutoFlow)

A website where people choose a ready-made automation, fill in a form and deploy it to **their own** GitHub Actions or server. Automation code never runs on the website.

- 23 working Python automations, each with a settings schema, documentation and tests
- Deployment to GitHub Actions with OAuth and PKCE, encrypted secrets, one atomic commit, confirmation by GitHub, runs, logs, retry, pause, update and delete
- Docker and source downloads that need no account
- Dashboard, saved connections, community submissions with review, admin area and 13 guides

**Working on the design?** Read [DESIGN.md](DESIGN.md). It shows which file holds each page, colour and button.

## Try it in two minutes

You need Node.js 20.9 or newer.

```sh
npm install
npm run dev
```

Open http://localhost:3000. Without any keys, you can browse, search, read the code and download automations. Accounts and GitHub deployment need the setup below.

## Set up accounts and deployment

Copy the settings file first: `cp .env.example .env`

### 1. Supabase

1. Create a free project at https://supabase.com.
2. Create the tables. In the **SQL Editor**, run the two files in `supabase/migrations` in order. With the Supabase CLI, use `supabase link` and `supabase db push` instead.
3. In **Project settings > API**, copy the URL, the anon key and the service role key into `.env`.
4. In **Authentication > URL Configuration**, set the Site URL to your `APP_URL` and add `APP_URL/auth/confirm` to the redirect URLs.
5. Before launch, set up your own SMTP server in Supabase. The built-in one sends only a few emails per hour.

Logins for Google, Slack and other services are optional: see [docs/logins.md](docs/logins.md).

### 2. GitHub OAuth app

1. Open https://github.com/settings/developers and select **New OAuth App**.
2. Homepage URL: your `APP_URL`. Callback URL: `APP_URL/api/github/callback`.
3. Copy the client ID and a new client secret into `.env`.

Use a separate OAuth app for local work and for the live site, because each has one callback address.

### 3. Encryption key (optional)

Without this, a key is derived from the Supabase service key. Set your own to be able to replace the service key later without reconnecting accounts.

```sh
openssl rand -base64 32
```

Put the result in `ENCRYPTION_KEY` and keep a safe copy. If it changes, everyone has to connect their accounts again.

### 4. First administrator

Sign up on the site, then run this in the Supabase SQL Editor:

```sql
update public.user_roles set role = 'admin'
where user_id = (select id from auth.users where email = 'you@example.com');
```

Open `/admin` and select **Sync official templates**.

## Put it online

Any Node.js host works. On Vercel:

1. Push this folder to a GitHub repository and import it.
2. Add the variables from `.env`, with `APP_URL` set to your real `https://` address.
3. Deploy, then update the addresses in Supabase and the GitHub OAuth app.

Vercel's free plan is for non-commercial use. Check its terms if you plan to earn money with the site. A deployment takes several seconds of server time, so the host must allow requests of up to 60 seconds.

Change the name with `NEXT_PUBLIC_BRAND_NAME` and `NEXT_PUBLIC_BRAND_TAGLINE`. The logo is in `components/header.tsx` and `app/icon.svg`.

## The edition without a server

`npm run build:site` writes `dist-site/`: the same marketplace as plain files, for any static host. People can search, read, set up and download automations. It has no accounts, dashboard or one-click deployment, because those need a server.

## Tests

```sh
pip install -r tests/requirements.txt && playwright install chromium
npm run test:all
```

This also needs Postgres 14 or newer on the machine, or `TEST_DATABASE_URL` pointing to an empty test database.

| Command | What it checks |
| --- | --- |
| `npm test` | Settings, search, workflow files, encryption, schedules, the save-progress step with real git, and Row Level Security in a real Postgres |
| `npm run test:templates` | Every automation, run as it is deployed, against local stand-ins |
| `npm run test:e2e` | The production build in a real browser, from sign-up to deletion |

The browser tests use small stand-ins for Supabase and GitHub (`tests/support`). The GitHub one stores real commits, decrypts real sealed secrets and really starts the committed `main.py`. It is still a stand-in, so do one real deployment before launch.

## Folder map

```
app/            pages and API routes
components/     interface
site/           edition without a server
lib/deploy/     deployment engine: provider interface, GitHub Actions, Docker download
lib/github/     GitHub client and OAuth
lib/integrations/  catalog, connection tests, encrypted storage
lib/templates/  schema, registry, validation, search, code review checks
templates/      automations, plus shared Python helpers in _shared
content/docs/   guides shown on the website
supabase/       database migrations
docs/           architecture, database, local agent design
tests/          unit, integration, templates, e2e
```

Read [docs/architecture.md](docs/architecture.md) and [docs/database.md](docs/database.md) for details, and [docs/status.md](docs/status.md) for known limitations and the roadmap.
