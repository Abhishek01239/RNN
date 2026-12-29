# Security and privacy

## What we store

- Your email address and name
- The settings of your automations, without secrets
- Deployment steps, and the status, time and error line of each run
- Saved connections and logins, encrypted

## What we do not store

- Secrets you enter while deploying
- Logs. They are read from GitHub when you open them.
- The files your automations process

## How your data is protected

- The database lets each account read only its own rows.
- Encrypted connections can be opened only by the server, and only for their owner.
- Login cookies cannot be read by scripts on the page.
- A run that uses a login proves which repository, branch and workflow it is with a statement signed by GitHub. Only then does it get a short-lived token, and only for the service you chose.
- Automations never run on our servers. Submitted community code is read, not executed.
- Workflows use fixed versions of GitHub's own actions and have the smallest permission that works.

## What to know about your repository

If you choose a public repository, anyone can read your settings, uploaded files, logs and saved results. Secrets stay hidden. Private is the default.

Community templates are reviewed, but no review finds everything. Read the source before you give one access to an important account.

## Logins

An automation with a login can do what that login allows, so the site keeps working access to the account while it is connected. Disconnect it on [Integrations](/integrations) when you no longer need it. Read the [privacy policy](/docs/privacy) for what each login is used for.

## Deleting your data

**Account**, then **Delete my account**, removes everything listed above and withdraws our access to GitHub and, where the service allows it, to your other logins. Automations in your repositories are yours and keep running, so delete them first if you want them to stop.
