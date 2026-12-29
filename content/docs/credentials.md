# Managing API credentials

## Where each secret is kept

| Secret | Where it is |
| --- | --- |
| Keys you enter while deploying | Encrypted secrets in your GitHub repository. We pass them on and do not store them. |
| Saved connections and your GitHub access | Our database, encrypted with AES-256-GCM |
| Logins, such as Google | Our database, encrypted the same way. A run on GitHub gets a token that ends by itself, and only for the service that automation uses. |
| Keys in a Docker folder | Only the `.env` file on your server. The website never asks for them. |

Secrets never go into `config.json`, the workflow file, the code or our logs.

## Changing a key

1. Open the automation and select **Edit settings**.
2. Select **Replace** next to the key and enter the new one.
3. Select **Save and redeploy**.

We cannot show a stored key, because GitHub does not let anyone read it back.

If you change a saved connection, redeploy each automation that uses it. Each one has its own copy.

## Logins

If a login ends, open [Integrations](/integrations) and log in again. You do not have to redeploy. **Disconnect** stops every automation that uses it. Slack and Discord logins give a channel address, which is copied into your repository like a key.

## If a key leaks

Delete it at the service that issued it first. Then create a new one and redeploy.
