# Connecting GitHub

1. Open [Integrations](/integrations) and select **Connect GitHub**.
2. Check the permissions on GitHub, then authorize.
3. You come back here, and your GitHub name appears.

## What we ask for

| Permission | Why |
| --- | --- |
| `repo` | Create a repository, commit files, store secrets, start runs and read logs |
| `workflow` | Add and update workflow files |

GitHub's OAuth permissions are broad: `repo` covers all repositories you can access. {{brand}} changes only the repository you choose, and only the automation's own folder and workflow. If you want a hard limit, use a separate GitHub account for your automations.

## Disconnecting

**Disconnect** deletes our copy of the token and withdraws our access on GitHub. Your automations keep running, but you cannot manage them here until you connect again.
