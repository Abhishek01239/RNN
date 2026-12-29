# Managing deployments

Open [My automations](/dashboard) and select **Manage**.

| Button | What it does |
| --- | --- |
| Run now | Asks GitHub to start a run |
| Pause | Turns the schedule off on GitHub |
| Resume | Turns it on again |
| Edit settings | Changes settings, keys or the schedule, then redeploys |
| Retry | Runs a failed run again |
| Cancel | Stops a run in progress |
| Delete | Removes the files, workflow and secrets from your repository |

The status is what GitHub reports. If you change a workflow on GitHub itself, the dashboard shows it after the next refresh.

## Updates

When a newer version of a template exists, the automation's page says so. Open **Edit settings** and save to update. Your settings, keys and progress stay.

Changes you made by hand to files in the automation's folder are replaced by a redeploy. Git keeps the earlier versions.
