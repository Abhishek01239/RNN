# Deploying your first automation

This guide uses the [Website Uptime Monitor](/automations/uptime-monitor).

1. Select **Deploy Automation**.
2. Connect GitHub if you have not done so.
3. Enter the websites to check, one per line. Each starts with `https://`.
4. Choose how often it runs.
5. Keep **Create a repository** and **Private** selected.
6. Select **Deploy**.

## What happens next

1. The repository is prepared.
2. Your secrets are encrypted and stored in GitHub.
3. The files are committed in one step.
4. We ask GitHub whether it sees the workflow. Only then does the status become Active.
5. The first run starts, if you asked for it.

If a step fails, the page shows which one and why. Correct the problem and deploy again. It continues in the same repository.

## What is in the repository

```
automations/<name>/
  main.py            the automation
  runtime.py         shared helpers
  config.json        your settings, without secrets
  requirements.txt   Python packages
  README.md
.github/workflows/<name>.yml
```
