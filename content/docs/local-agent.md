# Installing the local agent

**The local agent is not available yet.** This page explains the plan and what you can do today.

## Run an automation on your computer today

1. Install [Python 3.12 or newer](https://www.python.org/downloads/).
2. On the automation's page, select **Download ZIP** and unpack it.
3. Fill in `config.json`.
4. In a terminal, open the folder and run:

   ```sh
   pip install -r requirements.txt
   SECRET_API_KEY="your key" python main.py
   ```

   On Windows PowerShell, set secrets with `$env:SECRET_API_KEY="your key"` first. Each README lists the names.

## How the agent will work

- You pair it with a short code, and it gets its own key that you can revoke.
- It asks the server for jobs. The server cannot open a connection to your computer.
- Each job is signed and names an approved template version. The agent checks the signature and the files before it runs anything.
- Secrets stay in your computer's keychain. The server receives only the status.

The technical design is in `docs/local-agent.md` in the source code.
