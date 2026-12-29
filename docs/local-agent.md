# Local agent design

Not built yet. This is the design to implement next.

## Pairing

1. The user runs the agent. It creates an Ed25519 key pair and shows an 8-character code that is valid for 10 minutes.
2. The user enters the code on the website while logged in.
3. The server stores the agent's public key for that user. Each request from the agent is signed with a time and a one-time number, so it cannot be replayed.

## Jobs

- The agent asks for work over HTTPS. It opens no port.
- A job contains an automation ID, template ID, version, settings and a SHA-256 hash of every file. It never contains a command.
- The server signs jobs with a separate key. Its public half is built into the agent.
- The agent runs a job only if the signature is valid, the template version is published, every hash matches and the user approved this automation once **on the computer**.
- It starts only `main.py`, in its own virtual environment and folder, with a time limit.

## Secrets

The user types them into the agent, which keeps them in the system keychain. The website stores only their names.

## Reports

Start, end, status and one error line with secrets removed. Full logs stay on the computer.

## Database changes

New tables `agents` (user, public key, name, last seen, revoked) and `agent_jobs` (agent, automation, desired state, signature). Add `local-agent` to the `target` check of `user_automations`.
