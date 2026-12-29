# Architecture

## From a click to a running workflow

1. `components/deploy-form.tsx` builds the form from `schema.json` and checks it in the browser.
2. `POST /api/automations` checks the origin, session, rate limit and settings again.
3. `lib/deploy/service.ts` records the automation and a deployment with its steps, then answers. The work continues after the response, and the page polls the steps.
4. `lib/deploy/github-actions.ts` prepares the repository, seals secrets with the repository's public key, makes one commit, and asks GitHub for the workflow.
5. The status turns `active` only when GitHub returns the workflow.

Every step can be repeated. A second attempt reuses the repository and skips the commit when nothing changed. A unique index allows one running deployment per automation, and one that was cut off is released after ten minutes.

## Adding an execution environment

Implement `DeploymentProvider` from `lib/deploy/types.ts`, add it to `providers` in `lib/deploy/service.ts`, and allow its name in the `target` check of `user_automations`. The dashboard uses only the interface.

## Templates

Official templates are folders in `templates/`. Community templates are rows in `template_versions`. `lib/templates/registry.ts` checks both with the same schema and leaves out broken ones.

The workflow is generated, and not stored in each template, so a fix reaches all of them. Settings go to `config.json` and are never placed in the workflow's scripts, which rules out script injection. GitHub's actions are pinned to commit hashes.

## Secrets

| Secret | Path |
| --- | --- |
| Typed while deploying | Browser, server memory, sealed, GitHub. Never written to our database or logs. |
| Saved connection, GitHub token | AES-256-GCM in `integration_credentials`, tied to the user and integration. Only the server role can read the table. |
| Docker download | Never sent. The API refuses secret values. |

## Requests

`route()` in `lib/api.ts` wraps every API route: sign-in, role, `Origin` check, rate limit, validation and safe errors. The browser never talks to Supabase, so session cookies are `httpOnly`.

Reads for pages use the user's own session, so Row Level Security applies. Writes about deployments use the server role and always filter by the user's ID.
