import "server-only";
import { randomUUID } from "node:crypto";
import { brand } from "../brand";
import { env } from "../env";
import { AppError } from "../errors";
import { githubFor } from "../github/connection";
import { loginApps } from "../connect/apps";
import { listConnections, loadCredential, setConnectionStatus, type Connection } from "../integrations/store";
import { log } from "../log";
import { scheduleProblem, toCron, type Schedule } from "../schedule";
import { adminClient, audit, must } from "../supabase/server";
import { validateConfig, type ConfigInput, type ConfigResult } from "../templates/config";
import { getTemplate, syncOfficial } from "../templates/registry";
import type { Template } from "../templates/schema";
import { automationFiles, secretName, workflowYaml } from "./files";
import { GitHubActions } from "./github-actions";
import type { DeploymentProvider, Location, RepoChoice, Step } from "./types";

export interface Automation {
  id: string; user_id: string; template_id: string; template_version: string; name: string; slug: string; target: string;
  status: "deploying" | "active" | "paused" | "failed" | "removed"; status_detail: string | null; location: Partial<Location>;
  cron: string | null; timezone: string; last_synced_at: string | null; created_at: string;
}
export interface DeployRequest { name: string; config: ConfigInput; schedule: Schedule; repo: RepoChoice; runNow: boolean }

/** Every environment is created here, so a new target needs one more line and its own provider. */
const providers: Record<string, (userId: string) => Promise<DeploymentProvider>> = {
  "github-actions": async (userId) => new GitHubActions(await githubFor(userId), process.env.GITHUB_API_URL ? 50 : 1500),
};
const providerFor = (a: Automation) => providers[a.target]!(a.user_id);
const prefix = (id: string) => `AUTO_${id.slice(0, 8).toUpperCase()}`;
const ready = (a: Automation): Location => {
  if (!a.location.repo || !a.location.workflow) throw new AppError(409, "This automation is not deployed yet.", "not_deployed");
  return a.location as Location;
};

export async function getAutomation(userId: string, id: string): Promise<Automation> {
  if (!/^[0-9a-f-]{36}$/.test(id)) throw new AppError(404, "Automation not found.", "not_found");
  const row = must(await adminClient().from("user_automations").select("*").eq("id", id).eq("user_id", userId).neq("status", "removed").maybeSingle()) as Automation | null;
  if (!row) throw new AppError(404, "Automation not found.", "not_found");
  return row;
}

/** connected: credentials that are copied into the repository as a secret. logins: accounts whose token is lent to each run. */
export function usable(all: Connection[]) {
  const ok = all.filter((c) => c.status === "connected"), lent = (c: Connection) => c.method === "login" && loginApps[c.integration_id]?.kind === "token";
  return { connected: ok.filter((c) => !lent(c)).map((c) => c.integration_id), logins: ok.filter(lent).map((c) => c.integration_id) };
}

async function check(userId: string, t: Template, req: Pick<DeployRequest, "config" | "schedule">, existing?: { values: Record<string, unknown>; secret_keys: string[] }) {
  const { connected, logins } = usable(await listConnections(userId));
  const config = validateConfig(t.fields, req.config, { connected, logins, existingSecrets: existing?.secret_keys, existingFiles: existing?.values });
  const problem = scheduleProblem(req.schedule);
  if (problem) config.errors.schedule = problem;
  if (req.schedule.every !== "manual" && !t.meta.triggers.schedule) config.errors.schedule = "This automation only runs when you start it";
  if (Object.keys(config.errors).length) throw new AppError(400, "Check the highlighted settings.", "invalid_config", config.errors);
  return config;
}

async function resolveSecrets(userId: string, t: Template, config: ConfigResult) {
  const out: Record<string, string> = {};
  for (const [key, input] of Object.entries(config.secrets)) {
    if ("value" in input) out[key] = input.value;
    if ("saved" in input) {
      const value = await loadCredential(userId, t.fields.find((f) => f.key === key)!.integration!);
      if (!value) throw new AppError(409, "A saved connection is missing. Connect it again.", "connection_missing");
      out[key] = value;
    }
  }
  return out;
}

export async function createAutomation(userId: string, templateId: string, req: DeployRequest) {
  const t = await getTemplate(templateId);
  if (!t) throw new AppError(404, "This automation is not in the marketplace.", "not_found");
  if (t.source === "official") await syncOfficial(templateId);
  const config = await check(userId, t, req);
  await providers["github-actions"]!(userId); // stop early when GitHub is not connected
  const id = randomUUID(), db = adminClient();
  const cron = toCron(req.schedule, parseInt(id.slice(0, 4), 16));
  const row = must(await db.from("user_automations").insert({ id, user_id: userId, template_id: templateId, template_version: t.meta.version, name: req.name,
    slug: `${templateId.slice(0, 50)}-${id.slice(0, 8)}`, target: "github-actions", cron, timezone: req.schedule.timezone }).select("*").single()) as Automation;
  must(await db.from("automation_configurations").insert({ automation_id: id, values: config.values, secret_keys: [] }));
  return { id, ...(await execute(row, t, config, req.repo, req.runNow, "deploy")) };
}

export async function updateAutomation(userId: string, id: string, req: Omit<DeployRequest, "repo"> & { repo?: RepoChoice }) {
  const a = await getAutomation(userId, id), db = adminClient();
  const t = await getTemplate(a.template_id);
  if (!t) throw new AppError(409, "This automation was removed from the marketplace, so it cannot be redeployed. Your copy keeps running.", "template_gone");
  if (t.source === "official") await syncOfficial(t.meta.id);
  const saved = must(await db.from("automation_configurations").select("values,secret_keys,logins").eq("automation_id", id).single()) as { values: Record<string, unknown>; secret_keys: string[]; logins: string[] };
  const config = await check(userId, t, req, saved);
  const cron = toCron(req.schedule, parseInt(id.slice(0, 4), 16));
  const next: Automation = { ...a, name: req.name, cron, timezone: req.schedule.timezone, template_version: t.meta.version };
  return { id, ...(await execute(next, t, config, req.repo ?? { mode: "existing", repo: a.location.repo ?? "" }, req.runNow, "redeploy", saved.secret_keys, saved.logins)) };
}

/** Claims the automation, then deploys in the background (`finished`). Records every step. The status turns active only after GitHub confirms the workflow. */
async function execute(a: Automation, t: Template, config: ConfigResult, repo: RepoChoice, runNow: boolean, action: "deploy" | "redeploy", hadSecrets: string[] = [], hadLogins: string[] = []) {
  const db = adminClient(), provider = await providerFor(a);
  // A server that stopped halfway leaves a "running" row behind. Free it after ten minutes.
  must(await db.from("deployment_records").update({ status: "failed", error: "The deployment was interrupted. Deploy again to continue.", error_code: "interrupted", finished_at: new Date().toISOString() })
    .eq("automation_id", a.id).eq("status", "running").lt("created_at", new Date(Date.now() - 600_000).toISOString()));
  const steps: Step[] = provider.steps.map((s) => ({ ...s, state: "waiting" }));
  const created = await db.from("deployment_records").insert({ automation_id: a.id, user_id: a.user_id, action, steps }).select("id").single();
  if (created.error?.code === "23505") throw new AppError(409, "A deployment is already running for this automation. Wait for it to finish.", "deploying");
  const record = must(created) as { id: string };
  const wasPaused = a.status === "paused";
  let located = a.location;
  const work = async () => { try {
    must(await db.from("user_automations").update({ status: "deploying", status_detail: null }).eq("id", a.id));
    const values = await resolveSecrets(a.user_id, t, config);
    const wanted = Object.keys(config.secrets);
    const result = await provider.deploy({
      slug: a.slug, message: `${action === "deploy" ? "Add" : "Update"} ${a.slug}\n\n${t.meta.id} ${t.meta.version}, deployed with ${brand.name}`,
      files: await automationFiles(t, config), keepFiles: Object.values(config.files).filter((f) => f.data === undefined).map((f) => `files/${f.name}`),
      workflow: workflowYaml(t, { slug: a.slug, name: a.name, cron: a.cron, timezone: a.timezone, secretPrefix: prefix(a.id) }, `automations/${a.slug}`, wanted, config.logins.length ? env.appUrl : ""),
      secrets: Object.fromEntries(Object.entries(values).map(([k, v]) => [secretName(prefix(a.id), k), v])),
      staleSecrets: hadSecrets.filter((k) => !wanted.includes(k)).map((k) => secretName(prefix(a.id), k)),
      repo, location: a.location, runNow, paused: wasPaused,
    }, {
      step: async (id, state, detail) => {
        Object.assign(steps.find((s) => s.id === id)!, { state, detail });
        // Recorded as soon as they are in GitHub, so a later failure or removal still cleans them up. The first run needs its logins before we finish.
        if (id === "secrets" && state === "done") must(await db.from("automation_configurations").update({ secret_keys: wanted, logins: [...new Set([...hadLogins, ...config.logins])] }).eq("automation_id", a.id));
        must(await db.from("deployment_records").update({ steps }).eq("id", record.id));
      },
      located: async (location) => { located = location; must(await db.from("user_automations").update({ location }).eq("id", a.id)); },
    });
    must(await db.from("automation_configurations").update({ values: config.values, secret_keys: wanted, logins: config.logins, updated_at: new Date().toISOString() }).eq("automation_id", a.id));
    must(await db.from("user_automations").update({ status: wasPaused ? "paused" : "active", status_detail: null, location: result.location, name: a.name, cron: a.cron, timezone: a.timezone, template_version: a.template_version, last_synced_at: null }).eq("id", a.id));
    must(await db.from("deployment_records").update({ status: "succeeded", commit_sha: result.commit, finished_at: new Date().toISOString() }).eq("id", record.id));
    await audit(a.user_id, `automation.${action}`, a.id, { template: t.meta.id, repo: result.location.repo });
  } catch (error) {
    const known = error instanceof AppError;
    const message = known ? error.message : "Something failed on our side. Deploy again to continue where it stopped.";
    log(known ? "warn" : "error", "deploy.failed", { automation: a.id, code: known ? error.code : "internal", message: String(error) });
    if (known && error.code === "github_auth") await setConnectionStatus(a.user_id, "github", error.message);
    // A redeploy that failed before the commit leaves the old version running, so ask GitHub instead of guessing
    const still = action === "redeploy" && located.workflow_id ? await provider.state(located as Location).then((s) => s.state, () => "missing") : "missing";
    // The automation first: a page that sees the deployment finished must also see the final state
    must(await db.from("user_automations").update({ status: still === "missing" ? "failed" : still, status_detail: still === "missing" ? message : `The last update failed: ${message}` }).eq("id", a.id));
    must(await db.from("deployment_records").update({ status: "failed", error: message, error_code: known ? error.code : "internal", finished_at: new Date().toISOString() }).eq("id", record.id));
  } };
  return { finished: work() };
}

/** Copies the real state from the provider into the database. */
export async function sync(a: Automation, force = false) {
  if (a.status === "deploying" || !a.location.workflow_id) return;
  if (!force && a.last_synced_at && Date.now() - Date.parse(a.last_synced_at) < 20_000) return;
  const db = adminClient(), provider = await providerFor(a), at = ready(a);
  const now = await provider.state(at);
  const status = now.state === "missing" ? "failed" : now.state;
  const detail = now.state === "missing" ? "The workflow no longer exists on GitHub. Redeploy to restore it." : now.detail ?? (status === a.status ? a.status_detail : null);
  if (now.state !== "missing") {
    const runs = await provider.runs(at);
    const known = new Map((must(await db.from("execution_records").select("provider_run_id,status,attempt,error").eq("automation_id", a.id).order("started_at", { ascending: false }).limit(100)) as { provider_run_id: string; status: string; attempt: number; error: string | null }[]).map((r) => [r.provider_run_id, r]));
    let lookups = 0;
    const rows = [];
    for (const r of runs) {
      const old = known.get(r.id);
      if (old && old.status === r.status && old.attempt === r.attempt && (r.status !== "failed" || old.error)) continue;
      const error = r.status === "failed" && lookups++ < 5 ? await provider.failure(at, r.id).catch(() => null) : null;
      rows.push({ automation_id: a.id, user_id: a.user_id, provider_run_id: r.id, attempt: r.attempt, trigger: r.trigger, status: r.status, started_at: r.startedAt, finished_at: r.finishedAt, url: r.url, error });
    }
    if (rows.length) must(await db.from("execution_records").upsert(rows, { onConflict: "automation_id,provider_run_id" }));
  }
  must(await db.from("user_automations").update({ status, status_detail: detail, last_synced_at: new Date().toISOString() }).eq("id", a.id).neq("status", "deploying"));
}

export type Action = "run" | "pause" | "resume" | "retry" | "cancel" | "sync";
export async function act(userId: string, id: string, action: Action, runId?: string) {
  const a = await getAutomation(userId, id);
  if (a.status === "deploying") throw new AppError(409, "Wait until the deployment has finished.", "deploying");
  const provider = await providerFor(a), at = ready(a);
  if (action === "retry" || action === "cancel") {
    const run = must(await adminClient().from("execution_records").select("status").eq("automation_id", id).eq("provider_run_id", runId ?? "").maybeSingle()) as { status: string } | null;
    if (!run) throw new AppError(404, "Run not found.", "not_found");
    await provider[action](at, runId!);
  } else if (action === "run") {
    if (a.status === "paused") throw new AppError(409, "Resume the automation before you run it.", "paused");
    await provider.run(at);
  } else if (action !== "sync") await provider.setPaused(at, action === "pause");
  if (action !== "sync") await audit(userId, `automation.${action}`, id);
  await sync(await getAutomation(userId, id), true);
}

export async function readLogs(userId: string, id: string, runId: string) {
  const a = await getAutomation(userId, id);
  const run = must(await adminClient().from("execution_records").select("id").eq("automation_id", id).eq("provider_run_id", runId).maybeSingle());
  if (!run) throw new AppError(404, "Run not found.", "not_found");
  return (await providerFor(a)).logs(ready(a), runId);
}

/** `forget` removes it from the dashboard only, for when GitHub can no longer be reached. */
export async function removeAutomation(userId: string, id: string, forget: boolean) {
  const a = await getAutomation(userId, id), db = adminClient();
  if (a.location.repo && a.location.workflow && !forget) {
    const cfg = must(await db.from("automation_configurations").select("secret_keys").eq("automation_id", id).single()) as { secret_keys: string[] };
    await (await providerFor(a)).remove(ready(a), cfg.secret_keys.map((k) => secretName(prefix(id), k)), `Remove ${a.slug}`);
  }
  must(await db.from("user_automations").update({ status: "removed", status_detail: null }).eq("id", id));
  must(await db.from("automation_configurations").update({ values: {}, secret_keys: [], logins: [] }).eq("automation_id", id));
  await audit(userId, forget ? "automation.forget" : "automation.remove", id);
}
