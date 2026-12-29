import "server-only";
import sodium from "libsodium-wrappers";
import { AppError } from "../errors";
import { GitHub, isStatus, REPO, sleep } from "../github/client";
import type { DeployHooks, DeployInput, DeploymentProvider, ExecutionStatus, Location, Run } from "./types";

interface Repo { id: number; full_name: string; default_branch: string; private: boolean; archived: boolean; permissions?: { push?: boolean } }
interface Workflow { id: number; state: string; path: string }
interface ApiRun { id: number; run_attempt: number; event: string; status: string; conclusion: string | null; run_started_at: string | null; created_at: string; updated_at: string; html_url: string }
interface TreeItem { path: string; mode: string; type: string; sha: string | null }

export function mapStatus(status: string, conclusion: string | null): ExecutionStatus {
  if (status === "in_progress") return "running";
  if (["queued", "waiting", "pending", "requested"].includes(status)) return "pending";
  if (status !== "completed") return "unknown";
  if (conclusion === "success") return "successful";
  if (["failure", "timed_out", "startup_failure"].includes(conclusion ?? "")) return "failed";
  return conclusion === "cancelled" || conclusion === "skipped" ? "cancelled" : "unknown";
}

export async function seal(publicKey: string, value: string) {
  await sodium.ready;
  const box = sodium.crypto_box_seal(sodium.from_string(value), sodium.from_base64(publicKey, sodium.base64_variants.ORIGINAL));
  return sodium.to_base64(box, sodium.base64_variants.ORIGINAL);
}

export class GitHubActions implements DeploymentProvider {
  id = "github-actions";
  steps = [
    { id: "repo", label: "Prepare the repository" }, { id: "secrets", label: "Store secrets in GitHub" },
    { id: "commit", label: "Commit the automation" }, { id: "verify", label: "Confirm that GitHub sees the workflow" },
    { id: "start", label: "Start the first run" },
  ];
  constructor(private gh: GitHub, private verifyDelay = 1500) {}

  async deploy(input: DeployInput, hooks: DeployHooks) {
    let at: Partial<Location> = { ...input.location };
    let current = "repo";
    const step = async (id: string, detail?: string) => { current = id; await hooks.step(id, "running", detail); };
    try {
      await step("repo");
      const repo = await this.repository(input, at.repo);
      at = { ...at, repo: repo.full_name, repo_id: repo.id, branch: repo.default_branch, private: repo.private, dir: `automations/${input.slug}`, workflow: `${input.slug}.yml` };
      await hooks.located(at); // saved now, so a retry finds the repository it created
      await hooks.step("repo", "done", repo.full_name);
      const place = at as Location, base = `/repos/${place.repo}`;

      await step("secrets");
      const names = Object.keys(input.secrets);
      if (names.length) {
        const key = await this.gh.get<{ key_id: string; key: string }>(`${base}/actions/secrets/public-key`);
        for (const name of names) await this.gh.json("PUT", `${base}/actions/secrets/${name}`, { encrypted_value: await seal(key.key, input.secrets[name]!), key_id: key.key_id });
      }
      for (const name of input.staleSecrets) await this.gh.raw("DELETE", `${base}/actions/secrets/${name}`).catch((e) => { if (!isStatus(e, 404)) throw e; });
      await hooks.step("secrets", "done", names.length ? `${names.length} encrypted` : "None to change");

      await step("commit");
      const files = { ...Object.fromEntries(Object.entries(input.files).map(([k, v]) => [`${place.dir}/${k}`, v])), [`.github/workflows/${place.workflow}`]: input.workflow };
      const keep = new Set([`${place.dir}/state.json`, ...input.keepFiles.map((f) => `${place.dir}/${f}`)]);
      const commit = await this.commit(place, input.message, files, (path) => path.startsWith(`${place.dir}/`) && !keep.has(path));
      await hooks.step("commit", "done", commit ? commit.slice(0, 7) : "Already up to date");

      await step("verify");
      const workflow = await this.verify(place);
      place.workflow_id = workflow.id;
      if (workflow.state !== "active" && !input.paused) await this.setPaused(place, false);
      if (workflow.state === "active" && input.paused) await this.setPaused(place, true);
      await hooks.located(place);
      await hooks.step("verify", "done", input.paused ? "Paused" : "Active");

      if (input.runNow && !input.paused) {
        await step("start");
        await this.run(place);
        await hooks.step("start", "done", "Requested");
      } else await hooks.step("start", "done", "Skipped");
      return { location: place, commit };
    } catch (error) {
      await hooks.step(current, "failed", error instanceof AppError ? error.message : "Unexpected error");
      throw error;
    }
  }

  private async repository(input: DeployInput, known?: string): Promise<Repo> {
    const choice = input.repo;
    if (known || choice.mode === "existing") {
      const name = known ?? (choice as { repo: string }).repo;
      if (!REPO.test(name)) throw new AppError(400, "Choose a repository from the list.", "repo_invalid");
      const repo = await this.gh.get<Repo>(`/repos/${name}`);
      if (repo.archived) throw new AppError(409, `${repo.full_name} is archived. Choose another repository.`, "repo_archived");
      if (repo.permissions && !repo.permissions.push) throw new AppError(403, `You cannot write to ${repo.full_name}. Choose another repository.`, "repo_read_only");
      return repo;
    }
    try {
      return await this.gh.json<Repo>("POST", "/user/repos", { name: choice.name, private: choice.private, auto_init: true, description: "My automations" });
    } catch (e) {
      if (isStatus(e, 422)) throw new AppError(409, `You already have a repository named ${choice.name}. Choose it from the list or enter another name.`, "repo_exists");
      throw e;
    }
  }

  /** One atomic commit. Returns null when the files are already identical. */
  private async commit(at: Location, message: string, files: Record<string, string | Uint8Array>, stale: (path: string) => boolean): Promise<string | null> {
    const base = `/repos/${at.repo}`, ref = `heads/${at.branch.split("/").map(encodeURIComponent).join("/")}`;
    const blobs = new Map<string, string>();
    for (const [path, data] of Object.entries(files)) if (typeof data !== "string")
      blobs.set(path, (await this.gh.json<{ sha: string }>("POST", `${base}/git/blobs`, { content: Buffer.from(data).toString("base64"), encoding: "base64" })).sha);
    for (let attempt = 1; ; attempt++) {
      let head: { object: { sha: string } };
      try { head = await this.gh.get(`${base}/git/ref/${ref}`); }
      catch (e) {
        if ((isStatus(e, 409) || isStatus(e, 404)) && attempt < 5) { await sleep(this.verifyDelay); continue; } // a new repository needs a moment
        if (isStatus(e, 409) || isStatus(e, 404)) throw new AppError(409, `${at.repo} is empty. Add a README on GitHub, then deploy again.`, "repo_empty");
        throw e;
      }
      const parent = await this.gh.get<{ tree: { sha: string } }>(`${base}/git/commits/${head.object.sha}`);
      const existing = await this.gh.get<{ tree: TreeItem[]; truncated: boolean }>(`${base}/git/trees/${parent.tree.sha}?recursive=1`);
      const tree: object[] = Object.entries(files).map(([path, data]) => ({ path, mode: "100644", type: "blob", ...(typeof data === "string" ? { content: data } : { sha: blobs.get(path) }) }));
      for (const item of existing.tree) if (item.type === "blob" && !(item.path in files) && stale(item.path)) tree.push({ path: item.path, mode: item.mode, type: "blob", sha: null });
      if (!tree.length) return null;
      const made = await this.gh.json<{ sha: string }>("POST", `${base}/git/trees`, { base_tree: parent.tree.sha, tree });
      if (made.sha === parent.tree.sha) return null;
      const commit = await this.gh.json<{ sha: string }>("POST", `${base}/git/commits`, { message, tree: made.sha, parents: [head.object.sha] });
      try {
        await this.gh.json("PATCH", `${base}/git/refs/${ref}`, { sha: commit.sha, force: false });
        return commit.sha;
      } catch (e) {
        const blocked = e instanceof AppError && /protected|rule violation/i.test(e.message);
        if (isStatus(e, 422) && !blocked && attempt < 4) { await sleep(300 * attempt); continue; } // someone pushed meanwhile: build on their commit
        if (blocked || isStatus(e, 409) || isStatus(e, 403)) throw new AppError(409, `The branch ${at.branch} of ${at.repo} is protected. Use another repository, or allow direct pushes.`, "branch_protected");
        throw e;
      }
    }
  }

  private async verify(at: Location): Promise<Workflow> {
    for (let i = 0; i < 12; i++) {
      try { return await this.gh.get<Workflow>(`/repos/${at.repo}/actions/workflows/${at.workflow}`); }
      catch (e) { if (!isStatus(e, 404)) throw e; await sleep(this.verifyDelay); }
    }
    throw new AppError(504, "The files are committed, but GitHub has not registered the workflow. Check that Actions is enabled in the repository, then retry.", "workflow_not_registered");
  }

  private wf = (at: Location) => `/repos/${at.repo}/actions/workflows/${at.workflow_id ?? at.workflow}`;

  async state(at: Location) {
    try {
      const w = await this.gh.get<Workflow>(this.wf(at));
      if (w.state === "active") return { state: "active" as const };
      if (w.state === "deleted") return { state: "missing" as const };
      return { state: "paused" as const, detail: w.state === "disabled_inactivity" ? "GitHub paused this because the repository had no activity for 60 days. Resume it to continue." : undefined };
    } catch (e) { if (isStatus(e, 404)) return { state: "missing" as const }; throw e; }
  }
  async run(at: Location) {
    // Right after registration GitHub can answer 422 for a few seconds
    for (let i = 0; ; i++) {
      try { await this.gh.raw("POST", `${this.wf(at)}/dispatches`, { ref: at.branch }); return; }
      catch (e) { if (isStatus(e, 422) && i < 3) { await sleep(this.verifyDelay); continue; } throw e; }
    }
  }
  async setPaused(at: Location, paused: boolean) { await this.gh.raw("PUT", `${this.wf(at)}/${paused ? "disable" : "enable"}`); }
  async retry(at: Location, runId: string) { await this.gh.raw("POST", `/repos/${at.repo}/actions/runs/${runId}/rerun`); }
  async cancel(at: Location, runId: string) { await this.gh.raw("POST", `/repos/${at.repo}/actions/runs/${runId}/cancel`); }

  async runs(at: Location): Promise<Run[]> {
    const data = await this.gh.get<{ workflow_runs: ApiRun[] }>(`${this.wf(at)}/runs?per_page=30`);
    return data.workflow_runs.map((r) => {
      const status = mapStatus(r.status, r.conclusion);
      return { id: String(r.id), attempt: r.run_attempt, trigger: r.event, status, startedAt: r.run_started_at ?? r.created_at, finishedAt: r.status === "completed" ? r.updated_at : null, url: r.html_url };
    });
  }
  private async job(at: Location, runId: string) {
    const { jobs } = await this.gh.get<{ jobs: { id: number; html_url: string; steps?: { name: string; conclusion: string | null }[] }[] }>(`/repos/${at.repo}/actions/runs/${runId}/jobs`);
    return jobs[0];
  }
  private async text(at: Location, jobId: number) {
    const res = await this.gh.raw("GET", `/repos/${at.repo}/actions/jobs/${jobId}/logs`);
    return (await res.text()).replace(/^\uFEFF?\d{4}-\d\d-\d\dT[\d:.]+Z /gm, "").replace(/\u001b\[[0-9;]*m/g, "");
  }
  /** The one line that explains a failure: the ::error:: written by the template, or the step that failed. */
  async failure(at: Location, runId: string) {
    const job = await this.job(at, runId);
    if (!job) return "GitHub could not start this run. Check the workflow and your Actions limits.";
    const bad = job.steps?.find((s) => s.conclusion === "failure")?.name;
    const text = await this.text(at, job.id).catch(() => "");
    const line = [...text.matchAll(/^##\[error\](?!Process completed)(.+)$/gm)][0]?.[1];
    return (line ?? (bad ? `The step "${bad}" failed. Open the log for details.` : "The run failed. Open the log for details.")).slice(0, 500);
  }
  async logs(at: Location, runId: string) {
    const job = await this.job(at, runId);
    if (!job) throw new AppError(404, "This run has no log yet.", "no_log");
    let text: string;
    try { text = await this.text(at, job.id); }
    catch (e) { if (isStatus(e, 404)) throw new AppError(404, "The log is not ready, or GitHub has deleted it. Logs appear when a run finishes.", "no_log"); throw e; }
    const max = 200_000;
    return { text: text.slice(-max), truncated: text.length > max, url: job.html_url };
  }

  async remove(at: Location, secretNames: string[], message: string) {
    try {
      await this.gh.get(`/repos/${at.repo}`);
    } catch (e) { if (isStatus(e, 404)) return; throw e; } // the repository is already gone
    const workflow = `.github/workflows/${at.workflow}`;
    await this.commit(at, message, {}, (path) => path.startsWith(`${at.dir}/`) || path === workflow);
    for (const name of secretNames) await this.gh.raw("DELETE", `/repos/${at.repo}/actions/secrets/${name}`).catch((e) => { if (!isStatus(e, 404)) throw e; });
  }
}
