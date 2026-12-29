"use client";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { Circle, CircleAlert, CircleCheck, LoaderCircle, Pause, Play, RefreshCw } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { messageOf, send } from "@/lib/client";
import type { Step } from "@/lib/deploy/types";
import { duration, Time } from "./time";
import { Notice, StatusTag } from "./ui";

/** Refreshes real states once when the dashboard opens. A failure keeps the last known state on screen. */
export function SyncOnOpen({ ids }: { ids: string[] }) {
  const router = useRouter(), key = ids.join(), done = useRef("");
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    if (!key || done.current === key) return;
    done.current = key;
    Promise.allSettled(key.split(",").map((id) => send("POST", `/api/automations/${id}/actions`, { action: "sync" }))).then((r) => { setFailed(r.some((x) => x.status === "rejected")); router.refresh(); });
  }, [key, router]);
  return failed ? <div className="mb-6"><Notice tone="warn">Some states could not be refreshed from GitHub. You see the last known ones.</Notice></div> : null;
}

export interface Deployment { id: string; action: string; status: string; steps: Step[]; error: string | null; error_code: string | null; created_at: string }
const marks = { waiting: Circle, running: LoaderCircle, done: CircleCheck, failed: CircleAlert };
const words = { waiting: "Waiting", running: "In progress", done: "Done", failed: "Failed" };

/** Follows the steps that the server records while it deploys. */
export function Progress({ id, initial }: { id: string; initial: Deployment }) {
  const router = useRouter(), [d, setD] = useState(initial), [lost, setLost] = useState(false);
  const running = d.status === "running";
  useEffect(() => {
    if (!running) return;
    const timer = setInterval(async () => {
      try { const r = await send<{ deployment: Deployment }>("GET", `/api/automations/${id}`); setLost(false); setD(r.deployment); if (r.deployment.status !== "running") router.refresh(); }
      catch { setLost(true); }
    }, 1200);
    return () => clearInterval(timer);
  }, [id, running, router]);
  return (
    <section aria-live="polite" className="panel p-5">
      <h2 className="text-lg">{running ? "Deploying" : d.status === "succeeded" ? "Deployed. GitHub confirmed the workflow." : "The deployment did not finish"}</h2>
      <ol className="mt-3 space-y-2">{d.steps.map((s) => { const Mark = marks[s.state]; return <li key={s.id} className="flex gap-3"><Mark aria-hidden className={`mt-0.5 size-5 shrink-0 ${s.state === "done" ? "text-ok" : s.state === "failed" ? "text-bad" : s.state === "running" ? "animate-spin text-blue" : "text-control"}`} /><span className="min-w-0 [overflow-wrap:anywhere]"><span className="sr-only">{words[s.state]}: </span>{s.label}{s.detail && <span className="text-soft">: {s.detail}</span>}</span></li>; })}</ol>
      {lost && <p className="mt-3 text-warn">Connection lost. Still trying to read the progress.</p>}
      {d.status === "failed" && <div className="mt-4 flex flex-wrap gap-3">{d.error_code === "github_auth" || d.error_code === "github_not_connected" ? <Link href="/integrations" className="btn btn-main">Reconnect GitHub</Link> : <Link href={`/dashboard/automations/${id}/settings`} className="btn btn-main">Check settings and deploy again</Link>}</div>}
    </section>
  );
}

interface Run { provider_run_id: string; attempt: number; trigger: string | null; status: string; started_at: string | null; finished_at: string | null; url: string | null; error: string | null }
const TRIGGERS: Record<string, string> = { schedule: "Schedule", workflow_dispatch: "Started by hand", repository_dispatch: "Event from your server" };

export function Manage({ id, status, runs, workflowUrl }: { id: string; status: string; runs: Run[]; workflowUrl: string | null }) {
  const router = useRouter();
  const [busy, setBusy] = useState(""), [error, setError] = useState(""), [note, setNote] = useState(""), [log, setLog] = useState<{ run: string; text: string; url: string; truncated: boolean } | null>(null);
  const [asking, setAsking] = useState(false), live = runs.some((r) => r.status === "pending" || r.status === "running"), [watching, setWatching] = useState(false);
  const act = useCallback(async (action: string, run?: string) => {
    setBusy(action + (run ?? "")); setError(""); setNote("");
    try { await send("POST", `/api/automations/${id}/actions`, { action, run }); if (action === "run" || action === "retry") { setNote("GitHub accepted the request. The run appears below in a few seconds."); setWatching(true); } router.refresh(); }
    catch (e) { setError(messageOf(e)); } finally { setBusy(""); }
  }, [id, router]);
  // Check again only while something is going on, and only while the page is visible
  useEffect(() => {
    if (!live && !watching) return;
    let tries = 0;
    const timer = setInterval(() => {
      if (document.hidden) return;
      if (++tries > (live ? 60 : 5)) { setWatching(false); clearInterval(timer); return; }
      send("POST", `/api/automations/${id}/actions`, { action: "sync" }).then(() => router.refresh(), () => {});
    }, 6000);
    return () => clearInterval(timer);
  }, [live, watching, id, router]);
  const read = async (run: string) => { setBusy("log" + run); setError(""); try { setLog({ run, ...await send<{ text: string; url: string; truncated: boolean }>("GET", `/api/automations/${id}/logs?run=${run}`) }); } catch (e) { setError(messageOf(e)); } finally { setBusy(""); } };
  const remove = async (forget: boolean) => { setBusy("remove"); setError(""); try { await send("DELETE", `/api/automations/${id}${forget ? "?forget=1" : ""}`); router.push("/dashboard"); router.refresh(); } catch (e) { setError(messageOf(e)); setBusy(""); } };
  const ready = status === "active" || status === "paused";
  return (
    <>
      <div className="flex flex-wrap gap-3">
        {ready && <button type="button" className="btn btn-main" disabled={Boolean(busy) || status === "paused"} onClick={() => act("run")}><Play aria-hidden className="size-5" />Run now</button>}
        {status === "active" && <button type="button" className="btn" disabled={Boolean(busy)} onClick={() => act("pause")}><Pause aria-hidden className="size-5" />Pause</button>}
        {status === "paused" && <button type="button" className="btn" disabled={Boolean(busy)} onClick={() => act("resume")}><Play aria-hidden className="size-5" />Resume</button>}
        {status !== "deploying" && <Link href={`/dashboard/automations/${id}/settings`} className="btn">Edit settings</Link>}
        {workflowUrl && <button type="button" className="btn" disabled={Boolean(busy)} onClick={() => act("sync")}><RefreshCw aria-hidden className={`size-5 ${busy === "sync" ? "animate-spin" : ""}`} />Refresh</button>}
      </div>
      <div className="mt-4 space-y-3">{error && <Notice tone="bad">{error}</Notice>}{note && <Notice tone="blue">{note}</Notice>}</div>
      <section className="mt-10"><h2 className="mb-3">Runs</h2>
        {runs.length ? <ul className="border-t border-rule">{runs.map((r) => (
          <li key={r.provider_run_id} className="border-b border-rule py-4">
            <div className="flex flex-wrap items-center gap-x-5 gap-y-2"><StatusTag status={r.status} /><Time value={r.started_at} /><span className="text-soft">{duration(r.started_at, r.finished_at)}</span><span className="text-soft">{TRIGGERS[r.trigger ?? ""] ?? r.trigger}{r.attempt > 1 && `, attempt ${r.attempt}`}</span>
              <span className="ml-auto flex flex-wrap gap-2">
                {r.finished_at && <button type="button" className="btn btn-small" disabled={Boolean(busy)} onClick={() => log?.run === r.provider_run_id ? setLog(null) : read(r.provider_run_id)}>{busy === "log" + r.provider_run_id ? "Loading" : log?.run === r.provider_run_id ? "Hide log" : "View log"}</button>}
                {(r.status === "failed" || r.status === "cancelled") && <button type="button" className="btn btn-small" disabled={Boolean(busy)} onClick={() => act("retry", r.provider_run_id)}>Retry</button>}
                {(r.status === "running" || r.status === "pending") && <button type="button" className="btn btn-small" disabled={Boolean(busy)} onClick={() => act("cancel", r.provider_run_id)}>Cancel</button>}
                {r.url && <a href={r.url} target="_blank" rel="noreferrer" className="btn btn-small">Open on GitHub</a>}
              </span></div>
            <p className="mt-1 text-sm text-soft">Run {r.provider_run_id}, GitHub Actions</p>
            {r.error && <p className="mt-2 font-medium text-bad [overflow-wrap:anywhere]">{r.error}</p>}
            {log?.run === r.provider_run_id && <div className="mt-3">{log.truncated && <p className="mb-2 text-soft">Only the end of the log is shown. <a className="link" href={log.url} target="_blank" rel="noreferrer">Read all of it on GitHub</a>.</p>}<pre tabIndex={0} aria-label="Run log" className="max-h-96 overflow-auto rounded-md bg-sunk p-4 text-sm">{log.text}</pre></div>}
          </li>))}</ul> : <p className="text-soft">{ready ? "No runs yet. Select Run now, or wait for the schedule." : "Runs appear here after the first deployment."}</p>}
      </section>
      {status !== "deploying" && <section className="mt-12 border-t border-rule pt-6"><h2 className="text-lg">Delete this automation</h2><p className="mt-1 max-w-[65ch] text-soft">This removes its files, workflow and secrets from your repository. The repository itself stays.</p>
        {asking ? <div className="mt-4 flex flex-wrap gap-3"><button type="button" className="btn btn-bad" disabled={Boolean(busy)} onClick={() => remove(false)}>{busy === "remove" ? "Deleting" : "Yes, delete it"}</button><button type="button" className="btn" onClick={() => setAsking(false)}>Keep it</button><button type="button" className="btn border-transparent" disabled={Boolean(busy)} onClick={() => remove(true)}>Only remove it from this list</button></div>
          : <button type="button" className="btn btn-bad mt-4" onClick={() => setAsking(true)}>Delete</button>}</section>}
    </>
  );
}
