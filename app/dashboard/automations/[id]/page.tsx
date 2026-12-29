import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import { Manage, Progress, type Deployment } from "@/components/manage";
import { Time } from "@/components/time";
import { Notice, StatusTag } from "@/components/ui";
import { getAutomation, sync } from "@/lib/deploy/service";
import { AppError } from "@/lib/errors";
import { requireUser } from "@/lib/page";
import { describeCron, nextRun } from "@/lib/schedule";
import { must, userClient } from "@/lib/supabase/server";
import { getTemplate } from "@/lib/templates/registry";

export const metadata: Metadata = { title: "Manage automation" };
export default async function ManagePage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = await params, user = await requireUser(`/dashboard/automations/${id}`);
  let stale = "";
  const load = () => getAutomation(user.id, id).catch((e) => { if (e instanceof AppError && e.status === 404) notFound(); throw e; });
  let a = await load();
  try { await sync(a); a = await load(); } catch (e) { if (!(e instanceof AppError)) throw e; stale = e.message; }
  const db = await userClient();
  const [runs, deployments, t] = await Promise.all([
    db.from("execution_records").select("provider_run_id,attempt,trigger,status,started_at,finished_at,url,error").eq("automation_id", id).order("started_at", { ascending: false }).limit(30).then(must),
    db.from("deployment_records").select("id,action,status,steps,error,error_code,created_at").eq("automation_id", id).order("created_at", { ascending: false }).limit(10).then(must) as Promise<Deployment[]>,
    getTemplate(a.template_id),
  ]);
  const latest = deployments[0], next = a.status === "active" ? nextRun(a.cron, a.timezone) : null, repo = a.location.repo, workflow = a.location.workflow_id ? `https://github.com/${repo}/actions/workflows/${a.location.workflow}` : null;
  const facts: [string, React.ReactNode][] = [["Schedule", describeCron(a.cron, a.timezone)], ["Next run", next ? <Time value={next.toISOString()} /> : "None planned"], ["Repository", repo ? <a className="link [overflow-wrap:anywhere]" href={`https://github.com/${repo}/tree/${a.location.branch}/${a.location.dir}`} target="_blank" rel="noreferrer">{repo}</a> : "Not created yet"], ["Template", t ? <Link className="link" href={`/automations/${a.template_id}`}>{t.meta.name} {a.template_version}</Link> : a.template_id]];
  return (
    <div className="wrap max-w-4xl py-10">
      <Link href="/dashboard" className="link">My automations</Link>
      <div className="mt-3 mb-6 flex flex-wrap items-center gap-3"><h1 className="min-w-0 [overflow-wrap:anywhere]">{a.name}</h1><StatusTag status={a.status} /></div>
      <div className="mb-6 space-y-4">
        {latest && (latest.status !== "succeeded" || Date.now() - Date.parse(latest.created_at) < 300_000) && <Progress key={latest.id} id={id} initial={latest} />}
        {a.status_detail && a.status !== "deploying" && <Notice tone={a.status === "failed" ? "bad" : "warn"}>{a.status_detail}</Notice>}
        {stale && <Notice tone="warn" title="Could not refresh from GitHub">{stale} You see the last known state.</Notice>}
        {t && t.meta.version !== a.template_version && a.status !== "deploying" && <Notice tone="blue" title={`Version ${t.meta.version} is available`}><Link className="link" href={`/dashboard/automations/${id}/settings`}>Review and redeploy</Link> to update.</Notice>}
      </div>
      <dl className="mb-8 grid gap-x-8 border-t-4 border-sheet sm:grid-cols-2">{facts.map(([k, v]) => <div key={k} className="border-b border-rule py-3"><dt className="text-sm text-soft">{k}</dt><dd className="font-medium">{v}</dd></div>)}</dl>
      <Manage id={id} status={a.status} runs={runs as never} workflowUrl={workflow} />
      {deployments.length > 1 && <section className="mt-12"><h2 className="mb-3 text-lg">Deployment history</h2><ul className="border-t border-rule">{deployments.map((d) => <li key={d.id} className="flex flex-wrap items-center gap-4 border-b border-rule py-3"><StatusTag status={d.status} /><span>{d.action === "deploy" ? "First deployment" : "Update"}</span><Time value={d.created_at} />{d.error && <span className="basis-full text-soft">{d.error}</span>}</li>)}</ul></section>}
    </div>
  );
}
