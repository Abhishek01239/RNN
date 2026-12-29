import type { Metadata } from "next";
import Link from "next/link";
import { SyncOnOpen } from "@/components/manage";
import { Time } from "@/components/time";
import { Empty, Notice, PageHead, StatusTag, Tag } from "@/components/ui";
import type { Automation } from "@/lib/deploy/service";
import { nextRun } from "@/lib/schedule";
import { requireUser } from "@/lib/page";
import { must, userClient } from "@/lib/supabase/server";
import { getCatalog } from "@/lib/templates/registry";

export const metadata: Metadata = { title: "My automations" };
interface RunRow { id: string; automation_id: string; provider_run_id: string; status: string; started_at: string | null; error: string | null }

export default async function Dashboard() {
  await requireUser("/dashboard");
  const db = await userClient();
  const [automations, runs, connections, favorites, submissions, catalog] = await Promise.all([
    db.from("user_automations").select("*").neq("status", "removed").order("created_at", { ascending: false }).then(must) as Promise<Automation[]>,
    db.from("execution_records").select("id,automation_id,provider_run_id,status,started_at,error").order("started_at", { ascending: false }).limit(1000).then(must) as Promise<RunRow[]>,
    db.from("user_integrations").select("integration_id,status").then(must) as Promise<{ integration_id: string; status: string }[]>,
    db.from("user_favorites").select("template_id").then(must) as Promise<{ template_id: string }[]>,
    db.from("community_submissions").select("id,name,status,review_note").order("created_at", { ascending: false }).limit(10).then(must) as Promise<{ id: string; name: string; status: string; review_note: string | null }[]>,
    getCatalog(),
  ]);
  const mine = new Set(automations.map((a) => a.id)), current = runs.filter((r) => mine.has(r.automation_id));
  const count = (s: string) => current.filter((r) => r.status === s).length;
  const stats: [string, number | string][] = [["Deployed", automations.length], ["Active", automations.filter((a) => a.status === "active").length], ["Successful runs", count("successful")], ["Failed runs", count("failed")], ["Connections", connections.filter((c) => c.status === "connected").length], ["Runs on", automations.length ? "GitHub Actions" : "Nothing yet"]];
  const template = (id: string) => catalog.templates.find((t) => t.meta.id === id);
  const saved = favorites.map((f) => template(f.template_id)).filter((t) => t !== undefined);
  const broken = connections.some((c) => c.status === "error");
  return (
    <div className="wrap py-10">
      <div className="flex flex-wrap items-start justify-between gap-4"><PageHead title="My automations" /><Link href="/explore" className="btn btn-main">Add an automation</Link></div>
      {broken && <div className="mb-6"><Notice tone="warn" title="A connection stopped working"><Link className="link" href="/integrations">Open Integrations</Link> to fix it.</Notice></div>}
      <SyncOnOpen ids={automations.filter((a) => a.location.workflow_id).slice(0, 10).map((a) => a.id)} />
      <dl className="grid grid-cols-2 border-t-4 border-sheet sm:grid-cols-3 lg:grid-cols-6">{stats.map(([k, v]) => <div key={k} className="border-b border-rule py-4 pr-3"><dt className="text-soft">{k}</dt><dd className={`font-bold tabular-nums ${typeof v === "number" ? "text-2xl" : "pt-1.5"}`}>{v}</dd></div>)}</dl>
      <section className="mt-10"><h2 className="sr-only">Deployed automations</h2>
        {automations.length ? <ul className="grid gap-4 md:grid-cols-2">{automations.map((a) => { const last = current.find((r) => r.automation_id === a.id), next = a.status === "active" ? nextRun(a.cron, a.timezone) : null, t = template(a.template_id); return (
          <li key={a.id} className="panel flex flex-col p-5">
            <div className="flex items-start justify-between gap-3"><h3 className="min-w-0 [overflow-wrap:anywhere]"><Link href={`/dashboard/automations/${a.id}`} className="hover:underline">{a.name}</Link></h3><StatusTag status={a.status} /></div>
            <p className="mt-1 text-soft">{catalog.categories.find((c) => c.id === t?.meta.category)?.name ?? "Unlisted"}, GitHub Actions</p>
            <dl className="my-4 grid grid-cols-2 gap-3"><div><dt className="text-sm text-soft">Last run</dt><dd>{last ? <><StatusTag status={last.status} /> <Time value={last.started_at} /></> : "None yet"}</dd></div><div><dt className="text-sm text-soft">Next run</dt><dd>{next ? <Time value={next.toISOString()} /> : a.cron ? "Not scheduled" : "When you start it"}</dd></div></dl>
            <Link href={`/dashboard/automations/${a.id}`} className="btn btn-small mt-auto self-start">Manage</Link>
          </li>); })}</ul>
          : <Empty title="Nothing deployed yet"><p>The uptime monitor needs only a GitHub account, so it is a good first one.</p><Link href="/automations/uptime-monitor/deploy" className="btn btn-main mt-4">Deploy the uptime monitor</Link></Empty>}
      </section>
      {current.length > 0 && <section className="mt-12"><h2 className="mb-3">Recent activity</h2><ul className="border-t border-rule">{current.slice(0, 8).map((r) => <li key={r.id} className="flex flex-wrap items-center gap-x-4 gap-y-1 border-b border-rule py-3"><StatusTag status={r.status} /><Link href={`/dashboard/automations/${r.automation_id}`} className="min-w-0 flex-1 font-semibold hover:underline">{automations.find((a) => a.id === r.automation_id)?.name}</Link><Time value={r.started_at} /></li>)}</ul></section>}
      {saved.length > 0 && <section className="mt-12"><h2 className="mb-3">Saved for later</h2><ul className="flex flex-wrap gap-2">{saved.map((t) => <li key={t.meta.id}><Link href={`/automations/${t.meta.id}`} className="btn">{t.meta.name}</Link></li>)}</ul></section>}
      {submissions.length > 0 && <section className="mt-12"><h2 className="mb-3">Your submissions</h2><ul className="border-t border-rule">{submissions.map((s) => <li key={s.id} className="border-b border-rule py-3"><span className="mr-3 font-semibold">{s.name}</span>{s.status === "pending" ? <Tag>Waiting for review</Tag> : <StatusTag status={s.status} />}{s.review_note && <p className="mt-1 text-soft">{s.review_note}</p>}</li>)}</ul></section>}
    </div>
  );
}
