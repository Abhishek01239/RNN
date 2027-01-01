import type { Metadata } from "next";
import Link from "next/link";
import { CategoryEditor, RoleButton, SyncTemplates, TemplateRow } from "@/components/admin";
import { Time } from "@/components/time";
import { PageHead, StatusTag } from "@/components/ui";
import { requireAdmin } from "@/lib/admin";
import { env, hasGitHub } from "@/lib/env";
import { callbackUrl, loginApps, loginReady } from "@/lib/connect/apps";
import { integrationById, integrations } from "@/lib/integrations/catalog";
import { adminClient, must } from "@/lib/supabase/server";
import { officialTemplates } from "@/lib/templates/registry";

export const metadata: Metadata = { title: "Admin" };
function Part({ title, children }: { title: string; children: React.ReactNode }) { return <section className="mt-12"><h2 className="mb-4">{title}</h2>{children}</section>; }

export default async function Admin() {
  const me = await requireAdmin(), db = adminClient(), since = new Date(Date.now() - 7 * 86_400_000).toISOString();
  const [templates, categories, users, roles, submissions, deployments, connections, audit, official] = await Promise.all([
    db.from("automation_templates").select("id,name,summary,category_id,status,featured,source,current_version").order("name").then(must), db.from("automation_categories").select("id,name,parent_id").order("position").then(must),
    db.from("profiles").select("id,display_name,created_at").order("created_at", { ascending: false }).limit(100).then(must), db.from("user_roles").select("user_id,role").then(must),
    db.from("community_submissions").select("id,name,author_name,status,created_at").order("created_at", { ascending: false }).limit(50).then(must),
    db.from("deployment_records").select("status,error_code").gte("created_at", since).limit(1000).then(must), db.from("user_integrations").select("integration_id,status").limit(1000).then(must),
    db.from("audit_logs").select("id,action,target,created_at").order("created_at", { ascending: false }).limit(20).then(must), officialTemplates(),
  ]);
  const failed = deployments!.filter((d) => d.status === "failed"), codes = new Map<string, number>();
  failed.forEach((d) => codes.set(d.error_code ?? "unknown", (codes.get(d.error_code ?? "unknown") ?? 0) + 1));
  const health: [string, boolean, string][] = [["Database", true, "Answers"], ["GitHub deployment", hasGitHub(), hasGitHub() ? "Keys are set" : "Add the GitHub and encryption keys"], ["Encryption key", Buffer.from(env.encryptionKey, "base64").length === 32, "Must be 32 bytes"], ["Stock videos", Boolean(env.pexelsKey), env.pexelsKey ? "Key is set" : "Add PEXELS_API_KEY, free at pexels.com/api"], ["Secure address", env.appUrl.startsWith("https://"), env.appUrl], ["Official templates", official.length === templates!.filter((t) => t.source === "official").length, `${official.length} on disk, ${templates!.filter((t) => t.source === "official").length} in the database`]];
  const waiting = submissions!.filter((s) => s.status === "pending");
  return (
    <div className="wrap max-w-5xl py-10">
      <PageHead title="Admin" />
      <Part title="Platform health"><dl className="border-t border-rule">{health.map(([k, ok, d]) => <div key={k} className="flex flex-wrap gap-x-4 border-b border-rule py-3"><dt className="w-48 font-semibold">{k}</dt><dd className={ok ? "text-ok" : "text-warn"}>{ok ? "OK" : "Check"}</dd><dd className="text-soft">{d}</dd></div>)}</dl></Part>
      <Part title="Logins"><p className="mb-3 text-soft">Register one app per service, then add its two keys in your hosting settings and redeploy. Every app uses this redirect address: <code className="[overflow-wrap:anywhere]">{callbackUrl()}</code></p>
        <ul className="border-t border-rule">{Object.entries(loginApps).map(([id, app]) => <li key={id} className="flex flex-wrap gap-x-4 border-b border-rule py-3"><span className="w-48 font-semibold">{integrationById(id)?.name}</span><span className={loginReady(id) ? "text-ok" : "text-soft"}>{loginReady(id) ? "Keys are set" : "Not set up"}</span><code className="text-soft [overflow-wrap:anywhere]">{app.keys}_CLIENT_ID, {app.keys}_CLIENT_SECRET</code></li>)}</ul></Part>
      <Part title="Deployments in the last 7 days"><p>{deployments!.length} started, {failed.length} failed.</p>{codes.size > 0 && <ul className="mt-2 border-t border-rule">{[...codes].sort((a, b) => b[1] - a[1]).map(([c, n]) => <li key={c} className="flex justify-between border-b border-rule py-2"><code>{c}</code><span>{n}</span></li>)}</ul>}</Part>
      <Part title={`Submissions to review (${waiting.length})`}>{submissions!.length ? <ul className="border-t border-rule">{submissions!.map((s) => <li key={s.id} className="flex flex-wrap items-center gap-x-4 gap-y-1 border-b border-rule py-3"><Link href={`/admin/submissions/${s.id}`} className="link flex-1">{s.name}</Link><span className="text-soft">{s.author_name}</span><Time value={s.created_at} /><StatusTag status={s.status} /></li>)}</ul> : <p className="text-soft">No submissions yet.</p>}</Part>
      <Part title="Automations"><SyncTemplates /><div className="mt-4 border-t border-rule">{templates!.map((t) => <TemplateRow key={`${t.id}-${t.status}`} t={t} categories={categories!} />)}</div></Part>
      <Part title="Categories"><CategoryEditor categories={categories!} /></Part>
      <Part title="People"><ul className="border-t border-rule">{users!.map((u) => { const role = roles!.find((r) => r.user_id === u.id)?.role ?? "user"; return <li key={u.id} className="flex flex-wrap items-center gap-x-4 gap-y-2 border-b border-rule py-3"><span className="flex-1 font-semibold">{u.display_name ?? "No name"}{role === "admin" && <span className="font-normal text-soft"> (admin)</span>}</span><span className="text-soft">Joined <Time value={u.created_at} /></span>{u.id === me.id ? <span className="text-soft">You</span> : <RoleButton user={u.id} role={role} />}</li>; })}</ul></Part>
      <Part title="Integrations"><p className="mb-3 text-soft">Which integrations exist is decided in <code>lib/integrations/catalog.ts</code>, because each one needs code for its connection test.</p><ul className="border-t border-rule">{integrations.filter((i) => i.support === "connect").map((i) => { const c = connections!.filter((x) => x.integration_id === i.id); return <li key={i.id} className="flex justify-between border-b border-rule py-2"><span>{i.name}</span><span className="text-soft">{c.length} connected, {c.filter((x) => x.status === "error").length} need attention</span></li>; })}</ul></Part>
      <Part title="Documentation"><p className="text-soft">Guides are Markdown files in <code>content/docs</code>. Edit them in the repository, so each change is reviewed and versioned. <Link href="/docs" className="link">View the guides</Link></p></Part>
      <Part title="Audit log"><ul className="border-t border-rule">{audit!.map((l) => <li key={l.id} className="flex flex-wrap gap-x-4 border-b border-rule py-2"><code>{l.action}</code><span className="flex-1 text-soft [overflow-wrap:anywhere]">{l.target}</span><Time value={l.created_at} /></li>)}</ul></Part>
    </div>
  );
}
