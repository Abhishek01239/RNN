import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import { Decision } from "@/components/admin";
import { Notice, PageHead, StatusTag } from "@/components/ui";
import { requireAdmin } from "@/lib/admin";
import { adminClient, must } from "@/lib/supabase/server";
import { reviewSource } from "@/lib/templates/review";

export const metadata: Metadata = { title: "Review submission" };
export default async function Review({ params }: { params: Promise<{ id: string }> }) {
  await requireAdmin();
  const { id } = await params;
  if (!/^[0-9a-f-]{36}$/.test(id)) notFound();
  const s = must(await adminClient().from("community_submissions").select("*").eq("id", id).maybeSingle());
  if (!s) notFound();
  const files = s.files as Record<string, string>, findings = reviewSource(files), all = { ...files, "metadata.json": JSON.stringify(s.metadata, null, 2), "schema.json": JSON.stringify(s.schema, null, 2) };
  return (
    <div className="wrap max-w-5xl py-10">
      <Link href="/admin" className="link">Admin</Link>
      <div className="mt-3"><PageHead title={s.name}><p>By {s.author_name} <StatusTag status={s.status} />{s.source_url && <> <a className="link" href={s.source_url} target="_blank" rel="noreferrer">Original source</a></>}</p></PageHead></div>
      {findings.length ? <Notice tone={findings.some((f) => f.level === "block") ? "bad" : "warn"} title="Automatic check"><ul className="list-disc pl-5">{findings.map((f, i) => <li key={i}>{f.file}, line {f.line}: {f.message}{f.level === "block" && " (blocks approval)"}</li>)}</ul></Notice> : <Notice tone="ok">The automatic check found nothing. Read the code before you approve it: a check cannot see intent.</Notice>}
      <div className="mt-8 space-y-6">{Object.entries(all).map(([n, text]) => <section key={n}><h2 className="mb-2 font-mono text-base">{n}</h2><pre tabIndex={0} className="panel max-h-[60vh] overflow-auto p-4 text-sm"><code>{text}</code></pre></section>)}</div>
      {s.status === "pending" && <section className="mt-10"><h2 className="mb-4">Decision</h2><Decision id={id} blocked={findings.some((f) => f.level === "block")} /></section>}
    </div>
  );
}
