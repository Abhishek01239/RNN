import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import { Download } from "lucide-react";
import { Feedback } from "@/components/feedback";
import { DIFFICULTY, Line, Tag, TARGETS } from "@/components/ui";
import { hasServer } from "@/lib/edition";
import { integrationById } from "@/lib/integrations/catalog";
import { SCHEDULE_LABELS } from "@/lib/schedule";
import { getViewer, userClient } from "@/lib/supabase/server";
import { getCatalog, getTemplate } from "@/lib/templates/registry";
import { isSecret } from "@/lib/templates/schema";

type Props = { params: Promise<{ id: string }> };
export async function generateMetadata({ params }: Props): Promise<Metadata> { const t = await getTemplate((await params).id); return { title: t?.meta.name ?? "Not found", description: t?.meta.summary }; }

function Block({ id, title, children }: { id?: string; title: string; children: React.ReactNode }) { return <section id={id} className="mt-10 scroll-mt-20"><h2 className="mb-3 text-xl">{title}</h2>{children}</section>; }
const Bullets = ({ items }: { items: string[] }) => <ul className="list-disc space-y-1.5 pl-5">{items.map((i) => <li key={i}>{i}</li>)}</ul>;

export default async function Detail({ params }: Props) {
  const { id } = await params;
  const t = await getTemplate(id);
  if (!t) notFound();
  const m = t.meta, user = await getViewer();
  const category = (await getCatalog()).categories.find((c) => c.id === m.category);
  let favorite = false, rating: number | null = null, canRate = false;
  if (user) {
    const db = await userClient();
    const [f, r, a] = await Promise.all([
      db.from("user_favorites").select("template_id").eq("user_id", user.id).eq("template_id", id).maybeSingle(),
      db.from("user_ratings").select("rating").eq("user_id", user.id).eq("template_id", id).maybeSingle(),
      db.from("user_automations").select("id").eq("user_id", user.id).eq("template_id", id),
    ]);
    favorite = Boolean(f.data); rating = r.data?.rating ?? null;
    if (a.data?.length) canRate = Boolean((await db.from("execution_records").select("id").in("automation_id", a.data.map((x) => x.id as string)).limit(1)).data?.length);
  }
  const names = (ids: string[]) => ids.map((i) => integrationById(i)?.name ?? i).join(", ");
  const facts: [string, React.ReactNode][] = [
    ["Price", "Free"], ["Difficulty", DIFFICULTY[m.difficulty]], ["Required tools", names(m.integrations.required) || "None"], ["Optional tools", names(m.integrations.optional) || "None"],
    ["Runs", m.triggers.schedule ? (m.default_schedule === "manual" ? "On demand, or on a schedule" : `On a schedule or on demand. Suggested: ${SCHEDULE_LABELS[m.default_schedule].toLowerCase()}`) : "On demand"],
    ["Runs on", m.targets.map((x) => TARGETS[x]).join(", ")], ["Resources", `About ${m.runtime.estimated_minutes} min per run, ${m.runtime.memory_mb} MB memory`],
    ["Compatibility", `Python ${m.runtime.version}`], ["Version", `${m.version}, updated ${m.updated}`], ["Author", t.authorName], ["License", m.license],
  ];
  return (
    <div className="wrap py-10">
      <nav aria-label="Breadcrumb" className="mb-4 text-soft"><Link href="/explore" className="hover:underline">Explore</Link> / <Link href={`/explore?category=${m.category}`} className="hover:underline">{category?.name ?? m.category}</Link></nav>
      <div className="grid gap-10 lg:grid-cols-[1fr_20rem]">
        <div className="min-w-0">
          <h1>{m.name}</h1>
          <p className="mt-3 max-w-[62ch] text-lg text-soft">{m.description}</p>
          {t.source === "community" && <p className="mt-3"><Tag tone="blue">Community automation by {t.authorName}</Tag></p>}
          <div className="mt-6 flex flex-wrap gap-3"><Link href={`/automations/${id}/deploy`} className="btn btn-main px-6">{hasServer ? "Deploy Automation" : "Set up this automation"}</Link><Link href={`/automations/${id}/source`} className="btn">View Source Code</Link><a href={`/api/templates/${id}/download`} className="btn"><Download aria-hidden className="size-5" />Download ZIP</a><a href="#setup" className="btn">Documentation</a></div>
          <div className="panel mt-8 p-5 sm:p-8"><Line flow={m.flow} large /></div>
          <Block title="What it does"><Bullets items={m.what_it_does} /></Block>
          <Block title="How it works"><ol className="list-decimal space-y-1.5 pl-5">{m.how_it_works.map((s) => <li key={s}>{s}</li>)}</ol></Block>
          <Block id="setup" title="Install it">
            {m.prerequisites.length > 0 && <><h3 className="mb-2">Before you start</h3><Bullets items={m.prerequisites} /></>}
            <h3 className="mt-5 mb-2">Steps</h3>
            <ol className="list-decimal space-y-1.5 pl-5">{(hasServer ? ["Select Deploy Automation and fill in the settings below.", "Choose a GitHub repository, or let us create a private one.", "Select Deploy. The first run starts when GitHub confirms the workflow."] : ["Select Set up this automation and fill in the settings below.", "Download the GitHub folder.", "Add its files and your secrets to a private repository, then start the first run."]).map((s) => <li key={s}>{s}</li>)}</ol>
            <p className="mt-3">Prefer your own server? Choose Docker on the same page to <Link className="link" href="/docs/vps">run it on a VPS</Link>.</p>
          </Block>
          <Block title="Settings">
            <dl className="border-t border-rule">{t.fields.map((f) => <div key={f.key} className="grid gap-x-6 border-b border-rule py-3 sm:grid-cols-[14rem_1fr]"><dt className="font-semibold">{f.label}</dt><dd className="text-soft">{[f.required ? (f.show_if ? "Required for some choices." : "Required.") : "Optional.", isSecret(f) ? "Stored as an encrypted secret." : "", f.options ? `Choices: ${f.options.map((o) => o.label).join(", ")}.` : "", f.help ?? ""].filter(Boolean).join(" ")}</dd></div>)}</dl>
          </Block>
          <Block title="Security and permissions"><Bullets items={[...m.permissions, ...m.security_notes, ...(m.persist_state ? ["On GitHub, it may write to its repository to remember its progress."] : ["On GitHub, it can only read its repository."])]} /></Block>
          {m.cost_notes && <Block title="Costs"><p>{m.cost_notes}</p></Block>}
          {m.troubleshooting.length > 0 && <Block title="Troubleshooting"><div className="border-t border-rule">{m.troubleshooting.map((x) => <details key={x.problem} className="border-b border-rule"><summary className="py-3 font-semibold">{x.problem}</summary><p className="pb-4 text-soft">{x.fix}</p></details>)}</div></Block>}
          <Block title="Version history"><ul>{m.changelog.map((c) => <li key={c.version}><strong>{c.version}</strong>, {c.date}: {c.notes}</li>)}</ul></Block>
        </div>
        <aside><div className="lg:sticky lg:top-24">
          <dl className="border-t-4 border-sheet">{facts.map(([k, v]) => <div key={k} className="border-b border-rule py-2.5"><dt className="text-sm text-soft">{k}</dt><dd className="font-medium">{v}</dd></div>)}</dl>
          {hasServer && <Feedback id={id} signedIn={Boolean(user)} favorite={favorite} rating={rating} canRate={canRate} average={t.stats.rating} count={t.stats.ratings} />}
        </div></aside>
      </div>
    </div>
  );
}
