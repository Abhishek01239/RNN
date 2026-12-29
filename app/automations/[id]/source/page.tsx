import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import { PageHead } from "@/components/ui";
import { hasServer } from "@/lib/edition";
import { workflowYaml } from "@/lib/deploy/files";
import { getTemplate, readShared } from "@/lib/templates/registry";
import { isSecret } from "@/lib/templates/schema";

export const metadata: Metadata = { title: "Source code" };
export default async function Source({ params, searchParams }: { params: Promise<{ id: string }>; searchParams: Promise<{ file?: string }> }) {
  const { id } = await params, t = await getTemplate(id);
  if (!t) notFound();
  const files: Record<string, string> = {
    "main.py": t.files["main.py"]!, ...(await readShared(t.meta.shared)), "requirements.txt": t.files["requirements.txt"]!, "schema.json": JSON.stringify({ fields: t.fields }, null, 2),
    "workflow.yml": workflowYaml(t, { slug: id, name: t.meta.name, cron: t.meta.triggers.schedule ? "17 9 * * *" : null, timezone: "UTC", secretPrefix: "AUTO" }, `automations/${id}`, t.fields.filter(isSecret).map((f) => f.key)),
    "README.md": t.files["README.md"]!,
  };
  const asked = (await searchParams).file ?? "", file = Object.hasOwn(files, asked) ? asked : "main.py";
  return (
    <div className="wrap py-10">
      <PageHead title={`${t.meta.name}: source code`}><p>These are the files that are deployed. {file === "workflow.yml" && "This workflow is an example. Yours uses your own schedule and settings."}</p></PageHead>
      <nav aria-label="Files" className="flex gap-1 overflow-x-auto pb-2">{Object.keys(files).map((f) => <Link key={f} href={`?file=${f}`} aria-current={f === file ? "page" : undefined} className="rounded-md px-3 py-2 font-mono text-sm whitespace-nowrap hover:bg-sunk aria-[current]:bg-sheet aria-[current]:text-sheet-ink">{f}</Link>)}</nav>
      <pre tabIndex={0} aria-label={file} className="panel max-h-[75vh] overflow-auto p-4 text-sm leading-relaxed"><code>{files[file]}</code></pre>
      <div className="mt-5 flex flex-wrap gap-3"><Link href={`/automations/${id}/deploy`} className="btn btn-main">{hasServer ? "Deploy Automation" : "Set up this automation"}</Link><a href={`/api/templates/${id}/download`} className="btn">Download ZIP</a><Link href={`/automations/${id}`} className="btn border-transparent">Back to details</Link></div>
    </div>
  );
}
