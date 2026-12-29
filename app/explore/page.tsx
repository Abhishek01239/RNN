import type { Metadata } from "next";
import Link from "next/link";
import { Empty, Grid, PageHead, TARGETS, TemplateCard } from "@/components/ui";
import { hasServer } from "@/lib/edition";
import { integrations } from "@/lib/integrations/catalog";
import { getCatalog } from "@/lib/templates/registry";
import { searchTemplates } from "@/lib/templates/search";

export const metadata: Metadata = { title: "Explore automations" };

export default async function Explore({ searchParams }: { searchParams: Promise<Record<string, string | string[] | undefined>> }) {
  const raw = await searchParams;
  const p = Object.fromEntries(Object.entries(raw).map(([k, v]) => [k, (Array.isArray(v) ? v[0] : v)?.slice(0, 100) ?? ""]));
  const { templates, categories } = await getCatalog();
  const result = searchTemplates(templates, categories, { ...p, page: Number(p.page) || 1 });
  const used = new Set(templates.flatMap((t) => [...t.meta.integrations.required, ...t.meta.integrations.optional]));
  const pageLink = (page: number) => `/explore?${new URLSearchParams({ ...Object.fromEntries(Object.entries(p).filter(([k, v]) => v && k !== "page")), page: String(page) })}`;
  const select = (name: string, label: string, any: string, options: [string, string][]) => (
    <label className="block"><span className="mb-1 block font-semibold">{label}</span><select name={name} defaultValue={p[name] ?? ""} className="input"><option value="">{any}</option>{options.map(([v, l]) => <option key={v} value={v}>{l}</option>)}</select></label>
  );
  return (
    <div className="wrap py-10">
      <PageHead title="Explore automations" />
      <form className="panel mb-8 p-5" role="search">
        <div className="flex gap-2"><label className="flex-1"><span className="sr-only">Search</span><input type="search" name="q" defaultValue={p.q} placeholder="Search names, categories and tags" className="input" /></label><button className="btn btn-main">Search</button></div>
        <details className="mt-3" open={["category", "integration", "target", "difficulty", "source", "sort"].some((k) => p[k])}>
          <summary className="w-fit py-2 font-semibold text-blue">Filter and sort</summary>
          <div className="mt-2 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {select("category", "Category", "All categories", categories.map((c) => [c.id, c.name]))}
            {select("integration", "Works with", "Any tool", integrations.filter((i) => used.has(i.id)).map((i) => [i.id, i.name]))}
            {select("target", "Runs on", "Anywhere", Object.entries(TARGETS))}
            {select("difficulty", "Difficulty", "Any level", [["beginner", "Beginner"], ["intermediate", "Intermediate"], ["advanced", "Advanced"]])}
            {hasServer && select("source", "Made by", "Everyone", [["official", "Official"], ["community", "Community"]])}
            {select("sort", "Sort by", "Best match", hasServer ? [["popular", "Most deployed"], ["recent", "Recently added"], ["rating", "Highest rated"]] : [["recent", "Recently added"]])}
          </div>
          <div className="mt-4 flex gap-3"><button className="btn">Apply</button><Link href="/explore" className="btn border-transparent">Clear</Link></div>
        </details>
      </form>
      <p className="mb-4 text-soft" role="status">{result.total} {result.total === 1 ? "automation" : "automations"}{p.q && ` for “${p.q}”`}</p>
      {result.total ? <Grid>{result.items.map((t) => <TemplateCard key={t.meta.id} t={t} category={categories.find((c) => c.id === t.meta.category)?.name} />)}</Grid>
        : <Empty title="Nothing matches"><p>Try fewer words or <Link href="/explore" className="link">clear the filters</Link>.{hasServer && <> You can also <Link href="/community" className="link">share an automation</Link> that is missing.</>}</p></Empty>}
      {result.pages > 1 && <nav aria-label="Pages" className="mt-8 flex items-center justify-center gap-4">{result.page > 1 && <Link href={pageLink(result.page - 1)} className="btn">Previous</Link>}<span>Page {result.page} of {result.pages}</span>{result.page < result.pages && <Link href={pageLink(result.page + 1)} className="btn">Next</Link>}</nav>}
    </div>
  );
}
