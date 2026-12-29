import type { Metadata } from "next";
import Link from "next/link";
import { Icon } from "@/components/icon";
import { PageHead } from "@/components/ui";
import { getCatalog } from "@/lib/templates/registry";

export const metadata: Metadata = { title: "Categories" };
export default async function Categories() {
  const { templates, categories } = await getCatalog();
  const count = (id: string) => templates.filter((t) => t.meta.category === id || categories.find((c) => c.id === t.meta.category)?.parent_id === id).length;
  return (
    <div className="wrap py-10">
      <PageHead title="Categories" />
      <ul className="grid gap-x-10 border-t border-rule md:grid-cols-2">
        {categories.filter((c) => !c.parent_id).map((c) => { const n = count(c.id); return (
          <li key={c.id} className="flex gap-4 border-b border-rule py-5">
            <Icon name={c.icon} className="mt-0.5 size-6 shrink-0" />
            <div className="min-w-0 flex-1">
              <h2 className="text-lg">{n ? <Link href={`/explore?category=${c.id}`} className="hover:underline">{c.name}</Link> : c.name}</h2>
              <p className="text-soft">{c.description}</p>
              {categories.filter((s) => s.parent_id === c.id).map((s) => <Link key={s.id} href={`/explore?category=${s.id}`} className="link mt-1 mr-4 inline-block">{s.name}</Link>)}
            </div>
            <span className="shrink-0 text-soft">{n || "None yet"}</span>
          </li>); })}
      </ul>
    </div>
  );
}
