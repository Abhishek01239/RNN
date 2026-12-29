import type { Metadata } from "next";
import Link from "next/link";
import { PageHead } from "@/components/ui";
import { docs } from "@/lib/docs";
export const metadata: Metadata = { title: "Documentation" };
export default function Docs() {
  return <div className="wrap py-10"><PageHead title="Documentation"><p>Short guides for setting up, scheduling and running automations.</p></PageHead><div className="grid gap-10 md:grid-cols-3">{docs.map(([title, list]) => <section key={title} className="border-t-4 border-sheet pt-4"><h2 className="text-xl">{title}</h2><ul className="mt-2">{list.map(([slug, name]) => <li key={slug} className="border-b border-rule"><Link href={`/docs/${slug}`} className="block py-3 font-medium hover:underline">{name}</Link></li>)}</ul></section>)}</div></div>;
}
