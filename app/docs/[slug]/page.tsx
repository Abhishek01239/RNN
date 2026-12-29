import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import Markdown from "react-markdown";
import gfm from "remark-gfm";
import { docs, docTitle, readDoc } from "@/lib/docs";
type Props = { params: Promise<{ slug: string }> };
export async function generateMetadata({ params }: Props): Promise<Metadata> { return { title: docTitle((await params).slug) ?? "Not found" }; }
export default async function Doc({ params }: Props) {
  const { slug } = await params, text = await readDoc(slug);
  if (!text) notFound();
  const nav = docs.map(([title, list]) => <div key={title} className="mb-5"><p className="font-bold">{title}</p><ul>{list.map(([s, name]) => <li key={s}><Link href={`/docs/${s}`} aria-current={s === slug ? "page" : undefined} className="block py-1.5 text-soft hover:underline aria-[current]:font-semibold aria-[current]:text-ink">{name}</Link></li>)}</ul></div>);
  return (
    <div className="wrap grid gap-10 py-10 lg:grid-cols-[15rem_1fr]">
      <nav aria-label="Documentation"><details className="panel p-4 lg:hidden"><summary className="font-semibold">All guides</summary><div className="mt-3">{nav}</div></details><div className="hidden lg:block">{nav}</div></nav>
      <article className="prose min-w-0"><Markdown remarkPlugins={[gfm]}>{text}</Markdown></article>
    </div>
  );
}
