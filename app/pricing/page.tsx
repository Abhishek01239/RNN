import type { Metadata } from "next";
import Link from "next/link";
import { hasServer } from "@/lib/edition";
import { PageHead, Tag } from "@/components/ui";

export const metadata: Metadata = { title: "Pricing" };
export default function Pricing() {
  const plans: [string, string, string, string, string][] = [
    ["Free automations", "Free", "Every official automation, its source code and everything needed to run it on GitHub.", "/explore?source=official", "Browse official automations"],
    ["Community automations", "Free", "Made by developers and reviewed before they appear. Each shows its author and license.", "/explore?source=community", "Browse community automations"],
    ["Self-hosted automations", "Free", "Docker folders for your own server. You pay only for the server.", "/docs/vps", "Read the server guide"],
  ].filter(([name]) => hasServer || name !== "Community automations") as [string, string, string, string, string][];
  return (
    <div className="wrap py-10">
      <PageHead title="Free to use"><p>There is no subscription and no payment form. We charge no fee for running automations, because they run on your infrastructure.</p></PageHead>
      <ul className="border-t-4 border-sheet">{plans.map(([n, p, d, href, l]) => <li key={n} className="grid gap-x-8 gap-y-2 border-b border-rule py-6 md:grid-cols-[16rem_1fr_auto]"><h2 className="text-xl">{n}</h2><p><strong>{p}.</strong> <span className="text-soft">{d}</span></p><Link href={href} className="link">{l}</Link></li>)}
        <li className="grid gap-x-8 gap-y-2 border-b border-rule py-6 md:grid-cols-[16rem_1fr_auto]"><h2 className="text-xl">Premium services</h2><p className="text-soft">Optional help and extras may come later. Everything above stays free.</p><Tag>Coming soon</Tag></li></ul>
      <section className="mt-14"><h2>Costs that other services may charge</h2><dl className="mt-4 grid gap-6 sm:grid-cols-2">
        {[["GitHub Actions", "Free accounts include 2,000 minutes per month for private repositories. Public repositories are free."], ["AI providers", "Automations that use AI need your own API key. Some providers have a free tier with limits."], ["YouTube, Google and Pinterest", "Their APIs are free up to a daily quota. Some need an approved developer app."], ["Your server", "You choose and pay for it. The smallest plan of most providers is enough."]].map(([k, v]) => <div key={k}><dt className="font-bold">{k}</dt><dd className="mt-1 text-soft">{v}</dd></div>)}</dl></section>
    </div>
  );
}
