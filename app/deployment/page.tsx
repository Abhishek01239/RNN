import type { Metadata } from "next";
import Link from "next/link";
import { PageHead, Tag } from "@/components/ui";

import { hasServer } from "@/lib/edition";

export const metadata: Metadata = { title: "Deployment" };
const rows: [string, string, string, string][] = [
  ["What you need", "A free GitHub account", "A Linux server with Docker", "Python 3.12 or newer"], ["Setup", hasServer ? "Automatic" : "Download, upload to a repository", "Download, fill in .env, one command", "Download, then run main.py"],
  ["Shortest schedule", "Every 5 minutes, sometimes late", "Every minute, on time", "Your own scheduler"], ["Status and logs", hasServer ? "On your dashboard" : "On GitHub, under Actions", "On your server", "On your computer"],
  ["Where secrets are", "GitHub encrypted secrets", "The .env file on your server", "Your computer"], ["Cost", "Free minutes, then GitHub's prices", "Your server", "None"],
];
export default function Deployment() {
  return (
    <div className="wrap py-10">
      <PageHead title="Choose where your automations run"><p>Nothing runs on our servers. We prepare the files, and your infrastructure does the work.</p></PageHead>
      <div className="overflow-x-auto" tabIndex={0} role="region" aria-label="Comparison of deployment options"><table className="w-full min-w-[44rem] border-t-4 border-sheet text-left"><thead><tr className="border-b border-rule align-bottom"><td className="w-44" /><th scope="col" className="py-4 pr-5 text-lg">GitHub Actions<br /><Tag tone="ok">Available</Tag></th><th scope="col" className="py-4 pr-5 text-lg">Your server<br /><Tag tone="ok">Download available</Tag></th><th scope="col" className="py-4 pr-5 text-lg">Your computer<br /><Tag tone="ok">Download available</Tag></th></tr></thead>
        <tbody>{rows.map(([k, ...v]) => <tr key={k} className="border-b border-rule align-top"><th scope="row" className="py-3 pr-5 font-semibold">{k}</th>{v.map((x, i) => <td key={i} className="py-3 pr-5">{x}</td>)}</tr>)}</tbody></table></div>
      <div className="mt-8 flex flex-wrap gap-3"><Link href="/explore" className="btn btn-main">Choose an automation</Link><Link href={hasServer ? "/docs/first-deployment" : "/docs/github-by-hand"} className="btn">Read the GitHub guide</Link><Link href="/docs/vps" className="btn">Read the server guide</Link></div>
      <section className="mt-14 grid gap-10 md:grid-cols-2">
        <div><h2>GitHub's free limits</h2><p className="mt-3 text-soft">Public repositories run standard workflows for free. Private repositories on a free account include 2,000 minutes per month, and each run is rounded up to a full minute. The deploy page estimates what your schedule uses. GitHub can change these limits, so check <a className="link" href="https://docs.github.com/en/billing/concepts/product-billing/github-actions">GitHub&apos;s billing page</a>.</p></div>
        <div><h2>Desktop agent <Tag>Coming soon</Tag></h2><p className="mt-3 text-soft">A small program for your computer that will receive only signed jobs that you approved, keep secrets local and report the status here. Until then, use the source download.</p></div>
      </section>
    </div>
  );
}
