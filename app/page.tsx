import Link from "next/link";
import { Search } from "lucide-react";
import { Icon } from "@/components/icon";
import { Grid, TemplateCard } from "@/components/ui";
import { hasServer } from "@/lib/edition";
import { SCHEDULE_LABELS } from "@/lib/schedule";
import { getCatalog, type CatalogEntry } from "@/lib/templates/registry";

const faq = [
  ["Is it really free?", "Browsing, downloading and deploying cost nothing here. Your automations run on your own GitHub account or server, so its limits apply. Some automations need an API that may charge you, and their page says so."],
  ["Do I need to know how to code?", "No. You fill in a form, and the files are created for you. You can read and change the code whenever you want."],
  ["Where do my passwords and API keys go?", hasServer ? "Straight into your repository's encrypted GitHub secrets. We keep only the connections you choose to save, and those are encrypted." : "You add them yourself, to your repository's encrypted secrets or a file on your server. This site never asks for them."],
  ["Can I run an automation every minute?", "Not on GitHub Actions. Its shortest schedule is every 5 minutes, and runs can start late when GitHub is busy. Use the Docker version on a server if you need exact times."],
  ["What happens if I leave?", "Everything keeps running. The code and schedule live in your repository and do not depend on this site."],
];
const steps = [["Choose an automation", "Search or browse, then read what it does, what it needs and its source code."], ["Fill in your settings", hasServer ? "Connect GitHub and answer a short form. Every setting is checked before anything is deployed." : "Answer a short form. Every setting is checked, and nothing you type leaves this page."], ["Let it run", hasServer ? "The files go to your repository, and GitHub starts the schedule. Follow each run from your dashboard." : "Download the folder and add it to your GitHub repository or server. The schedule starts there."]];

function Section({ title, href, more, children }: { title: string; href?: string; more?: string; children: React.ReactNode }) {
  return <section className="wrap mt-16"><div className="mb-5 flex flex-wrap items-baseline justify-between gap-2"><h2>{title}</h2>{href && <Link href={href} className="link">{more}</Link>}</div>{children}</section>;
}

export default async function Home() {
  const { templates, categories } = await getCatalog();
  const featured = templates.filter((t) => t.featured).slice(0, 6);
  const board = featured.filter((t) => t.meta.triggers.schedule);
  const popular = templates.filter((t) => t.stats.deployments > 0).sort((a, b) => b.stats.deployments - a.stats.deployments).slice(0, 3);
  const recent = [...templates].sort((a, b) => b.addedAt.localeCompare(a.addedAt)).filter((t) => !featured.includes(t)).slice(0, 3);
  const community = templates.filter((t) => t.source === "community").slice(0, 3);
  const name = (t: CatalogEntry) => categories.find((c) => c.id === t.meta.category)?.name;
  const cards = (list: CatalogEntry[]) => <Grid>{list.map((t) => <TemplateCard key={t.meta.id} t={t} category={name(t)} />)}</Grid>;
  return (
    <>
      <section className="wrap grid items-center gap-10 pt-10 lg:grid-cols-[1.05fr_1fr] lg:pt-16">
        <div>
          <h1 className="text-[2.6rem] leading-[1.05] font-extrabold sm:text-6xl">Automate Everything. Pay Nothing to Get Started.</h1>
          <p className="mt-5 max-w-[46ch] text-lg text-soft">Discover powerful automation workflows, connect your tools and deploy them on your own infrastructure.</p>
          <form action="/explore" role="search" className="mt-7 flex max-w-xl gap-2">
            <label className="relative flex-1"><span className="sr-only">Search automations</span><Search aria-hidden className="absolute top-3.5 left-3.5 size-5 text-soft" /><input name="q" type="search" placeholder="Try email or CSV" className="input min-h-12 pl-11" /></label>
            <button className="btn min-h-12">Search</button>
          </form>
          <div className="mt-4 flex flex-wrap gap-3"><Link href="/explore" className="btn btn-main min-h-12 px-5">Explore Automations</Link><Link href="/automations/uptime-monitor/deploy" className="btn min-h-12 px-5">Create Your First Automation</Link></div>
        </div>
        <div className="rounded-lg bg-sheet p-5 text-sheet-ink sm:p-7">
          <h2 className="text-xl">Ready to run</h2>
          <ul className="mt-3 border-t-2 border-sheet-ink">
            {board.map((t) => (
              <li key={t.meta.id} className="border-b border-sheet-rule"><Link href={`/automations/${t.meta.id}`} className="grid gap-x-4 py-3 hover:underline sm:grid-cols-[1fr_auto]">
                <span className="font-bold">{t.meta.name}</span><span className="sm:text-right">{t.meta.default_schedule === "manual" ? "On demand" : SCHEDULE_LABELS[t.meta.default_schedule]}</span>
                <span className="text-[0.95rem] sm:col-span-2">{t.meta.flow[0]!.label} to {t.meta.flow[2]!.label}</span>
              </Link></li>
            ))}
          </ul>
        </div>
      </section>
      <Section title="Featured automations" href="/explore" more={`See all ${templates.length}`}>{cards(featured)}</Section>
      {hasServer && <Section title="Popular automations">{popular.length ? cards(popular) : <p className="max-w-[60ch] text-soft">This list counts real deployments, and nobody has deployed one here yet. <Link href="/automations/uptime-monitor" className="link">Start with the uptime monitor</Link>, which needs no other account.</p>}</Section>}
      <Section title="Recently added" href="/explore?sort=recent" more="See the newest">{cards(recent)}</Section>
      <Section title="Browse by category" href="/categories" more="All categories">
        <ul className="grid gap-x-8 border-t border-rule sm:grid-cols-2 lg:grid-cols-3">
          {categories.filter((c) => templates.some((t) => t.meta.category === c.id)).map((c) => <li key={c.id} className="border-b border-rule"><Link href={`/explore?category=${c.id}`} className="flex items-center gap-3 py-3.5 font-semibold hover:underline"><Icon name={c.icon} /><span className="flex-1">{c.name}</span><span className="font-normal text-soft">{templates.filter((t) => t.meta.category === c.id).length}</span></Link></li>)}
        </ul>
      </Section>
      <Section title="How it works">
        <ol className="grid gap-8 md:grid-cols-3">{steps.map(([title, text], i) => <li key={title} className="border-t-4 border-sheet pt-4"><h3>{i + 1}. {title}</h3><p className="mt-1 text-soft">{text}</p></li>)}</ol>
      </Section>
      <Section title="Deploy on your infrastructure" href="/deployment" more="Compare the options">
        <div className="grid gap-px overflow-hidden rounded-lg border border-rule bg-rule md:grid-cols-3">
          {[["GitHub Actions", hasServer ? "Deployed for you, with status and logs in your dashboard. Needs only a free GitHub account." : "Download a folder that is ready for your repository. Needs only a free GitHub account."], ["Your server", "Download a Docker folder with your settings already in it."], ["Your computer", "Download the source and run it with Python. A connected desktop agent is coming soon."]].map(([t, d]) => <div key={t} className="bg-panel p-6"><h3>{t}</h3><p className="mt-1 text-soft">{d}</p></div>)}
        </div>
      </Section>
      <Section title="Why use our platform?">
        <dl className="grid gap-x-10 gap-y-6 sm:grid-cols-2">
          {[["You own everything", "The code is in your repository. Read it, change it or take it elsewhere."], ["Your secrets stay with you", "Keys go to your repository's encrypted secrets, never into the code."], hasServer ? ["Status you can trust", "We show what GitHub reports. If a deployment is not confirmed, it is not called successful."] : ["Checked before you download", "Mistakes in your settings are shown in the form, not in a failed run."], ["Clear about cost", "Each page lists the accounts, quotas and paid APIs an automation needs."]].map(([t, d]) => <div key={t}><dt className="text-lg font-bold">{t}</dt><dd className="mt-1 max-w-[50ch] text-soft">{d}</dd></div>)}
        </dl>
      </Section>
      {hasServer && <Section title="Community contributions" href="/community" more="Share yours">{community.length ? cards(community) : <p className="max-w-[60ch] text-soft">No community automations are published yet. Share one, and it will appear here after a review.</p>}</Section>}
      <Section title="Frequently asked questions">
        <div className="max-w-3xl border-t border-rule">{faq.map(([q, a]) => <details key={q} className="border-b border-rule"><summary className="py-4 text-lg font-semibold">{q}</summary><p className="max-w-[65ch] pb-5 text-soft">{a}</p></details>)}</div>
      </Section>
    </>
  );
}
