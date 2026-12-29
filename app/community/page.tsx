import type { Metadata } from "next";
import Link from "next/link";
import { SubmitForm } from "@/components/submit-form";
import { Grid, Notice, PageHead, TemplateCard } from "@/components/ui";
import { hasAccounts } from "@/lib/env";
import { getViewer } from "@/lib/supabase/server";
import { getCatalog } from "@/lib/templates/registry";

export const metadata: Metadata = { title: "Community" };
export default async function Community() {
  const user = await getViewer(), list = (await getCatalog()).templates.filter((t) => t.source === "community");
  return (
    <div className="wrap py-10">
      <PageHead title="Community automations"><p>Built by developers, reviewed before they are published, and credited to their authors.</p></PageHead>
      {list.length ? <Grid>{list.map((t) => <TemplateCard key={t.meta.id} t={t} />)}</Grid> : <p className="text-soft">Nothing is published yet. Yours can be the first.</p>}
      <section className="mt-14"><h2>Share an automation</h2><p className="mt-2 mb-6 max-w-[65ch] text-soft">Send your template, and we check its format and code without running it. Then an administrator reads it. Follow <Link href="/docs/custom-templates" className="link">the template guide</Link> to prepare the files.</p>
        {user ? <SubmitForm /> : <Notice tone="blue">{hasAccounts() ? <><Link href="/login?next=/community" className="link">Log in</Link> to submit an automation.</> : "Submissions open when accounts are set up on this site."}</Notice>}</section>
    </div>
  );
}
