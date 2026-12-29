import type { Metadata } from "next";
import { notFound } from "next/navigation";
import { DeployForm } from "@/components/deploy-form";
import { Notice, PageHead } from "@/components/ui";
import { hasGitHub } from "@/lib/env";
import { listConnections } from "@/lib/integrations/store";
import { requireUser } from "@/lib/page";
import { must, userClient } from "@/lib/supabase/server";
import { getTemplate } from "@/lib/templates/registry";

export const metadata: Metadata = { title: "Edit settings" };
export default async function Settings({ params }: { params: Promise<{ id: string }> }) {
  const { id } = await params, user = await requireUser(`/dashboard/automations/${id}/settings`), db = await userClient();
  if (!/^[0-9a-f-]{36}$/.test(id)) notFound();
  const a = must(await db.from("user_automations").select("id,name,template_id,template_version,cron,timezone,location").eq("id", id).neq("status", "removed").maybeSingle());
  if (!a) notFound();
  const c = must(await db.from("automation_configurations").select("values,secret_keys").eq("automation_id", id).single());
  const t = await getTemplate(a.template_id as string);
  if (!t) return <div className="wrap py-10"><PageHead title="Edit settings" /><Notice tone="warn">This automation was removed from the marketplace, so it cannot be redeployed. Your copy keeps running, and you can edit its files on GitHub.</Notice></div>;
  const connections = Object.fromEntries((await listConnections(user.id)).filter((x) => x.status === "connected").map((x) => [x.integration_id, x.account_label])), m = t.meta;
  return (
    <div className="wrap py-10">
      <PageHead title={`Edit ${a.name}`}><p>Saving updates the files in your repository.{a.template_version !== m.version && ` This also updates it from version ${a.template_version} to ${m.version}.`}</p></PageHead>
      {!connections.github && <div className="mb-8 max-w-2xl"><Notice tone="warn" title="GitHub is not connected"><a className="link" href="/integrations">Connect GitHub</a> before you save.</Notice></div>}
      <DeployForm template={{ id: m.id, name: m.name, schedule: m.triggers.schedule, defaultSchedule: m.default_schedule, minutes: m.runtime.estimated_minutes, costNotes: m.cost_notes, local: false }} fields={t.fields} signedIn githubReady={hasGitHub()} connections={connections}
        existing={{ id, name: a.name as string, values: c!.values as Record<string, unknown>, secretKeys: c!.secret_keys as string[], cron: a.cron as string | null, timezone: a.timezone as string, repo: (a.location as { repo?: string }).repo ?? null }} />
    </div>
  );
}
