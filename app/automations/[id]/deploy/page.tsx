import type { Metadata } from "next";
import { notFound } from "next/navigation";
import { DeployForm } from "@/components/deploy-form";
import { Notice, PageHead } from "@/components/ui";
import { hasGitHub } from "@/lib/env";
import { formConnections } from "@/lib/connect/form";
import { getViewer } from "@/lib/supabase/server";
import { getTemplate } from "@/lib/templates/registry";

export const metadata: Metadata = { title: "Deploy" };
export default async function Deploy({ params, searchParams }: { params: Promise<{ id: string }>; searchParams: Promise<{ connected?: string }> }) {
  const t = await getTemplate((await params).id);
  if (!t) notFound();
  const user = await getViewer(), m = t.meta;
  const { connections, logins } = await formConnections(user?.id), connected = (await searchParams).connected ?? "", login = Object.hasOwn(logins, connected) ? logins[connected] : undefined;
  return (
    <div className="wrap py-10">
      <PageHead title={`${hasGitHub() ? "Deploy" : "Set up"} ${m.name}`}><p>{m.summary}</p></PageHead>
      {connected === "github" && connections.github && <div className="mb-8 max-w-2xl"><Notice tone="ok">GitHub is connected as {connections.github}.</Notice></div>}
      {login?.account && <div className="mb-8 max-w-2xl"><Notice tone="ok">{login.name} is connected as {login.account}.</Notice></div>}
      <DeployForm template={{ id: m.id, name: m.name, schedule: m.triggers.schedule, defaultSchedule: m.default_schedule, minutes: m.runtime.estimated_minutes, costNotes: m.cost_notes, local: m.targets.includes("local") }} fields={t.fields} signedIn={Boolean(user)} githubReady={hasGitHub()} connections={connections} logins={logins} />
    </div>
  );
}
