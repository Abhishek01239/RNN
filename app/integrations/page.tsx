import type { Metadata } from "next";
import Link from "next/link";
import { Connect } from "@/components/connect";
import { Icon } from "@/components/icon";
import { Time } from "@/components/time";
import { Notice, PageHead, Tag } from "@/components/ui";
import { env, hasAccounts, hasGitHub } from "@/lib/env";
import { loginApps, loginReady } from "@/lib/connect/apps";
import { integrations, type Integration } from "@/lib/integrations/catalog";
import { listConnections, type Connection } from "@/lib/integrations/store";
import { getViewer } from "@/lib/supabase/server";

export const metadata: Metadata = { title: "Integrations" };
const ERRORS: Record<string, string> = { oauth_state: "The connection request expired or was opened in another browser. Connect again.", oauth_denied: "You cancelled the connection on GitHub.", oauth_scopes: "GitHub did not grant repository and workflow access. Connect again and approve both.", oauth_failed: "GitHub did not confirm the connection. Try again.", github_not_configured: "The site owner has not added the GitHub keys yet.", rate_limited: "Too many tries. Wait ten minutes.",
  login_state: "The connection request expired or was opened in another browser. Connect again.", login_denied: "You cancelled the connection.", login_failed: "The service did not confirm the connection. Try again.", login_scopes: "One of the permissions was left unticked. Connect again and tick every box.", login_not_configured: "The site owner has not set up this login yet.", login_unreachable: "The service did not answer. Try again in a minute." };

export default async function Integrations({ searchParams }: { searchParams: Promise<{ error?: string; connected?: string }> }) {
  const q = await searchParams, user = await getViewer(), connections: Connection[] = user ? await listConnections(user.id) : [];
  const support = (i: Integration) => (loginReady(i.id) || connections.some((c) => c.integration_id === i.id) ? "connect" : i.support);
  const card = (i: Integration) => { const c = connections.find((x) => x.integration_id === i.id), login = loginReady(i.id), kind = loginApps[i.id]?.kind; return (
    <li key={i.id} className="border-b border-rule py-5"><div className="flex gap-4"><Icon name={i.icon} className="mt-1 size-6 shrink-0" /><div className="min-w-0 flex-1">
      <div className="flex flex-wrap items-center gap-2"><h3>{i.name}</h3>{c ? <Tag tone={c.status === "connected" ? "ok" : "bad"}>{c.status === "connected" ? "Connected" : "Needs attention"}</Tag> : support(i) === "soon" ? <Tag>Coming soon</Tag> : null}</div>
      <p className="text-soft">{i.description}</p>
      <p className="mt-1 text-sm text-soft">{login ? "Log in with your account" : i.auth}{i.permissions.length > 0 && `. ${i.permissions.join(". ")}.`}</p>
      {c && <p className="mt-1 [overflow-wrap:anywhere]">{c.account_label}, tested <Time value={c.last_tested_at} /></p>}
      {c?.last_error && <p className="mt-1 font-medium text-bad">{c.last_error}</p>}
      {support(i) === "connect" && user && <div className="mt-3"><Connect id={i.id} label={i.label} help={i.help} multiline={i.multiline} connected={Boolean(c)} ready={i.id === "github" ? hasGitHub() : Boolean(env.encryptionKey)} login={login} keyed={i.support === "connect"} loggedIn={c?.method === "login"} testable={i.id !== "slack" && !(kind === "webhook" && i.support !== "connect")} /></div>}
    </div></div></li>); };
  const group = (title: string, text: string, kind: Integration["support"]) => <section className="mt-12"><h2>{title}</h2><p className="mt-1 mb-4 max-w-[65ch] text-soft">{text}</p><ul className="grid gap-x-12 border-t border-rule lg:grid-cols-2">{integrations.filter((i) => support(i) === kind).map(card)}</ul></section>;
  return (
    <div className="wrap py-10">
      <PageHead title="Integrations"><p>Connect GitHub to deploy. Save other connections once to reuse them in several automations.</p></PageHead>
      {q.error && <Notice tone="bad">{ERRORS[q.error] ?? "The connection failed. Try again."}</Notice>}{q.connected === "github" && connections.some((c) => c.integration_id === "github") && <Notice tone="ok">GitHub is connected.</Notice>}
 {q.connected && q.connected !== "github" && connections.some((c) => c.integration_id === q.connected) && <Notice tone="ok">{integrations.find((i) => i.id === q.connected)?.name} is connected.</Notice>}
      {!user && <Notice tone="blue">{hasAccounts() ? <><Link href="/login?next=/integrations" className="link">Log in</Link> to connect your accounts.</> : "Accounts are not set up on this site yet. The Docker download works without one."}</Notice>}
      {group("Connections", "A connection is saved only after a real test succeeds. It is encrypted, and it leaves this site only for automations you deploy with it.", "connect")}
      {group("Set up in each automation", "You enter these when you deploy. They go directly to your repository's encrypted secrets, and we keep no copy.", "per-automation")}
      {group("Coming soon", "These do not work yet.", "soon")}
    </div>
  );
}
