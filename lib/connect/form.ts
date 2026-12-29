import "server-only";
import { usable } from "../deploy/service";
import { listConnections } from "../integrations/store";
import { integrations } from "../integrations/catalog";
import { loginReady } from "./apps";

/** What a settings form needs: saved credentials, and the services with a login. A null label means not connected yet. */
export async function formConnections(userId?: string) {
  const all = userId ? await listConnections(userId) : [], can = usable(all);
  const label = (id: string) => all.find((c) => c.integration_id === id)!.account_label;
  const loggedIn = new Set(all.filter((c) => c.method === "login" && c.status === "connected").map((c) => c.integration_id));
  return {
    connections: Object.fromEntries(can.connected.map((id) => [id, label(id)])) as Record<string, string>,
    logins: Object.fromEntries(integrations.filter((i) => loginReady(i.id)).map((i) => [i.id, { name: i.name, account: loggedIn.has(i.id) ? label(i.id) : null }])) as Record<string, { name: string; account: string | null }>,
  };
}
