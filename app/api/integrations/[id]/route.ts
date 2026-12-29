import { z } from "zod";
import { body, route } from "@/lib/api";
import { AppError } from "@/lib/errors";
import { env } from "@/lib/env";
import { githubFor, revokeGitHub } from "@/lib/github/connection";
import { loginApps } from "@/lib/connect/apps";
import { revokeLogin, testLogin } from "@/lib/connect/logins";
import { integrationById } from "@/lib/integrations/catalog";
import { deleteConnection, listConnections, loadCredential, saveConnection, setConnectionStatus } from "@/lib/integrations/store";
import { testCredential } from "@/lib/integrations/test";
import { audit } from "@/lib/supabase/server";

const connectable = (id: string) => {
  const found = integrationById(id);
  if (!found || (found.support !== "connect" && !loginApps[id])) throw new AppError(404, "This integration cannot be connected.", "not_found");
  return found;
};

/** Connect with a key. It is stored only after the service accepts it. */
export const POST = route("user", [15, 600], async ({ req, params, user }) => {
  const { id } = connectable(params.id!);
  if (id === "github") throw new AppError(400, "Use the Connect GitHub button.", "use_oauth");
  if (!env.encryptionKey) throw new AppError(503, "The site owner has not set ENCRYPTION_KEY, so connections cannot be stored safely.", "not_configured");
  const { credential } = await body(req, z.strictObject({ credential: z.string().trim().min(8, "Enter the full value").max(20_000) }));
  const label = await testCredential(id, credential);
  await saveConnection(user.id, id, label, [], credential);
  await audit(user.id, "integration.connect", id);
  return { ok: true, label };
});

/** Test a stored connection again. */
export const PUT = route("user", [30, 600], async ({ params, user }) => {
  const { id } = connectable(params.id!);
  const [credential, all] = await Promise.all([loadCredential(user.id, id), listConnections(user.id)]);
  const lent = id !== "github" && loginApps[id]?.kind === "token" && all.some((c) => c.integration_id === id && c.method === "login");
  if (!credential) throw new AppError(404, "This integration is not connected.", "not_found");
  try {
    const label = id === "github" ? (await (await githubFor(user.id)).get<{ login: string }>("/user")).login : lent ? await testLogin(user.id, id) : await testCredential(id, credential);
    await setConnectionStatus(user.id, id, null);
    return { ok: true, label };
  } catch (error) {
    if (error instanceof AppError && ["test_failed", "github_auth", "login_ended"].includes(error.code)) await setConnectionStatus(user.id, id, error.message);
    throw error;
  }
});

export const DELETE = route("user", [30, 600], async ({ params, user }) => {
  const { id } = connectable(params.id!);
  if (id === "github") await revokeGitHub(user.id);
  else await revokeLogin(user.id, id);
  await deleteConnection(user.id, id);
  await audit(user.id, "integration.disconnect", id);
  return { ok: true };
});
