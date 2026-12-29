import { z } from "zod";
import { body, route } from "@/lib/api";
import { AppError } from "@/lib/errors";
import { revokeLogin } from "@/lib/connect/logins";
import { listConnections } from "@/lib/integrations/store";
import { revokeGitHub } from "@/lib/github/connection";
import { adminClient, must, userClient } from "@/lib/supabase/server";

export const PATCH = route("user", [20, 300], async ({ req, user }) => {
  const { name } = await body(req, z.strictObject({ name: z.string().trim().min(1, "Enter a name").max(80) }));
  must(await (await userClient()).from("profiles").update({ display_name: name }).eq("id", user.id));
  return { ok: true };
});

/** Deletes the account and everything we hold about it. Automations in the user's repositories stay theirs. */
export const DELETE = route("user", [5, 600], async ({ req, user }) => {
  const { email } = await body(req, z.strictObject({ email: z.string() }));
  if (email.trim().toLowerCase() !== user.email.toLowerCase()) throw new AppError(400, "Type your email address to confirm.", "confirm");
  await Promise.all([revokeGitHub(user.id), ...(await listConnections(user.id)).filter((c) => c.method === "login").map((c) => revokeLogin(user.id, c.integration_id, true))]);
  const { error } = await adminClient().auth.admin.deleteUser(user.id);
  if (error) throw new Error(error.message);
  await (await userClient()).auth.signOut({ scope: "local" }).catch(() => {});
  return { ok: true };
});
