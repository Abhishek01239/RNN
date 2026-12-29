import "server-only";
import { decrypt, encrypt } from "../crypto";
import { adminClient, must } from "../supabase/server";

const context = (userId: string, integration: string) => `${userId}:${integration}`;
export interface Connection { integration_id: string; account_label: string; scopes: string[]; status: "connected" | "error"; last_tested_at: string | null; last_error: string | null }

/** Call this only after a real test has passed. */
export async function saveConnection(userId: string, integration: string, label: string, scopes: string[], credential: string) {
  const db = adminClient(), now = new Date().toISOString();
  const ciphertext = encrypt(credential, context(userId, integration));
  const row = must(await db.from("user_integrations").upsert({ user_id: userId, integration_id: integration, account_label: label.slice(0, 200), scopes, status: "connected", last_tested_at: now, last_error: null },
    { onConflict: "user_id,integration_id" }).select("id").single()) as { id: string };
  must(await db.from("integration_credentials").upsert({ user_integration_id: row.id, ciphertext, updated_at: now }, { onConflict: "user_integration_id" }));
}

export async function loadCredential(userId: string, integration: string): Promise<string | null> {
  const db = adminClient();
  const row = must(await db.from("user_integrations").select("id").eq("user_id", userId).eq("integration_id", integration).maybeSingle()) as { id: string } | null;
  if (!row) return null;
  const cred = must(await db.from("integration_credentials").select("ciphertext").eq("user_integration_id", row.id).maybeSingle()) as { ciphertext: string } | null;
  return cred ? decrypt(cred.ciphertext, context(userId, integration)) : null;
}

export async function listConnections(userId: string): Promise<Connection[]> {
  return must(await adminClient().from("user_integrations").select("integration_id,account_label,scopes,status,last_tested_at,last_error").eq("user_id", userId)) as Connection[];
}
export async function setConnectionStatus(userId: string, integration: string, error: string | null) {
  must(await adminClient().from("user_integrations").update({ status: error ? "error" : "connected", last_error: error, last_tested_at: new Date().toISOString() }).eq("user_id", userId).eq("integration_id", integration));
}
export async function deleteConnection(userId: string, integration: string) {
  must(await adminClient().from("user_integrations").delete().eq("user_id", userId).eq("integration_id", integration));
}
