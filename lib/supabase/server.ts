import "server-only";
import { cache } from "react";
import { cookies } from "next/headers";
import { createServerClient } from "@supabase/ssr";
import { createClient, type SupabaseClient } from "@supabase/supabase-js";
import { env, hasAccounts } from "../env";
import { AppError } from "../errors";

/** The browser never talks to Supabase, so session cookies can stay out of reach of scripts. */
export const cookieOptions = () => ({ httpOnly: true, sameSite: "lax" as const, secure: env.appUrl.startsWith("https://"), path: "/" });

/**
 * Next.js reuses identical GET requests within one render, so reading a row again after changing it would return the old row.
 * Passing a signal turns that off. It also puts a limit on slow queries.
 */
const freshFetch: typeof fetch = (input, init) => fetch(input, { ...init, cache: "no-store", signal: init?.signal ?? AbortSignal.timeout(15_000) });

/** Acts as the signed-in user. Row Level Security applies to every query. */
export async function userClient() {
  if (!hasAccounts()) throw new AppError(503, "Accounts are not set up on this site yet.", "not_configured");
  const jar = await cookies();
  return createServerClient(env.supabaseUrl, env.supabaseAnonKey, {
    cookieOptions: cookieOptions(),
    global: { fetch: freshFetch },
    cookies: {
      getAll: () => jar.getAll(),
      setAll: (all) => {
        try { all.forEach(({ name, value, options }) => jar.set(name, value, options)); }
        catch { /* Server Components cannot set cookies. proxy.ts refreshes the session instead. */ }
      },
    },
  });
}

let anon: SupabaseClient | undefined, admin: SupabaseClient | undefined;
const options = { auth: { persistSession: false, autoRefreshToken: false }, global: { fetch: freshFetch } };

/** Public data only. */
export const anonClient = () => (anon ??= createClient(env.supabaseUrl, env.supabaseAnonKey, options));

/** Ignores Row Level Security. Every query must filter by the user's id itself. */
export function adminClient(): SupabaseClient {
  if (!hasAccounts()) throw new AppError(503, "Accounts are not set up on this site yet.", "not_configured");
  return (admin ??= createClient(env.supabaseUrl, env.supabaseServiceKey, options));
}

export interface Viewer { id: string; email: string; name: string; isAdmin: boolean }

/** The signed-in user, checked with the auth server and not only read from the cookie. */
export const getViewer = cache(async (): Promise<Viewer | null> => {
  if (!hasAccounts()) return null;
  const db = await userClient();
  const { data } = await db.auth.getUser();
  if (!data.user) return null;
  const [profile, role] = await Promise.all([
    db.from("profiles").select("display_name").eq("id", data.user.id).maybeSingle(),
    db.from("user_roles").select("role").eq("user_id", data.user.id).maybeSingle(),
  ]);
  const email = data.user.email ?? "";
  return { id: data.user.id, email, name: profile.data?.display_name || email.split("@")[0] || "You", isAdmin: role.data?.role === "admin" };
});

/** Throws on a database error, so a failed query is never shown as an empty list. */
export function must<T>(result: { data: T; error: { message: string } | null }): NonNullable<T> | T {
  if (result.error) throw new Error(`Database: ${result.error.message}`);
  return result.data;
}

export async function audit(actor: string | null, action: string, target?: string, details: Record<string, unknown> = {}) {
  must(await adminClient().from("audit_logs").insert({ actor_id: actor, action, target, details }));
}
