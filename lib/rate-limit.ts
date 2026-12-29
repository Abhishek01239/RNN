import "server-only";
import { hasAccounts } from "./env";
import { AppError } from "./errors";
import { adminClient, must } from "./supabase/server";

const memory = new Map<string, { hits: number; resets: number }>();

/** Counted in the database, so it holds across server instances. Falls back to memory without one. */
export async function rateLimit(key: string, limit: number, seconds: number) {
  let allowed: boolean;
  if (hasAccounts()) {
    allowed = must(await adminClient().rpc("hit_rate_limit", { p_key: key, p_limit: limit, p_seconds: seconds })) as boolean;
  } else {
    const now = Date.now();
    if (memory.size > 5000) for (const [k, v] of memory) if (v.resets < now) memory.delete(k);
    const entry = memory.get(key);
    if (!entry || entry.resets < now) memory.set(key, { hits: 1, resets: now + seconds * 1000 });
    else entry.hits++;
    allowed = memory.get(key)!.hits <= limit;
  }
  if (!allowed) throw new AppError(429, "Too many requests. Wait a minute and try again.", "rate_limited");
}
