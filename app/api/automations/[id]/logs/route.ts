import { route } from "@/lib/api";
import { readLogs } from "@/lib/deploy/service";

/** Fetched from GitHub on request and never stored. */
export const GET = route("user", [60, 300], async ({ req, params, user }) =>
  readLogs(user.id, params.id!, (req.nextUrl.searchParams.get("run") ?? "").replace(/\D/g, "")));
