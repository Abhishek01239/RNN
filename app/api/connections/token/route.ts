import { NextResponse, type NextRequest } from "next/server";
import { errorResponse } from "@/lib/api";
import { loginToken } from "@/lib/connect/logins";
import { notAllowed, runningAutomation } from "@/lib/connect/running";
import { log } from "@/lib/log";
import { rateLimit } from "@/lib/rate-limit";
import { adminClient, must } from "@/lib/supabase/server";

/** Lends a short-lived token to a running automation, only for the logins its owner chose for it. The renewal code never leaves this server. */
export async function GET(req: NextRequest) {
  try {
    const a = await runningAutomation(req), service = req.nextUrl.searchParams.get("service") ?? "";
    const config = must(await adminClient().from("automation_configurations").select("logins").eq("automation_id", a.id).single()) as { logins: string[] };
    if (!config.logins.includes(service)) throw notAllowed();
    await rateLimit(`lend:${a.id}`, 30, 600);
    const token = await loginToken(a.userId, service);
    log("info", "login.lent", { automation: a.id, service, run: a.run });
    return NextResponse.json({ access_token: token.access_token, expires_at: token.expires_at ?? null }, { headers: { "Cache-Control": "no-store" } });
  } catch (error) { return errorResponse(error, "GET /api/connections/token"); }
}
