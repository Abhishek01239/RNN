import { NextResponse, type NextRequest } from "next/server";
import { errorResponse } from "@/lib/api";
import { loginToken } from "@/lib/connect/logins";
import { verifyRun } from "@/lib/connect/identity";
import { AppError } from "@/lib/errors";
import { log } from "@/lib/log";
import { rateLimit } from "@/lib/rate-limit";
import { adminClient, must } from "@/lib/supabase/server";

interface Row { id: string; user_id: string; location: { repo_id?: number; branch?: string; workflow?: string } }

/**
 * Lends a short-lived token to a running automation. GitHub's signature proves the repository, branch and workflow file,
 * and the automation gets only the logins its owner chose for it. The renewal code never leaves this server.
 */
export async function GET(req: NextRequest) {
  try {
    const ip = req.headers.get("x-forwarded-for")?.split(",")[0]?.trim() ?? "local";
    await rateLimit(`lend-ip:${ip}`, 120, 60);
    const run = await verifyRun(/^bearer (.+)$/i.exec(req.headers.get("authorization") ?? "")?.[1] ?? "");
    const service = req.nextUrl.searchParams.get("service") ?? "";
    const refuse = () => new AppError(403, "This automation has no permission for this login. Open its settings on the site, then save and redeploy.", "login_not_allowed");
    const match = /^[^/]+\/[^/]+\/\.github\/workflows\/([a-z0-9-]+)\.yml@refs\/heads\/(.+)$/.exec(run.workflow_ref);
    if (!match) throw refuse();
    const db = adminClient();
    const rows = must(await db.from("user_automations").select("id,user_id,location").eq("slug", match[1]!).neq("status", "removed")) as Row[];
    // The number stays the same when a repository is renamed, and a new repository with an old name gets another one
    const a = rows.find((r) => String(r.location.repo_id ?? "") === run.repository_id && r.location.branch === match[2] && r.location.workflow === `${match[1]}.yml`);
    if (!a) throw refuse();
    const config = must(await db.from("automation_configurations").select("logins").eq("automation_id", a.id).single()) as { logins: string[] };
    if (!config.logins.includes(service)) throw refuse();
    await rateLimit(`lend:${a.id}`, 30, 600);
    const token = await loginToken(a.user_id, service);
    log("info", "login.lent", { automation: a.id, service, run: run.run_id });
    return NextResponse.json({ access_token: token.access_token, expires_at: token.expires_at ?? null }, { headers: { "Cache-Control": "no-store" } });
  } catch (error) { return errorResponse(error, "GET /api/connections/token"); }
}
