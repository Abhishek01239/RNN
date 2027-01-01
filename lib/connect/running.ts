import "server-only";
import type { NextRequest } from "next/server";
import { AppError } from "../errors";
import { rateLimit } from "../rate-limit";
import { adminClient, must } from "../supabase/server";
import { verifyRun } from "./identity";

interface Row { id: string; user_id: string; location: { repo_id?: number; branch?: string; workflow?: string } }
export const notAllowed = () => new AppError(403, "This automation has no permission for this. Open its settings on the site, then save and redeploy.", "login_not_allowed");

/** The automation behind a request from a run. GitHub's signature proves the repository, branch and workflow file. */
export async function runningAutomation(req: NextRequest) {
  const ip = req.headers.get("x-forwarded-for")?.split(",")[0]?.trim() ?? "local";
  await rateLimit(`lend-ip:${ip}`, 120, 60);
  const run = await verifyRun(/^bearer (.+)$/i.exec(req.headers.get("authorization") ?? "")?.[1] ?? "");
  const match = /^[^/]+\/[^/]+\/\.github\/workflows\/([a-z0-9-]+)\.yml@refs\/heads\/(.+)$/.exec(run.workflow_ref);
  if (!match) throw notAllowed();
  const rows = must(await adminClient().from("user_automations").select("id,user_id,location").eq("slug", match[1]!).neq("status", "removed")) as Row[];
  // The number stays the same when a repository is renamed, and a new repository with an old name gets another one
  const a = rows.find((r) => String(r.location.repo_id ?? "") === run.repository_id && r.location.branch === match[2] && r.location.workflow === `${match[1]}.yml`);
  if (!a) throw notAllowed();
  return { id: a.id, userId: a.user_id, run: run.run_id };
}
