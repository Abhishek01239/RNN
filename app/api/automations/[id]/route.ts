import { after } from "next/server";
import { body, route } from "@/lib/api";
import { MAX_BODY, updateInput } from "@/lib/deploy/request";
import { getAutomation, removeAutomation, updateAutomation } from "@/lib/deploy/service";
import { adminClient, must } from "@/lib/supabase/server";

export const maxDuration = 60;

export const GET = route("user", [240, 60], async ({ params, user }) => {
  await getAutomation(user.id, params.id!); // checks the owner
  const deployment = must(await adminClient().from("deployment_records").select("id,action,status,steps,error,error_code,created_at").eq("automation_id", params.id!).order("created_at", { ascending: false }).limit(1).maybeSingle());
  const a = await getAutomation(user.id, params.id!); // read last, so it is never older than the deployment
  return { id: a.id, status: a.status, detail: a.status_detail, repo: a.location.repo ?? null, deployment };
});

export const PATCH = route("user", [20, 600], async ({ req, params, user }) => {
  const { id, finished } = await updateAutomation(user.id, params.id!, await body(req, updateInput, MAX_BODY));
  after(finished);
  return { id };
});

export const DELETE = route("user", [20, 600], async ({ req, params, user }) => {
  await removeAutomation(user.id, params.id!, req.nextUrl.searchParams.get("forget") === "1");
  return { ok: true };
});
