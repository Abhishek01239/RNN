import { z } from "zod";
import { body, route } from "@/lib/api";
import { dockerZip, githubZip } from "@/lib/deploy/bundle";
import { configInput, MAX_BODY, nameInput, scheduleInput } from "@/lib/deploy/request";
import { AppError } from "@/lib/errors";
import { scheduleProblem, toCron } from "@/lib/schedule";
import { validateConfig } from "@/lib/templates/config";
import { getTemplate } from "@/lib/templates/registry";
import { isSecret } from "@/lib/templates/schema";

/** A Docker or GitHub folder with the user's settings. Secret values are refused: people add those to .env on their own server. */
export const POST = route("public", [20, 60], async ({ req, params }) => {
  const { config, schedule, target, name } = await body(req, z.strictObject({ config: configInput.extend({ secrets: z.strictObject({}) }), schedule: scheduleInput, target: z.enum(["docker", "github"]).default("docker"), name: nameInput.optional() }), MAX_BODY);
  const t = await getTemplate(params.id!);
  if (!t) throw new AppError(404, "Automation not found.", "not_found");
  const result = validateConfig(t.fields, config, { existingSecrets: t.fields.filter(isSecret).map((f) => f.key), connected: t.fields.flatMap((f) => (f.type === "oauth" ? [f.integration!] : [])) });
  const problem = scheduleProblem(schedule);
  if (problem) result.errors.schedule = problem;
  if (Object.keys(result.errors).length) throw new AppError(400, "Check the highlighted settings.", "invalid_config", result.errors);
  const when = { cron: toCron(schedule), timezone: schedule.timezone };
  const zip = target === "github" ? await githubZip(t, result, when, name ?? t.meta.name) : await dockerZip(t, result, when);
  return new Response(Buffer.from(zip), { headers: { "Content-Type": "application/zip", "Content-Disposition": `attachment; filename="${t.meta.id}-${target}.zip"` } });
});
