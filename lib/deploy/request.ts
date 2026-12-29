import { z } from "zod";
import { REPO } from "../github/client";
import { SCHEDULES } from "../templates/schema";

export const secretInput = z.union([z.strictObject({ value: z.string().max(20_000) }), z.strictObject({ saved: z.literal(true) }), z.strictObject({ keep: z.literal(true) })]);
export const configInput = z.strictObject({ values: z.record(z.string().max(60), z.unknown()), secrets: z.record(z.string().max(60), secretInput) });
export const scheduleInput = z.strictObject({ every: z.enum(SCHEDULES), time: z.string().optional(), weekday: z.number().optional(), cron: z.string().max(100).optional(), timezone: z.string().max(60) });
export const repoInput = z.discriminatedUnion("mode", [
  z.strictObject({ mode: z.literal("existing"), repo: z.string().regex(REPO, "Choose a repository") }),
  z.strictObject({ mode: z.literal("create"), name: z.string().regex(/^[A-Za-z0-9._-]{1,100}$/, "Use letters, numbers, dots and hyphens"), private: z.boolean() }),
]);
export const nameInput = z.string().trim().min(1, "Enter a name").max(80).regex(/^[^\r\n]*$/, "Use one line");
export const updateInput = z.strictObject({ name: nameInput, config: configInput, schedule: scheduleInput, runNow: z.boolean(), repo: repoInput.optional() });
export const deployInput = updateInput.extend({ template: z.string().max(60), repo: repoInput });
export const MAX_BODY = 4_000_000;
