import { z } from "zod";

/** The contract for a template: metadata.json and schema.json are checked against this. */
export const FIELD_TYPES = ["text", "textarea", "number", "email", "secret", "select", "multiselect", "checkbox", "radio",
  "date", "time", "file", "credentials", "oauth"] as const;
export const SHARED_MODULES = ["runtime", "notify", "llm", "sheets", "mailbox_tools", "youtube", "feeds", "twitch", "drive", "video", "moments", "learning", "writer", "voice", "photos", "wiki"] as const;
export const ASSET_FOLDERS = ["shorts"] as const;
export const SCHEDULES = ["manual", "15_minutes", "30_minutes", "hourly", "6_hours", "daily", "weekly", "custom"] as const;

const id = z.string().regex(/^[a-z0-9]+(-[a-z0-9]+)*$/, "use lowercase letters, numbers and hyphens").max(60);
const short = z.string().trim().min(1).max(200);
const long = z.string().trim().min(1).max(1500);

// A repeated group that itself repeats, like (a+)+, can take minutes to check on crafted text.
const slowPattern = /\([^)]*[+*][^)]*\)[+*{]/;
const validPattern = (p: string) => { if (slowPattern.test(p)) return false; try { new RegExp(p, "u"); return true; } catch { return false; } };

export const fieldSchema = z.strictObject({
  key: z.string().regex(/^[a-z][a-z0-9_]{0,49}$/, "use lowercase letters, numbers and underscores"),
  type: z.enum(FIELD_TYPES),
  label: short,
  help: z.string().max(400).optional(),
  required: z.boolean().optional(),
  default: z.union([z.string(), z.number(), z.boolean(), z.array(z.string())]).optional(),
  placeholder: z.string().max(200).optional(),
  options: z.array(z.strictObject({ value: z.string().min(1), label: short })).min(1).max(50).optional(),
  min: z.number().optional(),
  max: z.number().optional(),
  max_length: z.number().int().positive().max(20000).optional(),
  pattern: z.string().max(200).refine(validPattern, "is not a valid regular expression").optional(),
  pattern_help: z.string().max(200).optional(),
  accept: z.string().max(200).optional(),
  integration: z.string().optional(),
  multiline: z.boolean().optional(),
  show_if: z.strictObject({ key: z.string(), equals: z.array(z.union([z.string(), z.boolean()])).min(1) }).optional(),
});
export type Field = z.infer<typeof fieldSchema>;

export const configSchema = z.strictObject({ fields: z.array(fieldSchema).max(50) }).superRefine(({ fields }, ctx) => {
  const seen = new Map<string, Field>();
  fields.forEach((f, i) => {
    const issue = (message: string) => ctx.addIssue({ code: "custom", message: `${f.key}: ${message}`, path: ["fields", i] });
    if (seen.has(f.key)) issue("is used twice");
    if (["select", "multiselect", "radio"].includes(f.type) && !f.options) issue("needs options");
    if (["credentials", "oauth"].includes(f.type) && !f.integration) issue("needs an integration");
    if (["secret", "credentials", "oauth"].includes(f.type) && f.default !== undefined) issue("a secret or login cannot have a default value");
    if (f.type === "oauth" && !/^use_([a-z0-9]+_)?login$/.test(f.key)) issue("a login field must use the key use_login, or use_NAME_login for a second one");
    if (f.show_if && !seen.has(f.show_if.key)) issue(`show_if must name an earlier field, not ${f.show_if.key}`);
    seen.set(f.key, f);
  });
});
export type ConfigSchema = z.infer<typeof configSchema>;

export const metadataSchema = z.strictObject({
  id, name: short.max(80), summary: short, description: long, category: id,
  tags: z.array(z.string().min(1).max(30)).max(10),
  version: z.string().regex(/^\d+\.\d+\.\d+$/, "use a version such as 1.0.0"),
  updated: z.iso.date(),
  difficulty: z.enum(["beginner", "intermediate", "advanced"]),
  license: short, author: short,
  flow: z.array(z.strictObject({ icon: z.string(), label: z.string().min(1).max(40) })).length(3),
  what_it_does: z.array(short).min(1).max(8),
  how_it_works: z.array(short).min(1).max(8),
  prerequisites: z.array(short).max(8),
  integrations: z.strictObject({ required: z.array(id.or(z.string().regex(/^[a-z_]+$/))), optional: z.array(z.string().regex(/^[a-z_]+$/)) }),
  permissions: z.array(short).max(8),
  triggers: z.strictObject({ schedule: z.boolean(), manual: z.literal(true), event: z.string().regex(/^[a-z-]{1,50}$/).nullable() }),
  default_schedule: z.enum(SCHEDULES),
  runtime: z.strictObject({ language: z.literal("python"), version: z.enum(["3.12", "3.13"]),
    estimated_minutes: z.number().min(1).max(30), memory_mb: z.number().min(64).max(7000) }),
  shared: z.array(z.enum(SHARED_MODULES)),
  /** Folders of fonts and models in templates/_assets, deployed as assets/ */
  assets: z.array(z.enum(ASSET_FOLDERS)).optional(),
  /** Large files in models/ are kept between runs. Change the name when the files change. */
  models: id.optional(),
  persist_state: z.boolean(),
  outputs: z.enum(["none", "artifact"]),
  targets: z.array(z.enum(["github-actions", "docker", "local"])).min(1),
  cost_notes: z.string().max(400),
  security_notes: z.array(z.string().max(400)).max(8),
  troubleshooting: z.array(z.strictObject({ problem: short, fix: z.string().min(1).max(400) })).max(12),
  changelog: z.array(z.strictObject({ version: z.string(), date: z.iso.date(), notes: z.string().max(500) })).min(1),
}).refine((m) => m.changelog.some((c) => c.version === m.version), { message: "changelog needs an entry for the current version", path: ["changelog"] });
export type Metadata = z.infer<typeof metadataSchema>;

/** Python requirements must name exact versions from PyPI: no links, paths or options. */
export const requirementsOk = (text: string) =>
  text.split("\n").map((l) => l.trim()).filter((l) => l && !l.startsWith("#")).every((l) => /^[A-Za-z0-9][\w.-]*(\[[\w,-]+\])?==[\w.]+$/.test(l));

export interface Template { meta: Metadata; fields: Field[]; files: Record<string, string>; source: "official" | "community"; featured: boolean; authorName: string }
export const isSecret = (f: Pick<Field, "type">) => f.type === "secret" || f.type === "credentials";
