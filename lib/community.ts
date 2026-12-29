import "server-only";
import { z } from "zod";
import { env } from "./env";
import { AppError } from "./errors";
import { adminClient, audit, must } from "./supabase/server";
import { clearCatalog, officialTemplates } from "./templates/registry";
import { reviewSource, type Finding } from "./templates/review";
import { configSchema, metadataSchema } from "./templates/schema";

const NAMES = ["metadata.json", "schema.json", "main.py", "requirements.txt", "README.md"] as const;
const LIMIT = 100_000;

/** Reads the five template files from a public GitHub folder. Nothing is executed. */
async function fromGitHub(url: string): Promise<Record<string, string>> {
  const m = /^https:\/\/github\.com\/([\w-]{1,39})\/([\w.-]{1,100}?)(?:\.git)?(?:\/tree\/([\w.-]+)((?:\/[\w.-]+)*))?\/?$/.exec(url.trim());
  if (!m || m[4]?.split("/").includes("..")) throw new AppError(400, "Enter a link such as https://github.com/name/repo/tree/main/folder", "bad_url", { source_url: "Enter a public GitHub folder link" });
  const [, owner, repo, branch, dir = ""] = m;
  const read = async (name: string) => {
    const res = await fetch(`${env.githubApi}/repos/${owner}/${repo}/contents${dir}/${name}${branch ? `?ref=${branch}` : ""}`, {
      headers: { Accept: "application/vnd.github.raw+json", "User-Agent": "automation-marketplace" }, signal: AbortSignal.timeout(15_000), cache: "no-store" }).catch(() => null);
    if (!res?.ok) throw new AppError(400, `${name} was not found at that link. The repository must be public and contain ${NAMES.join(", ")}.`, "missing_file", { source_url: `Could not read ${name}` });
    return await res.text();
  };
  return Object.fromEntries(await Promise.all(NAMES.map(async (n) => [n, await read(n)] as const)));
}

export const submissionInput = z.strictObject({ source_url: z.string().max(300).optional(), files: z.record(z.enum(NAMES), z.string().max(LIMIT)).optional() });

export async function submitTemplate(user: { id: string; name: string }, input: z.infer<typeof submissionInput>) {
  const raw: Record<string, string> = input.source_url ? await fromGitHub(input.source_url) : { ...input.files };
  const fail = (file: string, message: string) => new AppError(400, `${file}: ${message}`, "invalid_template", { [file]: message });
  for (const n of NAMES) {
    if (!raw[n]?.trim()) throw fail(n, "is missing");
    if (raw[n]!.length > LIMIT) throw fail(n, "is larger than 100 KB");
  }
  const parse = (file: "metadata.json" | "schema.json") => { try { return JSON.parse(raw[file]!); } catch { throw fail(file, "is not valid JSON"); } };
  const meta = metadataSchema.safeParse(parse("metadata.json")), schema = configSchema.safeParse(parse("schema.json"));
  const first = (e: z.ZodError) => `${e.issues[0]!.path.join(".")} ${e.issues[0]!.message}`.trim();
  if (!meta.success) throw fail("metadata.json", first(meta.error));
  if (!schema.success) throw fail("schema.json", first(schema.error));
  const id = meta.data.id, db = adminClient();
  if ((await officialTemplates()).some((t) => t.meta.id === id)) throw fail("metadata.json", `the id "${id}" is used by an official automation`);
  const owner = must(await db.from("automation_templates").select("author_id,current_version").eq("id", id).maybeSingle()) as { author_id: string; current_version: string } | null;
  if (owner && owner.author_id !== user.id) throw fail("metadata.json", `the id "${id}" belongs to another author`);
  if (owner?.current_version === meta.data.version) throw fail("metadata.json", "raise the version to submit an update");
  const files = { "main.py": raw["main.py"]!, "requirements.txt": raw["requirements.txt"]!, "README.md": raw["README.md"]! };
  const findings = reviewSource(files);
  const waiting = must(await db.from("community_submissions").select("id").eq("user_id", user.id).eq("status", "pending")) as unknown[];
  if (waiting.length >= 5) throw new AppError(409, "You already have 5 submissions waiting for review.", "too_many");
  must(await db.from("community_submissions").insert({ user_id: user.id, template_id: id, name: meta.data.name, author_name: user.name, source_url: input.source_url || null, metadata: meta.data, schema: schema.data, files, findings }));
  await audit(user.id, "submission.create", id);
  return { ok: true, findings };
}

interface Submission { id: string; user_id: string; template_id: string; author_name: string; metadata: unknown; schema: unknown; files: Record<string, string>; findings: Finding[]; status: string }

/** An admin decision. Code with a blocking finding cannot be approved, whoever asks. */
export async function decide(admin: { id: string }, id: string, approve: boolean, note: string) {
  const db = adminClient();
  const s = must(await db.from("community_submissions").select("*").eq("id", id).eq("status", "pending").maybeSingle()) as Submission | null;
  if (!s) throw new AppError(404, "This submission was already reviewed.", "not_found");
  if (approve) {
    if (reviewSource(s.files).some((f) => f.level === "block")) throw new AppError(409, "This code has blocking findings. Reject it and explain what to change.", "blocked");
    const meta = metadataSchema.parse(s.metadata);
    const owner = must(await db.from("automation_templates").select("author_id").eq("id", s.template_id).maybeSingle()) as { author_id: string | null } | null;
    if (owner && owner.author_id !== s.user_id) throw new AppError(409, "Another author now uses this ID.", "taken");
    if (!must(await db.from("automation_categories").select("id").eq("id", meta.category).maybeSingle())) throw new AppError(409, `The category "${meta.category}" does not exist.`, "no_category");
    // The version goes in before the template points to it, so visitors never see one without code
    must(await db.from("automation_templates").upsert({ id: s.template_id, source: "community", category_id: meta.category, name: meta.name, summary: meta.summary, status: "draft", current_version: meta.version, author_id: s.user_id, author_name: s.author_name, license: meta.license }, { onConflict: "id", ignoreDuplicates: true }));
    must(await db.from("template_versions").upsert({ template_id: s.template_id, version: meta.version, metadata: meta, schema: s.schema, files: s.files, notes: meta.changelog[0]!.notes }, { onConflict: "template_id,version" }));
    must(await db.from("template_integrations").delete().eq("template_id", s.template_id));
    const links = [...meta.integrations.required.map((i) => ({ i, required: true })), ...meta.integrations.optional.map((i) => ({ i, required: false }))].map(({ i, required }) => ({ template_id: s.template_id, integration_id: i, required }));
    if (links.length) must(await db.from("template_integrations").insert(links));
    must(await db.from("automation_templates").update({ category_id: meta.category, name: meta.name, summary: meta.summary, status: "published", current_version: meta.version, license: meta.license }).eq("id", s.template_id));
  }
  must(await db.from("community_submissions").update({ status: approve ? "approved" : "rejected", review_note: note || null, reviewed_by: admin.id, reviewed_at: new Date().toISOString() }).eq("id", id));
  await audit(admin.id, approve ? "submission.approve" : "submission.reject", s.template_id);
  clearCatalog();
}
