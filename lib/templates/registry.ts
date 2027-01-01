import "server-only";
import { readdir, readFile } from "node:fs/promises";
import path from "node:path";
import { cache } from "react";
import { seedCategories, type Category } from "../categories";
import { hasAccounts } from "../env";
import { log } from "../log";
import { adminClient, anonClient, must } from "../supabase/server";
import { ASSET_FOLDERS, configSchema, metadataSchema, requirementsOk, SHARED_MODULES, type Template } from "./schema";

const ROOT = path.join(process.cwd(), "templates");
export const TEMPLATE_FILES = ["main.py", "requirements.txt", "README.md"] as const;

export async function loadTemplateFolder(dir: string): Promise<Template> {
  const read = (name: string) => readFile(path.join(dir, name), "utf8");
  const meta = metadataSchema.parse(JSON.parse(await read("metadata.json")));
  const { fields } = configSchema.parse(JSON.parse(await read("schema.json")));
  const files = Object.fromEntries(await Promise.all(TEMPLATE_FILES.map(async (f) => [f, await read(f)] as const)));
  if (!requirementsOk(files["requirements.txt"]!)) throw new Error("requirements.txt must list exact versions, such as requests==2.34.2");
  if (path.basename(dir) !== meta.id || path.basename(path.dirname(dir)) !== meta.category) throw new Error("the folder must be templates/<category>/<id>");
  return { meta, fields, files, source: "official", featured: false, authorName: meta.author };
}

let official: Promise<Template[]> | undefined;
/** Loads every valid folder in /templates. A broken one is logged and left out, so it cannot take the site down. */
export function officialTemplates(): Promise<Template[]> {
  if (official && process.env.NODE_ENV === "production") return official;
  return (official = (async () => {
    const out: Template[] = [];
    for (const category of await readdir(ROOT, { withFileTypes: true })) {
      if (!category.isDirectory() || category.name.startsWith("_")) continue;
      for (const folder of await readdir(path.join(ROOT, category.name), { withFileTypes: true })) {
        if (!folder.isDirectory()) continue;
        try { out.push(await loadTemplateFolder(path.join(ROOT, category.name, folder.name))); }
        catch (error) { log("error", "template.invalid", { folder: `${category.name}/${folder.name}`, message: String(error) }); }
      }
    }
    return out.sort((a, b) => a.meta.name.localeCompare(b.meta.name));
  })());
}

export const readShared = async (names: readonly string[]) =>
  Object.fromEntries(await Promise.all(names.filter((n) => (SHARED_MODULES as readonly string[]).includes(n))
    .map(async (n) => [`${n}.py`, await readFile(path.join(ROOT, "_shared", `${n}.py`), "utf8")] as const)));
/** Fonts and models. They are the same for everyone and come only from this repository. */
export async function readAssets(names: readonly string[] = []): Promise<Record<string, Uint8Array>> {
  const out: Record<string, Uint8Array> = {};
  for (const n of names.filter((n) => (ASSET_FOLDERS as readonly string[]).includes(n))) for (const file of await readdir(path.join(ROOT, "_assets", n))) out[`assets/${file}`] = new Uint8Array(await readFile(path.join(ROOT, "_assets", n, file)));
  return out;
}
export const readDocker = async (name: string) => readFile(path.join(ROOT, "_docker", name), "utf8");

export interface Stats { deployments: number; favorites: number; rating: number | null; ratings: number }
export interface CatalogEntry extends Template { stats: Stats; addedAt: string }
export interface Catalog { templates: CatalogEntry[]; categories: Category[] }

const none: Stats = { deployments: 0, favorites: 0, rating: null, ratings: 0 };
const FEATURED = new Set(["topic-to-youtube-short", "uptime-monitor", "content-distribution", "excel-to-csv", "email-to-google-sheets", "csv-database-import", "document-summarizer"]);
interface Row { id: string; source: "official" | "community"; category_id: string; name: string; summary: string; status: string; featured: boolean; current_version: string; author_name: string | null; created_at: string }

// Pages and API routes are bundled apart, so the shared copy lives on globalThis: an admin's change must reach both.
const shared = globalThis as { __catalog?: { at: number; value: Promise<Catalog> } };
export const clearCatalog = () => { shared.__catalog = undefined; };

async function build(): Promise<Catalog> {
  const local = await officialTemplates();
  if (!hasAccounts()) {
    return { categories: seedCategories, templates: local.map((t) => ({ ...t, featured: FEATURED.has(t.meta.id), stats: none, addedAt: t.meta.changelog.at(-1)!.date })) };
  }
  // The server role is needed to see which official templates an admin has unpublished
  const [categories, rows, stats] = await Promise.all([
    anonClient().from("automation_categories").select("id,name,icon,description,parent_id").order("position").then(must),
    adminClient().from("automation_templates").select("id,source,category_id,name,summary,status,featured,current_version,author_name,created_at").then(must),
    anonClient().rpc("template_stats").then(must),
  ]) as [Category[], Row[], ({ template_id: string } & Stats)[]];
  const byId = new Map(rows.map((r) => [r.id, r]));
  const statsOf = (id: string): Stats => {
    const s = stats.find((x) => x.template_id === id);
    return s ? { deployments: Number(s.deployments), favorites: Number(s.favorites), rating: s.rating === null ? null : Number(s.rating), ratings: Number(s.ratings) } : none;
  };
  const entry = (t: Template, r?: Row): CatalogEntry => ({
    ...t, meta: r ? { ...t.meta, name: r.name, summary: r.summary, category: r.category_id } : t.meta,
    featured: r ? r.featured : FEATURED.has(t.meta.id), stats: statsOf(t.meta.id), addedAt: r?.created_at ?? t.meta.changelog.at(-1)!.date,
  });
  const templates = local.filter((t) => (byId.get(t.meta.id)?.status ?? "published") === "published").map((t) => entry(t, byId.get(t.meta.id)));
  const community = rows.filter((r) => r.source === "community" && r.status === "published");
  if (community.length) {
    const versions = must(await adminClient().from("template_versions").select("template_id,version,metadata,schema,files").in("template_id", community.map((r) => r.id))) as { template_id: string; version: string; metadata: unknown; schema: unknown; files: Record<string, string> }[];
    for (const r of community) {
      const v = versions.find((x) => x.template_id === r.id && x.version === r.current_version);
      const meta = metadataSchema.safeParse(v?.metadata), schema = configSchema.safeParse(v?.schema);
      if (!v?.files || !meta.success || !schema.success) { log("error", "template.invalid", { id: r.id }); continue; }
      templates.push(entry({ meta: meta.data, fields: schema.data.fields, files: v.files, source: "community", featured: false, authorName: r.author_name ?? meta.data.author }, r));
    }
  }
  return { categories, templates };
}

/** The marketplace, refreshed every 30 seconds per server. */
export const getCatalog = cache(async (): Promise<Catalog> => {
  const now = Date.now();
  if (shared.__catalog && now - shared.__catalog.at < 30_000) return shared.__catalog.value;
  const value = build();
  shared.__catalog = { at: now, value };
  value.catch(clearCatalog);
  return value;
});
export const getTemplate = async (id: string) => (await getCatalog()).templates.find((t) => t.meta.id === id) ?? null;

/** Creates or updates the database rows for official templates. Admin edits to name, category and status are kept. */
export async function syncOfficial(only?: string) {
  const db = adminClient();
  const list = (await officialTemplates()).filter((t) => !only || t.meta.id === only);
  const existing = new Map((must(await db.from("automation_templates").select("id,current_version")) as { id: string; current_version: string }[]).map((r) => [r.id, r.current_version]));
  let changed = 0;
  for (const t of list) {
    const m = t.meta;
    if (existing.get(m.id) === m.version) continue;
    if (existing.has(m.id)) must(await db.from("automation_templates").update({ current_version: m.version }).eq("id", m.id).eq("source", "official"));
    else must(await db.from("automation_templates").upsert({ id: m.id, source: "official", category_id: m.category, name: m.name, summary: m.summary,
      status: "published", featured: FEATURED.has(m.id), current_version: m.version, author_name: m.author, license: m.license }, { onConflict: "id", ignoreDuplicates: true }));
    must(await db.from("template_versions").upsert({ template_id: m.id, version: m.version, metadata: m, schema: { fields: t.fields }, notes: m.changelog[0]!.notes }, { onConflict: "template_id,version" }));
    must(await db.from("template_integrations").delete().eq("template_id", m.id));
    const links = [...m.integrations.required.map((i) => ({ template_id: m.id, integration_id: i, required: true })), ...m.integrations.optional.map((i) => ({ template_id: m.id, integration_id: i, required: false }))];
    if (links.length) must(await db.from("template_integrations").insert(links));
    changed++;
  }
  if (changed) clearCatalog();
  return { total: list.length, changed };
}
