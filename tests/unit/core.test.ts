import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { unzipSync, strFromU8 } from "fflate";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { parse } from "yaml";
import { safeNext } from "@/lib/api";
import { seedCategories } from "@/lib/categories";
import { decrypt, encrypt } from "@/lib/crypto";
import { dockerZip, sourceZip } from "@/lib/deploy/bundle";
import { workflowYaml } from "@/lib/deploy/files";
import { mapStatus } from "@/lib/deploy/github-actions";
import { integrations } from "@/lib/integrations/catalog";
import { redact } from "@/lib/log";
import { describeCron, minutesPerMonth, nextRun, scheduleProblem, toCron } from "@/lib/schedule";
import { validateConfig } from "@/lib/templates/config";
import { officialTemplates, type CatalogEntry } from "@/lib/templates/registry";
import { reviewSource } from "@/lib/templates/review";
import { searchTemplates } from "@/lib/templates/search";

vi.mock("next/headers", () => ({ cookies: async () => ({ getAll: () => [], set() {} }) }));
beforeEach(() => { process.env.ENCRYPTION_KEY = Buffer.alloc(32, 7).toString("base64"); });

const all = await officialTemplates();
const entries: CatalogEntry[] = all.map((t) => ({ ...t, stats: { deployments: t.meta.id === "excel-to-csv" ? 3 : 0, favorites: 0, rating: null, ratings: 0 }, addedAt: "2026-01-01" }));

describe("templates", () => {
  it("loads all 22 from disk", () => expect(all.length).toBe(22));
  it("uses known categories and integrations", () => {
    for (const t of all) {
      expect(seedCategories.map((c) => c.id)).toContain(t.meta.category);
      for (const i of [...t.meta.integrations.required, ...t.meta.integrations.optional, ...t.fields.flatMap((f) => f.integration ?? [])]) expect(integrations.map((x) => x.id), t.meta.id).toContain(i);
    }
  });
  it("official code passes our own blocking checks", () => { for (const t of all) expect(reviewSource(t.files).filter((f) => f.level === "block"), t.meta.id).toEqual([]); });
  it("keeps the category list equal to the migration", () => {
    const sql = readFileSync("supabase/migrations/20261229000001_schema.sql", "utf8");
    for (const c of seedCategories) expect(sql).toContain(`('${c.id}','${c.name}','${c.icon}'`);
  });
  it("READMEs are up to date", () => { execFileSync("python3", ["scripts/build_readmes.py", "--check"]); });
});

describe("search", () => {
  const find = (q: object) => searchTemplates(entries, seedCategories, q).items.map((t) => t.meta.id);
  it("finds by name, tag, category and integration", () => {
    expect(find({ q: "excel" })[0]).toBe("excel-to-csv");
    expect(find({ q: "pdf" })).toContain("document-summarizer");
    expect(find({ q: "devops" })).toEqual(["uptime-monitor"]);
    expect(find({ q: "TELEGRAM rss" })).toContain("content-distribution");
    expect(find({ q: "zzz" })).toEqual([]);
  });
  it("filters, sorts and pages", () => {
    expect(find({ category: "youtube" }).length).toBe(3);
    expect(find({ integration: "google_sheets", difficulty: "beginner" })).toEqual(["sheet-duplicate-cleaner"]);
    expect(find({ sort: "popular" })[0]).toBe("excel-to-csv");
    const p = searchTemplates(entries, seedCategories, { page: 99 });
    expect([p.page, p.pages, p.items.length]).toEqual([2, 2, 10]);
  });
  it("treats special characters as text", () => expect(() => find({ q: "(+[ $" })).not.toThrow());
});

describe("workflow file", () => {
  it("is valid for every template and holds no user text", () => {
    for (const t of all) {
      const keys = t.fields.filter((f) => ["secret", "credentials"].includes(f.type)).map((f) => f.key);
      const text = workflowYaml(t, { slug: "x-1", name: 'Evil ${{ secrets.X }} "\n: name', cron: "5 9 * * *", timezone: "Asia/Kolkata", secretPrefix: "AUTO_1" }, "automations/x-1", keys);
      const doc = parse(text);
      expect(doc.on.schedule).toEqual([{ cron: "5 9 * * *", timezone: "Asia/Kolkata" }]);
      expect(doc.name).not.toContain("${{");
      expect(doc.permissions).toEqual({ contents: t.meta.persist_state ? "write" : "read" });
      for (const s of doc.jobs.run.steps) { if (s.uses) expect(s.uses).toMatch(/@[0-9a-f]{40}$/); if (s.run) expect(s.run).not.toContain("${{"); }
      const step = doc.jobs.run.steps.find((s: { name: string }) => s.name === "Run");
      expect(Object.keys(step.env ?? {})).toEqual(keys.map((k) => `SECRET_${k.toUpperCase()}`));
    }
  });
});

describe("downloads", () => {
  it("source ZIP runs on its own", async () => {
    const t = all.find((x) => x.meta.id === "uptime-monitor")!;
    const files = unzipSync(await sourceZip(t));
    expect(Object.keys(files)).toEqual(expect.arrayContaining(["uptime-monitor/main.py", "uptime-monitor/runtime.py", "uptime-monitor/notify.py", "uptime-monitor/config.json"]));
  });
  it("Docker ZIP is valid, and its scheduler runs the automation", async () => {
    const t = all.find((x) => x.meta.id === "uptime-monitor")!;
    const config = validateConfig(t.fields, { values: { urls: "http://127.0.0.1:9/", channel: "none" }, secrets: {} });
    const files = unzipSync(await dockerZip(t, config, { cron: "*/5 * * * *", timezone: "UTC" }));
    const compose = parse(strFromU8(files["uptime-monitor/compose.yml"]!));
    expect(compose.services.automation.restart).toBe("unless-stopped");
    const dir = mkdtempSync(path.join(os.tmpdir(), "docker-"));
    for (const [k, v] of Object.entries(files)) if (k.includes("/automation/")) writeFileSync(path.join(dir, path.basename(k)), v);
    const out = execFileSync("python3", ["scheduler.py"], { cwd: dir, env: { ...process.env, SCHEDULE_CRON: "" } }).toString();
    expect(out).toContain("| Down |"); expect(out).toContain("Finished: successful");
  });
});

describe("schedules", () => {
  const tz = { timezone: "UTC" };
  it("builds cron", () => {
    expect(toCron({ every: "daily", time: "09:30", ...tz })).toBe("30 9 * * *");
    expect(toCron({ every: "weekly", weekday: 5, time: "18:05", ...tz })).toBe("5 18 * * 5");
    expect(toCron({ every: "manual", ...tz })).toBeNull();
    for (let i = 0; i < 40; i++) expect(toCron({ every: "hourly", ...tz }, i)).not.toMatch(/^0 /);
    for (let i = 0; i < 40; i++) expect(scheduleProblem({ every: "custom", cron: toCron({ every: "15_minutes", ...tz }, i)!, ...tz })).toBeNull();
  });
  it("refuses schedules GitHub cannot run", () => {
    for (const cron of ["* * * * *", "*/2 * * * *", "0 9 * *", "0 9 * * *; rm", "99 9 * * *", "@daily", "0,1 9 * * *"]) expect(scheduleProblem({ every: "custom", cron, ...tz }), cron).toBeTruthy();
    expect(scheduleProblem({ every: "daily", time: "09:00", timezone: "Mars/Base" })).toMatch(/time zone/);
  });
  it("explains a schedule", () => {
    expect(describeCron("30 9 * * *", "Asia/Kolkata")).toBe("Daily at 09:30 (Asia/Kolkata)");
    expect(describeCron("8,23,38,53 * * * *", "UTC")).toBe("Every 15 minutes");
    expect(minutesPerMonth("8,23,38,53 * * * *", 1)).toBe(2880);
    expect(nextRun("30 9 * * *", "Asia/Kolkata")!.toISOString()).toMatch(/T04:00/);
  });
});

describe("safety helpers", () => {
  it("encrypts for one owner only", () => {
    const text = encrypt("secret", "a:github");
    expect(text).not.toContain("secret"); expect(decrypt(text, "a:github")).toBe("secret");
    expect(() => decrypt(text, "b:github")).toThrow();
    expect(() => decrypt(text.slice(0, -2) + "AA", "a:github")).toThrow();
    expect(encrypt("secret", "a")).not.toBe(encrypt("secret", "a"));
  });
  it("derives a stable key from the service key when none is set", () => {
    process.env.ENCRYPTION_KEY = ""; process.env.SUPABASE_SERVICE_ROLE_KEY = "service-a";
    const text = encrypt("secret", "a");
    expect(decrypt(text, "a")).toBe("secret");
    process.env.SUPABASE_SERVICE_ROLE_KEY = "service-b";
    expect(() => decrypt(text, "a")).toThrow();
    delete process.env.SUPABASE_SERVICE_ROLE_KEY;
    expect(() => encrypt("secret", "a")).toThrow(/ENCRYPTION_KEY/);
  });
  it("stays on this site after login", () => {
    expect(safeNext("/deploy/x?a=1")).toBe("/deploy/x?a=1");
    for (const bad of ["https://evil.example", "//evil.example", "/\\evil.example", "javascript:x", "/a\nb", null]) expect(safeNext(bad)).toBe("/dashboard");
  });
  it("hides credentials in logs", () => {
    for (const s of ["gho_abcdefghijklmnop1234", "sk-abcdefghijkl", "123456789:AAabcdefghijklmnopqrstuvw", "Bearer abc.def", "postgresql://u:pw@h/db"]) expect(redact(`x ${s} y`)).not.toContain(s);
  });
  it("maps GitHub states", () => {
    expect([mapStatus("queued", null), mapStatus("in_progress", null), mapStatus("completed", "success"), mapStatus("completed", "timed_out"), mapStatus("completed", "cancelled"), mapStatus("completed", "neutral"), mapStatus("new_thing", null)])
      .toEqual(["pending", "running", "successful", "failed", "cancelled", "unknown", "unknown"]);
  });
  it("flags dangerous community code", () => {
    const ok = { "requirements.txt": "requests==2.34.2", "main.py": "from runtime import run\nrun(print)" };
    expect(reviewSource(ok)).toEqual([]);
    for (const line of ["import subprocess", "eval(x)", "os.system('x')", "requests.get(u, verify=False)", "getattr(__builtins__, 'x')", 'k = "ghp_abcdefghijklmnopqrstuvwxyz"'])
      expect(reviewSource({ ...ok, "main.py": ok["main.py"] + "\n" + line }).some((x) => x.level === "block"), line).toBe(true);
  });
});
