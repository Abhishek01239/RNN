/** Builds dist-site/: the website as static files, without accounts. Usage: npm run build:site */
import { execFileSync } from "node:child_process";
import { cpSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import path from "node:path";
import { build } from "esbuild";

const root = path.resolve(import.meta.dirname, ".."), out = path.join(root, "dist-site"), read = (p) => readFileSync(path.join(root, p), "utf8");
rmSync(out, { recursive: true, force: true }); mkdirSync(out);

const folders = readdirSync(path.join(root, "templates")).filter((d) => !d.startsWith("_")).flatMap((c) => readdirSync(path.join(root, "templates", c)).map((t) => `templates/${c}/${t}`));
const templates = folders.map((d) => { const meta = JSON.parse(read(`${d}/metadata.json`)); return { meta, fields: JSON.parse(read(`${d}/schema.json`)).fields, files: Object.fromEntries(["main.py", "requirements.txt", "README.md"].map((f) => [f, read(`${d}/${f}`)])), source: "official", featured: false, authorName: meta.author }; }).sort((a, b) => a.meta.name.localeCompare(b.meta.name));
const texts = (dir, ext) => Object.fromEntries(readdirSync(path.join(root, dir)).filter((f) => f.endsWith(ext)).map((f) => [f.slice(0, -ext.length), read(`${dir}/${f}`)]));
const featured = [...read("lib/templates/registry.ts").match(/FEATURED = new Set\(\[(.*?)\]/)[1].matchAll(/"([\w-]+)"/g)].map((m) => m[1]);
writeFileSync(path.join(out, "data.json"), JSON.stringify({ templates, shared: texts("templates/_shared", ".py"), docker: { "scheduler.py": read("templates/_docker/scheduler.py") }, assets: Object.fromEntries(readdirSync(path.join(root, "templates/_assets")).map((d) => [d, Object.fromEntries(readdirSync(path.join(root, "templates/_assets", d)).map((f) => [f, readFileSync(path.join(root, "templates/_assets", d, f)).toString("base64")]))])), docs: texts("content/docs", ".md"), featured }));

const shim = (f) => path.join(root, "site/shims", f);
const swaps = [[/^server-only$/, null], [/^next\/(link|navigation)$/, "navigation.tsx"], [/templates\/registry$/, "registry.ts"], [/lib\/client$/, "client.ts"], [/lib\/docs$/, "docs.ts"], [/(supabase\/server|integrations\/store|connect\/(?:apps|form)|lib\/env)$/, "server.ts"]];
await build({
  entryPoints: [path.join(root, "site/main.tsx")], outfile: path.join(out, "app.js"), bundle: true, minify: true, format: "iife", target: "es2022", jsx: "automatic", legalComments: "none",
  define: { "process.env.NODE_ENV": '"production"', "process.env.NEXT_PUBLIC_CONTACT_EMAIL": "undefined", "process.env.NEXT_PUBLIC_EDITION": '"static"', "process.env.NEXT_PUBLIC_BRAND_NAME": JSON.stringify(process.env.NEXT_PUBLIC_BRAND_NAME ?? ""), "process.env.NEXT_PUBLIC_BRAND_TAGLINE": JSON.stringify(process.env.NEXT_PUBLIC_BRAND_TAGLINE ?? "") },
  plugins: [{ name: "swaps", setup(b) {
    b.onResolve({ filter: /.*/ }, (a) => { for (const [test, file] of swaps) if (test.test(a.path)) return file ? { path: shim(file) } : { path: a.path, namespace: "empty" }; });
    b.onLoad({ filter: /.*/, namespace: "empty" }, () => ({ contents: "" }));
  } }],
});

const css = read("app/globals.css").replace(/@import "@fontsource[^;]+;/, "").replace('@import "tailwindcss";', '@import "tailwindcss";\n@source "../components"; @source "../app"; @source "../site";');
const tmp = path.join(root, "site/.tmp.css");
writeFileSync(tmp, `${css}\n@font-face { font-family: "Schibsted Grotesk Variable"; font-weight: 400 900; font-display: swap; src: url(font.woff2) format("woff2"); }`);
execFileSync("npx", ["@tailwindcss/cli", "-i", tmp, "-o", path.join(out, "style.css"), "--minify"], { cwd: root, stdio: "pipe" });
rmSync(tmp);
cpSync(path.join(root, "node_modules/@fontsource-variable/schibsted-grotesk/files/schibsted-grotesk-latin-wght-normal.woff2"), path.join(out, "font.woff2"));
cpSync(path.join(root, "site/index.html"), path.join(out, "index.html"));
for (const f of readdirSync(out)) console.log(f, readFileSync(path.join(out, f)).length);
