import "server-only";
import { brand } from "../brand";
import type { ConfigResult } from "../templates/config";
import { readAssets, readShared } from "../templates/registry";
import { isSecret, type Field, type Template } from "../templates/schema";

export type FileMap = Record<string, string | Uint8Array>;
export interface Target { slug: string; name: string; cron: string | null; timezone: string; secretPrefix: string }

/** Everything the automation needs, without secrets. Paths are relative to its folder. */
export async function automationFiles(t: Template, config: Pick<ConfigResult, "values" | "files">): Promise<FileMap> {
  const logins = Object.fromEntries(t.fields.filter((f) => f.type === "oauth").map((f) => [f.key, f.integration]));
  const out: FileMap = {
    ...(await readShared(t.meta.shared)), ...t.files, ...(await readAssets(t.meta.assets)),
    "config.json": JSON.stringify(config.values, null, 2) + "\n",
    "automation.json": JSON.stringify({ template: t.meta.id, version: t.meta.version, generated_by: brand.name, ...(Object.keys(logins).length ? { logins } : {}) }, null, 2) + "\n",
  };
  for (const file of Object.values(config.files)) if (file.data !== undefined) out[`files/${file.name}`] = Buffer.from(file.data, "base64");
  return out;
}

export const secretName = (prefix: string, key: string) => `${prefix}_${key}`.toUpperCase();
export const secretFields = (fields: Field[]) => fields.filter(isSecret);

const q = (s: string) => JSON.stringify(s).replaceAll("${{", "$ {{"); // a name can never become a GitHub expression

// Pinned to exact commits, so a moved tag cannot change what runs next to the user's secrets.
export const ACTIONS = {
  checkout: "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7",
  python: "actions/setup-python@6d4fd22b20465ccc0f7354476588e8df7c9ca0e0 # v7",
  cache: "actions/cache@55cc8345863c7cc4c66a329aec7e433d2d1c52a9 # v6",
  upload: "actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9 # v7",
};

/** Builds the workflow. Settings stay in config.json, so user text never becomes part of a script. */
export function workflowYaml(t: Template, target: Target, dir: string, secretKeys: string[], loginUrl = ""): string {
  const { meta } = t;
  const on = ["  workflow_dispatch:"];
  if (target.cron) on.push("  schedule:", `    - cron: ${q(target.cron)}`, `      timezone: ${q(target.timezone)}`);
  if (meta.triggers.event) on.push("  repository_dispatch:", `    types: [${q(meta.triggers.event)}]`);
  const env = secretKeys.map((k) => `          SECRET_${k.toUpperCase()}: \${{ secrets.${secretName(target.secretPrefix, k)} }}`);
  if (loginUrl) env.push(`          LOGIN_URL: ${q(loginUrl)}`);
  const lines = [
    `# Created by ${brand.name}. Change it from your dashboard: a redeploy replaces this file.`,
    `name: ${q(target.name)}`, "on:", ...on,
    "permissions:", `  contents: ${meta.persist_state ? "write" : "read"}`,
    // Lets the run prove to us which automation it is, so no password for the login is stored in the repository
    ...(loginUrl ? ["  id-token: write"] : []),
    "concurrency:", `  group: ${target.slug}`, "  cancel-in-progress: false",
    "jobs:", "  run:", "    runs-on: ubuntu-24.04", `    timeout-minutes: ${meta.runtime.estimated_minutes >= 15 ? 150 : 30}`,
    "    defaults:", "      run:", `        working-directory: ${dir}`,
    "    steps:",
    `      - uses: ${ACTIONS.checkout}`, "        with:", ...(meta.persist_state ? ["          ref: ${{ github.ref_name }} # the newest state, also when this run waited for another"] : ["          persist-credentials: false"]),
    `      - uses: ${ACTIONS.python}`, "        with:", `          python-version: "${meta.runtime.version}"`,
    "          cache: pip", `          cache-dependency-path: ${dir}/requirements.txt`,
    ...(meta.models ? [`      - uses: ${ACTIONS.cache}`, "        with:", `          path: ${dir}/models`, `          key: models-${meta.models}`] : []),
    "      - name: Install", "        run: pip install --disable-pip-version-check -q -r requirements.txt",
    "      - name: Run", "        run: python main.py", ...(env.length ? ["        env:", ...env] : []),
  ];
  if (meta.outputs === "artifact") lines.push("      - name: Save files", "        if: always()", `        uses: ${ACTIONS.upload}`, "        with:",
    `          name: ${target.slug}`, `          path: ${dir}/output/`, "          if-no-files-found: ignore", "          retention-days: 14");
  if (meta.persist_state) lines.push("      - name: Remember progress", "        if: always()", "        run: |",
    "          [ -f state.json ] || exit 0",
    '          git config user.name "github-actions[bot]"',
    '          git config user.email "41898282+github-actions[bot]@users.noreply.github.com"',
    "          git add state.json", "          git diff --cached --quiet && exit 0",
    `          git commit -q -m "Save progress of ${target.slug} [skip ci]"`,
    "          for try in 1 2 3; do", "            git pull -q --rebase --autostash && git push -q && exit 0", "            sleep $((try * 3))", "          done", "          exit 1");
  return lines.join("\n") + "\n";
}
