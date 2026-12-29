import "server-only";
import { strToU8, zipSync } from "fflate";
import { brand } from "../brand";
import type { ConfigResult } from "../templates/config";
import { readDocker } from "../templates/registry";
import type { Template } from "../templates/schema";
import { automationFiles, secretFields, secretName, workflowYaml, type FileMap } from "./files";

const zip = (files: FileMap) => zipSync(Object.fromEntries(Object.entries(files).map(([k, v]) => [k, typeof v === "string" ? strToU8(v) : v])), { level: 6 });

/** The plain source, with example settings and a GitHub workflow to copy. */
export async function sourceZip(t: Template) {
  const values = Object.fromEntries(t.fields.filter((f) => !["secret", "credentials"].includes(f.type)).map((f) => [f.key, f.default ?? (f.type === "multiselect" ? [] : f.type === "checkbox" || f.type === "oauth" ? false : "")]));
  const files = await automationFiles(t, { values, files: {} });
  const root = t.meta.id, secrets = secretFields(t.fields).map((f) => f.key);
  return zip(Object.fromEntries([
    ...Object.entries(files).map(([k, v]) => [`${root}/${k}`, v] as const),
    [`${root}/metadata.json`, JSON.stringify(t.meta, null, 2) + "\n"], [`${root}/schema.json`, JSON.stringify({ fields: t.fields }, null, 2) + "\n"],
    [`${root}/github-workflow-example.yml`, workflowYaml(t, { slug: t.meta.id, name: t.meta.name, cron: null, timezone: "UTC", secretPrefix: "AUTO" }, `automations/${root}`, secrets)],
  ]));
}

/** The files as they belong in a repository, for people who add them to GitHub by hand. */
export async function githubZip(t: Template, config: ConfigResult, schedule: { cron: string | null; timezone: string }, name: string) {
  const slug = t.meta.id, dir = `automations/${slug}`;
  const secrets = secretFields(t.fields).filter((f) => f.key in config.secrets);
  const files: FileMap = Object.fromEntries(Object.entries(await automationFiles(t, config)).map(([k, v]) => [`${dir}/${k}`, v]));
  files[`.github/workflows/${slug}.yml`] = workflowYaml(t, { slug, name, ...schedule, secretPrefix: "AUTO" }, dir, secrets.map((f) => f.key))
    .replace("Change it from your dashboard: a redeploy replaces this file.", "This copy is yours to change.");
  files["SETUP.md"] = `# Set up ${t.meta.name} on GitHub

1. Create a **private** repository at https://github.com/new and select **Add a README file**.
2. Select **Add file**, then **Upload files**. Drag the \`automations\` and \`.github\` folders in, then commit.
   On a Mac, press Cmd+Shift+. to see the \`.github\` folder.
${secrets.length ? `3. Open **Settings > Secrets and variables > Actions** and add these repository secrets:

${secrets.map((f) => `   - \`${secretName("AUTO", f.key)}\`: ${f.label}${f.required ? "" : " (optional)"}`).join("\n")}
4. ` : "3. "}Open **Actions**, choose **${name}**, then **Run workflow**.

${schedule.cron ? "After that, the schedule starts by itself." : "It runs only when you start it."} If the run fails, open it to read the reason.
`;
  return zip(files);
}

/** A folder that runs on any server or computer with Docker. Secrets go in .env, which the user fills in. */
export async function dockerZip(t: Template, config: ConfigResult, schedule: { cron: string | null; timezone: string }) {
  const root = t.meta.id;
  const secrets = secretFields(t.fields).filter((f) => f.key in config.secrets);
  const files: FileMap = Object.fromEntries(Object.entries(await automationFiles(t, config)).map(([k, v]) => [`${root}/automation/${k}`, v]));
  files[`${root}/automation/scheduler.py`] = await readDocker("scheduler.py");
  files[`${root}/Dockerfile`] = `FROM python:${t.meta.runtime.version}-slim
WORKDIR /app
COPY automation/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt croniter==8.0.1 tzdata==2026.6
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
CMD ["python", "scheduler.py"]
`;
  files[`${root}/compose.yml`] = `services:
  automation:
    build: .
    # The same user as yours on most Linux servers, so the container can write to ./automation
    user: "\${RUN_AS:-1000:1000}"
    env_file: .env
    volumes:
      - ./automation:/app
    restart: ${schedule.cron ? "unless-stopped" : '"no"'}
    read_only: true
    tmpfs: [/tmp]
    cap_drop: [ALL]
    security_opt: ["no-new-privileges:true"]
    mem_limit: ${Math.max(256, t.meta.runtime.memory_mb)}m
    logging:
      options: { max-size: 5m, max-file: "3" }
`;
  files[`${root}/.env.example`] = [
    "# Copy this file to .env and fill it in. Never share or commit .env.",
    `SCHEDULE_CRON='${schedule.cron ?? ""}'`, `TZ=${schedule.timezone}`,
    ...secrets.flatMap((f) => ["", `# ${f.label}${f.required ? "" : " (optional)"}`, ...(f.multiline ? ["# Put the whole value on one line, between single quotes."] : []), `SECRET_${f.key.toUpperCase()}=''`]),
  ].join("\n") + "\n";
  files[`${root}/.gitignore`] = ".env\nautomation/state.json\nautomation/output/\n";
  files[`${root}/INSTALL.md`] = `# Install ${t.meta.name}

You need a server or computer with Docker. On Ubuntu, follow https://docs.docker.com/engine/install/ubuntu/

1. Copy this folder to the server and open it in a terminal.
2. Create your secrets file, then fill it in:

   \`\`\`sh
   cp .env.example .env
   chmod 600 .env
   nano .env
   \`\`\`
3. Start it:

   \`\`\`sh
   ${schedule.cron ? "docker compose up -d --build" : "docker compose run --build --rm automation"}
   \`\`\`
4. Read the log:

   \`\`\`sh
   docker compose logs -f
   \`\`\`

If you see "Permission denied", run \`id -u\` and \`id -g\`, then add \`RUN_AS=<user>:<group>\` to .env.

- Stop it: \`docker compose down\`
- Run it once now: \`docker compose run --rm automation python main.py\`
- Change settings: edit \`automation/config.json\`. The next run uses them.
- Saved files are in \`automation/output\`.

## Without Docker (Linux with cron)

\`\`\`sh
cd automation
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
set -a; . ../.env; set +a
.venv/bin/python main.py
\`\`\`

To repeat it, add a line with \`crontab -e\`:

\`\`\`
${schedule.cron ?? "0 9 * * *"} cd /path/to/${root}/automation && set -a && . ../.env && set +a && .venv/bin/python main.py >> run.log 2>&1
\`\`\`

This copy is yours. ${brand.name} cannot see or control it, so it does not appear in your dashboard.
`;
  return zip(files);
}
