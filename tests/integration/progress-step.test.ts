import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { expect, it } from "vitest";
import { parse } from "yaml";
import { workflowYaml } from "@/lib/deploy/files";
import { officialTemplates } from "@/lib/templates/registry";

/** Runs the real shell step of the workflow with real git, while someone else pushes at the same time. */
it("saves progress even when the repository changed meanwhile", async () => {
  const t = (await officialTemplates()).find((x) => x.meta.id === "uptime-monitor")!;
  const steps = parse(workflowYaml(t, { slug: "up-1", name: "Up", cron: null, timezone: "UTC", secretPrefix: "A" }, "automations/up-1", [])).jobs.run.steps;
  const script = steps.find((s: { name?: string }) => s.name === "Remember progress").run as string;
  const root = mkdtempSync(path.join(os.tmpdir(), "git-")), git = (dir: string, ...a: string[]) => execFileSync("git", ["-c", "user.name=t", "-c", "user.email=t@t.t", ...a], { cwd: dir, stdio: "pipe" }).toString();
  git(root, "init", "-q", "--bare", "-b", "main", "origin.git");
  for (const d of ["mine", "theirs"]) git(root, "clone", "-q", "origin.git", d);
  const mine = path.join(root, "mine"), theirs = path.join(root, "theirs"), dir = path.join(mine, "automations/up-1");
  mkdirSync(dir, { recursive: true }); writeFileSync(path.join(dir, "main.py"), "x");
  git(mine, "add", "."); git(mine, "commit", "-qm", "first"); git(mine, "push", "-q", "origin", "HEAD:main"); git(mine, "branch", "-q", "--set-upstream-to=origin/main");
  git(theirs, "pull", "-q", "origin", "main"); writeFileSync(path.join(theirs, "other.txt"), "y"); git(theirs, "add", "."); git(theirs, "commit", "-qm", "other"); git(theirs, "push", "-q", "origin", "HEAD:main");
  const run = () => execFileSync("bash", ["-e", "-c", script], { cwd: dir, stdio: "pipe" });
  run(); // no state yet: nothing happens
  writeFileSync(path.join(dir, "state.json"), "{}"); mkdirSync(path.join(dir, "output")); writeFileSync(path.join(dir, "output/private.csv"), "z");
  run(); run();
  git(theirs, "pull", "-q", "origin", "main");
  expect(readFileSync(path.join(theirs, "automations/up-1/state.json"), "utf8")).toBe("{}");
  expect(existsSync(path.join(theirs, "automations/up-1/output"))).toBe(false);
  expect(git(theirs, "log", "--oneline").trim().split("\n").length).toBe(3);
});
