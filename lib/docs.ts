import "server-only";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { brand } from "./brand";
import { cleanDoc } from "./doc-text";

export const docs = [
  ["Start here", [["getting-started", "Getting started"], ["connect-github", "Connecting GitHub"], ["first-deployment", "Deploying your first automation"], ["github-by-hand", "Adding files to GitHub yourself"]]],
  ["Use it", [["external-tools", "Connecting external tools"], ["credentials", "Managing API credentials"], ["schedules", "Configuring schedules"], ["managing", "Managing deployments"], ["logs", "Understanding execution logs"], ["troubleshooting", "Troubleshooting"]]],
  ["Go further", [["custom-templates", "Creating custom templates"], ["vps", "Deploying to a VPS"], ["local-agent", "Installing the local agent"], ["security", "Security and privacy"]]],
  ["Legal", [["privacy", "Privacy policy"], ["terms", "Terms of use"]]],
] as const;
export const docTitle = (slug: string) => docs.flatMap(([, list]) => [...list]).find(([s]) => s === slug)?.[1] ?? null;
export const readDoc = async (slug: string) => (docTitle(slug) ? cleanDoc(await readFile(path.join(process.cwd(), "content/docs", `${slug}.md`), "utf8"), brand.name) : null);
