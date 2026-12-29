import { brand } from "../../lib/brand";
import { cleanDoc } from "../../lib/doc-text";
import { data } from "./data";
export const docs = [
  ["Set it up", [["github-by-hand", "Adding files to GitHub"], ["vps", "Deploying to a VPS"], ["external-tools", "Connecting external tools"]]],
  ["Use it", [["schedules", "Configuring schedules"], ["local-agent", "Running on your computer"]]],
] as const;
export const docTitle = (slug: string) => docs.flatMap(([, list]) => [...list]).find(([s]) => s === slug)?.[1] ?? null;
export const readDoc = async (slug: string) => (docTitle(slug) ? cleanDoc(data.docs[slug]!, brand.name, false) : null);
