import { dockerZip, githubZip, sourceZip } from "../../lib/deploy/bundle";
import { toCron, type Schedule } from "../../lib/schedule";
import { validateConfig, type ConfigInput } from "../../lib/templates/config";
import { isSecret } from "../../lib/templates/schema";
import { getTemplate } from "./registry";

export class RequestError extends Error { constructor(message: string, public code: string, public fields: Record<string, string> = {}) { super(message); } }
export const messageOf = (e: unknown) => (e instanceof Error ? e.message : "Something failed. Try again.");

/** The form asks an API for its download. Here the same code runs in the browser. */
export async function send<T>(_method: string, url: string, body?: unknown): Promise<T> {
  const t = await getTemplate(/templates\/([^/]+)/.exec(url)?.[1] ?? "");
  if (!t) throw new RequestError("This automation was not found.", "not_found");
  if (url.endsWith("/download")) return new Blob([(await sourceZip(t)) as BlobPart]) as T;
  const { config, schedule, target, name } = body as { config: ConfigInput; schedule: Schedule; target: string; name: string };
  const result = validateConfig(t.fields, config, { existingSecrets: t.fields.filter(isSecret).map((f) => f.key) });
  if (Object.keys(result.errors).length) throw new RequestError("Check the highlighted settings.", "invalid", result.errors);
  const when = { cron: toCron(schedule), timezone: schedule.timezone };
  return new Blob([(target === "github" ? await githubZip(t, result, when, name) : await dockerZip(t, result, when)) as BlobPart]) as T;
}

type Saver = { save(r: { filename: string; data: Blob }): Promise<unknown> };
export async function saveBlob(blob: Blob, filename: string) {
  const claude = (window as { claude?: { use(n: string): Promise<Saver | null> } }).claude;
  if (claude) {
    const saver = await claude.use("downloads");
    if (!saver) throw new RequestError("Downloads are not available in this view. Open the page in a browser while signed in.", "unavailable");
    try { await saver.save({ filename, data: blob }); return; }
    catch (e) {
      const code = (e as { code?: string }).code;
      throw new RequestError(code === "declined" ? "The download was cancelled." : code === "host_unavailable" ? "This app cannot save files. Open the page in your browser." : code === "rate_limited" ? "A download is already waiting for your answer." : "The file could not be saved. Open the page in your browser and try again.", code ?? "failed");
    }
  }
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = filename; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 10_000);
}
