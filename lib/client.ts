export class RequestError extends Error { constructor(message: string, public code: string, public fields: Record<string, string> = {}) { super(message); } }

/** Calls our API from the browser and turns every failure into a message that can be shown. */
export async function send<T = { ok: true }>(method: string, url: string, data?: unknown): Promise<T> {
  let res: Response;
  try { res = await fetch(url, { method, headers: data === undefined ? {} : { "Content-Type": "application/json" }, body: data === undefined ? undefined : JSON.stringify(data) }); }
  catch { throw new RequestError("No connection. Check your internet and try again.", "offline"); }
  if (!res.ok) {
    const e = await res.json().catch(() => ({})) as { error?: string; code?: string; fields?: Record<string, string> };
    throw new RequestError(e.error ?? `The request failed (${res.status}). Try again.`, e.code ?? "error", e.fields);
  }
  return (res.headers.get("content-type")?.includes("json") ? await res.json() : await res.blob()) as T;
}
export const messageOf = (e: unknown) => (e instanceof Error ? e.message : "Something failed. Try again.");
export async function saveBlob(blob: Blob, name: string) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 10_000);
}
