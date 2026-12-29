import "server-only";

const SECRET = /(gh[opsur]_[A-Za-z0-9]{8,}|github_pat_\w+|sk-[\w-]{8,}|\b\d{6,}:[\w-]{20,}|eyJ[\w-]+\.[\w-]+\.[\w-]+|-----BEGIN[\s\S]+?-----END[^-]+-----|Bearer\s+\S+|\/\/[^/\s:]+:[^@\s]+@|webhooks\/\d+\/[\w-]+)/g;
export const redact = (text: string) => text.replace(SECRET, "[hidden]");

/** One JSON line per event, with anything that looks like a credential removed. */
export function log(level: "info" | "warn" | "error", event: string, data: Record<string, unknown> = {}) {
  const line = redact(JSON.stringify({ time: new Date().toISOString(), level, event, ...data }));
  (level === "error" ? console.error : console.log)(line);
}
