import "server-only";
import { createSign } from "node:crypto";
import { AppError } from "../errors";

/** Real calls to each service. Returns the account's name, so "connected" is never a guess. */
async function call(url: string, init: RequestInit = {}): Promise<{ status: number; data: any }> { // eslint-disable-line @typescript-eslint/no-explicit-any
  try {
    const res = await fetch(url, { ...init, cache: "no-store", redirect: "error", signal: AbortSignal.timeout(12_000) });
    return { status: res.status, data: await res.json().catch(() => null) };
  } catch { throw new AppError(502, "The service did not answer. Try again in a minute.", "test_unreachable"); }
}
const refuse = (message: string) => new AppError(400, message, "test_failed");
const bearer = (token: string, extra = {}) => ({ headers: { Authorization: `Bearer ${token}`, ...extra } });

const tests: Record<string, (credential: string) => Promise<string>> = {
  async telegram(token) {
    if (!/^\d{5,}:[\w-]{30,}$/.test(token)) throw refuse("A bot token looks like 123456789:ABC... Copy it again from @BotFather.");
    const { data } = await call(`https://api.telegram.org/bot${token}/getMe`);
    if (!data?.ok) throw refuse("Telegram does not accept this token.");
    return `@${data.result.username}`;
  },
  async discord(url) {
    if (!/^https:\/\/(?:\w+\.)?discord(?:app)?\.com\/api\/webhooks\/\d+\/[\w-]+$/.test(url)) throw refuse("A webhook URL starts with https://discord.com/api/webhooks/");
    const { status, data } = await call(url);
    if (status !== 200) throw refuse("Discord does not know this webhook. It may be deleted.");
    return String(data?.name ?? "Webhook");
  },
  async notion(token) {
    const { status, data } = await call("https://api.notion.com/v1/users/me", bearer(token, { "Notion-Version": "2022-06-28" }));
    if (status !== 200) throw refuse("Notion does not accept this token.");
    return String(data?.bot?.workspace_name ?? data?.name ?? "Notion");
  },
  async airtable(token) {
    const { status, data } = await call("https://api.airtable.com/v0/meta/whoami", bearer(token));
    if (status !== 200) throw refuse("Airtable does not accept this token.");
    return String(data?.email ?? data?.id ?? "Airtable");
  },
  async google_sheets(text) {
    let key: { client_email?: string; private_key?: string };
    let jwt: string;
    try {
      key = JSON.parse(text);
      const now = Math.floor(Date.now() / 1000), part = (o: object) => Buffer.from(JSON.stringify(o)).toString("base64url");
      const head = `${part({ alg: "RS256", typ: "JWT" })}.${part({ iss: key.client_email, scope: "https://www.googleapis.com/auth/spreadsheets", aud: "https://oauth2.googleapis.com/token", iat: now, exp: now + 300 })}`;
      jwt = `${head}.${createSign("RSA-SHA256").update(head).sign(key.private_key!, "base64url")}`;
      if (!key.client_email) throw new Error();
    } catch { throw refuse("Paste the whole JSON key file, from the first { to the last }."); }
    const { data } = await call("https://oauth2.googleapis.com/token", { method: "POST", body: new URLSearchParams({ grant_type: "urn:ietf:params:oauth:grant-type:jwt-bearer", assertion: jwt }) });
    if (!data?.access_token) throw refuse("Google does not accept this key. It may be deleted or disabled.");
    return key.client_email;
  },
};
export const testCredential = (id: string, credential: string) => {
  const test = tests[id];
  if (!test) throw new AppError(400, "This integration cannot be connected here.", "unsupported");
  return test(credential);
};
