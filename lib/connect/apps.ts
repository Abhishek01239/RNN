import "server-only";
import { env } from "../env";
import { AppError } from "../errors";

/** The services people can connect by logging in. Each needs one app, registered once by the site owner. */
export interface Answer { access_token?: string; refresh_token?: string; expires_in?: number; scope?: string | string[]; error?: string; [key: string]: unknown }
interface LoginApp {
  /** The keys are read from {keys}_CLIENT_ID and {keys}_CLIENT_SECRET. Integrations can share one app. */
  keys: string;
  authorize: string; token: string;
  scopes: string[]; separator?: "," | " ";
  /** Permissions that must be granted. People can untick some on Google's page. */
  needed?: string[];
  extra?: Record<string, string>;
  pkce: boolean;
  client: "basic" | "body"; json?: boolean;
  /** token: renewed here and lent to runs. webhook: a lasting address that is deployed like any other secret. */
  kind: "token" | "webhook";
  /** Renew when fewer seconds are left. Short where a renewal ends the token that another run is using. */
  margin?: number;
  /** A real call, or the service's own signed-in answer, so "connected" is never a guess. */
  label(answer: Answer): Promise<string>;
  webhook?(answer: Answer): string | undefined;
  revoke?(token: { access_token: string; refresh_token?: string }): Promise<unknown>;
}

const real = (url: string) => (env.connectTestUrl ? url.replace("https://", `${env.connectTestUrl}/`) : url);
export async function call(url: string, init: RequestInit = {}): Promise<{ status: number; data: any }> { // eslint-disable-line @typescript-eslint/no-explicit-any
  try {
    const res = await fetch(real(url), { ...init, cache: "no-store", redirect: "error", signal: AbortSignal.timeout(15_000) });
    return { status: res.status, data: await res.json().catch(() => null) };
  } catch { throw new AppError(502, "The service did not answer. Try again in a minute.", "login_unreachable"); }
}
const who = async (url: string, token: string, read: (d: any) => unknown, init: RequestInit = {}) => { // eslint-disable-line @typescript-eslint/no-explicit-any
  const { status, data } = await call(url, { ...init, headers: { Authorization: `Bearer ${token}`, ...init.headers } });
  const name = status === 200 && read(data);
  if (!name) throw new AppError(400, "The service did not accept the new login. Connect again.", "login_failed");
  return String(name);
};
const form = (data: Record<string, string>): RequestInit => ({ method: "POST", body: new URLSearchParams(data) });
const basic = (keys: string) => { const k = keysOf(keys)!; return `Basic ${Buffer.from(`${k.id}:${k.secret}`).toString("base64")}`; };

/** extra: permissions that make more possible, and that a user may leave unticked. */
const google = (scope: string, ...extra: string[]): LoginApp => ({
  keys: "GOOGLE", authorize: "https://accounts.google.com/o/oauth2/v2/auth", token: "https://oauth2.googleapis.com/token",
  scopes: ["openid", "email", scope, ...extra], needed: [scope], extra: { access_type: "offline", prompt: "consent select_account" }, pkce: true, client: "body", kind: "token", margin: 1800,
  label: (a) => who("https://openidconnect.googleapis.com/v1/userinfo", a.access_token!, (d) => d?.email),
  revoke: (t) => call("https://oauth2.googleapis.com/revoke", form({ token: t.refresh_token ?? t.access_token })),
});

export const loginApps: Record<string, LoginApp> = {
  google_sheets: google("https://www.googleapis.com/auth/spreadsheets"),
  google_drive: google("https://www.googleapis.com/auth/drive.readonly"),
  youtube: google("https://www.googleapis.com/auth/youtube.upload", "https://www.googleapis.com/auth/yt-analytics.readonly"),
  twitch: {
    keys: "TWITCH", authorize: "https://id.twitch.tv/oauth2/authorize", token: "https://id.twitch.tv/oauth2/token", scopes: ["channel:manage:clips", "editor:manage:clips"], needed: ["channel:manage:clips", "editor:manage:clips"],
    extra: { force_verify: "true" }, pkce: false, client: "body", kind: "token", margin: 1800,
    label: (a) => who("https://id.twitch.tv/oauth2/validate", a.access_token!, (d) => d?.login, { headers: { Authorization: `OAuth ${a.access_token}` } }),
    revoke: (t) => call("https://id.twitch.tv/oauth2/revoke", form({ client_id: keysOf("TWITCH")!.id, token: t.access_token })),
  },
  slack: {
    keys: "SLACK", authorize: "https://slack.com/oauth/v2/authorize", token: "https://slack.com/api/oauth.v2.access", scopes: ["incoming-webhook"], pkce: false, client: "basic", kind: "webhook",
    label: async (a) => { const w = a.incoming_webhook as { channel?: string } | undefined, t = a.team as { name?: string } | undefined; return [t?.name, w?.channel].filter(Boolean).join(", ") || "Slack"; },
    webhook: (a) => (a.incoming_webhook as { url?: string } | undefined)?.url,
  },
  discord: {
    keys: "DISCORD", authorize: "https://discord.com/oauth2/authorize", token: "https://discord.com/api/oauth2/token", scopes: ["webhook.incoming"], pkce: true, client: "basic", kind: "webhook",
    label: async (a) => String((a.webhook as { name?: string } | undefined)?.name ?? "Discord webhook"),
    webhook: (a) => (a.webhook as { url?: string } | undefined)?.url,
  },
  pinterest: {
    keys: "PINTEREST", authorize: "https://www.pinterest.com/oauth/", token: "https://api.pinterest.com/v5/oauth/token", scopes: ["boards:read", "boards:write", "pins:read", "pins:write", "user_accounts:read"], separator: ",",
    pkce: false, client: "basic", kind: "token", margin: 86_400,
    label: (a) => who("https://api.pinterest.com/v5/user_account", a.access_token!, (d) => d?.username),
  },
  notion: {
    keys: "NOTION", authorize: "https://api.notion.com/v1/oauth/authorize", token: "https://api.notion.com/v1/oauth/token", scopes: [], extra: { owner: "user" }, pkce: false, client: "basic", json: true, kind: "token", margin: 300,
    label: (a) => who("https://api.notion.com/v1/users/me", a.access_token!, (d) => a.workspace_name || d?.bot?.workspace_name || d?.name, { headers: { "Notion-Version": "2022-06-28" } }),
    revoke: (t) => call("https://api.notion.com/v1/oauth/revoke", { method: "POST", headers: { Authorization: basic("NOTION"), "Content-Type": "application/json" }, body: JSON.stringify({ token: t.access_token }) }),
  },
  airtable: {
    keys: "AIRTABLE", authorize: "https://airtable.com/oauth2/v1/authorize", token: "https://airtable.com/oauth2/v1/token", scopes: ["data.records:read", "data.records:write", "schema.bases:read", "user.email:read"], pkce: true, client: "basic", kind: "token", margin: 300,
    label: (a) => who("https://api.airtable.com/v0/meta/whoami", a.access_token!, (d) => d?.email ?? d?.id),
  },
  dropbox: {
    keys: "DROPBOX", authorize: "https://www.dropbox.com/oauth2/authorize", token: "https://api.dropboxapi.com/oauth2/token", scopes: ["account_info.read", "files.content.read", "files.content.write"], extra: { token_access_type: "offline" }, pkce: true, client: "body", kind: "token", margin: 1800,
    label: (a) => who("https://api.dropboxapi.com/2/users/get_current_account", a.access_token!, (d) => d?.email, { method: "POST" }),
    revoke: (t) => call("https://api.dropboxapi.com/2/auth/token/revoke", { method: "POST", headers: { Authorization: `Bearer ${t.access_token}` } }),
  },
};

export function keysOf(prefix: string) {
  const id = process.env[`${prefix}_CLIENT_ID`]?.trim(), secret = process.env[`${prefix}_CLIENT_SECRET`]?.trim();
  return id && secret ? { id, secret } : null;
}
/** True when the site owner has registered this service's app and login can work. */
export const loginReady = (id: string) => Boolean(loginApps[id] && env.encryptionKey && keysOf(loginApps[id].keys));
export const callbackUrl = () => `${env.appUrl}/api/connect/callback`;

/** Asks the service for tokens. Never throws on a refusal: `error` says why. */
export async function exchange(app: LoginApp, params: Record<string, string>): Promise<Answer> {
  const keys = keysOf(app.keys);
  if (!keys) return { error: "not_configured" };
  const data = app.client === "body" ? { ...params, client_id: keys.id, client_secret: keys.secret } : params;
  const { status, data: answer } = await call(app.token, {
    method: "POST", body: app.json ? JSON.stringify(data) : new URLSearchParams(data),
    headers: { Accept: "application/json", "Content-Type": app.json ? "application/json" : "application/x-www-form-urlencoded", ...(app.client === "basic" ? { Authorization: basic(app.keys) } : {}) },
  });
  if (status >= 500 || status === 429 || status === 409) throw new AppError(502, "The service is busy. Try again in a minute.", "login_unreachable");
  return status < 300 && answer?.access_token ? answer as Answer : { error: typeof answer?.error === "string" ? answer.error : `http_${status}` };
}
