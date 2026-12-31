import "server-only";
import { AppError } from "../errors";
import { sleep } from "../github/client";
import { integrationById } from "../integrations/catalog";
import { listConnections, loadCredential, saveConnection, setConnectionStatus } from "../integrations/store";
import { log } from "../log";
import { callbackUrl, exchange, loginApps, type Answer } from "./apps";

interface Token { access_token: string; refresh_token?: string; expires_at?: number }
const nameOf = (id: string) => integrationById(id)?.name ?? id;
const toToken = (a: Answer, old?: Token): Token => ({ access_token: a.access_token!, refresh_token: a.refresh_token ?? old?.refresh_token, expires_at: a.expires_in ? Date.now() + a.expires_in * 1000 : undefined });

export async function finishLogin(userId: string, id: string, code: string, verifier: string) {
  const app = loginApps[id]!;
  const answer = await exchange(app, { grant_type: "authorization_code", code, redirect_uri: callbackUrl(), ...(app.pkce ? { code_verifier: verifier } : {}) });
  if (!answer.access_token) { log("warn", "login.refused", { service: id, reason: answer.error }); throw new AppError(400, "The service did not confirm the login.", "login_failed"); }
  const scopes = (Array.isArray(answer.scope) ? answer.scope : (answer.scope ?? "").split(/[\s,]+/)).filter(Boolean);
  if (app.needed?.some((s) => !scopes.includes(s))) throw new AppError(400, "A permission was not granted.", "login_scopes");
  const label = await app.label(answer);
  const credential = app.kind === "webhook" ? app.webhook!(answer) : JSON.stringify(toToken(answer));
  if (!credential) throw new AppError(400, "No channel was chosen.", "login_failed");
  if (app.kind === "token" && answer.expires_in && !answer.refresh_token) throw new AppError(400, "The service gave no lasting access.", "login_failed");
  await saveConnection(userId, id, label, scopes, credential, "login");
  return label;
}

/** A working access token for one of the user's logins, renewed when little time is left. */
export async function loginToken(userId: string, id: string): Promise<Token> {
  const app = loginApps[id], raw = await loadCredential(userId, id, "login");
  if (!app || app.kind !== "token" || !raw) throw new AppError(409, `${nameOf(id)} is not connected. Log in to it again on the Integrations page.`, "login_missing");
  const token = JSON.parse(raw) as Token;
  if (!token.expires_at || token.expires_at > Date.now() + (app.margin ?? 300) * 1000) return token;
  const answer = await exchange(app, { grant_type: "refresh_token", refresh_token: token.refresh_token ?? "" });
  if (!answer.access_token) {
    // Some renewal codes work once. If another run used it a moment ago, take the token which that one saved.
    for (let i = 0; i < 6; i++) {
      await sleep(500);
      const saved = await loadCredential(userId, id, "login");
      if (saved && saved !== raw) return JSON.parse(saved) as Token;
    }
    if (answer.error === "not_configured") throw new AppError(503, `${nameOf(id)} login is switched off on this site.`, "login_not_configured");
    const message = `The ${nameOf(id)} login has ended. Log in to it again on the Integrations page.`;
    log("warn", "login.renew_refused", { service: id, reason: answer.error });
    if (/invalid_grant|invalid_token|expired|http_40[01]|^bad request$/i.test(answer.error ?? "")) await setConnectionStatus(userId, id, message);
    throw new AppError(409, message, "login_ended");
  }
  const next = toToken(answer, token), row = (await listConnections(userId)).find((c) => c.integration_id === id);
  if (row) await saveConnection(userId, id, row.account_label, row.scopes, JSON.stringify(next), "login");
  return next;
}

/** A real call with the current token. */
export async function testLogin(userId: string, id: string) {
  const token = await loginToken(userId, id);
  try { return await loginApps[id]!.label(token as unknown as Answer); }
  catch (error) { throw error instanceof AppError && error.code === "login_failed" ? new AppError(409, `The ${nameOf(id)} login has ended. Log in to it again.`, "login_ended") : error; }
}

/** Ends our access at the service too. Google ends every permission of the app at once, so a login that shares it keeps it open. */
export async function revokeLogin(userId: string, id: string, all = false) {
  const app = loginApps[id];
  if (app?.kind !== "token" || !app.revoke) return;
  try {
    if (!all && (await listConnections(userId)).some((c) => c.method === "login" && c.integration_id !== id && loginApps[c.integration_id]?.keys === app.keys)) return;
    const raw = await loadCredential(userId, id, "login");
    if (raw) await app.revoke(JSON.parse(raw) as Token);
  } catch { log("warn", "login.revoke_failed", { service: id }); }
}
