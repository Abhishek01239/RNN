import "server-only";
import { env } from "../env";
import { AppError } from "../errors";
import { loadCredential, saveConnection } from "../integrations/store";
import { log } from "../log";
import { adminClient, must } from "../supabase/server";
import { GitHub, isStatus, sleep } from "./client";

/** `repo` covers private repositories, files, Actions and secrets. `workflow` allows workflow files. OAuth apps have nothing narrower. */
export const SCOPES = ["repo", "workflow"];
interface Token { access_token: string; refresh_token?: string; expires_at?: number }
interface TokenAnswer { access_token?: string; refresh_token?: string; expires_in?: number; scope?: string; error?: string }

async function tokenCall(params: Record<string, string>): Promise<TokenAnswer> {
  const res = await fetch(`${env.githubWeb}/login/oauth/access_token`, {
    method: "POST", headers: { Accept: "application/json", "Content-Type": "application/json" }, signal: AbortSignal.timeout(15_000), cache: "no-store",
    body: JSON.stringify({ client_id: env.githubClientId, client_secret: env.githubClientSecret, ...params }),
  });
  return res.ok ? await res.json() as TokenAnswer : { error: `http_${res.status}` };
}
const toToken = (a: TokenAnswer): Token => ({ access_token: a.access_token!, refresh_token: a.refresh_token, expires_at: a.expires_in ? Date.now() + a.expires_in * 1000 : undefined });

export async function finishOAuth(userId: string, code: string, verifier: string) {
  const answer = await tokenCall({ code, code_verifier: verifier, redirect_uri: `${env.appUrl}/api/github/callback` });
  if (!answer.access_token) throw new AppError(400, "GitHub did not confirm the connection. Try connecting again.", "oauth_failed");
  const scopes = (answer.scope ?? "").split(/[\s,]+/).filter(Boolean);
  const missing = answer.refresh_token && !scopes.length ? [] : SCOPES.filter((s) => !scopes.includes(s)); // GitHub App tokens have permissions, not scopes
  if (missing.length) throw new AppError(400, `GitHub did not grant: ${missing.join(", ")}. Connect again and approve them.`, "oauth_scopes");
  const me = await new GitHub(answer.access_token).get<{ login: string }>("/user"); // a real call before we say "connected"
  await saveConnection(userId, "github", me.login, scopes, JSON.stringify(toToken(answer)), "login");
  return me.login;
}

/** The user's GitHub client. Renews tokens that expire. */
export async function githubFor(userId: string): Promise<GitHub> {
  const raw = await loadCredential(userId, "github");
  if (!raw) throw new AppError(409, "Connect GitHub first.", "github_not_connected");
  let token = JSON.parse(raw) as Token;
  if (token.expires_at && token.refresh_token && token.expires_at < Date.now() + 120_000) {
    const answer = await tokenCall({ grant_type: "refresh_token", refresh_token: token.refresh_token });
    if (!answer.access_token) {
      // A renewal code works once. If another request used it a moment ago, take the token which that one saved.
      for (let i = 0; i < 6; i++) {
        await sleep(500);
        const saved = await loadCredential(userId, "github");
        if (saved && saved !== raw) return new GitHub((JSON.parse(saved) as Token).access_token);
      }
      throw new AppError(409, "The GitHub connection expired. Connect GitHub again.", "github_auth");
    }
    token = toToken(answer);
    const row = must(await adminClient().from("user_integrations").select("account_label,scopes").eq("user_id", userId).eq("integration_id", "github").single()) as { account_label: string; scopes: string[] };
    await saveConnection(userId, "github", row.account_label, row.scopes, JSON.stringify(token), "login");
  }
  return new GitHub(token.access_token);
}

/** Ends our access on GitHub's side too, not only here. */
export async function revokeGitHub(userId: string) {
  const raw = await loadCredential(userId, "github").catch(() => null);
  if (!raw) return;
  try {
    const res = await fetch(`${env.githubApi}/applications/${env.githubClientId}/grant`, {
      method: "DELETE", signal: AbortSignal.timeout(15_000),
      headers: { Authorization: `Basic ${Buffer.from(`${env.githubClientId}:${env.githubClientSecret}`).toString("base64")}`, Accept: "application/vnd.github+json", "User-Agent": "automation-marketplace" },
      body: JSON.stringify({ access_token: (JSON.parse(raw) as Token).access_token }),
    });
    if (!res.ok && res.status !== 404 && res.status !== 422) log("warn", "github.revoke_failed", { status: res.status });
  } catch { log("warn", "github.revoke_failed", { status: 0 }); }
}
export { isStatus };
