import "server-only";
import { createPublicKey, verify, type JsonWebKeyInput } from "node:crypto";
import { env } from "../env";
import { AppError } from "../errors";

/** What GitHub signs about a running workflow. */
export interface RunIdentity { repository: string; repository_id: string; workflow_ref: string; run_id: string }
type Key = JsonWebKeyInput["key"] & { kid?: string; kty?: string };
let keys: Key[] = [], loaded = 0;

async function keyFor(kid: string): Promise<Key | undefined> {
  const found = keys.find((k) => k.kid === kid);
  if (found && Date.now() - loaded < 3_600_000) return found;
  if (Date.now() - loaded > 30_000) { // an unknown key cannot make us call GitHub on every request
    const res = await fetch(`${env.githubOidc}/.well-known/jwks`, { cache: "no-store", signal: AbortSignal.timeout(10_000) }).catch(() => null);
    if (!res?.ok) throw new AppError(502, "GitHub's identity service did not answer. Run the automation again.", "identity_unreachable");
    keys = ((await res.json()) as { keys: Key[] }).keys; loaded = Date.now();
  }
  return keys.find((k) => k.kid === kid);
}

const refuse = () => new AppError(401, "This run could not prove which automation it is.", "identity_refused");
const part = (text: string) => JSON.parse(Buffer.from(text, "base64url").toString("utf8")) as Record<string, unknown>;

/** Checks the token GitHub gives to a running workflow, so automations need no stored password for this site. */
export async function verifyRun(jwt: string): Promise<RunIdentity> {
  const bits = jwt.split(".");
  if (bits.length !== 3 || jwt.length > 10_000) throw refuse();
  let head: Record<string, unknown>, claims: Record<string, unknown>;
  try { head = part(bits[0]!); claims = part(bits[1]!); } catch { throw refuse(); }
  if (head.alg !== "RS256" || typeof head.kid !== "string") throw refuse();
  const key = await keyFor(head.kid);
  if (!key || key.kty !== "RSA" || !verify("RSA-SHA256", Buffer.from(`${bits[0]}.${bits[1]}`), createPublicKey({ key, format: "jwk" }), Buffer.from(bits[2]!, "base64url"))) throw refuse();
  const now = Date.now() / 1000;
  if (claims.iss !== env.githubOidc || claims.aud !== env.appUrl || !(Number(claims.exp) > now - 30) || !(Number(claims.nbf ?? 0) < now + 60)) throw refuse();
  const { repository, repository_id, workflow_ref, run_id } = claims;
  if (![repository, repository_id, workflow_ref].every((v) => typeof v === "string" && v)) throw refuse();
  return { repository, repository_id, workflow_ref, run_id: String(run_id ?? "") } as RunIdentity;
}
