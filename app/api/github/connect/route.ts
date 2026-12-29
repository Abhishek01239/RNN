import { NextResponse, type NextRequest } from "next/server";
import { safeNext } from "@/lib/api";
import { encrypt, randomToken, sha256url } from "@/lib/crypto";
import { env, hasGitHub } from "@/lib/env";
import { SCOPES } from "@/lib/github/connection";
import { cookieOptions, getViewer } from "@/lib/supabase/server";

/** Starts GitHub OAuth. State stops forged callbacks, and PKCE stops a stolen code from being used. */
export async function GET(req: NextRequest) {
  const next = safeNext(req.nextUrl.searchParams.get("next"), "/integrations");
  const user = await getViewer();
  if (!user) return NextResponse.redirect(`${env.appUrl}/login?next=${encodeURIComponent(next)}`);
  if (!hasGitHub()) return NextResponse.redirect(`${env.appUrl}/integrations?error=github_not_configured`);
  const state = randomToken(), verifier = randomToken();
  const url = new URL(`${env.githubWeb}/login/oauth/authorize`);
  url.search = new URLSearchParams({ client_id: env.githubClientId, redirect_uri: `${env.appUrl}/api/github/callback`, scope: SCOPES.join(" "),
    state, code_challenge: sha256url(verifier), code_challenge_method: "S256" }).toString();
  const res = NextResponse.redirect(url);
  res.cookies.set("gh_oauth", encrypt(JSON.stringify({ state, verifier, next, at: Date.now() }), `oauth:${user.id}`), { ...cookieOptions(), maxAge: 600 });
  return res;
}
