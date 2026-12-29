import { NextResponse, type NextRequest } from "next/server";
import { safeNext } from "@/lib/api";
import { callbackUrl, keysOf, loginApps, loginReady } from "@/lib/connect/apps";
import { encrypt, randomToken, sha256url } from "@/lib/crypto";
import { env } from "@/lib/env";
import { cookieOptions, getViewer } from "@/lib/supabase/server";

/** Sends the user to the service's own login page. State stops forged callbacks, and PKCE stops a stolen code from being used. */
export async function GET(req: NextRequest, ctx: { params: Promise<{ id: string }> }) {
  const { id } = await ctx.params, next = safeNext(req.nextUrl.searchParams.get("next"), "/integrations");
  const user = await getViewer();
  if (!user) return NextResponse.redirect(`${env.appUrl}/login?next=${encodeURIComponent(next)}`);
  const app = Object.hasOwn(loginApps, id) ? loginApps[id] : undefined;
  if (!app || !loginReady(id)) return NextResponse.redirect(`${env.appUrl}/integrations?error=login_not_configured`);
  const state = randomToken(), verifier = randomToken(), url = new URL(app.authorize);
  url.search = new URLSearchParams({ client_id: keysOf(app.keys)!.id, redirect_uri: callbackUrl(), response_type: "code", state, ...(app.scopes.length ? { scope: app.scopes.join(app.separator ?? " ") } : {}),
    ...(app.pkce ? { code_challenge: sha256url(verifier), code_challenge_method: "S256" } : {}), ...app.extra }).toString();
  const res = NextResponse.redirect(env.connectTestUrl ? url.toString().replace("https://", `${env.connectTestUrl}/`) : url);
  res.cookies.set("login_flow", encrypt(JSON.stringify({ id, state, verifier, next, at: Date.now() }), `login:${user.id}`), { ...cookieOptions(), maxAge: 600 });
  return res;
}
