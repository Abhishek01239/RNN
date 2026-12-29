import { NextResponse, type NextRequest } from "next/server";
import { decrypt, safeEqual } from "@/lib/crypto";
import { env } from "@/lib/env";
import { AppError } from "@/lib/errors";
import { finishOAuth } from "@/lib/github/connection";
import { log } from "@/lib/log";
import { rateLimit } from "@/lib/rate-limit";
import { audit, getViewer } from "@/lib/supabase/server";

export async function GET(req: NextRequest) {
  const back = (path: string, params: Record<string, string>) => {
    const url = new URL(path, env.appUrl);
    Object.entries(params).forEach(([k, v]) => url.searchParams.set(k, v));
    const res = NextResponse.redirect(url);
    res.cookies.set("gh_oauth", "", { path: "/", maxAge: 0 });
    return res;
  };
  const user = await getViewer();
  if (!user) return back("/login", { next: "/integrations" });
  let saved: { state: string; verifier: string; next: string; at: number };
  try {
    saved = JSON.parse(decrypt(req.cookies.get("gh_oauth")?.value ?? "", `oauth:${user.id}`));
    if (Date.now() - saved.at > 600_000 || !safeEqual(saved.state, req.nextUrl.searchParams.get("state") ?? "")) throw new Error();
  } catch { return back("/integrations", { error: "oauth_state" }); }
  const code = req.nextUrl.searchParams.get("code");
  if (!code) return back("/integrations", { error: "oauth_denied" });
  try {
    await rateLimit(`oauth:${user.id}`, 10, 600);
    const login = await finishOAuth(user.id, code, saved.verifier);
    await audit(user.id, "integration.connect", "github", { login });
    return back(saved.next, { connected: "github" });
  } catch (error) {
    log("error", "github.oauth_failed", { message: String(error) });
    return back("/integrations", { error: error instanceof AppError ? error.code : "oauth_failed" });
  }
}
