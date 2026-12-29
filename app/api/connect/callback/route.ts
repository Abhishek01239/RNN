import { NextResponse, type NextRequest } from "next/server";
import { finishLogin } from "@/lib/connect/logins";
import { decrypt, safeEqual } from "@/lib/crypto";
import { env } from "@/lib/env";
import { AppError } from "@/lib/errors";
import { log } from "@/lib/log";
import { rateLimit } from "@/lib/rate-limit";
import { audit, getViewer } from "@/lib/supabase/server";

/** Every service returns here. The encrypted cookie, not the address, says which one was asked. */
export async function GET(req: NextRequest) {
  const back = (path: string, params: Record<string, string>) => {
    const url = new URL(path, env.appUrl);
    Object.entries(params).forEach(([k, v]) => url.searchParams.set(k, v));
    const res = NextResponse.redirect(url);
    res.cookies.set("login_flow", "", { path: "/", maxAge: 0 });
    return res;
  };
  const user = await getViewer();
  if (!user) return back("/login", { next: "/integrations" });
  let flow: { id: string; state: string; verifier: string; next: string; at: number };
  try {
    flow = JSON.parse(decrypt(req.cookies.get("login_flow")?.value ?? "", `login:${user.id}`));
    if (Date.now() - flow.at > 600_000 || !safeEqual(flow.state, req.nextUrl.searchParams.get("state") ?? "")) throw new Error();
  } catch { return back("/integrations", { error: "login_state" }); }
  const code = req.nextUrl.searchParams.get("code");
  if (!code) {
    const reason = req.nextUrl.searchParams.get("error") ?? "";
    if (!/denied|cancel/.test(reason)) log("warn", "login.not_granted", { service: flow.id, reason: reason.slice(0, 100) });
    return back("/integrations", { error: /denied|cancel/.test(reason) ? "login_denied" : "login_failed" });
  }
  try {
    await rateLimit(`oauth:${user.id}`, 20, 600);
    await finishLogin(user.id, flow.id, code, flow.verifier);
    await audit(user.id, "integration.connect", flow.id);
    return back(flow.next, { connected: flow.id });
  } catch (error) {
    log("error", "login.failed", { service: flow.id, message: String(error) });
    return back("/integrations", { error: error instanceof AppError ? error.code : "login_failed" });
  }
}
