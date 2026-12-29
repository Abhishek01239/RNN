import { NextResponse, type NextRequest } from "next/server";
import type { EmailOtpType } from "@supabase/supabase-js";
import { safeNext } from "@/lib/api";
import { env, hasAccounts } from "@/lib/env";
import { userClient } from "@/lib/supabase/server";

/** Opens the links in confirmation and password emails. */
export async function GET(req: NextRequest) {
  const q = req.nextUrl.searchParams, next = safeNext(q.get("next"));
  if (hasAccounts()) {
    const db = await userClient(), code = q.get("code"), token = q.get("token_hash"), type = q.get("type");
    const result = code ? await db.auth.exchangeCodeForSession(code)
      : token && type ? await db.auth.verifyOtp({ token_hash: token, type: type as EmailOtpType }) : null;
    if (result && !result.error) return NextResponse.redirect(`${env.appUrl}${next}`);
  }
  return NextResponse.redirect(`${env.appUrl}/login?error=link`);
}
