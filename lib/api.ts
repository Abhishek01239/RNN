import "server-only";
import { randomUUID } from "node:crypto";
import { NextResponse, type NextRequest } from "next/server";
import { ZodError, type ZodType } from "zod";
import { env } from "./env";
import { AppError } from "./errors";
import { log } from "./log";
import { rateLimit } from "./rate-limit";
import { getViewer, type Viewer } from "./supabase/server";

type Access = "public" | "user" | "admin";
interface Context<A extends Access> { req: NextRequest; params: Record<string, string>; user: A extends "public" ? Viewer | null : Viewer }

/** Requests that change something must come from our own pages. Cookies are SameSite=Lax as well. */
export function checkOrigin(req: Request) {
  if (["GET", "HEAD", "OPTIONS"].includes(req.method)) return;
  if (req.headers.get("origin") !== new URL(env.appUrl).origin) {
    throw new AppError(403, `This request did not come from ${env.appUrl}. Open the site at that address, or correct APP_URL.`, "bad_origin");
  }
}

export function errorResponse(error: unknown, event: string) {
  if (error instanceof AppError) {
    return NextResponse.json({ error: error.message, code: error.code, fields: error.fields }, { status: error.status });
  }
  if (error instanceof ZodError) {
    const issue = error.issues[0];
    return NextResponse.json({ error: `${issue?.path.join(".") || "Request"}: ${issue?.message ?? "is not valid"}`, code: "invalid" }, { status: 400 });
  }
  const id = randomUUID().slice(0, 8);
  log("error", event, { id, message: error instanceof Error ? error.message : String(error), stack: error instanceof Error ? error.stack : undefined });
  return NextResponse.json({ error: `Something failed on our side. Try again, or report code ${id}.`, code: "internal" }, { status: 500 });
}

/** Wraps a route with sign-in, role, origin, rate limit and error handling. */
export function route<A extends Access>(access: A, limit: [count: number, seconds: number],
  handler: (ctx: Context<A>) => Promise<Response | object>) {
  return async (req: NextRequest, ctx: { params: Promise<Record<string, string>> }): Promise<Response> => {
    const name = `${req.method} ${req.nextUrl.pathname}`;
    try {
      checkOrigin(req);
      const user = await getViewer();
      if (access !== "public" && !user) throw new AppError(401, "Log in to continue.", "signed_out");
      // Same answer as a missing page, so the admin area is not advertised
      if (access === "admin" && !user?.isAdmin) throw new AppError(404, "Not found.", "not_found");
      const who = user?.id ?? req.headers.get("x-forwarded-for")?.split(",")[0]?.trim() ?? "local";
      const kind = req.nextUrl.pathname.replace(/[0-9a-f-]{36}/g, "id");
      await rateLimit(`${req.method}:${kind}:${who}`, ...limit);
      const result = await handler({ req, params: await ctx.params, user: user as Context<A>["user"] });
      return result instanceof Response ? result : NextResponse.json(result, { headers: { "Cache-Control": "no-store" } });
    } catch (error) {
      return errorResponse(error, name);
    }
  };
}

export async function body<T>(req: Request, schema: ZodType<T>, maxBytes = 200_000): Promise<T> {
  const text = await req.text();
  if (Buffer.byteLength(text) > maxBytes) throw new AppError(413, "The request is too large.", "too_large");
  let json: unknown;
  try { json = JSON.parse(text || "{}"); } catch { throw new AppError(400, "The request is not valid JSON.", "invalid"); }
  return schema.parse(json);
}

/** Only paths inside this site, so a link cannot send people elsewhere after login. */
export function safeNext(value: string | null | undefined, fallback = "/dashboard") {
  if (!value || !value.startsWith("/") || /^\/[/\\]/.test(value) || /[\\\r\n\t]/.test(value)) return fallback;
  return value;
}
