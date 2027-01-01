import { NextResponse, type NextRequest } from "next/server";
import { errorResponse } from "@/lib/api";
import { runningAutomation } from "@/lib/connect/running";
import { env } from "@/lib/env";
import { AppError } from "@/lib/errors";
import { log } from "@/lib/log";
import { rateLimit } from "@/lib/rate-limit";

interface Video { id: number; duration: number; url: string; user?: { name?: string }; video_files: { file_type: string; width: number; height: number; link: string }[] }

/** Searches upright stock videos for a running automation, with the site's own free Pexels key. The key never leaves this server. */
export async function GET(req: NextRequest) {
  try {
    const a = await runningAutomation(req), query = (req.nextUrl.searchParams.get("query") ?? "").trim().toLowerCase().slice(0, 80);
    if (!query) throw new AppError(400, "Say what to search for.", "no_query");
    if (!env.pexelsKey) throw new AppError(503, "The stock video search is not set up on this site. Its owner must add a Pexels key.", "stock_not_configured");
    await rateLimit(`stock:${a.id}`, 120, 3600);
    const root = env.connectTestUrl ? `${env.connectTestUrl}/api.pexels.com` : "https://api.pexels.com";
    // The same search is answered from our copy for a day, which keeps the shared limit free
    const res = await fetch(`${root}/v1/videos/search?${new URLSearchParams({ query, orientation: "portrait", per_page: "30" })}`, { headers: { Authorization: env.pexelsKey }, next: { revalidate: 86_400 }, signal: AbortSignal.timeout(15_000) }).catch(() => null);
    if (!res?.ok) {
      log("warn", "stock.failed", { status: res?.status ?? 0 });
      throw new AppError(503, res?.status === 401 ? "Pexels does not accept this site's key. Its owner must check it." : "The stock video search is busy. Run the automation again in an hour.", "stock_unavailable");
    }
    const { videos = [] } = (await res.json()) as { videos?: Video[] };
    return NextResponse.json({ videos: videos.map((v) => ({ id: v.id, duration: v.duration, url: v.url, user: { name: v.user?.name }, video_files: v.video_files.map((f) => ({ file_type: f.file_type, width: f.width, height: f.height, link: f.link })) })) }, { headers: { "Cache-Control": "no-store" } });
  } catch (error) { return errorResponse(error, "GET /api/stock"); }
}
