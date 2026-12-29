import { z } from "zod";
import { body, route } from "@/lib/api";
import { AppError } from "@/lib/errors";
import { must, userClient } from "@/lib/supabase/server";
import { clearCatalog } from "@/lib/templates/registry";

/** The database accepts a rating only from someone whose copy has run. */
export const PUT = route("user", [30, 60], async ({ req, params, user }) => {
  const { rating } = await body(req, z.strictObject({ rating: z.number().int().min(1).max(5) }));
  const db = await userClient();
  const mine = db.from("user_ratings").select("rating").eq("user_id", user.id).eq("template_id", params.id!).maybeSingle();
  if (must(await mine)) must(await db.from("user_ratings").update({ rating }).eq("user_id", user.id).eq("template_id", params.id!));
  else {
    const { error } = await db.from("user_ratings").insert({ user_id: user.id, template_id: params.id!, rating });
    if (error) throw error.code === "42501" ? new AppError(403, "Run this automation once before you rate it.", "not_used") : new Error(error.message);
  }
  clearCatalog();
  return { ok: true };
});
