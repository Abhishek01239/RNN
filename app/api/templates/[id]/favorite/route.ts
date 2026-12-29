import { route } from "@/lib/api";
import { AppError } from "@/lib/errors";
import { must, userClient } from "@/lib/supabase/server";
import { clearCatalog, getTemplate, syncOfficial } from "@/lib/templates/registry";

const ready = async (id: string) => {
  const t = await getTemplate(id);
  if (!t) throw new AppError(404, "Automation not found.", "not_found");
  if (t.source === "official") await syncOfficial(id);
};
export const PUT = route("user", [60, 60], async ({ params, user }) => {
  await ready(params.id!);
  must(await (await userClient()).from("user_favorites").upsert({ user_id: user.id, template_id: params.id! }, { onConflict: "user_id,template_id", ignoreDuplicates: true }));
  clearCatalog();
  return { ok: true };
});
export const DELETE = route("user", [60, 60], async ({ params, user }) => {
  must(await (await userClient()).from("user_favorites").delete().eq("user_id", user.id).eq("template_id", params.id!));
  clearCatalog();
  return { ok: true };
});
