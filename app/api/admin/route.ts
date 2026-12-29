import { z } from "zod";
import { body, route } from "@/lib/api";
import { decide } from "@/lib/community";
import { AppError } from "@/lib/errors";
import { adminClient, audit, must } from "@/lib/supabase/server";
import { clearCatalog, syncOfficial } from "@/lib/templates/registry";

const slug = z.string().regex(/^[a-z0-9]+(-[a-z0-9]+)*$/, "Use lowercase letters, numbers and hyphens").max(60);
const input = z.discriminatedUnion("action", [
  z.strictObject({ action: z.literal("sync_templates") }),
  z.strictObject({ action: z.literal("update_template"), id: slug, name: z.string().trim().min(2).max(80), summary: z.string().trim().min(2).max(200), category_id: slug, status: z.enum(["published", "unpublished"]), featured: z.boolean() }),
  z.strictObject({ action: z.literal("save_category"), id: slug, name: z.string().trim().min(2).max(60), description: z.string().trim().max(200), parent_id: slug.nullable() }),
  z.strictObject({ action: z.literal("delete_category"), id: slug }),
  z.strictObject({ action: z.literal("set_role"), user: z.uuid(), role: z.enum(["user", "admin"]) }),
  z.strictObject({ action: z.literal("review"), id: z.uuid(), approve: z.boolean(), note: z.string().trim().max(1000) }),
]);

export const POST = route("admin", [60, 60], async ({ req, user }) => {
  const data = await body(req, input), db = adminClient();
  switch (data.action) {
    case "sync_templates": {
      const result = await syncOfficial();
      await audit(user.id, "admin.sync_templates", undefined, result);
      return result;
    }
    case "update_template": {
      const { action: _, id, ...values } = data;
      if (!must(await db.from("automation_templates").update(values).eq("id", id).select("id").maybeSingle())) throw new AppError(404, "Sync templates first.", "not_found");
      await audit(user.id, "admin.update_template", id, { status: values.status });
      break;
    }
    case "save_category": {
      const { action: _, ...values } = data;
      if (values.parent_id) {
        const parent = must(await db.from("automation_categories").select("parent_id").eq("id", values.parent_id).maybeSingle()) as { parent_id: string | null } | null;
        if (!parent || parent.parent_id || values.parent_id === values.id) throw new AppError(400, "Choose a top-level category as the parent.", "bad_parent");
      }
      must(await db.from("automation_categories").upsert(values, { onConflict: "id" }));
      await audit(user.id, "admin.save_category", data.id);
      break;
    }
    case "delete_category": {
      if ((must(await db.from("automation_templates").select("id").eq("category_id", data.id).limit(1)) as unknown[]).length) throw new AppError(409, "Move its automations to another category first.", "in_use");
      must(await db.from("automation_categories").delete().eq("id", data.id));
      await audit(user.id, "admin.delete_category", data.id);
      break;
    }
    case "set_role":
      if (data.user === user.id) throw new AppError(409, "You cannot change your own role. Ask another administrator.", "own_role");
      must(await db.from("user_roles").update({ role: data.role }).eq("user_id", data.user));
      await audit(user.id, "admin.set_role", data.user, { role: data.role });
      break;
    case "review":
      if (!data.approve && !data.note) throw new AppError(400, "Tell the author what to change.", "note_needed");
      await decide(user, data.id, data.approve, data.note);
  }
  clearCatalog();
  return { ok: true };
});
