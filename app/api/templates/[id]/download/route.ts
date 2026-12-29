import { route } from "@/lib/api";
import { sourceZip } from "@/lib/deploy/bundle";
import { AppError } from "@/lib/errors";
import { getTemplate } from "@/lib/templates/registry";

export const GET = route("public", [30, 60], async ({ params }) => {
  const t = await getTemplate(params.id!);
  if (!t) throw new AppError(404, "Automation not found.", "not_found");
  return new Response(Buffer.from(await sourceZip(t)), { headers: { "Content-Type": "application/zip", "Content-Disposition": `attachment; filename="${t.meta.id}-${t.meta.version}.zip"` } });
});
