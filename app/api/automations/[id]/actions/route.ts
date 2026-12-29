import { z } from "zod";
import { body, route } from "@/lib/api";
import { act } from "@/lib/deploy/service";

const input = z.strictObject({ action: z.enum(["run", "pause", "resume", "retry", "cancel", "sync"]), run: z.string().regex(/^\d+$/).optional() });
export const POST = route("user", [60, 300], async ({ req, params, user }) => {
  const { action, run } = await body(req, input);
  await act(user.id, params.id!, action, run);
  return { ok: true };
});
