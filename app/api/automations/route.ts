import { after } from "next/server";
import { body, route } from "@/lib/api";
import { deployInput, MAX_BODY } from "@/lib/deploy/request";
import { createAutomation } from "@/lib/deploy/service";

export const maxDuration = 60;
export const POST = route("user", [20, 600], async ({ req, user }) => {
  const { template, ...input } = await body(req, deployInput, MAX_BODY);
  const { id, finished } = await createAutomation(user.id, template, input);
  after(finished); // the page follows the recorded steps
  return { id };
});
