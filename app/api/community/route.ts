import { body, route } from "@/lib/api";
import { submissionInput, submitTemplate } from "@/lib/community";

export const POST = route("user", [10, 600], async ({ req, user }) => submitTemplate(user, await body(req, submissionInput, 500_000)));
