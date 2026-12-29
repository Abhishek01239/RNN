import { z } from "zod";
import { body, route } from "@/lib/api";
import { env } from "@/lib/env";
import { AppError } from "@/lib/errors";
import { rateLimit } from "@/lib/rate-limit";
import { userClient } from "@/lib/supabase/server";

const email = z.email("Enter an email address such as name@example.com").max(200).transform((s) => s.toLowerCase());
const password = z.string().min(10, "Use at least 10 characters").max(200);
const input = z.discriminatedUnion("action", [
  z.strictObject({ action: z.literal("login"), email, password: z.string().min(1, "Enter your password").max(200) }),
  z.strictObject({ action: z.literal("signup"), email, password, name: z.string().trim().min(1, "Enter your name").max(80) }),
  z.strictObject({ action: z.literal("forgot"), email }),
  z.strictObject({ action: z.literal("password"), password }),
  z.strictObject({ action: z.literal("logout") }),
]);

/** All account actions. Done on the server, so tokens stay in cookies that scripts cannot read. */
export const POST = route("public", [30, 300], async ({ req, user }) => {
  const parsed = input.safeParse(await body(req, z.record(z.string(), z.unknown())));
  if (!parsed.success) {
    const fields = Object.fromEntries(parsed.error.issues.map((i) => [String(i.path[0]), i.message]));
    throw new AppError(400, Object.values(fields)[0] ?? "Check the form.", "invalid", fields);
  }
  const data = parsed.data, db = await userClient();
  if ("email" in data) await rateLimit(`auth:${data.action}:${data.email}`, 8, 900);
  switch (data.action) {
    case "login": {
      const { error } = await db.auth.signInWithPassword({ email: data.email, password: data.password });
      if (error?.code === "email_not_confirmed") throw new AppError(403, "Confirm your email first. Check your inbox for the link.", "unconfirmed");
      if (error) throw new AppError(error.status === 429 ? 429 : 401, error.status === 429 ? "Too many tries. Wait a few minutes." : "The email or password is wrong.", "login_failed");
      return { ok: true };
    }
    case "signup": {
      const { data: made, error } = await db.auth.signUp({ email: data.email, password: data.password, options: { data: { display_name: data.name }, emailRedirectTo: `${env.appUrl}/auth/confirm` } });
      if (error?.code === "weak_password") throw new AppError(400, "Choose a stronger password.", "weak_password", { password: "Choose a stronger password" });
      if (error && error.code !== "user_already_exists") throw new AppError(error.status === 429 ? 429 : 400, error.status === 429 ? "Too many sign-ups right now. Try again later." : "The account could not be created. Check your details.", "signup_failed");
      // The same answer for a known address, so nobody can test who has an account
      return { ok: true, confirm: !made.session };
    }
    case "forgot":
      await db.auth.resetPasswordForEmail(data.email, { redirectTo: `${env.appUrl}/auth/confirm?next=/account` });
      return { ok: true };
    case "password": {
      if (!user) throw new AppError(401, "Log in to continue.", "signed_out");
      const { error } = await db.auth.updateUser({ password: data.password });
      if (error) throw new AppError(400, error.code === "same_password" ? "Choose a password you have not used here." : "The password could not be changed. Log in again and retry.", "password_failed");
      await db.auth.signOut({ scope: "others" });
      return { ok: true };
    }
    case "logout":
      await db.auth.signOut({ scope: "local" });
      return { ok: true };
  }
});
