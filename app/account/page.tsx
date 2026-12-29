import type { Metadata } from "next";
import { DeleteAccount, Profile } from "@/components/account";
import { AuthForm } from "@/components/auth-form";
import { PageHead } from "@/components/ui";
import { requireUser } from "@/lib/page";

export const metadata: Metadata = { title: "Account" };
export default async function Account() {
  const user = await requireUser("/account");
  return <div className="wrap max-w-xl space-y-12 py-10"><PageHead title="Account" /><Profile name={user.name} email={user.email} /><section><h2 className="mb-4">Password</h2><AuthForm mode="password" /></section><section><h2 className="mb-3">Delete account</h2><DeleteAccount email={user.email} /></section></div>;
}
