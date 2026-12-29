import type { Metadata } from "next";
import { redirect } from "next/navigation";
import { AuthForm } from "@/components/auth-form";
import { Notice } from "@/components/ui";
import { safeNext } from "@/lib/api";
import { hasAccounts } from "@/lib/env";
import { getViewer } from "@/lib/supabase/server";

export const metadata: Metadata = { title: "Reset your password" };
export default async function Page({ searchParams }: { searchParams: Promise<{ next?: string; error?: string }> }) {
  const q = await searchParams, next = safeNext(q.next);
  if (await getViewer()) redirect(next);
  return (
    <div className="mx-auto w-full max-w-md px-4 py-14">
      <h1 className="mb-6">Reset your password</h1>
      {q.error === "link" && <div className="mb-5"><Notice tone="bad">This link expired or was already used. Log in, or ask for a new one.</Notice></div>}
      {hasAccounts() ? <AuthForm mode="forgot" next={next} /> : <Notice tone="warn" title="Accounts are not set up yet">The site owner still has to connect Supabase. You can browse, read the code and download automations without an account.</Notice>}
    </div>
  );
}
