import "server-only";
import { redirect } from "next/navigation";
import { getViewer } from "./supabase/server";
/** For pages that need an account. Comes back to the same page after login. */
export async function requireUser(next: string) { return (await getViewer()) ?? redirect(`/login?next=${encodeURIComponent(next)}`); }
