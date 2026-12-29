import "server-only";
import { notFound } from "next/navigation";
import { getViewer } from "./supabase/server";
export async function requireAdmin() { const user = await getViewer(); if (!user?.isAdmin) notFound(); return user; }
