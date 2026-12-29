"use client";
import { useRouter } from "next/navigation";
import { useState } from "react";
import { messageOf, send } from "@/lib/client";

function useAdmin() {
  const router = useRouter(), [note, setNote] = useState<{ ok: boolean; text: string } | null>(null), [busy, setBusy] = useState(false);
  const act = async (data: object, done = "Saved.") => { setBusy(true); setNote(null); try { const r = await send<{ changed?: number }>("POST", "/api/admin", data); setNote({ ok: true, text: r.changed === undefined ? done : `${r.changed} added or updated.` }); router.refresh(); return true; } catch (e) { setNote({ ok: false, text: messageOf(e) }); return false; } finally { setBusy(false); } };
  return { act, busy, message: note && <span role="status" className={note.ok ? "text-ok" : "text-bad"}>{note.text}</span> };
}
type Categories = { id: string; name: string; parent_id?: string | null }[];

export function SyncTemplates() { const { act, busy, message } = useAdmin(); return <div className="flex flex-wrap items-center gap-3"><button type="button" className="btn" disabled={busy} onClick={() => act({ action: "sync_templates" })}>{busy ? "Syncing" : "Sync official templates"}</button>{message}</div>; }

export function TemplateRow({ t, categories }: { t: { id: string; name: string; summary: string; category_id: string; status: string; featured: boolean; source: string; current_version: string }; categories: Categories }) {
  const { act, busy, message } = useAdmin(), [v, setV] = useState(t);
  return (
    <details className="border-b border-rule"><summary className="flex flex-wrap items-center gap-x-4 py-3"><span className="flex-1 font-semibold">{t.name}</span><span className="text-soft">{t.source === "community" ? "Community, " : ""}{t.status}, {t.current_version}</span></summary>
      <div className="grid gap-4 pb-5 sm:grid-cols-2">
        <label><span className="mb-1 block font-semibold">Name</span><input className="input" value={v.name} onChange={(e) => setV({ ...v, name: e.target.value })} /></label>
        <label><span className="mb-1 block font-semibold">Category</span><select className="input" value={v.category_id} onChange={(e) => setV({ ...v, category_id: e.target.value })}>{categories.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}</select></label>
        <label className="sm:col-span-2"><span className="mb-1 block font-semibold">Summary</span><input className="input" value={v.summary} onChange={(e) => setV({ ...v, summary: e.target.value })} /></label>
        <label className="flex min-h-11 items-center gap-3"><input type="checkbox" className="size-5" checked={v.featured} onChange={(e) => setV({ ...v, featured: e.target.checked })} />Show on the homepage</label>
        <div className="flex flex-wrap items-center gap-3 sm:col-span-2">
          <button type="button" className="btn btn-main" disabled={busy} onClick={() => act({ action: "update_template", id: t.id, name: v.name, summary: v.summary, category_id: v.category_id, featured: v.featured, status: t.status === "published" ? "published" : "unpublished" })}>Save</button>
          <button type="button" className="btn" disabled={busy} onClick={() => act({ action: "update_template", id: t.id, name: v.name, summary: v.summary, category_id: v.category_id, featured: v.featured, status: t.status === "published" ? "unpublished" : "published" })}>{t.status === "published" ? "Unpublish" : "Publish"}</button>{message}</div>
      </div></details>);
}
export function CategoryEditor({ categories }: { categories: Categories }) {
  const { act, busy, message } = useAdmin(), blank = { id: "", name: "", description: "", parent_id: "" }, [v, setV] = useState(blank), [remove, setRemove] = useState("");
  const slug = v.name.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
  return <div className="grid gap-4 sm:grid-cols-2">
    <label><span className="mb-1 block font-semibold">New category</span><input className="input" value={v.name} onChange={(e) => setV({ ...v, name: e.target.value })} /></label>
    <label><span className="mb-1 block font-semibold">Inside</span><select className="input" value={v.parent_id} onChange={(e) => setV({ ...v, parent_id: e.target.value })}><option value="">Top level</option>{categories.filter((c) => !c.parent_id).map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}</select></label>
    <label className="sm:col-span-2"><span className="mb-1 block font-semibold">Description</span><input className="input" value={v.description} onChange={(e) => setV({ ...v, description: e.target.value })} /></label>
    <div className="flex items-center gap-3 sm:col-span-2"><button type="button" className="btn" disabled={busy || slug.length < 2 || categories.some((c) => c.id === slug)} onClick={async () => { if (await act({ action: "save_category", id: slug, name: v.name, description: v.description, parent_id: v.parent_id || null }, "Added.")) setV(blank); }}>Add category</button>{message}</div>
    <label><span className="mb-1 block font-semibold">Delete an empty category</span><select className="input" value={remove} onChange={(e) => setRemove(e.target.value)}><option value="">Choose</option>{categories.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}</select></label>
    <div className="flex items-end"><button type="button" className="btn btn-bad" disabled={busy || !remove} onClick={async () => { if (await act({ action: "delete_category", id: remove }, "Deleted.")) setRemove(""); }}>Delete category</button></div></div>;
}
export function RoleButton({ user, role }: { user: string; role: string }) { const { act, busy, message } = useAdmin(); return <span className="flex items-center gap-3">{message}<button type="button" className="btn btn-small" disabled={busy} onClick={() => act({ action: "set_role", user, role: role === "admin" ? "user" : "admin" })}>{role === "admin" ? "Remove admin" : "Make admin"}</button></span>; }
export function Decision({ id, blocked }: { id: string; blocked: boolean }) {
  const { act, busy, message } = useAdmin(), [note, setNote] = useState("");
  return <div className="space-y-4"><label className="block"><span className="mb-1 block font-semibold">Note to the author</span><textarea rows={3} className="input" value={note} onChange={(e) => setNote(e.target.value)} /></label><div className="flex flex-wrap items-center gap-3"><button type="button" className="btn btn-main" disabled={busy || blocked} onClick={() => act({ action: "review", id, approve: true, note }, "Published.")}>Approve and publish</button><button type="button" className="btn btn-bad" disabled={busy || !note.trim()} onClick={() => act({ action: "review", id, approve: false, note }, "Sent back.")}>Ask for changes</button>{message}</div>{blocked && <p className="text-soft">This code has findings that must be fixed before it can be approved.</p>}</div>;
}
