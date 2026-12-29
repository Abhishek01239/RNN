"use client";
import { useRouter } from "next/navigation";
import { useState } from "react";
import { messageOf, send } from "@/lib/client";
import { Row } from "./fields";
import { Notice } from "./ui";

export function Profile({ name, email }: { name: string; email: string }) {
  const router = useRouter(), [value, setValue] = useState(name), [note, setNote] = useState(""), [error, setError] = useState("");
  return <form className="space-y-4" onSubmit={async (e) => { e.preventDefault(); setNote(""); setError(""); try { await send("PATCH", "/api/account", { name: value }); setNote("Saved."); router.refresh(); } catch (x) { setError(messageOf(x)); } }}>
    <p className="text-soft">{email}</p><Row id="display" label="Name" error={error}>{(p) => <input {...p} className="input" maxLength={80} value={value} onChange={(e) => setValue(e.target.value)} />}</Row><button className="btn">Save name</button>{note && <p role="status" className="text-ok">{note}</p>}</form>;
}
export function DeleteAccount({ email }: { email: string }) {
  const [typed, setTyped] = useState(""), [error, setError] = useState(""), [busy, setBusy] = useState(false);
  return <form className="space-y-4" onSubmit={async (e) => { e.preventDefault(); setBusy(true); setError(""); try { await send("DELETE", "/api/account", { email: typed }); location.href = "/"; } catch (x) { setError(messageOf(x)); setBusy(false); } }}>
    <p className="text-soft">This deletes your account, connections, history and submissions here, and it cannot be undone. Automations in your GitHub repositories keep running. Delete those first if you want them to stop.</p>
    <Row id="confirm" label={`Type ${email} to confirm`}>{(p) => <input {...p} className="input" autoComplete="off" value={typed} onChange={(e) => setTyped(e.target.value)} />}</Row>{error && <Notice tone="bad">{error}</Notice>}
    <button className="btn btn-bad" disabled={busy || typed.trim().toLowerCase() !== email.toLowerCase()}>Delete my account</button></form>;
}
