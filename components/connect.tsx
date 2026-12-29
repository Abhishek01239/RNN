"use client";
import { useRouter } from "next/navigation";
import { useState } from "react";
import { messageOf, send } from "@/lib/client";
import { Row } from "./fields";

export function Connect({ id, label, help, multiline, connected, ready, login = false, keyed = true, testable = true, loggedIn = false }: { id: string; login?: boolean; keyed?: boolean; testable?: boolean; loggedIn?: boolean; label?: string; help?: string; multiline?: boolean; connected: boolean; ready: boolean }) {
  const router = useRouter();
  const [open, setOpen] = useState(false), [value, setValue] = useState(""), [busy, setBusy] = useState(""), [error, setError] = useState(""), [note, setNote] = useState(""), [asking, setAsking] = useState(false);
  const act = async (kind: string, work: () => Promise<string>) => { setBusy(kind); setError(""); setNote(""); try { setNote(await work()); setValue(""); setOpen(false); setAsking(false); } catch (e) { setError(messageOf(e)); } finally { setBusy(""); router.refresh(); } };
  if (!ready) return <p className="text-soft">The site owner still has to set this up.</p>;
  return (
    <div>
      {connected ? asking ? <div className="space-y-3"><p>{id === "github" ? "Deployed automations keep running on GitHub, but you cannot manage them here until you connect again." : loggedIn && testable ? "Automations that use this login stop working until you connect again." : "Deployed automations keep their own copy and continue to run."}</p><div className="flex gap-2"><button type="button" className="btn btn-bad btn-small" disabled={Boolean(busy)} onClick={() => act("off", async () => { await send("DELETE", `/api/integrations/${id}`); return "Disconnected."; })}>Yes, disconnect</button><button type="button" className="btn btn-small" onClick={() => setAsking(false)}>Keep it</button></div></div>
        : <div className="flex flex-wrap gap-2">{login && <a href={`/api/connect/${id}`} className="btn btn-small">Log in again</a>}{testable && <button type="button" className="btn btn-small" disabled={Boolean(busy)} onClick={() => act("test", async () => `Works. Connected as ${(await send<{ label: string }>("PUT", `/api/integrations/${id}`)).label}.`)}>{busy === "test" ? "Testing" : "Test connection"}</button>}<button type="button" className="btn btn-small" onClick={() => setAsking(true)}>Disconnect</button></div>
        : id === "github" ? <a href="/api/github/connect" className="btn btn-main btn-small">Connect GitHub</a>
        : !open ? <div className="flex flex-wrap gap-2">{login && <a href={`/api/connect/${id}`} className="btn btn-main btn-small">Connect</a>}{keyed && <button type="button" className="btn btn-small" onClick={() => setOpen(true)}>{login ? "Use a key instead" : "Connect"}</button>}</div>
        : <form className="space-y-3" onSubmit={(e) => { e.preventDefault(); void act("on", async () => `Connected as ${(await send<{ label: string }>("POST", `/api/integrations/${id}`, { credential: value })).label}.`); }}>
            <Row id={`c-${id}`} label={label ?? "Credential"} help={help}>{(p) => multiline ? <textarea {...p} rows={4} required autoComplete="off" spellCheck={false} className="input font-mono text-sm" value={value} onChange={(e) => setValue(e.target.value)} /> : <input {...p} type="password" required autoComplete="new-password" className="input" value={value} onChange={(e) => setValue(e.target.value)} />}</Row>
            <div className="flex gap-2"><button className="btn btn-main btn-small" disabled={Boolean(busy)}>{busy ? "Testing" : "Test and connect"}</button><button type="button" className="btn btn-small" onClick={() => { setOpen(false); setValue(""); }}>Cancel</button></div></form>}
      {error && <p role="alert" className="mt-2 font-medium text-bad">{error}</p>}{note && <p role="status" className="mt-2 font-medium text-ok">{note}</p>}
    </div>
  );
}
