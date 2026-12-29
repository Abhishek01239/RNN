"use client";
import { useState } from "react";
import { messageOf, RequestError, send } from "@/lib/client";
import type { Finding } from "@/lib/templates/review";
import { Row } from "./fields";
import { Notice } from "./ui";

const FILES = ["metadata.json", "schema.json", "main.py", "requirements.txt", "README.md"];
export function SubmitForm() {
  const [mode, setMode] = useState<"url" | "files">("url"), [url, setUrl] = useState(""), [files, setFiles] = useState<Record<string, string>>({}), [busy, setBusy] = useState(false), [problem, setProblem] = useState(""), [errors, setErrors] = useState<Record<string, string>>({}), [done, setDone] = useState<Finding[] | null>(null);
  if (done) return <Notice tone="ok" title="Submitted for review"><p>You can follow it on your dashboard.</p>{done.length > 0 && <><p className="mt-3 font-semibold">The automatic check has notes for the reviewer:</p><ul className="mt-1 list-disc pl-5">{done.map((f, i) => <li key={i}>{f.file}, line {f.line}: {f.message}{f.level === "block" && " (must be changed before approval)"}</li>)}</ul></>}</Notice>;
  return (
    <form className="max-w-xl space-y-5" onSubmit={async (e) => { e.preventDefault(); setBusy(true); setProblem(""); setErrors({}); try { setDone((await send<{ findings: Finding[] }>("POST", "/api/community", mode === "url" ? { source_url: url } : { files })).findings); } catch (x) { setProblem(messageOf(x)); if (x instanceof RequestError) setErrors(x.fields); } finally { setBusy(false); } }}>
      <fieldset className="flex flex-wrap gap-x-6"><legend className="font-semibold">Where is your template?</legend>{([["url", "Public GitHub folder"], ["files", "Files on this device"]] as const).map(([v, l]) => <label key={v} className="flex min-h-11 items-center gap-2.5"><input type="radio" name="mode" className="size-5 accent-blue" checked={mode === v} onChange={() => setMode(v)} />{l}</label>)}</fieldset>
      {mode === "url" ? <Row id="source" label="GitHub link" error={errors.source_url} help="The folder must contain metadata.json, schema.json, main.py, requirements.txt and README.md.">{(p) => <input {...p} type="url" className="input" placeholder="https://github.com/you/repo/tree/main/my-automation" value={url} onChange={(e) => setUrl(e.target.value)} />}</Row>
        : <Row id="files" label="Template files" help={Object.keys(files).length ? `Selected: ${Object.keys(files).join(", ")}` : `Select these five files together: ${FILES.join(", ")}`}>{(p) => <input {...p} type="file" multiple className="input" onChange={async (e) => setFiles(Object.fromEntries(await Promise.all([...(e.target.files ?? [])].filter((f) => FILES.includes(f.name) && f.size <= 100_000).map(async (f) => [f.name, await f.text()] as const))))} />}</Row>}
      {problem && <Notice tone="bad">{problem}</Notice>}
      <button className="btn btn-main" disabled={busy}>{busy ? "Checking" : "Submit for review"}</button>
    </form>
  );
}
