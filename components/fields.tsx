"use client";
import type { ReactNode } from "react";
import { Eye, EyeOff } from "lucide-react";
import { useState } from "react";
import type { Field } from "@/lib/templates/schema";
import { isSecret } from "@/lib/templates/schema";
import { MAX_FILE_BYTES, type FileInput, type SecretInput } from "@/lib/templates/config";

/** Label, help and error, connected for screen readers. */
export function Row({ id, label, help, error, optional, children }: { id: string; label: string; help?: ReactNode; error?: string; optional?: boolean; children: (props: { id: string; "aria-describedby"?: string; "aria-invalid"?: boolean }) => ReactNode }) {
  const describedBy = [help && `${id}-help`, error && `${id}-error`].filter(Boolean).join(" ") || undefined;
  return (
    <div>
      <label htmlFor={id} className="mb-1.5 block font-semibold">{label}{optional && <span className="font-normal text-soft"> (optional)</span>}</label>
      {children({ id, "aria-describedby": describedBy, "aria-invalid": error ? true : undefined })}
      {help && <p id={`${id}-help`} className="mt-1.5 text-sm text-soft">{help}</p>}
      {error && <p id={`${id}-error`} className="mt-1.5 font-medium text-bad">{error}</p>}
    </div>
  );
}

export interface Login { name: string; account: string | null }
/** Leaves for the service's login page and comes back to this form. */
function LoginLink({ id, login, onLeave, ...rest }: { id: string; login: Login; onLeave: () => void }) {
  return <a {...rest} className="btn btn-main" href={`/api/connect/${id}`} onClick={(e) => { onLeave(); e.currentTarget.href = `/api/connect/${id}?next=${encodeURIComponent(location.pathname)}`; }}>Connect {login.name}</a>;
}

function Secret({ field: f, value, onChange, stored, connected, login, onLeave, error }: { field: Field; value?: SecretInput; onChange: (v?: SecretInput) => void; stored: boolean; connected?: string; login?: Login; onLeave: () => void; error?: string }) {
  const [show, setShow] = useState(false), [replace, setReplace] = useState(false);
  const id = `f-${f.key}`, typed = value && "value" in value ? value.value : "";
  const saved = Boolean(value && "saved" in value);
  if (stored && !replace && !saved) return <Row id={id} label={f.label} help="Stored in your repository. We cannot read it back." error={error}>{(p) => <button type="button" {...p} className="btn" onClick={() => setReplace(true)}>Replace</button>}</Row>;
  return (
    <div>
      {connected && <label className="mb-2 flex min-h-11 items-center gap-3 rounded-md bg-blue-wash px-3"><input type="checkbox" className="size-5 accent-blue" checked={saved} onChange={(e) => onChange(e.target.checked ? { saved: true } : undefined)} /><span>Use my saved connection for {f.label.toLowerCase()} ({connected})</span></label>}
      {!connected && login && f.integration && <div className="mb-3"><LoginLink id={f.integration} login={login} onLeave={onLeave} /><p className="mt-2 text-sm text-soft">Or paste it yourself:</p></div>}
      {!saved && <Row id={id} label={f.label} help={f.help} error={error} optional={!f.required}>{(p) => f.multiline
        ? <textarea {...p} rows={4} autoComplete="off" spellCheck={false} className="input font-mono text-sm" value={typed} onChange={(e) => onChange({ value: e.target.value })} />
        : <div className="flex gap-2"><input {...p} type={show ? "text" : "password"} autoComplete="new-password" spellCheck={false} className="input" value={typed} onChange={(e) => onChange({ value: e.target.value })} /><button type="button" className="btn px-3" aria-label={show ? "Hide the value" : "Show the value"} onClick={() => setShow(!show)}>{show ? <EyeOff aria-hidden className="size-5" /> : <Eye aria-hidden className="size-5" />}</button></div>}</Row>}
    </div>
  );
}

export function ConfigField(props: { field: Field; value: unknown; secret?: SecretInput; error?: string; stored: boolean; connected?: string; login?: Login; onLeave: () => void; onValue: (v: unknown) => void; onSecret: (v?: SecretInput) => void; onError: (m: string) => void }) {
  const { field: f, value, error, onValue } = props, id = `f-${f.key}`;
  if (isSecret(f)) return <Secret field={f} value={props.secret} onChange={props.onSecret} stored={props.stored} connected={props.connected} login={props.login} onLeave={props.onLeave} error={error} />;
  if (f.type === "oauth") {
    if (!props.login) return null; // the fields for an own key are shown instead
    const on = value === true, { login } = props;
    return (
      <fieldset aria-describedby={error ? `${id}-error` : undefined}><legend className="mb-1 font-semibold">{f.label}</legend>
        <div className="flex flex-wrap gap-x-6">{([[true, `Log in with ${login.name}`], [false, "Use my own key"]] as const).map(([v, l]) => <label key={l} className="flex min-h-11 items-center gap-2.5"><input type="radio" name={id} className="size-5 accent-blue" checked={on === v} onChange={() => onValue(v)} />{l}</label>)}</div>
        {on && <div className="mt-2">{login.account ? <p>Connected as <strong>{login.account}</strong>. <a className="link" href="/integrations">Change</a></p> : <LoginLink id={f.integration!} login={login} onLeave={props.onLeave} />}{f.help && <p className="mt-2 text-sm text-soft">{f.help}</p>}</div>}
        {error && <p id={`${id}-error`} className="mt-1.5 font-medium text-bad">{error}</p>}
      </fieldset>
    );
  }
  if (f.type === "checkbox") return <div><label className="flex items-start gap-3 py-1"><input id={id} type="checkbox" className="mt-0.5 size-5 shrink-0 accent-blue" checked={Boolean(value)} onChange={(e) => onValue(e.target.checked)} /><span><span className="font-semibold">{f.label}</span>{f.help && <span className="block text-sm text-soft">{f.help}</span>}</span></label>{error && <p className="text-bad">{error}</p>}</div>;
  if (f.type === "radio" || f.type === "multiselect") {
    const list = Array.isArray(value) ? value as string[] : [];
    return <fieldset aria-describedby={error ? `${id}-error` : undefined}><legend className="mb-1 font-semibold">{f.label}</legend>{f.help && <p className="text-sm text-soft">{f.help}</p>}<div className="flex flex-wrap gap-x-6">{f.options!.map((o) => <label key={o.value} className="flex min-h-11 items-center gap-2.5"><input type={f.type === "radio" ? "radio" : "checkbox"} name={id} className="size-5 accent-blue" checked={f.type === "radio" ? value === o.value : list.includes(o.value)} onChange={(e) => onValue(f.type === "radio" ? o.value : e.target.checked ? [...list, o.value] : list.filter((v) => v !== o.value))} />{o.label}</label>)}</div>{error && <p id={`${id}-error`} className="font-medium text-bad">{error}</p>}</fieldset>;
  }
  if (f.type === "file") {
    const file = value as FileInput | "" | undefined;
    const pick = (input: File | undefined) => {
      if (!input) return onValue("");
      if (input.size > MAX_FILE_BYTES) { props.onError("The file is larger than 1 MB. Use a link instead."); return onValue(""); }
      const reader = new FileReader();
      reader.onload = () => onValue({ name: input.name, data: String(reader.result).split(",")[1] ?? "" });
      reader.onerror = () => props.onError("The file could not be read");
      reader.readAsDataURL(input);
    };
    return <Row id={id} label={f.label} error={error} optional={!f.required} help={file && file.name ? `Selected: ${file.name}. It will be saved in your repository.` : "Up to 1 MB. It will be saved in your repository."}>{(p) => <input {...p} type="file" accept={f.accept} className="input file:mr-3 file:border-0 file:bg-transparent file:font-semibold file:text-blue" onChange={(e) => pick(e.target.files?.[0])} />}</Row>;
  }
  const text = String(value ?? ""), change = (e: { target: { value: string } }) => onValue(e.target.value);
  return <Row id={id} label={f.label} help={f.help} error={error} optional={!f.required}>{(p) =>
    f.type === "textarea" ? <textarea {...p} rows={4} maxLength={f.max_length} placeholder={f.placeholder} className="input" value={text} onChange={change} />
    : f.type === "select" ? <select {...p} className="input" value={text} onChange={change}>{f.default === undefined && <option value="">Choose</option>}{f.options!.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}</select>
    : <input {...p} type={f.type === "text" ? "text" : f.type} min={f.min} max={f.max} step={f.type === "number" ? "any" : undefined} maxLength={f.max_length} placeholder={f.placeholder} className="input" value={text} onChange={change} />}</Row>;
}
