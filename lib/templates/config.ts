import { isSecret, type Field } from "./schema";

/** Checks settings against a template's fields. Used by the form and, as the real gate, by the server. */
export type Value = string | number | boolean | string[];
export interface FileInput { name: string; data?: string }
/** A new value, the user's saved connection, or the value already stored in their repository. */
export type SecretInput = { value: string } | { saved: true } | { keep: true };
export interface ConfigInput { values: Record<string, unknown>; secrets: Record<string, SecretInput> }
export interface ConfigResult { values: Record<string, Value>; secrets: Record<string, SecretInput>; files: Record<string, FileInput>; logins: string[]; errors: Record<string, string> }

export const MAX_FILE_BYTES = 1_000_000;

export function isVisible(field: Field, fields: Field[], values: Record<string, unknown>): boolean {
  if (!field.show_if) return true;
  const parent = fields.find((f) => f.key === field.show_if!.key);
  if (!parent || !isVisible(parent, fields, values)) return false;
  const value = values[parent.key] ?? parent.default ?? (parent.type === "checkbox" || parent.type === "oauth" ? false : undefined);
  return field.show_if.equals.some((v) => v === value);
}

export function defaults(fields: Field[]): Record<string, unknown> {
  return Object.fromEntries(fields.filter((f) => !isSecret(f))
    .map((f) => [f.key, f.default ?? (f.type === "checkbox" || f.type === "oauth" ? false : f.type === "multiselect" ? [] : "")]));
}

export const safeFileName = (name: string) =>
  name.split(/[\\/]/).pop()!.normalize("NFKC").replace(/[^\p{L}\p{N}._-]+/gu, "-").replace(/^[.-]+/, "").slice(-80) || "file";

export function validateConfig(fields: Field[], input: ConfigInput, context: {
  existingSecrets?: string[]; existingFiles?: Record<string, unknown>; connected?: string[]; logins?: string[];
} = {}): ConfigResult {
  const out: ConfigResult = { values: {}, secrets: {}, files: {}, logins: [], errors: {} };
  const known = new Set(fields.map((f) => f.key));
  for (const key of [...Object.keys(input.values), ...Object.keys(input.secrets)]) {
    if (!known.has(key)) out.errors[key] = "This setting does not exist in this automation";
  }
  for (const f of fields) {
    if (!isVisible(f, fields, input.values)) continue;
    const fail = (message: string) => { out.errors[f.key] = message; };
    if (f.type === "oauth") {
      // On: use the account the user logged in to. Off: the fields for their own key are shown instead.
      const on = input.values[f.key] === true;
      if (on ? !context.logins?.includes(f.integration!) : f.required) fail("Connect this account first");
      out.values[f.key] = on;
      if (on) out.logins.push(f.integration!);
      continue;
    }
    if (isSecret(f)) {
      if (f.key in input.values) { fail("Secrets must be sent separately"); continue; }
      const s = input.secrets[f.key];
      if (s && "saved" in s) {
        if (context.connected?.includes(f.integration ?? "")) out.secrets[f.key] = { saved: true };
        else fail("This account is not connected yet");
      } else if (s && "value" in s && s.value.trim()) {
        if (s.value.length > 20_000) fail("This value is too long");
        else out.secrets[f.key] = { value: s.value.trim() };
      } else if (context.existingSecrets?.includes(f.key)) out.secrets[f.key] = { keep: true };
      else if (f.required) fail("Enter a value");
      continue;
    }
    const raw = input.values[f.key];
    if (f.type === "file") {
      if (raw && typeof raw === "object" && "name" in raw) {
        const file = raw as FileInput;
        const size = Math.floor(((file.data?.length ?? 0) * 3) / 4);
        const types = f.accept?.split(",").filter((t) => t.startsWith(".")) ?? [];
        if (file.data === undefined) {
          if (context.existingFiles?.[f.key] === `files/${file.name}`) { out.values[f.key] = `files/${file.name}`; out.files[f.key] = { name: file.name }; }
          else fail("Choose the file again");
        } else if (!/^[A-Za-z0-9+/]*={0,2}$/.test(file.data)) fail("The file could not be read");
        else if (size > MAX_FILE_BYTES) fail("The file is larger than 1 MB. Use a link instead.");
        else if (types.length && !types.some((t) => file.name.toLowerCase().endsWith(t))) fail(`Choose a file of type ${types.join(", ")}`);
        else { const name = safeFileName(file.name); out.values[f.key] = `files/${name}`; out.files[f.key] = { name, data: file.data }; }
      } else if (f.required) fail("Choose a file");
      else out.values[f.key] = "";
      continue;
    }
    if (f.type === "checkbox") {
      if (raw !== undefined && typeof raw !== "boolean") fail("Choose on or off");
      else if (f.required && !raw) fail("Tick this box to continue");
      else out.values[f.key] = Boolean(raw ?? f.default ?? false);
      continue;
    }
    if (f.type === "multiselect") {
      const list = Array.isArray(raw) ? raw : [];
      if (!list.every((v) => f.options!.some((o) => o.value === v))) fail("Choose from the list");
      else if (f.required && !list.length) fail("Choose at least one");
      else out.values[f.key] = [...new Set(list)] as string[];
      continue;
    }
    if (raw !== undefined && raw !== null && !["string", "number"].includes(typeof raw)) { fail("Enter text"); continue; }
    const text = String(raw ?? "").replace(/\r\n/g, "\n").trim();
    if (!text) {
      if (f.required) fail(f.options ? "Choose one" : "Enter a value");
      else out.values[f.key] = "";
      continue;
    }
    if (f.type === "number") {
      const n = Number(text);
      if (!Number.isFinite(n)) fail("Enter a number");
      else if (f.min !== undefined && n < f.min) fail(`Enter ${f.min} or more`);
      else if (f.max !== undefined && n > f.max) fail(`Enter ${f.max} or less`);
      else out.values[f.key] = n;
      continue;
    }
    if (text.length > (f.max_length ?? (f.type === "textarea" ? 20_000 : 2000))) fail(`Use at most ${f.max_length ?? 2000} characters`);
    else if (f.options && !f.options.some((o) => o.value === text)) fail("Choose from the list");
    else if (f.type !== "textarea" && text.includes("\n")) fail("Use one line");
    else if (f.type === "email" && !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(text)) fail("Enter an email address such as name@example.com");
    else if (f.type === "date" && Number.isNaN(Date.parse(text))) fail("Choose a date");
    else if (f.type === "time" && !/^([01]\d|2[0-3]):[0-5]\d$/.test(text)) fail("Choose a time");
    else if (f.pattern && !new RegExp(f.pattern, "u").test(text)) fail(f.pattern_help ?? "Check the format");
    else out.values[f.key] = text;
  }
  return out;
}
