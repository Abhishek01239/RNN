import { requirementsOk } from "./schema";

/** Static checks for submitted code. They never run it, and they help a reviewer rather than replace one. */
export interface Finding { level: "block" | "warn"; file: string; line: number; message: string }

const RULES: [RegExp, Finding["level"], string][] = [
  [/\b(eval|exec|compile|__import__)\s*\(/, "block", "Runs code built at runtime"],
  [/\b(os\.(system|popen|exec\w*|spawn\w*)|subprocess|pty|ctypes)\b/, "block", "Starts other programs"],
  [/\b(pickle|marshal|shelve)\.loads?\b/, "block", "Loads data that can run code"],
  [/\bimportlib\b|\bbuiltins\b|\b__(globals|subclasses|builtins|bases|mro)__\b/, "block", "Reaches Python internals"],
  [/verify\s*=\s*False|_create_unverified_context|CERT_NONE/, "block", "Turns off certificate checks"],
  [/(gh[opsur]_[A-Za-z0-9]{20,}|sk-[\w-]{20,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY)/, "block", "Contains what looks like a real credential"],
  [/\bsocket\b/, "warn", "Opens raw network connections"],
  [/b(64|32|85)decode|bytes\.fromhex|codecs\.decode/, "warn", "Decodes hidden data"],
  [/os\.environ(?!\.get\("GITHUB_)/, "warn", "Reads environment variables directly instead of using runtime.secret()"],
  [/https?:\/\/(?!example\.)[^\s"'<>]+/, "warn", "Contacts a fixed web address"],
  [/\b(open|unlink|rmtree|remove)\s*\(/, "warn", "Reads, writes or deletes files directly"],
  [/\bgetattr\s*\(/, "warn", "Looks up names at runtime"],
];

export function reviewSource(files: Record<string, string>): Finding[] {
  const out: Finding[] = [];
  (files["main.py"] ?? "").split("\n").forEach((text, i) => {
    if (text.length > 1000) out.push({ level: "block", file: "main.py", line: i + 1, message: "A line is over 1,000 characters, which can hide code" });
    if (/[\u202a-\u202e\u2066-\u2069]/.test(text)) out.push({ level: "block", file: "main.py", line: i + 1, message: "Contains invisible characters that reorder text" });
    for (const [rule, level, message] of RULES) if (rule.test(text)) out.push({ level, file: "main.py", line: i + 1, message });
  });
  if (!requirementsOk(files["requirements.txt"] ?? "")) out.push({ level: "block", file: "requirements.txt", line: 1, message: "List exact PyPI versions only, such as requests==2.34.2" });
  if (!/from runtime import[^\n]*\brun\b/.test(files["main.py"] ?? "")) out.push({ level: "warn", file: "main.py", line: 1, message: "Does not use runtime.run(), so errors may show secrets" });
  return out;
}
