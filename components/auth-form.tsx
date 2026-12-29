"use client";
import Link from "next/link";
import { useState } from "react";
import { messageOf, RequestError, send } from "@/lib/client";
import { Row } from "./fields";
import { Notice } from "./ui";

type Mode = "login" | "signup" | "forgot" | "password";
const text = { login: "Log in", signup: "Create account", forgot: "Send reset link", password: "Change password" };

export function AuthForm({ mode, next = "/dashboard" }: { mode: Mode; next?: string }) {
  const [errors, setErrors] = useState<Record<string, string>>({}), [problem, setProblem] = useState(""), [done, setDone] = useState(""), [busy, setBusy] = useState(false);
  const submit = async (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    const form = e.currentTarget;
    setBusy(true); setErrors({}); setProblem("");
    try {
      const r = await send<{ confirm?: boolean }>("POST", "/api/auth", { action: mode, ...Object.fromEntries(new FormData(form)) });
      if (mode === "forgot") setDone("If this address has an account, a reset link is on its way.");
      else if (mode === "password") { setDone("Your password is changed."); form.reset(); }
      else if (r.confirm) setDone("Check your inbox. Open the link in our email to finish.");
      else location.href = next; // a full load, so every page sees the new session
    } catch (x) { setProblem(messageOf(x)); if (x instanceof RequestError) setErrors(x.fields); } finally { setBusy(false); }
  };
  if (done && mode !== "password") return <Notice tone="ok">{done}</Notice>;
  return (
    <form onSubmit={submit} noValidate className="space-y-5">
      {mode === "signup" && <Row id="name" label="Name" error={errors.name}>{(p) => <input {...p} name="name" autoComplete="name" className="input" />}</Row>}
      {mode !== "password" && <Row id="email" label="Email" error={errors.email}>{(p) => <input {...p} name="email" type="email" autoComplete="email" className="input" />}</Row>}
      {mode !== "forgot" && <Row id="password" label={mode === "password" ? "New password" : "Password"} help={mode === "login" ? undefined : "At least 10 characters"} error={errors.password}>{(p) => <input {...p} name="password" type="password" autoComplete={mode === "login" ? "current-password" : "new-password"} className="input" />}</Row>}
      {problem && !Object.keys(errors).length && <Notice tone="bad">{problem}</Notice>}{done && <Notice tone="ok">{done}</Notice>}
      <button disabled={busy} className={`btn btn-main ${mode === "password" ? "" : "w-full"}`}>{busy ? "One moment" : text[mode]}</button>
      {mode === "login" && <div className="flex justify-between"><Link href="/forgot" className="link">Forgot password?</Link><Link href={`/signup?next=${encodeURIComponent(next)}`} className="link">Create account</Link></div>}
      {mode === "signup" && <p className="text-soft">Have an account? <Link href={`/login?next=${encodeURIComponent(next)}`} className="link">Log in</Link></p>}
    </form>
  );
}
