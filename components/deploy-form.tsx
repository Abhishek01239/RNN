"use client";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";
import { messageOf, RequestError, saveBlob, send } from "@/lib/client";
import { currentZone, describeCron, minutesPerMonth, scheduleProblem, SCHEDULE_LABELS, toCron, WEEKDAYS, type Schedule, type ScheduleName } from "@/lib/schedule";
import { defaults, isVisible, validateConfig, type SecretInput } from "@/lib/templates/config";
import { isSecret, type Field } from "@/lib/templates/schema";
import { hasServer } from "@/lib/edition";
import { ConfigField, Row } from "./fields";
import { Notice } from "./ui";

export interface DeployFormProps {
  template: { id: string; name: string; schedule: boolean; defaultSchedule: ScheduleName; minutes: number; costNotes: string; local: boolean };
  fields: Field[]; signedIn: boolean; githubReady: boolean; connections: Record<string, string>;
  /** Services with a login on this site. account is null until the user logs in. */
  logins?: Record<string, { name: string; account: string | null }>;
  existing?: { id: string; name: string; values: Record<string, unknown>; secretKeys: string[]; cron: string | null; timezone: string; repo: string | null };
}
type Where = "github" | "docker";
const never = () => () => {};

export function DeployForm({ template: t, fields, signedIn, githubReady, connections, logins = {}, existing }: DeployFormProps) {
  const router = useRouter(), path = usePathname(), github = connections.github;
  const zone = useSyncExternalStore(never, () => currentZone(Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC"), () => "UTC");
  const start = useMemo(() => {
    // Logging in is easier than making a key, so it is chosen first wherever it is possible
    if (!existing) return { ...defaults(fields), ...Object.fromEntries(fields.filter((f) => f.type === "oauth").map((f) => [f.key, Boolean(logins[f.integration!])])) };
    const file = (f: Field) => { const v = existing.values[f.key]; return f.type === "file" && v ? { name: String(v).replace(/^files\//, "") } : v; };
    // A login that a newer version added is also chosen first
    return { ...defaults(fields), ...Object.fromEntries(fields.filter((f) => f.type === "oauth").map((f) => [f.key, Boolean(logins[f.integration!])])), ...Object.fromEntries(fields.filter((f) => f.key in existing.values).map((f) => [f.key, file(f)])) };
  }, [existing, fields, logins]);
  const [picked, setValues] = useState<Record<string, unknown>>(start), [secrets, setSecrets] = useState<Record<string, SecretInput>>(() => (existing ? {} : Object.fromEntries(fields.filter((f) => isSecret(f) && logins[f.integration ?? ""]?.account).map((f) => [f.key, { saved: true as const }]))));
  const [name, setName] = useState(existing?.name ?? t.name), [where, setWhere] = useState<Where>("github");
  const [schedule, setSchedule] = useState<Omit<Schedule, "timezone"> & { timezone?: string }>(existing ? (existing.cron ? { every: "custom", cron: existing.cron, timezone: existing.timezone } : { every: "manual", timezone: existing.timezone }) : { every: t.schedule ? t.defaultSchedule : "manual", time: "09:20", weekday: 1 });
  const [repos, setRepos] = useState<{ name: string; private: boolean }[] | null>(null), [repoError, setRepoError] = useState("");
  const chosen = useRef(false); // the list may load after the user has already picked
  const [mode, setMode] = useState<"create" | "existing">("create"), [repo, setRepo] = useState(""), [newRepo, setNewRepo] = useState("my-automations"), [isPrivate, setPrivate] = useState(true);
  const [runNow, setRunNow] = useState(!existing), [errors, setErrors] = useState<Record<string, string>>({}), [problem, setProblem] = useState(""), [busy, setBusy] = useState(false);
  // Without the GitHub keys we cannot deploy, but people can still add the files to their repository themselves.
  const manual = where === "github" && !githubReady && !existing, download = where === "docker" || manual;
  // A login works only for runs on GitHub that we deploy ourselves
  const values = useMemo(() => ({ ...picked, ...Object.fromEntries(fields.filter((f) => f.type === "oauth" && (download || !logins[f.integration!])).map((f) => [f.key, false])) }), [picked, download, fields, logins]);
  const [ready, setReady] = useState<string[] | null>(null);
  const draft = `draft:${existing ? path : t.id}`;

  // Connecting an account leaves this page. Settings (never secrets or files) are kept in this tab meanwhile.
  useEffect(() => {
    try { const saved = JSON.parse(sessionStorage.getItem(draft) ?? "null"); if (saved) { setValues((v) => ({ ...v, ...saved.values })); setName(saved.name); setSchedule(saved.schedule); } sessionStorage.removeItem(draft); } catch { /* storage can be off */ }
  }, [draft]);
  const keepDraft = () => { try { sessionStorage.setItem(draft, JSON.stringify({ name, schedule, values: Object.fromEntries(fields.filter((f) => !isSecret(f) && f.type !== "file").map((f) => [f.key, values[f.key]])) })); } catch { /* storage can be off */ } };

  // The edition without a server can reload when it is updated, so it always keeps the draft in this tab
  useEffect(() => { if (!hasServer) keepDraft(); });

  useEffect(() => {
    if (!github || existing) return;
    send<{ repos: { name: string; private: boolean }[] }>("GET", "/api/github/repos").then((r) => {
      setRepos(r.repos);
      const mine = r.repos.find((x) => x.name === `${github}/my-automations`);
      if (mine) { if (!chosen.current) setMode("existing"); setRepo((r) => r || mine.name); }
    }, (e) => setRepoError(messageOf(e)));
  }, [github, existing]);

  const full: Schedule = { ...schedule, timezone: schedule.timezone ?? zone };
  const cron = toCron(full), minutes = minutesPerMonth(cron, t.minutes);
  const set = (key: string, value: unknown) => { setValues((v) => ({ ...v, [key]: value })); setErrors(({ [key]: _, ...rest }) => rest); };
  const input = () => ({ values: Object.fromEntries(fields.filter((f) => !isSecret(f) && isVisible(f, fields, values)).map((f) => [f.key, values[f.key]])),
    secrets: Object.fromEntries(Object.entries(secrets).filter(([k]) => { const f = fields.find((x) => x.key === k); return f && isVisible(f, fields, values); })) });

  async function submit(event: React.FormEvent) {
    event.preventDefault();
    setProblem("");
    const config = input(), keys = fields.filter(isSecret).map((f) => f.key);
    const found = validateConfig(fields, config, { existingSecrets: download ? keys : existing?.secretKeys, existingFiles: existing?.values, connected: Object.keys(connections), logins: Object.keys(logins).filter((id) => logins[id]!.account) }).errors;
    const late = scheduleProblem(full);
    if (late) found.schedule = late;
    if (!name.trim()) found.name = "Enter a name";
    if (!download && !existing && mode === "existing" && !repo) found.repo = "Choose a repository";
    if (!download && !existing && mode === "create" && !/^[A-Za-z0-9._-]{1,100}$/.test(newRepo)) found.repo = "Use letters, numbers, dots and hyphens";
    setErrors(found);
    if (Object.keys(found).length) return focusFirst(found);
    setBusy(true);
    try {
      if (download) {
        await saveBlob(await send<Blob>("POST", `/api/templates/${t.id}/bundle`, { config: { values: config.values, secrets: {} }, schedule: full, target: where, name: name.trim() }), `${t.id}-${where}.zip`);
        setReady(fields.filter((f) => isSecret(f) && isVisible(f, fields, values)).map((f) => (manual ? `AUTO_${f.key.toUpperCase()}` : `SECRET_${f.key.toUpperCase()}`)));
        return;
      }
      const body = { name: name.trim(), config, schedule: full, runNow };
      const { id } = existing ? await send<{ id: string }>("PATCH", `/api/automations/${existing.id}`, body)
        : await send<{ id: string }>("POST", "/api/automations", { ...body, template: t.id, repo: mode === "create" ? { mode, name: newRepo, private: isPrivate } : { mode, repo } });
      setSecrets({});
      router.push(`/dashboard/automations/${id}`);
    } catch (e) {
      setProblem(messageOf(e));
      if (e instanceof RequestError) { setErrors(e.fields); focusFirst(e.fields); }
    } finally { setBusy(false); }
  }
  const focusFirst = (found: Record<string, string>) => setTimeout(() => {
    const el = Object.keys(found).map((k) => document.getElementById(`f-${k}`)).filter(Boolean).sort((a, b) => a!.getBoundingClientRect().top - b!.getBoundingClientRect().top)[0];
    el?.scrollIntoView({ block: "center" }); el?.focus({ preventScroll: true });
  });

  const canDeploy = download || (signedIn && github);
  return (
    <form onSubmit={submit} noValidate className="max-w-2xl space-y-12">
      {!existing && (
        <fieldset><legend className="mb-3 text-xl font-bold">Where it runs</legend>
          <div className="grid gap-3 sm:grid-cols-2">
            {([["github", "GitHub Actions", githubReady ? "We deploy it to your repository and show its status here." : "Download the files, then add them to your repository."], ["docker", "Your own server", "Download a Docker folder. No account needed."]] as const).map(([v, title, text]) => (
              <label key={v} className={`panel flex gap-3 p-4 ${where === v ? "border-blue ring-1 ring-blue" : ""}`}><input type="radio" name="where" className="mt-1 size-5 shrink-0 accent-blue" checked={where === v} onChange={() => setWhere(v)} /><span><span className="block font-bold">{title}</span><span className="text-soft">{text}</span></span></label>))}
          </div>
          {t.local && <p className="mt-3 text-soft">To run it on this computer, <a className="link" href={`/api/templates/${t.id}/download`}>download the source</a>. A connected desktop agent is coming soon.</p>}
          {where === "github" && githubReady && !github && <div className="mt-4"><Notice tone="blue" title={signedIn ? "Connect GitHub to deploy" : "Log in to deploy"}>
            {signedIn
              ? <><p>We ask for access to repositories and workflows, and use it only for the repository you choose.</p><a href={`/api/github/connect?next=${encodeURIComponent(`/automations/${t.id}/deploy`)}`} onClick={keepDraft} className="btn btn-main mt-3">Connect GitHub</a></>
              : <Link href={`/login?next=${encodeURIComponent(`/automations/${t.id}/deploy`)}`} onClick={keepDraft} className="btn btn-main mt-2">Log in</Link>}
          </Notice></div>}
        </fieldset>)}

      <section className="space-y-6"><h2 className="text-xl">Settings</h2>
        {where === "github" && <Row id="f-name" label="Name" error={errors.name}>{(p) => <input {...p} className="input" maxLength={80} value={name} onChange={(e) => setName(e.target.value)} />}</Row>}
        {fields.filter((f) => isVisible(f, fields, values)).map((f) => download && isSecret(f)
          ? <div key={f.key}><p className="font-semibold">{f.label}</p><p className="text-soft">{manual ? "You add this in your repository's secrets on GitHub." : "You add this on your server, in the .env file."} It is never sent to us.</p></div>
          : <ConfigField key={f.key} field={f} value={values[f.key]} secret={secrets[f.key]} error={errors[f.key]} stored={existing?.secretKeys.includes(f.key) ?? false} connected={connections[f.integration ?? ""]} login={logins[f.integration ?? ""]} onLeave={keepDraft} onValue={(v) => set(f.key, v)}
              onSecret={(v) => { setSecrets(({ [f.key]: _, ...rest }) => (v ? { ...rest, [f.key]: v } : rest)); setErrors(({ [f.key]: _, ...rest }) => rest); }} onError={(m) => setErrors((e) => ({ ...e, [f.key]: m }))} />)}
        {t.costNotes && <Notice tone="warn">{t.costNotes}</Notice>}
      </section>

      <section className="space-y-5"><h2 className="text-xl">Schedule</h2>
        {!t.schedule ? <p className="text-soft">This automation runs only when you start it.</p> : <>
          <Row id="f-schedule" label="How often" error={errors.schedule}>{(p) => <select {...p} className="input" value={schedule.every} onChange={(e) => { const every = e.target.value as ScheduleName; setSchedule((s) => ({ ...s, every, cron: every === "custom" ? s.cron ?? cron ?? "20 9 * * *" : undefined, time: s.time ?? "09:20", weekday: s.weekday ?? 1 })); }}>{Object.entries(SCHEDULE_LABELS).map(([v, l]) => <option key={v} value={v}>{l}</option>)}</select>}</Row>
          {schedule.every !== "manual" && <div className="grid gap-5 sm:grid-cols-2">
            {schedule.every === "weekly" && <Row id="f-weekday" label="Day">{(p) => <select {...p} className="input" value={schedule.weekday ?? 1} onChange={(e) => setSchedule((s) => ({ ...s, weekday: Number(e.target.value) }))}>{WEEKDAYS.map((d, i) => <option key={d} value={i}>{d}</option>)}</select>}</Row>}
            {(schedule.every === "daily" || schedule.every === "weekly") && <Row id="f-time" label="Time">{(p) => <input {...p} type="time" className="input" value={schedule.time ?? "09:20"} onChange={(e) => setSchedule((s) => ({ ...s, time: e.target.value }))} />}</Row>}
            {schedule.every === "custom" && <Row id="f-cron" label="Cron schedule" help="Minute, hour, day, month, weekday">{(p) => <input {...p} className="input font-mono" value={schedule.cron ?? ""} onChange={(e) => setSchedule((s) => ({ ...s, cron: e.target.value }))} />}</Row>}
            <Row id="f-zone" label="Time zone">{(p) => <><input {...p} list="zones" className="input" value={full.timezone} onChange={(e) => setSchedule((s) => ({ ...s, timezone: e.target.value }))} /><datalist id="zones">{["UTC", ...Intl.supportedValuesOf("timeZone").map(currentZone)].map((z) => <option key={z} value={z} />)}</datalist></>}</Row>
          </div>}
          {cron && !scheduleProblem(full) && <p>Runs: <strong>{describeCron(cron, full.timezone)}</strong></p>}
          {where === "github" && minutes > 0 && <p className="text-soft">Uses about {minutes.toLocaleString("en")} GitHub Actions minutes per month. Free GitHub accounts include 2,000 for private repositories. GitHub can start runs late, sometimes by hours. Times on the full hour are the busiest.</p>}
          {where === "github" && minutes > 2000 && isPrivate && <Notice tone="warn">This schedule is likely to use more than the free 2,000 minutes. GitHub stops running private workflows at the limit unless you allow paid use.</Notice>}
        </>}
      </section>

      {where === "github" && github && !existing && (
        <section className="space-y-5"><h2 className="text-xl">Repository</h2>
          <p className="text-soft">Connected as {github}. Files go into their own folder, so nothing else in the repository changes.</p>
          <fieldset className="flex flex-wrap gap-x-6"><legend className="sr-only">Repository type</legend>{([["create", "Create a repository"], ["existing", "Use an existing one"]] as const).map(([v, l]) => <label key={v} className="flex min-h-11 items-center gap-2.5"><input type="radio" name="repo-mode" className="size-5 accent-blue" checked={mode === v} onChange={() => { chosen.current = true; setMode(v); }} onClick={() => { chosen.current = true; }} />{l}</label>)}</fieldset>
          {mode === "create" ? <>
            <Row id="f-repo" label="Repository name" error={errors.repo}>{(p) => <input {...p} className="input" value={newRepo} onChange={(e) => setNewRepo(e.target.value)} />}</Row>
            <label className="flex items-start gap-3"><input type="checkbox" className="mt-0.5 size-5 accent-blue" checked={isPrivate} onChange={(e) => setPrivate(e.target.checked)} /><span><span className="font-semibold">Private</span><span className="block text-sm text-soft">Your settings and saved files are visible to anyone if the repository is public.</span></span></label>
          </> : <>
            <Row id="f-repo" label="Repository" error={errors.repo ?? repoError}>{(p) => <select {...p} className="input" value={repo} disabled={!repos} onChange={(e) => setRepo(e.target.value)}><option value="">{repos ? "Choose a repository" : repoError ? "Not available" : "Loading your repositories"}</option>{repos?.map((r) => <option key={r.name} value={r.name}>{r.name}{r.private ? "" : " (public)"}</option>)}</select>}</Row>
            {repos?.some((r) => r.name === repo && !r.private) && <Notice tone="warn">This repository is public. Anyone can see your settings, uploaded files, logs and saved results. Secrets stay hidden.</Notice>}
          </>}
        </section>)}

      <section className="space-y-4 border-t border-rule pt-6">
        {!download && <label className="flex items-center gap-3"><input type="checkbox" className="size-5 accent-blue" checked={runNow} onChange={(e) => setRunNow(e.target.checked)} />Run it once when the deployment is ready</label>}
        {problem && <Notice tone="bad">{problem}</Notice>}
        {!problem && Object.keys(errors).length > 0 && <Notice tone="bad">Check the highlighted settings.</Notice>}
        <button className="btn btn-main min-h-12 px-6" disabled={busy || !canDeploy}>{busy ? (download ? "Preparing the download" : "Starting") : where === "docker" ? "Download Docker folder" : manual ? "Download GitHub folder" : existing ? "Save and redeploy" : "Deploy"}</button>
        {ready && <Notice tone="ok" title="Your folder is ready"><p>{manual ? "Upload its two folders to a private GitHub repository. " : "Copy it to your server. "}{ready.length > 0 && `Then add ${manual ? "these repository secrets" : "these values to .env"}: ${ready.join(", ")}.`}</p><Link href={manual ? "/docs/github-by-hand" : "/docs/vps"} className="link">Follow the guide</Link></Notice>}
        {where === "docker" && <p className="text-soft">Then follow INSTALL.md in the folder, or read <Link href="/docs/vps" className="link">Deploying to a VPS</Link>.</p>}
      </section>
    </form>
  );
}
