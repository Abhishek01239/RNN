/**
 * A stand-in for GitHub with a small in-memory git. It is strict where GitHub is strict (PKCE, sealed secrets, fast-forward pushes),
 * and a dispatched workflow really runs: secrets are decrypted and the committed main.py is started with Python.
 */
import { spawn } from "node:child_process";
import { createHash, createSign, generateKeyPairSync, randomBytes } from "node:crypto";
import { mkdirSync, mkdtempSync, readFileSync, existsSync, writeFileSync } from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import sodium from "libsodium-wrappers";
import { parse } from "yaml";

const sha = (s) => createHash("sha1").update(s).digest("hex");

export async function startGitHub({ port = 0, env = {} } = {}) {
  await sodium.ready;
  const gh = { repos: new Map(), tokens: new Map(), codes: new Map(), refresh: new Set(), expires: 0, calls: [], fail: new Map(), revoked: [], user: "octo-user", scopes: "repo,workflow" };
  const blobs = new Map(), trees = new Map(), commits = new Map();
  let ids = 100;
  const signer = generateKeyPairSync("rsa", { modulusLength: 2048 }), jwk = { ...signer.publicKey.export({ format: "jwk" }), kid: "run-key", alg: "RS256", use: "sig" };
  /** What GitHub signs for a workflow run. A test can change claims, the header or the key to try to cheat. */
  gh.identity = (claims = {}, header = {}, key = signer.privateKey) => {
    const part = (o) => Buffer.from(JSON.stringify(o)).toString("base64url"), now = Math.floor(Date.now() / 1000);
    const text = `${part({ typ: "JWT", alg: "RS256", kid: "run-key", ...header })}.${part({ iss: gh.url, iat: now, nbf: now - 5, exp: now + 300, run_id: "1", ...claims })}`;
    return `${text}.${createSign("RSA-SHA256").update(text).sign(key, "base64url")}`;
  };
  gh.strangerKey = generateKeyPairSync("rsa", { modulusLength: 2048 }).privateKey;
  gh.claims = (repo, wf) => ({ repository: repo, repository_id: String(gh.repos.get(repo).id), workflow_ref: `${repo}/${wf}@refs/heads/main` });
  const putTree = (files) => { const id = sha(JSON.stringify(Object.entries(files).sort())); trees.set(id, files); return id; };
  const putBlob = (buf) => { const id = sha(buf); blobs.set(id, buf); return id; };
  const commitTo = (r, files) => { const c = { sha: sha(randomBytes(8)), tree: putTree(files), parent: r.head }; commits.set(c.sha, c); r.head = c.sha; register(r); };
  const filesOf = (r) => trees.get(commits.get(r.head).tree);
  gh.read = (repo, file) => { const f = filesOf(gh.repos.get(repo)); return f[file] && blobs.get(f[file]).toString(); };
  gh.list = (repo) => Object.keys(filesOf(gh.repos.get(repo)));
  gh.push = (repo, file, text) => { const r = gh.repos.get(repo); commitTo(r, { ...filesOf(r), [file]: putBlob(Buffer.from(text)) }); };
  gh.secrets = (repo) => { const r = gh.repos.get(repo); return Object.fromEntries([...r.secrets].map(([k, v]) => [k, open(r, v)])); };
  const open = (r, v) => sodium.to_string(sodium.crypto_box_seal_open(sodium.from_base64(v, sodium.base64_variants.ORIGINAL), r.keys.publicKey, r.keys.privateKey));
  gh.addRepo = (full_name, extra = {}) => {
    const r = { id: ids++, full_name, private: true, archived: false, default_branch: "main", permissions: { push: true }, secrets: new Map(), workflows: new Map(), runs: [], keys: sodium.crypto_box_keypair(), ...extra };
    gh.repos.set(full_name, r);
    if (!extra.empty) commitTo(r, { "README.md": putBlob(Buffer.from("# Hi")) });
    return r;
  };
  const register = (r) => {
    const files = filesOf(r);
    for (const f of Object.keys(files).filter((f) => f.startsWith(".github/workflows/"))) if (!r.workflows.has(f)) {
      const doc = parse(blobs.get(files[f]).toString());
      if (!doc?.on || !doc?.jobs) continue;
      r.workflows.set(f, { id: ids++, path: f, state: "active", hidden: 1 }); // GitHub needs a moment to register
    }
    for (const f of r.workflows.keys()) if (!files[f]) r.workflows.delete(f);
  };
  function start(r, wf) {
    const run = { id: ids++, wf: wf.id, run_attempt: 1, event: "workflow_dispatch", status: "queued", conclusion: null, run_started_at: new Date().toISOString(), created_at: new Date().toISOString(), updated_at: new Date().toISOString(), html_url: `https://github.com/${r.full_name}/actions/runs/${ids}` };
    r.runs.unshift(run);
    execute(r, wf, run);
  }
  function execute(r, wf, run) {
    Object.assign(run, { status: "in_progress", conclusion: null });
    const files = filesOf(r), doc = parse(blobs.get(files[wf.path]).toString()), job = doc.jobs.run;
    const tmp = mkdtempSync(path.join(os.tmpdir(), "run-"));
    for (const [f, b] of Object.entries(files)) { mkdirSync(path.dirname(path.join(tmp, f)), { recursive: true }); writeFileSync(path.join(tmp, f), blobs.get(b)); }
    const dir = job.defaults.run["working-directory"], step = job.steps.find((s) => s.name === "Run");
    const secrets = Object.fromEntries(Object.entries(step.env ?? {}).map(([k, v]) => [k, /secrets\./.test(v) ? open(r, r.secrets.get(/secrets\.(\w+)/.exec(v)[1])) : v]));
    if (doc.permissions["id-token"] === "write") Object.assign(secrets, { ACTIONS_ID_TOKEN_REQUEST_URL: `${gh.url}/identity?workflow=${encodeURIComponent(`${r.full_name}|${wf.path}`)}`, ACTIONS_ID_TOKEN_REQUEST_TOKEN: "run-proof" });
    const child = spawn("python3", ["main.py"], { cwd: path.join(tmp, dir), env: { PATH: process.env.PATH, HOME: process.env.HOME, GITHUB_ACTIONS: "true", ...env, ...secrets } });
    let out = "";
    child.stdout.on("data", (d) => (out += d)); child.stderr.on("data", (d) => (out += d));
    child.on("close", (code) => {
      const state = path.join(tmp, dir, "state.json");
      if (doc.permissions.contents === "write" && existsSync(state)) commitTo(r, { ...filesOf(r), [`${dir}/state.json`]: putBlob(readFileSync(state)) });
      const stamp = new Date().toISOString();
      run.log = out.split("\n").map((l) => `${stamp} ${l.replace(/^::error::/, "##[error]")}`).join("\n");
      Object.assign(run, { status: "completed", conclusion: code === 0 ? "success" : "failure", updated_at: stamp });
    });
  }

  function api(req, p, q, data) {
    const token = /^Bearer (.+)$/.exec(req.headers.authorization ?? "")?.[1];
    if (req.method === "DELETE" && p.startsWith("/applications/")) { gh.revoked.push(data.access_token); gh.tokens.delete(data.access_token); return [204]; }
    if (!gh.tokens.has(token)) return [401, { message: "Bad credentials" }];
    if (p === "/user") return [200, { login: gh.user }];
    if (p === "/user/repos" && req.method === "GET") return [200, q.get("page") === "1" ? [...gh.repos.values()].map(({ full_name, private: priv, archived, permissions }) => ({ full_name, private: priv, archived, permissions })) : []];
    if (p === "/user/repos") {
      if (gh.repos.has(`${gh.user}/${data.name}`)) return [422, { message: "Repository creation failed.", errors: [{ message: "name already exists on this account" }] }];
      const r = gh.addRepo(`${gh.user}/${data.name}`, { private: data.private });
      return [201, view(r)];
    }
    const m = /^\/repos\/([^/]+\/[^/]+)(\/.*)?$/.exec(p), r = m && gh.repos.get(m[1]), s = m?.[2] ?? "";
    if (!r) return [404, { message: "Not Found" }];
    if (!s) return [200, view(r)];
    let x;
    if (s === "/actions/secrets/public-key") return [200, { key_id: "k1", key: sodium.to_base64(r.keys.publicKey, sodium.base64_variants.ORIGINAL) }];
    if ((x = /^\/actions\/secrets\/(\w+)$/.exec(s))) {
      if (req.method === "DELETE") return r.secrets.delete(x[1]) ? [204] : [404, { message: "Not Found" }];
      if (x[1].startsWith("GITHUB_") || /^\d/.test(x[1])) return [422, { message: "bad secret name" }];
      open(r, data.encrypted_value); r.secrets.set(x[1], data.encrypted_value); return [201, {}];
    }
    if (s === "/git/blobs") return [201, { sha: putBlob(Buffer.from(data.content, "base64")) }];
    if (s === "/git/ref/heads/main") return r.head ? [200, { object: { sha: r.head } }] : [409, { message: "Git Repository is empty." }];
    if ((x = /^\/git\/commits\/(\w+)$/.exec(s))) return [200, { tree: { sha: commits.get(x[1]).tree } }];
    if ((x = /^\/git\/trees\/(\w+)$/.exec(s))) return [200, { truncated: false, tree: Object.entries(trees.get(x[1])).map(([path, sha]) => ({ path, mode: "100644", type: "blob", sha })) }];
    if (s === "/git/trees") {
      const files = { ...trees.get(data.base_tree) };
      for (const t of data.tree) { if (t.sha === null) { if (!files[t.path]) return [422, { message: "missing path" }]; delete files[t.path]; } else files[t.path] = t.sha ?? putBlob(Buffer.from(t.content)); }
      return [201, { sha: putTree(files) }];
    }
    if (s === "/git/commits") { const c = { sha: sha(randomBytes(8)), tree: data.tree, parent: data.parents[0] }; commits.set(c.sha, c); return [201, { sha: c.sha }]; }
    if (s === "/git/refs/heads/main") { if (r.protected) return [422, { message: "Protected branch update failed" }]; if (commits.get(data.sha).parent !== r.head) return [422, { message: "Update is not a fast forward" }]; r.head = data.sha; register(r); return [200, {}]; }
    if ((x = /^\/actions\/workflows\/([^/]+)(?:\/(\w+))?$/.exec(s))) {
      const w = [...r.workflows.values()].find((w) => String(w.id) === x[1] || w.path.endsWith(`/${x[1]}`));
      if (!w || w.hidden-- > 0) return [404, { message: "Not Found" }];
      if (!x[2]) return [200, { id: w.id, path: w.path, state: w.state }];
      if (x[2] === "runs") return [200, { workflow_runs: r.runs.filter((u) => u.wf === w.id).map(({ log, ...u }) => u) }];
      if (x[2] === "disable") { w.state = "disabled_manually"; return [204]; }
      if (x[2] === "enable") { w.state = "active"; return [204]; }
      if (x[2] === "dispatches") { if (w.state !== "active") return [422, { message: "workflow is disabled" }]; start(r, w); return [204]; }
    }
    if ((x = /^\/actions\/runs\/(\d+)\/(\w+)$/.exec(s))) {
      const run = r.runs.find((u) => String(u.id) === x[1]);
      if (!run) return [404, { message: "Not Found" }];
      if (x[2] === "jobs") return [200, { jobs: [{ id: run.id, html_url: run.html_url, steps: [{ name: "Run", conclusion: run.conclusion }] }] }];
      if (x[2] === "rerun") { run.run_attempt++; run.run_started_at = new Date().toISOString(); execute(r, [...r.workflows.values()].find((w) => w.id === run.wf), run); return [201, {}]; }
      if (x[2] === "cancel") return [run.status === "completed" ? 409 : 202, { message: "Cannot cancel a completed run" }];
    }
    if ((x = /^\/actions\/jobs\/(\d+)\/logs$/.exec(s))) { const run = r.runs.find((u) => String(u.id) === x[1]); return run?.log ? [200, run.log] : [404, { message: "Not Found" }]; }
    return [404, { message: `not in the stand-in: ${s}` }];
  }
  const view = (r) => ({ id: r.id, full_name: r.full_name, private: r.private, archived: r.archived, default_branch: r.default_branch, permissions: r.permissions });

  const server = http.createServer(async (req, res) => {
    let text = ""; for await (const part of req) text += part;
    const url = new URL(req.url, "http://x"), q = url.searchParams, data = text ? JSON.parse(text) : null;
    gh.calls.push({ method: req.method, path: url.pathname });
    if (url.pathname === "/login/oauth/authorize") {
      const code = randomBytes(8).toString("hex");
      gh.codes.set(code, { challenge: q.get("code_challenge"), scope: q.get("scope") });
      const back = new URL(q.get("redirect_uri"));
      back.search = new URLSearchParams(gh.deny ? { error: "access_denied", state: q.get("state") } : { code, state: q.get("state") });
      res.writeHead(302, { Location: back.toString() }); return res.end();
    }
    let out;
    if (url.pathname === "/.well-known/jwks") out = [200, { keys: [jwk] }];
    else if (url.pathname === "/identity") out = req.headers.authorization === "Bearer run-proof" ? [200, { value: gh.identity({ ...gh.claims(...q.get("workflow").split("|")), aud: q.get("audience") }) }] : [401, {}];
    else if (url.pathname === "/login/oauth/access_token") {
      const c = gh.codes.get(data.code); gh.codes.delete(data.code);
      const renew = data.grant_type === "refresh_token" && data.client_secret === "test-client-secret" && gh.refresh.delete(data.refresh_token); // works once
      const ok = renew || c && data.client_secret === "test-client-secret" && createHash("sha256").update(data.code_verifier ?? "").digest("base64url") === c.challenge;
      const token = `gho_${randomBytes(18).toString("hex")}`;
      if (ok) gh.tokens.set(token, true);
      const next = gh.expires ? { refresh_token: `ghr_${randomBytes(18).toString("hex")}`, expires_in: gh.expires } : {};
      if (ok && next.refresh_token) gh.refresh.add(next.refresh_token);
      out = [200, ok ? { access_token: token, scope: gh.scopes, token_type: "bearer", ...next } : { error: "bad_verification_code" }];
    } else {
      const rule = [...gh.fail].find(([k]) => `${req.method} ${url.pathname}`.includes(k));
      if (rule) { if (--rule[1].times <= 0) gh.fail.delete(rule[0]); out = rule[1].answer; } else out = api(req, url.pathname, q, data);
    }
    const body = out[1] === undefined ? "" : typeof out[1] === "string" ? out[1] : JSON.stringify(out[1]);
    res.writeHead(out[0], { "Content-Type": "application/json" }); res.end(body);
  });
  await new Promise((r) => server.listen(port, "127.0.0.1", r));
  gh.url = `http://127.0.0.1:${server.address().port}`;
  gh.close = () => { server.closeAllConnections(); server.close(); };
  return gh;
}
