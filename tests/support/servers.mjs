/** Starts the stand-ins for Supabase and GitHub, plus a control port that lets a test look inside and cause failures. */
import http from "node:http";
import { startGitHub } from "./github.mjs";
import { ANON, createDatabase, SERVICE, startSupabase } from "./supabase.mjs";

const base = Number(process.env.TEST_PORT ?? 4600);
const db = await startSupabase(await createDatabase("test_e2e"), base + 1);
const gh = await startGitHub({ port: base + 2, env: { AUTOMATION_BACKOFF: "0" } });
http.createServer(async (req, res) => {
  let text = ""; for await (const part of req) text += part;
  const data = text ? JSON.parse(text) : {};
  let out = {};
  try {
    if (req.url === "/repo") out = { files: Object.fromEntries(gh.list(data.repo).map((f) => [f, gh.read(data.repo, f)])), secrets: gh.secrets(data.repo), private: gh.repos.get(data.repo).private };
    if (req.url === "/fail") gh.fail.set(data.match, { times: data.times ?? 1, answer: data.answer });
    if (req.url === "/push") gh.push(data.repo, data.file, data.text);
    if (req.url === "/add-repo") gh.addRepo(data.repo, data.extra);
    if (req.url === "/deny") gh.deny = data.deny;
    if (req.url === "/expires") gh.expires = data.seconds;
    if (req.url === "/forget-renewals") gh.refresh.clear();
    if (req.url === "/github") out = { tokens: [...gh.tokens.keys()], revoked: gh.revoked, repos: [...gh.repos.keys()] };
    if (req.url === "/sql") out = (await db.pool.query(data.sql, data.args)).rows;
  } catch (e) { res.writeHead(500); return res.end(String(e.stack)); }
  res.end(JSON.stringify(out));
}).listen(base + 3, "127.0.0.1", () => console.log(JSON.stringify({ NEXT_PUBLIC_SUPABASE_URL: db.url, NEXT_PUBLIC_SUPABASE_ANON_KEY: ANON, SUPABASE_SERVICE_ROLE_KEY: SERVICE, GITHUB_API_URL: gh.url, GITHUB_WEB_URL: gh.url })));
