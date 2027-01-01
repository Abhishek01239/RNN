/** Starts the stand-ins for Supabase and GitHub, plus a control port that lets a test look inside and cause failures. */
import http from "node:http";
import { startGitHub } from "./github.mjs";
import { startLogins } from "./logins.mjs";
import { ANON, createDatabase, SERVICE, startSupabase } from "./supabase.mjs";

const base = Number(process.env.TEST_PORT ?? 4600);
const db = await startSupabase(await createDatabase("test_e2e"), base + 1);
const logins = await startLogins(base + 5);
const gh = await startGitHub({ port: base + 2, env: { AUTOMATION_BACKOFF: "0", SHEETS_API: `${logins.url}/sheets.googleapis.com`, DRIVE_API: `${logins.url}/www.googleapis.com`, TWITCH_API: `${logins.url}/api.twitch.tv`, TWITCH_ID_API: `${logins.url}/id.twitch.tv`, YOUTUBE_API: `${logins.url}/www.googleapis.com` } });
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
    if (req.url === "/logins") { Object.assign(logins, data); out = { ...logins, live: [...logins.live.keys()], renewals: [...logins.renewals.keys()], codes: undefined }; }
    if (req.url === "/end-logins") { logins.renewals.clear(); logins.live.clear(); }
    if (req.url === "/identity") out = { token: gh.identity({ ...gh.claims(data.repo, data.workflow), aud: data.aud, ...data.claims }, data.header, data.stranger ? gh.strangerKey : undefined) };
    if (req.url === "/github") out = { tokens: [...gh.tokens.keys()], revoked: gh.revoked, repos: [...gh.repos.keys()] };
    if (req.url === "/sql") out = (await db.pool.query(data.sql, data.args)).rows;
  } catch (e) { res.writeHead(500); return res.end(String(e.stack)); }
  res.end(JSON.stringify(out));
}).listen(base + 3, "127.0.0.1", () => console.log(JSON.stringify({ NEXT_PUBLIC_SUPABASE_URL: db.url, NEXT_PUBLIC_SUPABASE_ANON_KEY: ANON, SUPABASE_SERVICE_ROLE_KEY: SERVICE, GITHUB_API_URL: gh.url, GITHUB_WEB_URL: gh.url, GITHUB_OIDC_URL: gh.url, CONNECT_TEST_URL: logins.url, PEXELS_API_KEY: "site-pexels-key", ...Object.fromEntries(["GOOGLE", "TWITCH", "SLACK", "DISCORD", "PINTEREST", "NOTION", "AIRTABLE", "DROPBOX"].flatMap((k) => [[`${k}_CLIENT_ID`, "login-id"], [`${k}_CLIENT_SECRET`, "login-secret"]])) })));
