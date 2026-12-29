/** Stand-ins for the services with a login. As strict as the real ones about client keys, PKCE, redirect addresses and one-time codes. */
import { createHash, randomBytes } from "node:crypto";
import http from "node:http";

const word = (p) => p + randomBytes(12).toString("hex");
/** host of the token address -> how that service checks the app, and what it answers */
const SERVICES = {
  "oauth2.googleapis.com": { page: "accounts.google.com", client: "body", pkce: true, expires: 3600, rotate: false },
  "api.pinterest.com": { page: "www.pinterest.com", client: "basic", expires: 2592000, rotate: true },
  "airtable.com": { page: "airtable.com", client: "basic", pkce: true, expires: 3600, rotate: true },
  "api.notion.com": { page: "api.notion.com", client: "basic", json: true, rotate: true },
  "api.dropboxapi.com": { page: "www.dropbox.com", client: "body", pkce: true, expires: 14400, rotate: false },
  "slack.com": { page: "slack.com", client: "basic", extra: (s) => ({ ok: true, team: { name: "Acme" }, incoming_webhook: { url: `${s.hooks}/slack`, channel: "#alerts" } }) },
  "discord.com": { page: "discord.com", client: "basic", pkce: true, expires: 604800, extra: (s) => ({ webhook: { name: "Alerts", url: `${s.hooks}/discord` } }) },
};
export async function startLogins(port) {
  const s = { codes: new Map(), live: new Map(), renewals: new Map(), revoked: [], posts: [], deny: false, untick: false, expires: 0, rows: [["Name"]], hooks: "" };
  const server = http.createServer(async (req, res) => {
    let text = ""; for await (const part of req) text += part;
    const url = new URL(req.url, "http://x"), [, host, ...rest] = url.pathname.split("/"), path = "/" + rest.join("/"), q = url.searchParams;
    const answer = (status, data) => { res.writeHead(status, { "Content-Type": "application/json" }); res.end(JSON.stringify(data)); };
    const token = /^Bearer (.+)$/.exec(req.headers.authorization ?? "")?.[1];
    if (host === "hooks") { s.posts.push({ path, body: JSON.parse(text) }); return answer(200, {}); }
    if (/oauth/.test(path) && /auth(orize)?$|oauth\/$/.test(path) && req.method === "GET") {
      const code = word("code"), back = new URL(q.get("redirect_uri"));
      if (!q.get("state") || q.get("response_type") !== "code") return answer(400, { error: "bad request" });
      s.codes.set(code, { page: host, challenge: q.get("code_challenge"), redirect: q.get("redirect_uri"), scope: q.get("scope") ?? "", offline: q.get("access_type") === "offline" || host !== "accounts.google.com" });
      back.search = new URLSearchParams(s.deny ? { error: "access_denied", state: q.get("state") } : { code, state: q.get("state") });
      res.writeHead(302, { Location: back.toString() }); return res.end();
    }
    const service = SERVICES[host];
    if (service && /token$|oauth\.v2\.access$/.test(path) && req.method === "POST" && !/revoke/.test(path)) {
      const type = req.headers["content-type"] ?? "";
      if (type.includes("json") !== Boolean(service.json)) return answer(400, { error: "wrong_content_type" });
      const data = service.json ? JSON.parse(text) : Object.fromEntries(new URLSearchParams(text));
      const basic = Buffer.from(/^Basic (.+)$/.exec(req.headers.authorization ?? "")?.[1] ?? "", "base64").toString();
      if (service.client === "basic" ? basic !== "login-id:login-secret" : data.client_id !== "login-id" || data.client_secret !== "login-secret") return answer(401, { error: "invalid_client" });
      let scope;
      if (data.grant_type === "refresh_token") {
        if (!s.renewals.has(data.refresh_token)) return answer(400, { error: "invalid_grant" });
        scope = s.renewals.get(data.refresh_token);
        if (service.rotate) s.renewals.delete(data.refresh_token);
      } else {
        const c = s.codes.get(data.code); s.codes.delete(data.code);
        const proof = createHash("sha256").update(data.code_verifier ?? "").digest("base64url");
        if (!c || c.page !== service.page || c.redirect !== data.redirect_uri || (service.pkce ? c.challenge !== proof : Boolean(c.challenge))) return answer(400, { error: "invalid_grant" });
        scope = s.untick ? "openid email" : c.scope;
      }
      const access = word("access-"), seconds = s.expires || service.expires, renewal = service.expires || service.rotate ? word("renewal-") : undefined;
      s.live.set(access, host);
      if (renewal && (service.rotate || data.grant_type !== "refresh_token")) s.renewals.set(renewal, scope);
      return answer(200, { access_token: access, scope, ...(seconds ? { expires_in: seconds } : {}), ...(renewal && (service.rotate || data.grant_type !== "refresh_token") ? { refresh_token: renewal } : {}), ...service.extra?.(s) });
    }
    if (/revoke/.test(path)) { s.revoked.push(host); return answer(200, {}); }
    if (!s.live.has(token)) return answer(401, { error: "expired" });
    if (/userinfo|get_current_account|whoami/.test(path)) return answer(200, { email: "me@example.com" });
    if (/user_account/.test(path)) return answer(200, { username: "pinner" });
    if (/users\/me/.test(path)) return answer(200, { bot: { workspace_name: "My workspace" } });
    if (path.endsWith(":append")) { s.rows.push(...JSON.parse(text).values); return answer(200, {}); }
    if (path.includes("/values/")) return answer(200, { values: s.rows });
    answer(404, { error: `not in the stand-in: ${host}${path}` });
  });
  await new Promise((r) => server.listen(port, "127.0.0.1", r));
  s.url = `http://127.0.0.1:${server.address().port}`; s.hooks = `${s.url}/hooks`;
  return s;
}
