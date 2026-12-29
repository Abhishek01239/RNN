/**
 * A small stand-in for Supabase's HTTP API on top of a real Postgres with our real migrations.
 * Requests run under the same database roles and JWT claims as in production, so Row Level Security is truly tested.
 * It covers only the calls this app makes. It is not a replacement for a final check on a Supabase project.
 */
import { createHmac, randomBytes } from "node:crypto";
import { readFileSync, readdirSync } from "node:fs";
import http from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";
import pg from "pg";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const SECRET = "test-jwt-secret";
const b64 = (o) => Buffer.from(typeof o === "string" ? o : JSON.stringify(o)).toString("base64url");
export const sign = (claims) => { const h = `${b64({ alg: "HS256", typ: "JWT" })}.${b64(claims)}`; return `${h}.${createHmac("sha256", SECRET).update(h).digest("base64url")}`; };
const claimsOf = (token) => { const [h, p, s] = token.split("."); if (createHmac("sha256", SECRET).update(`${h}.${p}`).digest("base64url") !== s) throw new Error("bad jwt"); const c = JSON.parse(Buffer.from(p, "base64url")); if (c.exp && c.exp < Date.now() / 1000) throw new Error("expired"); return c; };
export const ANON = sign({ role: "anon" }), SERVICE = sign({ role: "service_role" });

export async function createDatabase(name) {
  const base = process.env.TEST_DATABASE_URL ?? "postgresql://postgres@127.0.0.1:54329/postgres";
  const root = new pg.Client(base);
  await root.connect();
  await root.query(`drop database if exists ${name} with (force)`);
  await root.query(`create database ${name}`);
  await root.end();
  const url = base.replace(/\/[^/]*$/, `/${name}`);
  const db = new pg.Client(url);
  await db.connect();
  await db.query(readFileSync(path.join(ROOT, "tests/support/bootstrap.sql"), "utf8"));
  const dir = path.join(ROOT, "supabase/migrations");
  for (const f of readdirSync(dir).sort()) await db.query(readFileSync(path.join(dir, f), "utf8"));
  await db.end();
  return url;
}

const id = (s) => { if (!/^[a-z_]+$/.test(s)) throw new Error(`bad name ${s}`); return `"${s}"`; };

export async function startSupabase(databaseUrl, port = 0) {
  pg.types.setTypeParser(20, Number);
  pg.types.setTypeParser(1184, (v) => new Date(v).toISOString());
  const pool = new pg.Pool({ connectionString: databaseUrl });
  const refresh = new Map();
  const session = (u) => {
    const now = Math.floor(Date.now() / 1000), token = randomBytes(12).toString("hex");
    refresh.set(token, u.id);
    return { access_token: sign({ sub: u.id, role: "authenticated", email: u.email, exp: now + 3600, aud: "authenticated" }), token_type: "bearer", expires_in: 3600, expires_at: now + 3600, refresh_token: token, user: publicUser(u) };
  };
  const publicUser = (u) => ({ id: u.id, aud: "authenticated", role: "authenticated", email: u.email, user_metadata: u.raw_user_meta_data, app_metadata: {}, created_at: u.created_at });

  async function auth(req, url, data) {
    const p = url.pathname.slice("/auth/v1".length);
    const me = async () => (await pool.query("select * from auth.users where id=$1", [claimsOf((req.headers.authorization ?? "").slice(7)).sub])).rows[0];
    if (p === "/signup") {
      const old = (await pool.query("select 1 from auth.users where email=$1", [data.email])).rowCount;
      if (old) return [422, { code: "user_already_exists", error_code: "user_already_exists", msg: "User already registered" }];
      return [200, session((await pool.query("insert into auth.users(email,password,raw_user_meta_data) values($1,$2,$3) returning *", [data.email, data.password, data.data ?? {}])).rows[0])];
    }
    if (p === "/token") {
      const u = url.searchParams.get("grant_type") === "password"
        ? (await pool.query("select * from auth.users where email=$1 and password=$2", [data.email, data.password])).rows[0]
        : (await pool.query("select * from auth.users where id=$1", [refresh.get(data.refresh_token) ?? null])).rows[0];
      return u ? [200, session(u)] : [400, { code: "invalid_credentials", error_code: "invalid_credentials", msg: "Invalid login credentials" }];
    }
    if (p === "/user") { const u = await me().catch(() => null); if (!u) return [401, { msg: "bad jwt", error_code: "bad_jwt" }]; if (req.method === "PUT") await pool.query("update auth.users set password=$2 where id=$1", [u.id, data.password]); return [200, publicUser(u)]; }
    if (p === "/logout") return [204, null];
    if (p === "/recover") return [200, {}];
    if (p.startsWith("/admin/users/") && claimsOf(req.headers.authorization.slice(7)).role === "service_role") {
      const u = (await pool.query("select * from auth.users where id=$1", [p.split("/")[3]])).rows[0];
      if (!u) return [404, { msg: "User not found", error_code: "user_not_found" }];
      if (req.method === "GET") return [200, publicUser(u)];
      await pool.query("delete from auth.users where id=$1", [p.split("/")[3]]); return [200, {}]; }
    return [404, { msg: "not found" }];
  }

  async function rest(req, url, data) {
    const claims = claimsOf((req.headers.authorization ?? "").slice(7));
    const name = url.pathname.slice("/rest/v1/".length), q = url.searchParams, prefer = req.headers.prefer ?? "";
    const args = [], arg = (v) => `$${args.push(v)}`;
    const cols = q.get("select") && q.get("select") !== "*" ? q.get("select").split(",").map((c) => id(c.trim())).join(",") : "*";
    const where = [];
    for (const [k, v] of q) {
      if (["select", "order", "limit", "offset", "on_conflict", "columns"].includes(k)) continue;
      const [, op, value] = /^(\w+)\.([\s\S]*)$/.exec(v);
      if (op === "in") where.push(`${id(k)}::text = any(${arg(value.slice(1, -1).split(",").map((s) => s.replace(/^"|"$/g, "")))})`);
      else if (op === "is") where.push(`${id(k)} is null`);
      else where.push(`${id(k)} ${{ eq: "=", neq: "<>", lt: "<", lte: "<=", gt: ">", gte: ">=" }[op]} ${arg(value)}`);
    }
    const filter = where.length ? ` where ${where.join(" and ")}` : "";
    let sql, rpc = false;
    if (name.startsWith("rpc/")) {
      rpc = true;
      const f = id(name.slice(4));
      sql = `select * from public.${f}(${Object.entries(data ?? {}).map(([k, v]) => `${id(k)} => ${arg(v)}`).join(",")})`;
    } else if (req.method === "GET") {
      const order = (q.get("order") ?? "").split(",").filter(Boolean).map((o) => { const [c, d] = o.split("."); return `${id(c)} ${d === "desc" ? "desc" : "asc"}`; }).join(",");
      sql = `select ${cols} from public.${id(name)}${filter}${order ? ` order by ${order}` : ""}${q.get("limit") ? ` limit ${Number(q.get("limit"))}` : ""}`;
    } else if (req.method === "POST") {
      const rows = Array.isArray(data) ? data : [data], keys = [...new Set(rows.flatMap(Object.keys))], list = keys.map(id).join(",");
      sql = `insert into public.${id(name)} (${list}) select ${list} from jsonb_populate_recordset(null::public.${id(name)}, ${arg(JSON.stringify(rows))}::jsonb)`;
      if (prefer.includes("resolution=")) {
        const on = q.get("on_conflict").split(",").map(id).join(",");
        sql += ` on conflict (${on}) do ${prefer.includes("ignore") ? "nothing" : `update set ${keys.map((k) => `${id(k)}=excluded.${id(k)}`).join(",")}`}`;
      }
    } else if (req.method === "PATCH") {
      const keys = Object.keys(data);
      sql = `update public.${id(name)} set (${keys.map(id).join(",")}) = (select ${keys.map(id).join(",")} from jsonb_populate_record(null::public.${id(name)}, ${arg(JSON.stringify(data))}::jsonb))${filter}`;
    } else sql = `delete from public.${id(name)}${filter}`;
    const wantsRows = req.method === "GET" || rpc || prefer.includes("return=representation");
    if (req.method !== "GET" && !rpc && wantsRows) sql += ` returning ${cols}`;
    const c = await pool.connect();
    try {
      await c.query("begin");
      await c.query("select set_config('request.jwt.claims',$1,true)", [JSON.stringify(claims)]);
      await c.query(`set local role ${id(claims.role)}`);
      const r = await c.query(sql, args);
      const one = (req.headers.accept ?? "").includes("vnd.pgrst.object");
      if (one && r.rows.length !== 1) { await c.query("rollback"); return [406, { code: "PGRST116", message: "not a single row", details: `The result contains ${r.rows.length} rows` }]; }
      await c.query("commit");
      if (!wantsRows) return [req.method === "POST" ? 201 : 204, null];
      if (rpc && r.fields.length === 1 && r.fields[0].name === name.slice(4)) return [200, r.rows[0][name.slice(4)]];
      return [200, one ? r.rows[0] : r.rows];
    } catch (e) {
      await c.query("rollback");
      return [e.code === "42501" ? 403 : e.code === "23505" ? 409 : 400, { code: e.code ?? "XX000", message: e.message }];
    } finally { c.release(); }
  }

  const server = http.createServer(async (req, res) => {
    let text = ""; for await (const part of req) text += part;
    let out;
    try {
      const url = new URL(req.url, "http://x"), data = text ? JSON.parse(text) : null;
      out = url.pathname.startsWith("/auth/v1") ? await auth(req, url, data) : await rest(req, url, data);
    } catch (e) { out = [401, { message: String(e), code: "PGRST301" }]; }
    res.writeHead(out[0], { "Content-Type": "application/json" });
    res.end(out[1] === null ? "" : JSON.stringify(out[1]));
  });
  await new Promise((r) => server.listen(port, "127.0.0.1", r));
  return { url: `http://127.0.0.1:${server.address().port}`, pool, close: async () => { server.closeAllConnections(); server.close(); await pool.end(); } };
}
