import { execFileSync } from "node:child_process";
import pg from "pg";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { createDatabase } from "../support/supabase.mjs";

let db: pg.Client;
const A = "00000000-0000-4000-8000-00000000000a", B = "00000000-0000-4000-8000-00000000000b", ADMIN = "00000000-0000-4000-8000-00000000000c";

/** Runs one statement as a signed-in user, a visitor or the server, then undoes it. */
async function as(who: string | null | "server", sql: string) {
  await db.query("begin");
  try {
    await db.query("select set_config('request.jwt.claims',$1,true)", [JSON.stringify(who && who !== "server" ? { sub: who } : {})]);
    await db.query(`set local role ${who === "server" ? "service_role" : who ? "authenticated" : "anon"}`);
    return await db.query(sql);
  } finally { await db.query("rollback"); }
}
const denied = (p: Promise<unknown>) => expect(p).rejects.toMatchObject({ code: "42501" });

beforeAll(async () => {
  execFileSync("scripts/test-db.sh");
  db = new pg.Client(await createDatabase("test_rls"));
  await db.connect();
  await db.query(`insert into auth.users(id,email,raw_user_meta_data) values ('${A}','a@x.co','{"display_name":"Ann"}'),('${B}','b@x.co','{}'),('${ADMIN}','c@x.co','{}');
    update user_roles set role='admin' where user_id='${ADMIN}';
    insert into automation_templates(id,category_id,name,summary,status,current_version) values ('pub','ai','P','p','published','1.0.0'),('hid','ai','H','h','draft','1.0.0');
    insert into template_versions(template_id,version,metadata,schema) values ('pub','1.0.0','{}','{}'),('hid','1.0.0','{}','{}');
    insert into user_integrations(id,user_id,integration_id,account_label) values ('${A}','${A}','github','ann');
    insert into integration_credentials(user_integration_id,ciphertext) values ('${A}','v1.x');
    insert into user_automations(id,user_id,template_id,template_version,name,slug,target) values ('${A}','${A}','pub','1.0.0','N','pub-1','github-actions');
    insert into automation_configurations(automation_id,values) values ('${A}','{"x":1}');
    insert into deployment_records(automation_id,user_id,action) values ('${A}','${A}','deploy');
    insert into execution_records(automation_id,user_id,provider_run_id,status) values ('${A}','${A}','1','running');
    update execution_records set status='successful'; update execution_records set url='x';
    insert into community_submissions(user_id,template_id,name,author_name,metadata,schema,files) values ('${A}','t','T','Ann','{}','{}','{}')`);
});
afterAll(() => db.end());

describe("Row Level Security", () => {
  it("is on for every table", async () => {
    const { rows } = await db.query("select relname from pg_class where relnamespace='public'::regnamespace and relkind='r' and not relrowsecurity");
    expect(rows).toEqual([]);
  });
  const own = ["user_integrations", "user_automations", "automation_configurations", "deployment_records", "execution_records", "execution_events", "community_submissions", "profiles", "user_roles"];
  it.each(own)("%s: owners see their rows, others and visitors do not", async (table) => {
    expect((await as(A, `select * from ${table}`)).rowCount).toBeGreaterThan(0);
    const others = (await as(B, `select * from ${table}`)).rows;
    expect(JSON.stringify(others)).not.toContain(A);
    await denied(as(null, `select * from ${table}`));
  });
  it.each(["integration_credentials", "audit_logs", "rate_limits"])("%s is closed to users, also admins", async (table) => {
    await denied(as(A, `select * from ${table}`)); await denied(as(ADMIN, `select * from ${table}`));
    await expect(as("server", `select * from ${table}`)).resolves.toBeTruthy();
  });
  it("shows only published templates to the public, and all to admins", async () => {
    expect((await as(null, "select id from automation_templates")).rows).toEqual([{ id: "pub" }]);
    expect((await as(B, "select template_id from template_versions")).rows).toEqual([{ template_id: "pub" }]);
    expect((await as(ADMIN, "select id from automation_templates")).rowCount).toBe(2);
  });
  it("stops users from changing what only the server may change", async () => {
    await denied(as(A, `update user_roles set role='admin' where user_id='${A}'`));
    await denied(as(A, "update user_automations set status='active'"));
    await denied(as(A, "update automation_templates set featured=true"));
    await denied(as(ADMIN, "delete from automation_templates"));
    await denied(as(A, `insert into execution_records(automation_id,user_id,provider_run_id) values ('${A}','${A}','9')`));
    await denied(as(A, "update community_submissions set status='approved'"));
    await denied(as(A, "select hit_rate_limit('x',1,1)"));
  });
  it("lets users edit only their own profile", async () => {
    expect((await as(A, "update profiles set display_name='New'")).rowCount).toBe(1);
  });
  it("lets only people who ran a template rate it, as themselves", async () => {
    const rate = (who: string, owner = who) => as(who, `insert into user_ratings(user_id,template_id,rating) values ('${owner}','pub',5)`);
    expect((await rate(A)).rowCount).toBe(1);
    await denied(rate(B)); await denied(rate(B, A));
    await denied(as(B, `insert into user_favorites(user_id,template_id) values ('${A}','pub')`));
  });
  it("records status changes once, limits deployments to one, and removes data with the account", async () => {
    expect((await db.query("select status from execution_events order by id")).rows.map((r) => r.status)).toEqual(["running", "successful"]);
    await expect(db.query(`insert into deployment_records(automation_id,user_id,action) values ('${A}','${A}','deploy')`)).rejects.toMatchObject({ code: "23505" });
    await db.query("begin"); await db.query(`delete from auth.users where id='${A}'`);
    expect((await db.query("select 1 from user_automations union all select 1 from integration_credentials")).rowCount).toBe(0);
    await db.query("rollback");
  });
  it("counts requests", async () => {
    const hit = async () => (await db.query("select hit_rate_limit('k',2,60) ok")).rows[0].ok;
    expect([await hit(), await hit(), await hit()]).toEqual([true, true, false]);
  });
});
