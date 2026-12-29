import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from conftest import KEYS, ROOT, SITE

FORM = {"Origin": SITE}


@pytest.fixture(scope="module")
def target():
    """A website and a Discord webhook for the automation to use."""
    state = {"status": 200, "messages": []}

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(state["status"]); self.end_headers()

        def do_POST(self):
            state["messages"].append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(204); self.end_headers()

        def log_message(self, *_): pass

    server = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    state["url"] = f"http://127.0.0.1:{server.server_port}"
    yield state
    server.shutdown()


def connect(page):
    page.goto(f"{SITE}/integrations")
    page.get_by_role("link", name="Connect GitHub").click()
    page.get_by_text("GitHub is connected.").wait_for()


def wait_status(page, text, seconds=30):
    for _ in range(seconds):
        if page.get_by_text(text, exact=True).count():
            return
        time.sleep(1)
    raise AssertionError(f"'{text}' never appeared: {page.locator('main').inner_text()[:1500]}")


def test_full_journey(page, account, servers, target):
    """Choose, configure, connect, deploy, run, fail, retry, pause, edit and delete."""
    account("Ravi")
    page.goto(f"{SITE}/automations/uptime-monitor/deploy")
    page.get_by_label("Websites to check").fill(target["url"] + "/")
    page.get_by_role("link", name="Connect GitHub").click()  # leaves the site, then comes back
    page.get_by_text("GitHub is connected as octo-user.").wait_for()
    assert page.get_by_label("Websites to check").input_value() == target["url"] + "/"  # the draft survived
    page.get_by_label("Send messages to").select_option("discord")
    page.get_by_role("button", name="Deploy", exact=True).click()
    assert page.get_by_text("Enter a value").is_visible()  # the webhook is still missing
    page.get_by_label("Discord webhook URL").fill(target["url"] + "/hook")
    page.get_by_label("How often").select_option("daily")
    page.get_by_label("Time", exact=True).fill("07:45")
    page.get_by_role("button", name="Deploy", exact=True).click()
    page.wait_for_url("**/dashboard/automations/*")
    page.get_by_text("Deployed. GitHub confirmed the workflow.").wait_for()
    wait_status(page, "Successful")  # the committed code really ran
    url = page.url
    automation = url.rsplit("/", 1)[1]

    repo = servers("repo", repo="octo-user/my-automations")
    folder = next(f for f in repo["files"] if f.endswith("/config.json")).rsplit("/", 1)[0]
    workflow = repo["files"][f".github/workflows/{folder.split('/')[1]}.yml"]
    everything = "\n".join(repo["files"].values())
    assert repo["private"] is True and "/hook" not in everything
    assert list(repo["secrets"].values()) == [target["url"] + "/hook"]
    assert 'cron: "45 7 * * *"' in workflow and 'timezone: "Asia/Kolkata"' in workflow
    assert json.loads(repo["files"][f"{folder}/state.json"])["status"] == {target["url"] + "/": True}
    page.get_by_text("Daily at 07:45 (Asia/Kolkata)").wait_for()

    # Nothing secret is kept by the platform, apart from the encrypted GitHub token
    dump = json.dumps(servers("sql", sql="select to_jsonb(a) a, (select jsonb_agg(c) from automation_configurations c) c, (select jsonb_agg(i) from integration_credentials i) i, (select jsonb_agg(d) from deployment_records d) d from user_automations a"))
    token = servers("github")["tokens"][-1]
    assert "/hook" not in dump and token not in dump and "v1." in dump
    assert token not in open("/tmp/e2e-site.log").read() and "/hook" not in open("/tmp/e2e-site.log").read()

    # The site goes down: the real automation alerts
    target["status"] = 500
    page.get_by_role("button", name="Run now").click()
    page.get_by_text("GitHub accepted the request").wait_for()
    for _ in range(20):
        if target["messages"]: break
        time.sleep(1)
    assert target["messages"][0]["content"].startswith("Down:")
    page.get_by_role("button", name="View log").nth(1).wait_for(timeout=30000)  # the page finds the new run by itself
    page.get_by_role("button", name="View log").first.click()
    page.get_by_label("Run log").wait_for()
    assert "| Down | HTTP 500 |" in page.get_by_label("Run log").inner_text()

    # Pause and resume are done on GitHub
    page.get_by_role("button", name="Pause").click()
    page.get_by_role("button", name="Resume").wait_for()
    assert page.get_by_role("button", name="Run now").is_disabled()
    page.get_by_role("button", name="Resume").click()
    page.get_by_role("button", name="Pause").wait_for()

    # Edit: the stored webhook is kept, a failing setting is reported, and state survives
    page.get_by_role("link", name="Edit settings").click()
    page.get_by_text("Stored in your repository. We cannot read it back.").wait_for()
    page.get_by_label("Websites to check").fill("not-a-website")
    page.get_by_label("Run it once when the deployment is ready").check()
    page.get_by_role("button", name="Save and redeploy").click()
    page.wait_for_url(url)
    page.get_by_text("Deployed. GitHub confirmed the workflow.").wait_for()
    page.get_by_text("'not-a-website' must start with https://").first.wait_for(timeout=40000)
    after = servers("repo", repo="octo-user/my-automations")
    assert after["secrets"] == repo["secrets"] and f"{folder}/state.json" in after["files"]

    # Retry uses the same run
    page.get_by_role("button", name="Retry").first.click()
    page.get_by_text("attempt 2").wait_for(timeout=40000)

    page.goto(f"{SITE}/dashboard")
    assert page.get_by_text("Failed runs").is_visible()

    # Rating is open only now that it has run
    page.goto(f"{SITE}/automations/uptime-monitor")
    page.get_by_role("button", name="4 of 5").click()
    page.get_by_text("Rated 4 of 5 by 1").wait_for()
    page.get_by_role("button", name="Save for later").click()
    page.get_by_role("button", name="Saved").wait_for()

    # Delete removes everything we added and nothing else
    page.goto(url)
    page.get_by_role("button", name="Delete", exact=True).click()
    page.get_by_role("button", name="Yes, delete it").click()
    page.wait_for_url("**/dashboard")
    end = servers("repo", repo="octo-user/my-automations")
    assert list(end["files"]) == ["README.md"] and end["secrets"] == {}
    assert page.request.get(f"{SITE}/api/automations/{automation}").status == 404


def deploy(page, repo, template="excel-to-csv", values=None, **extra):
    return page.request.post(f"{SITE}/api/automations", headers=FORM, data={"template": template, "name": "Test", "runNow": False, "schedule": {"every": "manual", "timezone": "UTC"},
                             "config": {"values": values or {"excel_url": "https://example.com/a.xlsx"}, "secrets": {}}, "repo": {"mode": "existing", "repo": repo}, **extra})


def finish(page, id):
    for _ in range(60):
        r = page.request.get(f"{SITE}/api/automations/{id}").json()
        if r["deployment"]["status"] != "running":
            return r
        time.sleep(0.5)
    raise AssertionError("still running")


def test_failures_are_reported_and_can_be_continued(page, account, servers):
    account("Mira")
    r = deploy(page, "octo-user/x")
    assert r.status == 409 and "Connect GitHub first" in r.json()["error"]
    connect(page)
    servers("add-repo", repo="octo-user/shared", extra={"private": False})
    servers("add-repo", repo="octo-user/locked", extra={"protected": True})
    servers("add-repo", repo="other/readonly", extra={"permissions": {"push": False}})
    servers("add-repo", repo="octo-user/empty", extra={"empty": True})
    for repo, text in [("octo-user/locked", "protected"), ("other/readonly", "cannot write"), ("octo-user/empty", "is empty"), ("octo-user/none", "cannot find")]:
        result = finish(page, deploy(page, repo).json()["id"])
        assert result["status"] == "failed" and text in result["detail"], repo

    # GitHub breaks after the secrets step. The status must not claim success, and a second try finishes.
    servers("fail", match="POST /repos/octo-user/shared/git/trees", answer=[500, {"message": "boom"}])
    id = deploy(page, "octo-user/shared").json()["id"]
    result = finish(page, id)
    assert result["status"] == "failed" and [s["state"] for s in result["deployment"]["steps"]] == ["done", "done", "failed", "waiting", "waiting"]
    page.goto(f"{SITE}/dashboard/automations/{id}")
    page.get_by_text("The deployment did not finish").wait_for()
    page.get_by_role("link", name="Check settings and deploy again").click()
    page.get_by_role("button", name="Save and redeploy").click()
    page.get_by_text("Deployed. GitHub confirmed the workflow.").wait_for()

    # The workflow disappears on GitHub: we notice instead of showing Active
    folder = next(f for f in servers("repo", repo="octo-user/shared")["files"] if f.endswith("/main.py")).split("/")[1]
    page.goto(f"{SITE}/pricing")  # stop the page's own refreshes, which could use up the failures below
    time.sleep(2)
    servers("sql", sql="update user_automations set last_synced_at=null")
    servers("fail", match="/actions/workflows/", times=3, answer=[404, {"message": "Not Found"}])
    page.goto(f"{SITE}/dashboard/automations/{id}")
    page.get_by_text("The workflow no longer exists on GitHub").wait_for()

    # Access withdrawn on GitHub
    servers("fail", match="GET /user", answer=[401, {"message": "Bad credentials"}])
    page.goto(f"{SITE}/integrations")
    page.get_by_role("button", name="Test connection").click()
    page.get_by_text("Needs attention").wait_for()
    assert folder


def test_bad_input_and_other_peoples_automations(page, account, servers, browser):
    account("Owner")
    connect(page)
    servers("add-repo", repo="octo-user/owner-repo", extra={})
    bad = deploy(page, "octo-user/owner-repo", schedule={"every": "custom", "cron": "* * * * *", "timezone": "UTC"})
    assert bad.status == 400 and "5 minutes" in bad.json()["fields"]["schedule"]
    assert deploy(page, "octo-user/owner-repo", values={"evil": "x"}).json()["fields"]["evil"]
    assert deploy(page, "../../x").status == 400
    assert deploy(page, "octo-user/owner-repo", template="nope").status == 404
    id = deploy(page, "octo-user/owner-repo").json()["id"]
    assert finish(page, id)["status"] == "active"

    other = browser.new_context()
    r = other.request
    assert r.post(f"{SITE}/api/auth", headers=FORM, data={"action": "signup", "name": "Eve", "email": f"eve{time.time_ns()}@test.example", "password": "a-long-password"}).ok
    assert r.get(f"{SITE}/api/automations/{id}").status == 404
    assert r.get(f"{SITE}/api/automations/{id}/logs?run=1").status == 404
    assert r.post(f"{SITE}/api/automations/{id}/actions", headers=FORM, data={"action": "run"}).status == 404
    assert r.delete(f"{SITE}/api/automations/{id}", headers=FORM).status == 404
    assert r.patch(f"{SITE}/api/automations/{id}", headers=FORM, data={"name": "x", "runNow": False, "schedule": {"every": "manual", "timezone": "UTC"}, "config": {"values": {}, "secrets": {}}}).status == 404
    assert r.get(f"{SITE}/dashboard/automations/{id}").status == 404
    assert r.post(f"{SITE}/api/admin", headers=FORM, data={"action": "sync_templates"}).status == 404
    other.close()


def test_oauth_is_protected(page, account, servers):
    account("Olga")
    page.goto(f"{SITE}/api/github/callback?code=stolen&state=guess")
    page.get_by_text("expired or was opened in another browser").wait_for()
    servers("deny", deny=True)
    page.goto(f"{SITE}/api/github/connect")
    page.get_by_text("You cancelled the connection").wait_for()
    servers("deny", deny=False)
    connect(page)
    token = servers("github")["tokens"][-1]
    page.get_by_role("button", name="Disconnect").click()
    page.get_by_role("button", name="Yes, disconnect").click()
    page.get_by_role("link", name="Connect GitHub").wait_for()
    assert token in servers("github")["revoked"]
    cookies = [c for c in page.context.cookies() if c["name"].startswith("sb-")]
    assert cookies and all(c["httpOnly"] and c["sameSite"] == "Lax" for c in cookies)


def test_login_logout_and_account_deletion(page, account, servers):
    email = account("Lena")
    page.locator("header details summary").click()
    page.get_by_role("button", name="Log out").click()
    page.wait_for_url(SITE + "/")
    page.goto(f"{SITE}/login?next=/account")
    page.get_by_label("Email").fill(email)
    page.get_by_label("Password").fill("wrong-password")
    page.get_by_role("button", name="Log in").click()
    page.get_by_text("The email or password is wrong.").wait_for()
    page.get_by_label("Password").fill("a-long-password")
    page.get_by_role("button", name="Log in").click()
    page.wait_for_url("**/account")
    page.get_by_label(re.compile("^Type")).fill(email)
    page.get_by_role("button", name="Delete my account").click()
    page.wait_for_url(SITE + "/")
    assert servers("sql", sql="select 1 from auth.users where email=$1", args=[email]) == []


def test_community_review_and_admin(page, account, servers):
    email = account("Dev")
    folder = ROOT / "templates/devops/uptime-monitor"
    meta = json.loads((folder / "metadata.json").read_text()) | {"id": "hello-check", "name": "Hello Check", "author": "Dev"}
    files = {n: (folder / n).read_text() for n in ["schema.json", "main.py", "requirements.txt", "README.md"]}
    post = lambda **f: page.request.post(f"{SITE}/api/community", headers=FORM, data={"files": {"metadata.json": json.dumps(meta), **files, **f}})
    assert "is used by an official" in post(**{"metadata.json": json.dumps(meta | {"id": "uptime-monitor"})}).json()["error"]
    assert "exact" not in post(**{"schema.json": "{"}).json()["error"]
    assert post(**{"main.py": files["main.py"] + "\nimport subprocess"}).json()["findings"][0]["level"] == "block"
    assert post().ok

    servers("sql", sql="update user_roles set role='admin' where user_id=(select id from auth.users where email=$1)", args=[email])
    page.goto(f"{SITE}/admin")
    page.get_by_role("button", name="Sync official templates").click()
    page.get_by_text("added or updated.").wait_for()
    waiting = servers("sql", sql="select id, findings from community_submissions where status='pending' order by created_at")
    page.goto(f"{SITE}/admin/submissions/{waiting[0]['id']}")
    assert page.get_by_role("button", name="Approve and publish").is_disabled()
    assert page.request.post(f"{SITE}/api/admin", headers=FORM, data={"action": "review", "id": waiting[0]["id"], "approve": True, "note": ""}).status == 409
    page.get_by_label("Note to the author").fill("Please remove subprocess.")
    page.get_by_role("button", name="Ask for changes").click()
    page.get_by_text("Changes needed").wait_for()
    page.goto(f"{SITE}/admin/submissions/{waiting[1]['id']}")
    page.get_by_role("button", name="Approve and publish").click()
    page.get_by_text("Approved", exact=True).wait_for()
    page.goto(f"{SITE}/explore?source=community")
    assert page.get_by_text("Hello Check").is_visible() and page.get_by_text("By Dev").is_visible()
    page.goto(f"{SITE}/dashboard")
    assert page.get_by_text("Please remove subprocess.").is_visible()

    # Unpublishing hides it, and categories can be managed
    admin = lambda **d: page.request.post(f"{SITE}/api/admin", headers=FORM, data=d)
    base = {"action": "update_template", "id": "hello-check", "name": "Hello Check", "summary": "Checks", "category_id": "devops", "featured": False}
    assert admin(**base, status="unpublished").ok and page.request.get(f"{SITE}/automations/hello-check").status == 404
    assert admin(action="save_category", id="backups", name="Backups", description="Copies", parent_id="devops").ok
    assert admin(action="delete_category", id="devops").status == 409 and admin(action="delete_category", id="backups").ok
    me = servers("sql", sql="select id from auth.users where email=$1", args=[email])[0]["id"]
    assert admin(action="set_role", user=me, role="user").status == 409


def test_requests_are_limited(page, servers):
    codes = [page.request.post(f"{SITE}/api/auth", headers=FORM, data={"action": "login", "email": "limit@test.example", "password": "x"}).status for _ in range(10)]
    assert codes[0] == 401 and codes[-1] == 429
    servers("sql", sql="delete from rate_limits")


def test_expiring_github_logins_are_renewed_once_and_shared(page, account, servers):
    account("Tara")
    servers("expires", seconds=60)  # so short that every request has to renew
    connect(page)
    servers("expires", seconds=60)
    codes = page.evaluate("Promise.all(Array.from({length: 6}, () => fetch('/api/github/repos').then(r => r.status)))")
    assert codes == [200] * 6, codes
    servers("forget-renewals")  # really expired: ask to connect again
    r = page.request.get(f"{SITE}/api/github/repos")
    assert r.status == 409 and "Connect GitHub again" in r.json()["error"]
    servers("expires", seconds=0)
