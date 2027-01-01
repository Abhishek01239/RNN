"""Accounts connected by logging in: connect, lend a token to a real run, renew, refuse cheats, disconnect."""
import json

import pytest

from conftest import SITE
from test_deploy import connect, wait_status

NAMES = {"google_sheets": "Google Sheets", "google_drive": "Google Drive", "youtube": "YouTube", "twitch": "Twitch", "pinterest": "Pinterest", "slack": "Slack", "discord": "Discord", "notion": "Notion", "airtable": "Airtable", "dropbox": "Dropbox"}
LABELS = {"twitch": "asha_plays", "pinterest": "pinner", "slack": "Acme, #alerts", "discord": "Alerts", "notion": "My workspace"}


@pytest.fixture(autouse=True)
def reset(servers):
    servers("sql", sql="delete from rate_limits")
    yield
    servers("logins", deny=False, untick=False, expires=0)


def ask(page, token, service="google_sheets"):
    r = page.request.get(f"{SITE}/api/connections/token?service={service}", headers={"Authorization": f"Bearer {token}"})
    return r.status, r.json()


def test_every_service_connects(page, account, servers):
    account("Lena")
    for service, name in NAMES.items():
        page.goto(f"{SITE}/api/connect/{service}")
        page.get_by_text(f"{name} is connected.", exact=True).wait_for()
        assert page.get_by_text(LABELS.get(service, "me@example.com") + ", tested").count(), service
    kept = json.dumps(servers("sql", sql="select * from integration_credentials"))
    s = servers("logins")
    assert not any(t in kept for t in s["live"] + s["renewals"])  # encrypted at rest
    page.get_by_role("listitem").filter(has=page.get_by_role("heading", name="Airtable")).get_by_role("button", name="Test connection").click()
    page.get_by_text("Works. Connected as me@example.com.").wait_for()


def test_cancelled_forged_and_partial_logins(page, account, servers):
    account("Milo")
    servers("logins", deny=True)
    page.goto(f"{SITE}/api/connect/google_sheets")
    page.get_by_text("You cancelled the connection.").wait_for()
    servers("logins", deny=False, untick=True)
    page.goto(f"{SITE}/api/connect/google_sheets")
    page.get_by_text("One of the permissions was left unticked").wait_for()
    page.goto(f"{SITE}/api/connect/callback?code=stolen&state=guess")
    page.get_by_text("expired or was opened in another browser").wait_for()
    page.goto(f"{SITE}/api/connect/constructor")
    page.get_by_text("has not set up this login").wait_for()
    assert servers("sql", sql="select count(*)::int n from user_integrations i join auth.users u on u.id = i.user_id where u.email like 'milo-%'")[0]["n"] == 0


def test_login_runs_an_automation_without_a_stored_password(page, account, servers):
    account("Nora")
    connect(page)
    servers("logins", expires=60, rows=[["Email"], ["a@x.com"], ["b@x.com"], ["a@x.com"]])  # a login so short that every run needs a renewal
    page.goto(f"{SITE}/automations/sheet-duplicate-cleaner/deploy")
    assert page.get_by_label("Google service account key").count() == 0  # login is the default
    page.get_by_label("Spreadsheet link or ID").fill("sheet123")
    page.get_by_role("link", name="Connect Google Sheets").click()
    page.get_by_text("Google Sheets is connected as me@example.com.").wait_for()
    assert page.get_by_label("Spreadsheet link or ID").input_value() == "sheet123"  # the draft survived
    page.get_by_label("Columns that identify a record").fill("Email")
    page.get_by_label("How often").select_option("manual")
    page.get_by_label("Create a repository").check()
    page.get_by_label("Repository name").fill("login-sheets")
    page.get_by_role("button", name="Deploy", exact=True).click()
    page.wait_for_url("**/dashboard/automations/*")
    wait_status(page, "Successful")
    url = page.url

    repo = servers("repo", repo="octo-user/login-sheets")
    path = next(f for f in repo["files"] if f.startswith(".github/workflows/"))
    workflow, everything = repo["files"][path], json.dumps(repo)
    s = servers("logins")
    assert repo["secrets"] == {} and "id-token: write" in workflow and f'LOGIN_URL: "{SITE}"' in workflow
    assert not any(t in everything for t in s["live"] + s["renewals"])
    assert not any(t in open("/tmp/e2e-site.log").read() for t in s["live"] + s["renewals"])

    # The real run may borrow the token. Nobody else can, whatever they claim.
    sign = lambda **k: servers("identity", **{"repo": "octo-user/login-sheets", "workflow": path, "aud": SITE, **k})["token"]
    status, data = ask(page, sign())
    assert status == 200 and data["access_token"] in servers("logins")["live"] and "refresh" not in json.dumps(data)
    assert ask(page, sign(), "youtube")[0] == 403                                      # a login this automation was not given
    for cheat in (dict(stranger=True), dict(aud="https://evil.example"), dict(header={"alg": "none"}), dict(header={"alg": "HS256"}), dict(claims={"exp": 1}), dict(claims={"iss": "https://evil.example"})):
        assert ask(page, sign(**cheat))[0] == 401, cheat
    ref = f"octo-user/login-sheets/{path}"
    for cheat in ({"repository_id": "999999"}, {"workflow_ref": f"{ref}@refs/heads/other"}, {"workflow_ref": f"{ref}@refs/pull/1/merge"}, {"workflow_ref": "octo-user/login-sheets/.github/workflows/other.yml@refs/heads/main"}):
        assert ask(page, sign(claims=cheat))[0] == 403, cheat
    assert ask(page, "nonsense")[0] == 401

    # Many runs at once share one renewal
    codes = [ask(page, sign())[0] for _ in range(3)]
    assert codes == [200] * 3

    # The owner withdraws access at Google: the run says what to do, and the site shows it
    servers("end-logins")
    page.get_by_role("button", name="Run now").click()
    wait_status(page, "Failed")
    page.get_by_text("The Google Sheets login has ended").first.wait_for()
    page.goto(f"{SITE}/integrations")
    page.get_by_text("Needs attention").wait_for()
    page.get_by_role("link", name="Log in again").first.click()
    page.get_by_text("Google Sheets is connected.", exact=True).wait_for()
    page.goto(url)
    page.get_by_role("button", name="Run now").click()
    page.wait_for_timeout(4000)
    page.reload()
    assert ask(page, sign())[0] == 200  # works again without a new deployment

    # Switching to an own key takes the permission away
    page.goto(url + "/settings")
    page.get_by_label("Use my own key").check()
    page.get_by_label("Google service account key").fill('{"client_email":"x"}')
    page.get_by_label("Run it once when the deployment is ready").uncheck()
    page.get_by_role("button", name="Save and redeploy").click()
    page.get_by_text("Deployed. GitHub confirmed the workflow.").wait_for()
    files = servers("repo", repo="octo-user/login-sheets")["files"]
    assert "id-token" not in files[path] and ask(page, sign())[0] == 403


def test_twitch_clips_reach_youtube_with_two_logins(page, account, servers):
    account("Ravi")
    connect(page)
    page.goto(f"{SITE}/automations/twitch-clips-to-youtube/deploy")
    page.screenshot(path="/tmp/twitch-form.png", full_page=True)
    page.get_by_label("Games").fill("Minecraft")
    page.get_by_label("Shorts per day").fill("1")
    page.get_by_role("link", name="Connect Twitch").click()
    page.get_by_text("Twitch is connected as asha_plays.").wait_for()
    page.get_by_role("link", name="Connect YouTube").click()
    page.get_by_text("YouTube is connected as me@example.com.").wait_for()
    assert page.get_by_label("Games").input_value() == "Minecraft"
    page.get_by_label("Create a repository").check()
    page.get_by_label("Repository name").fill("my-clips")
    page.get_by_role("button", name="Deploy", exact=True).click()
    page.get_by_text("Tick this box to continue").first.wait_for()
    page.get_by_label("I own these clips").check()
    assert page.get_by_label("Which clips to use").input_value() == "new"
    page.get_by_label("Which clips to use").select_option("recent")
    page.get_by_role("button", name="Deploy", exact=True).click()
    page.wait_for_url("**/dashboard/automations/*")
    page.get_by_text("Successful").first.wait_for(timeout=170000)
    (up,) = servers("logins")["uploads"]
    assert up["snippet"]["title"] == "What a save | Asha #shorts" and up["bytes"] > 50_000
    repo = servers("repo", repo="octo-user/my-clips")
    assert repo["secrets"] == {} and sum("/assets/" in f for f in repo["files"]) == 8
    assert any("timeout-minutes: 150" in v for f, v in repo["files"].items() if f.endswith(".yml"))

    # An automation from before Google Drive was possible is switched over in its settings
    servers("sql", sql="update automation_configurations set values = values - 'source' - 'use_drive_login' where automation_id in (select id from user_automations where template_id = 'twitch-clips-to-youtube')")
    page.goto(page.url.split("?")[0].rstrip("/") + "/settings")
    assert page.get_by_label("Where the clips come from").input_value() == "twitch"
    page.get_by_label("Where the clips come from").select_option("drive")
    assert page.get_by_label("Google Drive refresh token").count() == 0 and page.get_by_label("Twitch channels", exact=True).count() == 0
    page.screenshot(path="/tmp/drive-form.png", full_page=True)
    settings = page.url
    page.get_by_role("link", name="Connect Google Drive").click()
    page.get_by_text("Nothing in your Drive is changed").wait_for()
    assert page.url.split("?")[0] == settings and page.get_by_label("Where the clips come from").input_value() == "drive"  # unsaved choices survive the login
    page.get_by_label("Link to your Google Drive folder").fill("https://drive.google.com/drive/folders/myClipsFolder1?usp=drive_link")
    page.get_by_label("Streamer's Twitch name").fill("asha plays")
    page.get_by_label("Shorts per day").fill("2")
    page.get_by_role("button", name="Save and redeploy").click()
    page.get_by_text("Use the name from the Twitch address").first.wait_for()
    page.get_by_label("Streamer's Twitch name").fill("asha_plays")
    page.get_by_label("Run it once").check()
    page.get_by_role("button", name="Save and redeploy").click()
    page.wait_for_url(lambda u: not u.endswith("/settings"))
    for _ in range(150):
        ups = servers("logins")["uploads"]
        if len(ups) == 2 and ups[1].get("bytes"):
            break
        page.wait_for_timeout(1000)
    assert ups[1]["snippet"]["title"] == "Best save | asha_plays #shorts"
    assert servers("repo", repo="octo-user/my-clips")["secrets"] == {}


def test_channel_logins_become_ordinary_secrets(page, account, servers):
    account("Omar")
    connect(page)
    page.goto(f"{SITE}/automations/uptime-monitor/deploy")
    page.get_by_label("Websites to check").fill("http://127.0.0.1:9/")
    page.get_by_label("Send messages to").select_option("slack")
    page.get_by_role("link", name="Connect Slack").click()
    page.get_by_text("Slack is connected as Acme, #alerts.").wait_for()
    assert page.get_by_label("Send messages to").input_value() == "slack"
    assert page.get_by_label("Use my saved connection").is_checked()
    page.get_by_label("Create a repository").check()
    page.get_by_label("Repository name").fill("login-slack")
    page.get_by_role("button", name="Deploy", exact=True).click()
    page.wait_for_url("**/dashboard/automations/*")
    wait_status(page, "Successful")
    s = servers("logins")
    assert list(servers("repo", repo="octo-user/login-slack")["secrets"].values()) == [f"{s['hooks']}/slack"]
    assert s["posts"][-1]["path"] == "/slack"


def test_disconnect_withdraws_access(page, account, servers):
    account("Pia")
    for service in ("google_sheets", "youtube"):
        page.goto(f"{SITE}/api/connect/{service}")
        page.get_by_text("is connected.").wait_for()
    before = len(servers("logins")["revoked"])
    for name, revoked in (("Google Sheets", 0), ("YouTube", 1)):  # Google withdraws both at once, so only the last one may ask for it
        card = page.get_by_role("listitem").filter(has=page.get_by_role("heading", name=name))
        card.get_by_role("button", name="Disconnect").click()
        card.get_by_role("button", name="Yes, disconnect").click()
        page.get_by_text("Disconnected.").first.wait_for()
        assert len(servers("logins")["revoked"]) - before == revoked, name
        page.reload()
    assert servers("sql", sql="select count(*)::int n from integration_credentials c join user_integrations i on i.id = c.user_integration_id join auth.users u on u.id = i.user_id where u.email like 'pia-%'")[0]["n"] == 0


def test_a_slow_repository_list_keeps_the_choice(page, account, servers):
    account("Zara")
    connect(page)
    page.route("**/api/github/repos", lambda route: (page.wait_for_timeout(1500), route.fulfill(json={"repos": [{"name": "octo-user/my-automations", "private": True}]})))
    page.goto(f"{SITE}/automations/uptime-monitor/deploy")
    page.get_by_label("Create a repository").click()
    page.get_by_label("Repository name").fill("fresh")
    page.wait_for_timeout(2500)
    assert page.get_by_label("Create a repository").is_checked() and page.get_by_label("Repository name").input_value() == "fresh"


def test_a_short_needs_no_key_and_gets_stock_videos_through_the_site(page, account, servers):
    account("Tara")
    connect(page)
    page.goto(f"{SITE}/automations/topic-to-youtube-short/deploy")
    page.get_by_label("What your channel is about").select_option("ocean")
    page.get_by_role("link", name="Connect YouTube").click()
    page.get_by_text("YouTube is connected as me@example.com.").wait_for()
    assert page.get_by_label("What your channel is about").input_value() == "ocean" and page.get_by_label("Pexels API key").count() == 0 and page.get_by_label("AI API key").count() == 0
    page.screenshot(path="/tmp/topic-form.png", full_page=True)
    page.get_by_label("Create a repository").check()
    page.get_by_label("Repository name").fill("my-shorts")
    page.get_by_label("Run it once").uncheck()
    page.get_by_role("button", name="Deploy", exact=True).click()
    page.wait_for_url("**/dashboard/automations/*")
    page.get_by_text("Active").first.wait_for(timeout=60000)
    repo = servers("repo", repo="octo-user/my-shorts")
    path = next(f for f in repo["files"] if f.startswith(".github/workflows/"))
    assert repo["secrets"] == {} and "actions/cache@" in repo["files"][path] and "/models" in repo["files"][path] and "upload-artifact" in repo["files"][path]
    token = servers("identity", repo="octo-user/my-shorts", workflow=path, aud=SITE)["token"]
    get = lambda t: page.request.get(f"{SITE}/api/stock?query=deep%20sea", headers={"Authorization": f"Bearer {t}"})
    r = get(token)
    assert r.status == 200 and r.json()["videos"][0]["video_files"][0]["height"] == 1920 and "site-pexels-key" not in r.text()
    get(token)
    assert servers("logins").get("stock", 0) <= 1  # the second answer is our copy, which even survives a restart
    assert get("nonsense").status == 401 and get(servers("identity", repo="octo-user/my-shorts", workflow=path, aud=SITE, stranger=True)["token"]).status == 401
