"""Starts the production build of the site against the stand-ins, then drives it with a real browser."""
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
BASE = int(os.environ.get("TEST_PORT", 4600))
SITE, PLAIN = f"http://localhost:{BASE}", f"http://localhost:{BASE + 4}"
KEYS = ["NEXT_PUBLIC_SUPABASE_URL", "NEXT_PUBLIC_SUPABASE_ANON_KEY", "SUPABASE_SERVICE_ROLE_KEY", "GITHUB_CLIENT_ID", "GITHUB_CLIENT_SECRET", "ENCRYPTION_KEY"]


def control(path, **data):
    req = urllib.request.Request(f"http://127.0.0.1:{BASE + 3}/{path}", json.dumps(data).encode())
    try:
        return json.loads(urllib.request.urlopen(req, timeout=20).read())
    except urllib.error.HTTPError as exc:
        raise AssertionError(f"The stand-in failed at {path}: {exc.read().decode()[:600]}") from exc


@pytest.fixture(scope="session")
def servers():
    subprocess.run([str(ROOT / "scripts/test-db.sh")], check=True)
    fakes = subprocess.Popen(["node", "tests/support/servers.mjs"], cwd=ROOT, stdout=subprocess.PIPE, text=True, env={**os.environ, "TEST_PORT": str(BASE)})
    env = json.loads(fakes.stdout.readline())
    env |= {"APP_URL": SITE, "GITHUB_CLIENT_ID": "test-client", "GITHUB_CLIENT_SECRET": "test-client-secret", "ENCRYPTION_KEY": "BwcHBwcHBwcHBwcHBwcHBwcHBwcHBwcHBwcHBwcHBwc="}
    log = open("/tmp/e2e-site.log", "w")
    start = lambda port, extra: subprocess.Popen(["node", "node_modules/next/dist/bin/next", "start", "-p", str(port)], cwd=ROOT, stdout=log, stderr=log, env={**os.environ, **extra})
    site, plain = start(BASE, env), start(BASE + 4, {"APP_URL": PLAIN, **{k: "" for k in KEYS}})
    for url in (SITE, PLAIN):
        for _ in range(80):
            try:
                urllib.request.urlopen(url, timeout=5)
                break
            except OSError:
                time.sleep(0.25)
    yield control
    for p in (site, plain, fakes):
        p.kill()


@pytest.fixture(scope="session")
def browser():
    with sync_playwright() as p:
        b = p.chromium.launch()
        yield b
        b.close()


@pytest.fixture
def page(browser, servers):
    """Fails a test when the page reports a script error or a content policy violation."""
    context = browser.new_context(viewport={"width": 1280, "height": 900}, timezone_id="Asia/Kolkata", accept_downloads=True)
    context.set_default_timeout(15000)
    p = context.new_page()
    problems = []
    p.on("pageerror", lambda e: problems.append(str(e)))
    p.on("console", lambda m: problems.append(m.text) if m.type == "error" and "Failed to load resource" not in m.text else None)
    yield p
    context.close()
    assert not problems, problems


@pytest.fixture
def account(page):
    def make(name):
        email = f"{name.lower()}-{time.time_ns()}@test.example"
        page.goto(f"{SITE}/signup")
        page.get_by_label("Name").fill(name)
        page.get_by_label("Email").fill(email)
        page.get_by_label("Password").fill("a-long-password")
        page.get_by_role("button", name="Create account").click()
        page.wait_for_url("**/dashboard")
        return email
    return make
