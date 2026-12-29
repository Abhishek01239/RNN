"""The edition without a server: every page, and both downloads, from plain files."""
import functools
import http.server
import json
import subprocess
import threading
import zipfile

import pytest
from playwright.sync_api import expect

from conftest import ROOT


@pytest.fixture(scope="module")
def site():
    subprocess.run(["npm", "run", "build:site"], cwd=ROOT, check=True, capture_output=True)
    quiet = type("Quiet", (http.server.SimpleHTTPRequestHandler,), {"log_message": lambda *_: None})
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(quiet, directory=str(ROOT / "dist-site")))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/"
    server.shutdown()


@pytest.fixture(params=[360, 1280])
def view(request, browser, site):
    p = browser.new_page(viewport={"width": request.param, "height": 800}, timezone_id="Asia/Kolkata", accept_downloads=True)
    p.set_default_timeout(8000)
    problems = []
    p.on("pageerror", lambda e: problems.append(str(e)))
    p.on("console", lambda m: problems.append(m.text) if m.type == "error" else None)
    p.goto(site)
    yield p
    p.close()
    assert not problems, problems


def test_every_link_opens_a_page_that_fits(view, site):
    ids = [p.parent.name for p in (ROOT / "templates").glob("*/*/metadata.json")]
    seen, todo = set(), {"#home", *(f"#{kind}-{i}" for i in ids for kind in ("a", "setup", "source"))}
    while todo:
        h = todo.pop()
        seen.add(h)
        view.goto("about:blank"); view.goto(site + h)
        view.locator("#root header").first.wait_for()
        view.locator("main h1").wait_for()
        assert "This page does not exist" not in view.locator("main").inner_text(), h
        assert view.evaluate("document.documentElement.scrollWidth <= innerWidth"), h
        links = view.eval_on_selector_all("a[href]", "a => a.map(x => x.getAttribute('href'))")
        assert not [x for x in links if x.startswith("/") and not x.startswith("/api/templates/") and x not in ("/automations/uptime-monitor", "/docs/vps", "/automations/website-form-to-google-sheets")], h
        todo |= {x for x in links if x.startswith("#") and x not in ("#main", "#setup")} - seen
    assert len(seen) > 70


def test_search_then_github_folder_runs(view, tmp_path):
    view.get_by_role("search").get_by_role("searchbox").fill("excel")
    view.get_by_role("button", name="Search").click()
    view.get_by_text("for “excel”").wait_for()
    view.get_by_role("link", name="Excel to CSV Converter").first.click()
    with view.expect_download() as d:
        view.get_by_role("link", name="Download ZIP").click()
    assert "excel-to-csv/main.py" in zipfile.ZipFile(d.value.path()).namelist()
    view.evaluate("location.hash = 'setup-uptime-monitor'")
    view.get_by_label("Websites to check").fill("http://127.0.0.1:9/")
    view.get_by_label("Send messages to").select_option("discord")
    view.reload()
    expect(view.get_by_label("Websites to check")).to_have_value("http://127.0.0.1:9/")
    with view.expect_download() as d:
        view.get_by_role("button", name="Download GitHub folder").click()
    view.get_by_text("AUTO_DISCORD_WEBHOOK_URL").wait_for()
    z = zipfile.ZipFile(d.value.path())
    z.extractall(tmp_path)
    flow = (tmp_path / ".github/workflows/uptime-monitor.yml").read_text()
    assert "Asia/Kolkata" in flow and "secrets.AUTO_DISCORD_WEBHOOK_URL" in flow and "AUTO_DISCORD_WEBHOOK_URL" in (tmp_path / "SETUP.md").read_text()
    folder = tmp_path / "automations/uptime-monitor"
    cfg = json.loads((folder / "config.json").read_text())
    (folder / "config.json").write_text(json.dumps(cfg | {"channel": "none"}))
    out = subprocess.run(["python3", "main.py"], cwd=folder, capture_output=True, text=True)
    assert out.returncode == 0 and "| Down |" in out.stdout


def test_uploaded_file_reaches_the_docker_folder(view):
    view.evaluate("location.hash = 'setup-excel-to-csv'")
    view.get_by_text("Your own server", exact=True).click()
    view.get_by_label("Excel file").set_input_files({"name": "my book.xlsx", "mimeType": "application/octet-stream", "buffer": bytes(range(256))})
    with view.expect_download() as d:
        view.get_by_role("button", name="Download Docker folder").click()
    z = zipfile.ZipFile(d.value.path())
    assert z.read("excel-to-csv/automation/files/my-book.xlsx") == bytes(range(256))
