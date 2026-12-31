import io
import re
import zipfile

import pytest

from conftest import PLAIN, SITE

PAGES = ["/", "/explore", "/categories", "/automations/uptime-monitor", "/automations/email-classification/source", "/automations/uptime-monitor/deploy", "/deployment",
         "/docs", "/docs/security", "/community", "/pricing", "/integrations", "/login", "/signup"]


@pytest.mark.parametrize("site", [SITE, PLAIN])
@pytest.mark.parametrize("width", [360, 1280])
def test_pages_load_and_fit(page, site, width):
    page.set_viewport_size({"width": width, "height": 800})
    for path in PAGES:
        assert page.goto(site + path).status == 200, path
        assert page.locator("h1").count() == 1, path
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), f"{path} is wider than {width}px"


def test_every_internal_link_works(page):
    seen, todo = set(), ["/"]
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        seen.add(path)
        res = page.request.get(SITE + path, max_redirects=5)
        assert res.status == 200, path
        if "text/html" in res.headers["content-type"]:
            todo += [h for h in re.findall(r'<a [^>]*?href="(/[^"#]*)"', res.text()) if not h.startswith("/api/github") and "?" not in h]
    assert len(seen) > 80 and "/docs/local-agent" in seen


def test_search_and_filters(page):
    page.goto(SITE)
    page.get_by_role("search").get_by_role("searchbox").fill("excel")
    page.get_by_role("button", name="Search").click()
    page.wait_for_url("**/explore?q=excel")
    assert page.get_by_role("heading", level=3).first.inner_text() == "Excel to CSV Converter"
    page.get_by_text("Filter and sort").click()
    page.get_by_role("searchbox").fill("")
    page.get_by_label("Category").select_option("youtube")
    page.get_by_role("button", name="Apply").click()
    assert page.get_by_text("3 automations").is_visible()
    page.goto(f"{SITE}/explore?q=zzzz")
    assert page.get_by_text("Nothing matches").is_visible()


def test_docker_download_without_an_account(page):
    page.goto(f"{PLAIN}/automations/uptime-monitor/deploy")
    page.get_by_text("Your own server", exact=True).click()
    page.get_by_role("button", name="Download Docker folder").click()
    assert page.get_by_text("Enter a value").is_visible()
    page.get_by_label("Websites to check").fill("https://example.com")
    page.get_by_label("Send messages to").select_option("telegram")
    page.get_by_label("Telegram chat ID").fill("42")
    with page.expect_download() as d:
        page.get_by_role("button", name="Download Docker folder").click()
    files = zipfile.ZipFile(io.BytesIO(open(d.value.path(), "rb").read()))
    env = files.read("uptime-monitor/.env.example").decode()
    assert "SECRET_TELEGRAM_BOT_TOKEN=''" in env and "DISCORD" not in env and "TZ=Asia/Kolkata" in env
    assert b'"telegram_chat_id": "42"' in files.read("uptime-monitor/automation/config.json")


def test_mobile_menu_and_dark_mode(page):
    page.set_viewport_size({"width": 390, "height": 800})
    page.goto(SITE)
    page.get_by_role("button", name="Open menu").click()
    page.get_by_label("Menu", exact=True).get_by_role("link", name="Pricing").click()
    page.wait_for_url("**/pricing")
    assert page.get_by_label("Menu", exact=True).count() == 0
    dark = "document.documentElement.classList.contains('dark')"
    before = page.evaluate(dark)
    page.get_by_role("button", name="Switch between light and dark").click()
    page.reload()
    assert page.evaluate(dark) != before


def test_security_headers_and_guards(page, servers):
    r = page.request
    h = r.get(SITE).headers
    assert "frame-ancestors 'none'" in h["content-security-policy"] and h["x-content-type-options"] == "nosniff" and "x-powered-by" not in h
    assert r.post(f"{SITE}/api/auth", data={"action": "logout"}, headers={"Origin": "https://evil.example"}).status == 403
    assert r.post(f"{SITE}/api/auth", data={"action": "logout"}).status == 403  # no Origin at all
    ok = {"Origin": SITE}
    for method, path in [("post", "/api/automations"), ("patch", "/api/account"), ("delete", "/api/integrations/github"), ("post", "/api/community")]:
        assert getattr(r, method)(SITE + path, data={}, headers=ok).status == 401, path
    assert r.post(f"{SITE}/api/admin", data={"action": "sync_templates"}, headers=ok).status == 401
    assert "/login?next=%2Fdashboard" in page.goto(f"{SITE}/dashboard").url
    assert page.request.get(f"{SITE}/admin").status == 404
    assert r.get(f"{SITE}/automations/uptime-monitor/source?file=__proto__").status == 200
