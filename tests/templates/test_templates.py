import csv
import io
import json

import psycopg
import pytest

from conftest import ROOT, TEMPLATES

TG = {"channel": "telegram", "telegram_chat_id": "42"}
TOKEN = {"telegram_bot_token": "123:SECRETTOKEN"}
SEND = "/bot123:SECRETTOKEN/sendMessage"
MAIL = {"imap_host": "imap.test", "imap_port": 993, "email_address": "me@test.example", "folder": "INBOX"}
PASS = {"email_password": "app-pass-1"}


def ai(server, reply):
    server.routes["POST /v1/chat/completions"] = lambda c: {"choices": [{"message": {"content": reply(json.loads(c["body"])) if callable(reply) else reply}}]}
    return {"ai_base_url": server.url + "/v1", "ai_model": "test-model"}, {"ai_api_key": "sk-test-key-1"}


@pytest.mark.parametrize("name", sorted(TEMPLATES))
def test_package_is_complete(name):
    folder = TEMPLATES[name]
    meta = json.loads((folder / "metadata.json").read_text())
    fields = json.loads((folder / "schema.json").read_text())["fields"]
    source = (folder / "main.py").read_text() + "".join((ROOT / f"templates/_shared/{s}.py").read_text() for s in meta["shared"])
    for field in fields:  # every setting shown to a user is really used by the code
        assert field["key"] in source, f"{field['key']} is never read"
    assert (folder / "README.md").exists() and all("==" in r for r in (folder / "requirements.txt").read_text().split("\n") if r)
    assert ("State()" in (folder / "main.py").read_text()) == meta["persist_state"]
    assert ("write_output(" in (folder / "main.py").read_text()) == (meta["outputs"] != "none")
    compile(source.replace("from __future__ import annotations", ""), name, "exec")


def test_uptime(deploy, server):
    server.routes |= {"GET /ok": "fine", "GET /site": (503, "down"), f"POST {SEND}": {"ok": True}}
    run = deploy("uptime-monitor", {"urls": f"{server.url}/ok\n{server.url}/site", **TG}, TOKEN)
    code, out = run()
    assert code == 0 and "| Down |" in out and "SECRETTOKEN" not in out
    run()  # still down: no second message
    assert len(server.sent(SEND)) == 1 and "Down" in server.sent(SEND)[0]["text"]
    server.routes["GET /site"] = "back"
    run()
    assert "Recovered" in server.sent(SEND)[1]["text"]


def test_uptime_retries_alert_when_sending_failed(deploy, server):
    server.routes |= {"GET /site": (500, ""), f"POST {SEND}": (403, "blocked")}
    run = deploy("uptime-monitor", {"urls": f"{server.url}/site", **TG}, TOKEN)
    code, out = run()
    assert code == 1 and "Telegram answered with HTTP 403" in out and "SECRETTOKEN" not in out
    server.routes[f"POST {SEND}"] = {"ok": True}
    assert run()[0] == 0 and len(server.sent(SEND)) == 2


def test_form_to_sheet(deploy, server, sheet, service_key):
    s = sheet([])
    server.routes["GET /forms"] = {"data": {"items": [{"id": 1, "name": "Asha", "email": "a@x.co"}, {"id": 2, "name": "=IMPORTDATA(1)", "email": None}]}}
    run = deploy("website-form-to-google-sheets", {"spreadsheet_id": "https://docs.google.com/spreadsheets/d/sheet123/edit", "worksheet_name": "Sheet1",
                 "source": "api", "api_url": server.url + "/forms", "items_path": "data.items", "id_field": "id", "columns": "name\nemail"},
                 {"google_service_account": service_key(server.url), "api_token": "tok-123456"})
    assert run()[0] == 0 and run()[0] == 0
    assert s.rows == [["name", "email"], ["Asha", "a@x.co"], ["=IMPORTDATA(1)", ""]]
    assert any(c["headers"].get("Authorization") == "Bearer tok-123456" for c in server.calls)


def test_form_event(deploy, server, sheet, service_key, tmp_path, monkeypatch):
    s = sheet([["email", "Notes"]])
    event = tmp_path / "event.json"
    event.write_text(json.dumps({"client_payload": {"email": "b@x.co"}}))
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(event))
    run = deploy("website-form-to-google-sheets", {"spreadsheet_id": "sheet123", "worksheet_name": "Sheet1", "source": "event", "id_field": "id", "columns": "email"},
                 {"google_service_account": service_key(server.url)})
    assert run()[0] == 0 and s.rows[1] == ["b@x.co", ""]


def test_csv_import(deploy, pg):
    with psycopg.connect(pg[0]) as c:
        c.execute('create table people(id int primary key, name text not null, "Full Age" int)')
        c.execute("insert into people values (1,'Old',1)")
    cfg = {"table": "public.people", "key_column": "id", "csv_file": "files/p.csv", "delimiter": ","}
    run = deploy("csv-database-import", cfg, {"database_url": pg[0]}, {"p.csv": "\ufeffid,name,Full Age\n1,New,30\n2,Zoë,\n".encode()})
    assert run()[0] == 0, run()
    rows = lambda: psycopg.connect(pg[0]).execute("select * from people order by id").fetchall()
    assert rows() == [(1, "New", 30), (2, "Zoë", None)]
    (run.folder / "files/p.csv").write_text("id,name,Full Age\n3,Ok,1\n4,,2\n")
    code, out = run()
    assert code == 1 and "Nothing was imported" in out and len(rows()) == 2
    (run.folder / "files/p.csv").write_text("id,nope\n3,Ok\n")
    assert "no column for: nope" in run()[1]


def test_file_path_cannot_escape(deploy, pg):
    run = deploy("csv-database-import", {"table": "t", "key_column": "id", "csv_file": "files/../config.json"}, {"database_url": pg[0]})
    assert run()[0] == 1 and "not found in the files folder" in run()[1]


@pytest.mark.parametrize("keep,left", [("first", ["A@x.co", "b@x.co"]), ("last", ["b@x.co", "a@x.co "])])
def test_duplicates(deploy, server, sheet, service_key, keep, left):
    s = sheet([["Email", "N"], ["A@x.co", 1], ["b@x.co", 2], ["", 3], ["", 4], ["a@x.co ", 5]])
    cfg = {"spreadsheet_id": "sheet123", "worksheet_name": "Sheet1", "match_columns": "Email", "keep": keep, "delete_rows": False}
    run = deploy("sheet-duplicate-cleaner", cfg, {"google_service_account": service_key(server.url)})
    assert "Preview: 1" in run()[1] and len(s.rows) == 6
    run.config(cfg | {"delete_rows": True})
    assert run()[0] == 0
    assert [r[0] for r in s.rows[1:] if r[0]] == left and len(s.rows) == 5
    assert (run.folder / "output/removed-rows.csv").read_text().count("\n") == 2


def test_excel(deploy):
    import datetime
    from openpyxl import Workbook
    book = Workbook()
    book.active.title = "Sales Q1"
    book.active.append(["Day", "Total", "Note"])
    book.active.append([datetime.datetime(2026, 1, 2), 5.0, "a,b"])
    book.create_sheet("Empty")
    buf = io.BytesIO()
    book.save(buf)
    run = deploy("excel-to-csv", {"excel_file": "files/b.xlsx"}, files={"b.xlsx": buf.getvalue(), "bad.xlsx": b"nope"})
    assert run()[0] == 0
    assert list(csv.reader(open(run.folder / "output/Sales Q1.csv"))) == [["Day", "Total", "Note"], ["2026-01-02", "5", "a,b"]]
    run.config({"excel_file": "files/bad.xlsx"})
    assert run()[0] == 1 and "not an .xlsx workbook" in run()[1]


def test_database_sync(deploy, pg):
    ddl = "create table items(id int primary key, data jsonb, tags text[], updated_at timestamptz not null default now())"
    for url in pg:
        with psycopg.connect(url) as c:
            c.execute(ddl)
    with psycopg.connect(pg[0]) as c:
        c.execute("insert into items select g, '{\"a\":1}', '{x,\"y z\"}', '2026-01-01' from generate_series(1,2500) g")
    run = deploy("database-sync", {"tables": "public.items", "updated_column": "updated_at"}, {"source_url": pg[0], "destination_url": pg[1]})
    code, out = run()
    assert code == 0 and "| 2500 |" in out, out
    with psycopg.connect(pg[0]) as c:
        c.execute("update items set data='{\"a\":2}', updated_at='2026-02-01' where id=7")
    run()
    assert "| 1 |" in run()[1]
    assert psycopg.connect(pg[1]).execute("select data, tags from items where id=7").fetchone() == ({"a": 2}, ["x", "y z"])


def youtube(server):
    server.routes |= {"POST /token": {"access_token": "yt"}, "GET /v.mp4": b"VIDEO" * 1000,
                      "POST /upload/youtube/v3/videos": (200, {}, {"Location": server.url + "/session"}), "PUT /session": {"id": "abc"}}
    return {"youtube_client_id": "client-1", "youtube_client_secret": "secret-1", "youtube_refresh_token": "refresh-1"}


def test_youtube_upload(deploy, server):
    run = deploy("youtube-video-upload", {"video_url": server.url + "/v.mp4", "title": "Hi", "tags": "a\nb", "privacy": "unlisted"}, youtube(server))
    assert "youtu.be/abc" in run()[1] and "already uploaded" in run()[1]
    puts = [c for c in server.calls if c["method"] == "PUT"]
    assert len(puts) == 1 and len(puts[0]["body"]) == 5000
    sent = server.sent("/upload/youtube/v3/videos")[0]
    assert sent["snippet"]["tags"] == ["a", "b"] and sent["status"]["privacyStatus"] == "unlisted"


def test_youtube_schedule(deploy, server):
    secrets = youtube(server)
    server.routes["GET /q.csv"] = f"id,video_url,title,publish_at\n1,{server.url}/v.mp4,Old,2020-01-01T00:00\n2,{server.url}/v.mp4,Next,2099-01-01T18:00:00+05:30\n3,{server.url}/v.mp4,Later,2099-01-02T00:00Z\n"
    run = deploy("youtube-scheduled-publishing", {"queue_url": server.url + "/q.csv", "max_per_run": 1}, secrets)
    code, out = run()
    assert code == 0 and "Skipped because publish_at has passed: 1" in out
    assert server.sent("/upload/youtube/v3/videos")[0]["status"] == {"privacyStatus": "private", "selfDeclaredMadeForKids": False, "publishAt": "2099-01-01T12:30:00Z"}
    run(); run()
    assert [s["snippet"]["title"] for s in server.sent("/upload/youtube/v3/videos")] == ["Next", "Later"]


@pytest.mark.parametrize("template,service", [("sheet-duplicate-cleaner", "google_sheets"), ("youtube-video-upload", "youtube"), ("pinterest-scheduled-publishing", "pinterest")])
def test_account_login(deploy, server, sheet, monkeypatch, template, service):
    """No key anywhere: the run proves itself to the site and borrows a token."""
    fake = sheet([["Email"], ["a"], ["a"]])
    youtube(server)
    server.routes |= {"GET /identity": {"value": "signed-by-github"}, "GET /api/connections/token": {"access_token": "borrowed-token"},
                      "GET /q.csv": "id,image_url,title,publish_at\na,https://x/i.png,Due,2020-01-01T00:00Z\n", "POST /pins": (201, {"id": "9"})}
    run = deploy(template, {"use_login": True, "spreadsheet_id": "sheet123", "worksheet_name": "Sheet1", "match_columns": "Email", "video_url": server.url + "/v.mp4", "title": "Hi",
                            "board_id": "5", "queue_url": server.url + "/q.csv"})
    (run.folder / "automation.json").write_text(json.dumps({"logins": {"use_login": service}}))
    code, out = run()
    assert code == 1 and "Account login works only" in out  # not on GitHub
    for key, value in {"ACTIONS_ID_TOKEN_REQUEST_URL": server.url + "/identity?api-version=2.0", "ACTIONS_ID_TOKEN_REQUEST_TOKEN": "proof", "LOGIN_URL": server.url}.items():
        monkeypatch.setenv(key, value)
    code, out = run()
    assert code == 0 and "borrowed-token" not in out, out
    asked = {c["path"]: c for c in server.calls}
    assert "api-version=2.0" in asked["/identity"]["query"] and "audience=http" in asked["/identity"]["query"]
    assert asked["/api/connections/token"]["query"] == f"service={service}" and asked["/api/connections/token"]["headers"]["Authorization"] == "Bearer signed-by-github"
    assert any(c["headers"].get("Authorization") == "Bearer borrowed-token" for c in server.calls)
    server.routes["GET /api/connections/token"] = (409, {"error": "The login has ended. Log in again."})
    (run.folder / "state.json").unlink(missing_ok=True)
    code, out = run()
    assert code == 1 and "The login has ended. Log in again." in out


def test_pinterest(deploy, server):
    server.routes |= {"GET /q.csv": "id,image_url,title,publish_at,link\na,https://x/i.png,Due,2020-01-01T00:00Z,https://x\nb,https://x/i.png,Not yet,2099-01-01T00:00Z,\n",
                      "POST /oauth/token": {"access_token": "p"}, "POST /pins": (201, {"id": "9"})}
    run = deploy("pinterest-scheduled-publishing", {"board_id": "55", "queue_url": server.url + "/q.csv"},
                 {"pinterest_app_id": "app-id-1", "pinterest_app_secret": "app-secret-1", "pinterest_refresh_token": "refresh-1"})
    assert run()[0] == 0 and "No pins are due" in run()[1]
    assert server.sent("/pins") == [{"board_id": "55", "title": "Due", "link": "https://x", "media_source": {"source_type": "image_url", "url": "https://x/i.png"}}]


def test_social_report(deploy, server):
    subs = ["100", "150"]
    server.routes |= {"GET /youtube/v3/channels": lambda _: {"items": [{"snippet": {"title": "Chan"}, "statistics": {"subscriberCount": subs.pop(0), "viewCount": "5000", "videoCount": "1"}, "contentDetails": {"relatedPlaylists": {"uploads": "UU1"}}}]},
                      "GET /youtube/v3/playlistItems": {"items": [{"contentDetails": {"videoId": "v1"}}]},
                      "GET /youtube/v3/videos": {"items": [{"id": "v1", "snippet": {"title": "Vid", "publishedAt": "2026-01-01"}, "statistics": {"viewCount": "10"}}]}}
    run = deploy("social-performance-report", {"channel_handle": "@chan", "channel": "none"}, {"youtube_api_key": "AIza-key-1"})
    assert "Subscribers: 100\n" in run()[1] and "+50 since last report" in run()[1]
    assert (run.folder / "output/history.csv").read_text().count("\n") == 3
    assert all("AIza" not in c["query"] for c in server.calls)


RSS = "<rss><channel><title>Blog</title>{}</channel></rss>"
ITEM = "<item><title>{0} &amp; co</title><link>https://b/{0}</link><guid>{0}</guid><description>about cats</description></item>"


def test_content_distribution(deploy, server):
    server.routes |= {"GET /feed": RSS.format(ITEM.format("one")), f"POST {SEND}": {"ok": True}}
    run = deploy("content-distribution", {"feeds": server.url + "/feed", "template": "{title}\n{link} ({source})", "max_per_run": 1, **TG}, TOKEN)
    run()
    assert not server.sent(SEND)
    server.routes["GET /feed"] = RSS.format("".join(ITEM.format(n) for n in ("three", "two", "one")))
    run(); run(); run()
    assert [m["text"] for m in server.sent(SEND)] == ["two & co\nhttps://b/two (Blog)", "three & co\nhttps://b/three (Blog)"]


def test_malicious_feed_is_refused(deploy, server):
    server.routes["GET /feed"] = '<!DOCTYPE x [<!ENTITY a "b">]><rss>&a;</rss>'
    code, out = deploy("content-distribution", {"feeds": server.url + "/feed", "template": "{title}", **TG}, TOKEN)()
    assert code == 1 and "not a valid RSS" in out


def test_attachments(deploy, imap):
    imap.add(1, "Shop <bill@shop.co>", "Invoice", attachments=[("../../evil.pdf", b"%PDF"), ("a.exe", b"x")])
    imap.add(2, "other@x.co", "Hi", attachments=[("b.pdf", b"%PDF")])
    run = deploy("email-attachment-downloader", {**MAIL, "sender_filter": "shop.co", "file_types": ["pdf"]}, PASS)
    assert run()[0] == 0
    assert [p.name for p in (run.folder / "output").iterdir()] == ["1-1-evil.pdf"] and imap.readonly is True
    assert "Checked 0 new" in run()[1]


def test_wrong_mail_password(deploy, imap):
    code, out = deploy("email-attachment-downloader", MAIL, {"email_password": "wrong-password"})()
    assert code == 1 and "app password" in out and "wrong-password" not in out


def test_email_to_sheet(deploy, imap, server, sheet, service_key):
    s = sheet([])
    imap.add(5, "Ana <ana@x.co>", "New order", "Hi\nOrder: 1234\nTotal = $20\n")
    run = deploy("email-to-google-sheets", {**MAIL, "spreadsheet_id": "sheet123", "worksheet_name": "Sheet1", "labels": "Order\nTotal"},
                 {**PASS, "google_service_account": service_key(server.url)})
    assert run()[0] == 0 and run()[0] == 0
    assert s.rows[0] == ["Date", "From", "Subject", "Message", "Order", "Total"] and len(s.rows) == 2
    assert s.rows[1][1] == "ana@x.co" and s.rows[1][4:] == ["1234", "$20"]


def test_email_report(deploy, server, monkeypatch):
    import smtplib
    sent = []

    class Smtp:
        def __init__(self, host, port, timeout, context):
            assert context.check_hostname

        def __enter__(self): return self
        def __exit__(self, *_): pass
        def login(self, *_): pass
        def send_message(self, m): sent.append(m)

    monkeypatch.setattr(smtplib, "SMTP_SSL", Smtp)
    server.routes["GET /d.csv"] = 'Item,Price\n<b>Pen</b>,"$1,000"\nCup,20\n'
    run = deploy("scheduled-email-report", {"report_title": "Sales", "csv_url": server.url + "/d.csv", "recipients": "a@x.co\nb@x.co", "row_limit": 5,
                 "smtp_host": "smtp.test", "smtp_port": 465, "email_address": "me@test.example"}, PASS)
    assert run()[0] == 0
    html = sent[0].get_body(("html",)).get_content()
    assert "1,020.00" in html and "&lt;b&gt;Pen" in html and sent[0]["To"] == "a@x.co, b@x.co"


def test_email_classification(deploy, imap, server):
    cfg, key = ai(server, '{"category": "Made up"}')
    imap.add(1, "a@x.co", "Your invoice")
    imap.add(2, "b@x.co", "Lunch?")
    base = {**MAIL, "rules": "Invoices: invoice\nWork: meeting", "apply": False, "use_ai": True, **cfg}
    run = deploy("email-classification", base, {**PASS, **key})
    assert "| Your invoice | Invoices |" in run()[1] and not imap.copies and imap.readonly is True
    run.config(base | {"apply": True})
    assert "| Lunch? | No match |" in run()[1]
    assert imap.copies == [("1", '"Invoices"')]


def test_email_notifications(deploy, imap, server):
    server.routes[f"POST {SEND}"] = {"ok": True}
    imap.add(1, "old@x.co", "Old")
    run = deploy("new-email-notifications", {**MAIL, **TG}, {**PASS, **TOKEN})
    run()
    assert not server.sent(SEND)
    imap.add(2, "boss@x.co", "Urgent")
    run(); run()
    assert len(server.sent(SEND)) == 1 and "Urgent" in server.sent(SEND)[0]["text"] and "Old" not in server.sent(SEND)[0]["text"]


def test_discord_and_slack(deploy, imap, server):
    server.routes |= {"POST /dc": (204, ""), "POST /sl": "ok"}
    for i, (channel, path) in enumerate([("discord", "/dc"), ("slack", "/sl")]):
        run = deploy("new-email-notifications", {**MAIL, "channel": channel}, {**PASS, f"{channel}_webhook_url": server.url + path})
        run()
        imap.add(10 + i, "x@x.co", "<!channel> @everyone")
        assert run()[0] == 0
        import shutil; shutil.rmtree(run.folder)
    assert server.sent("/dc")[0]["allowed_mentions"] == {"parse": []}
    assert "&lt;!channel&gt;" in server.sent("/sl")[0]["text"]


def test_summarizer(deploy, server):
    cfg, key = ai(server, lambda b: "SUMMARY" if "Write a summary" in b["messages"][1]["content"] else "notes")
    run = deploy("document-summarizer", {**cfg, "document_file": "files/d.txt"}, key, {"d.txt": ("Fact number one. " * 1500).encode(), "x.pdf": b"%PDF-1.4 broken"})
    code, out = run()
    assert code == 0 and "SUMMARY" in out and len(server.sent("/v1/chat/completions")) == 4
    run.config({**cfg, "document_file": "files/x.pdf"})
    assert run()[0] == 1


def test_article(deploy, server):
    cfg, key = ai(server, "# Title\n\nText [check]")
    run = deploy("ai-article-generator", {**cfg, "topics": "Cats & dogs\nFish", "audience": "Kids"}, key)
    assert "1 fact(s) to check" in run()[1]
    run()
    assert sorted(p.name for p in (run.folder / "output").iterdir()) == ["cats-dogs.md", "fish.md"]
    assert "Every topic has a draft" in run()[1]


def test_ai_error_hides_key(deploy, server):
    cfg, key = ai(server, "")
    server.routes["POST /v1/chat/completions"] = (401, "bad key sk-test-key-1")
    code, out = deploy("ai-article-generator", {**cfg, "topics": "A", "audience": "B"}, key)()
    assert code == 1 and "HTTP 401" in out and "sk-test-key-1" not in out


def test_text_classification(deploy, server):
    cfg, key = ai(server, lambda b: json.dumps({"labels": ["Good"] * len(json.loads(b["messages"][1]["content"]))}))
    data = "id,text\n" + "\n".join(f"{i},nice" for i in range(25)) + "\n99,\n"
    run = deploy("text-classification", {**cfg, "csv_file": "files/a.csv", "text_column": "text", "labels": "Good\nBad", "max_rows": 100}, key, {"a.csv": data.encode()})
    assert "| Good | 25 |" in run()[1] and len(server.sent("/v1/chat/completions")) == 2
    rows = list(csv.DictReader(open(run.folder / "output/labeled.csv")))
    assert len(rows) == 26 and rows[0]["label"] == "Good" and rows[-1]["label"] == ""


def test_images(deploy, server):
    import base64
    cfg, key = ai(server, "")
    server.routes["POST /v1/images/generations"] = {"data": [{"b64_json": base64.b64encode(b"\x89PNG123").decode()}]}
    run = deploy("ai-image-generation", {**cfg, "prompts": "A cat\nA dog", "style": "Flat", "max_images": 1}, key)
    run(); run()
    assert sorted(p.name for p in (run.folder / "output").iterdir()) == ["a-cat.png", "a-dog.png"]
    assert server.sent("/v1/images/generations")[0]["prompt"] == "A cat. Flat" and "Every prompt" in run()[1]


def test_research(deploy, server):
    cfg, key = ai(server, "Finding [1] and [7].")
    server.routes["GET /arxiv"] = '<feed xmlns="http://www.w3.org/2005/Atom"><title>arXiv</title><entry><id>http://arxiv.org/abs/1</id><title>Paper on solar</title><summary>Text</summary><link href="https://arxiv.org/abs/1" rel="alternate"/></entry></feed>'
    server.routes["GET /feed"] = RSS.format(ITEM.format("solar") + ITEM.format("sports"))
    code, out = deploy("research-report", {**cfg, "topic": "solar cells", "feeds": server.url + "/feed", "use_arxiv": True, "max_sources": 5}, key)()
    assert code == 0 and "1. [Paper on solar](https://arxiv.org/abs/1)" in out and "do not exist: [7]" in out and "sports" not in out


def test_http_retries_then_succeeds(deploy, server):
    answers = [(500, ""), (429, ""), "Item,Price\nA,1\n"]
    server.routes["GET /site"] = lambda _: answers.pop(0)
    run = deploy("csv-database-import", {"table": "t", "key_column": "nope", "csv_url": server.url + "/site"}, {"database_url": "postgresql://x"})
    assert "has no column named 'nope'" in run()[1] and not answers
