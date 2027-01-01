"""Runs each template exactly as it is deployed: main.py plus only the shared files it declares.

A local HTTP server plays every outside service, so no test uses the internet or a real account.
"""
import contextlib
import io
import json
import os
import runpy
import shutil
import subprocess
import sys
import threading
from email.message import EmailMessage
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TEMPLATES = {p.parent.name: p.parent for p in (ROOT / "templates").glob("*/*/metadata.json")}
PG = os.environ.get("TEST_DATABASE_URL", "postgresql://postgres@127.0.0.1:54329/postgres")


class Server:
    """Routes are set per test: {"GET /path": response or function(request)}."""

    def __init__(self):
        self.routes, self.calls = {}, []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def handle_any(self):
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                path = self.path.split("?")[0]
                call = {"method": self.command, "path": path, "query": self.path.partition("?")[2],
                        "headers": dict(self.headers), "body": body}
                outer.calls.append(call)
                answer = outer.routes.get(f"{self.command} {path}", (404, "not found"))
                answer = answer(call) if callable(answer) else answer
                status, data, *extra = answer if isinstance(answer, tuple) else (200, answer)
                raw = data if isinstance(data, bytes) else data.encode() if isinstance(data, str) else json.dumps(data).encode()
                self.send_response(status)
                for k, v in (extra[0] if extra else {}).items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            do_GET = do_POST = do_PUT = do_DELETE = handle_any

            def log_message(self, *_):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def sent(self, path):
        return [json.loads(c["body"]) for c in self.calls if c["path"] == path and c["body"]]


@pytest.fixture
def server():
    s = Server()
    yield s
    s.httpd.shutdown()


@pytest.fixture
def deploy(tmp_path, monkeypatch, server):
    """deploy(id, config, secrets) returns run() -> (exit code, printed text); repeat run() for later runs."""

    def make(template, config, secrets=None, files=None):
        folder = tmp_path / template
        folder.mkdir()
        meta = json.loads((TEMPLATES[template] / "metadata.json").read_text())
        shutil.copy(TEMPLATES[template] / "main.py", folder)
        for name in meta["shared"]:
            shutil.copy(ROOT / "templates/_shared" / f"{name}.py", folder)
        for name in meta.get("assets", []):
            shutil.copytree(ROOT / "templates/_assets" / name, folder / "assets")
        for name, data in (files or {}).items():
            (folder / "files").mkdir(exist_ok=True)
            (folder / "files" / name).write_bytes(data)
        (folder / "config.json").write_text(json.dumps(config))
        env = {"AUTOMATION_DIR": str(folder), "AUTOMATION_BACKOFF": "0", "TELEGRAM_API": server.url,
               "SHEETS_API": server.url, "PINTEREST_API": server.url, "YOUTUBE_API": server.url,
               "GOOGLE_TOKEN_API": server.url + "/token", "ARXIV_API": server.url + "/arxiv",
               "TWITCH_API": server.url, "DRIVE_API": server.url, "COMMONS_API": server.url + "/commons", "WIKIPEDIA_API": server.url + "/wiki", "YOUTUBE_ANALYTICS_API": server.url, "TWITCH_ID_API": server.url + "/id"}
        env |= {"SECRET_" + k.upper(): v for k, v in (secrets or {}).items()}
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        monkeypatch.syspath_prepend(str(folder))

        def run():
            for name in [p.stem for p in (ROOT / "templates/_shared").glob("*.py")]:
                sys.modules.pop(name, None)
            out = io.StringIO()
            code = 0
            with contextlib.redirect_stdout(out):
                try:
                    runpy.run_path(str(folder / "main.py"), run_name="__main__")
                except SystemExit as exc:
                    code = exc.code or 0
            return code, out.getvalue()

        run.folder, run.config = folder, lambda c: (folder / "config.json").write_text(json.dumps(c))
        return run

    return make


@pytest.fixture(scope="session")
def service_key():
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    key = rsa.generate_private_key(65537, 2048)
    pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    return lambda url: json.dumps({"type": "service_account", "client_email": "bot@test.example", "token_uri": url + "/token",
                                   "private_key": pem.decode(), "private_key_id": "1", "project_id": "test"})


class SheetFake:
    def __init__(self, server, rows, tab="Sheet1"):
        self.rows = rows
        base = "/v4/spreadsheets/sheet123"
        rng = base + f"/values/%27{tab}%27"
        server.routes |= {
            "POST /token": {"access_token": "t", "expires_in": 3600, "token_type": "Bearer"},
            f"GET {rng}": lambda _: {"values": self.rows},
            f"POST {rng}:append": self.append,
            f"GET {base}": {"sheets": [{"properties": {"sheetId": 7, "title": tab}}]},
            f"POST {base}:batchUpdate": self.batch}

    def append(self, call):
        assert "valueInputOption=RAW" in call["query"]
        self.rows += json.loads(call["body"])["values"]
        return {}

    def batch(self, call):
        for req in json.loads(call["body"])["requests"]:
            r = req["deleteDimension"]["range"]
            assert r["sheetId"] == 7
            del self.rows[r["startIndex"]:r["endIndex"]]
        return {}


@pytest.fixture
def sheet(server):
    return lambda rows: SheetFake(server, rows)


@pytest.fixture
def imap(monkeypatch):
    """A stand-in for the IMAP connection with the commands the templates use."""
    import imaplib

    class Fake:
        error = imaplib.IMAP4.error
        mails, copies, readonly = {}, [], None

        def __init__(self, host, port, timeout, ssl_context):
            assert ssl_context.check_hostname

        def login(self, user, password):
            if password != "app-pass-1":
                raise imaplib.IMAP4.error("AUTHENTICATIONFAILED")

        def select(self, folder, readonly):
            Fake.readonly = readonly
            return "OK", [b"1"]

        def response(self, _):
            return "UIDVALIDITY", [b"99"]

        def create(self, folder):
            return "NO", []

        def uid(self, command, *args):
            if command == "SEARCH":
                found = [u for u, m in self.mails.items()
                         if "FROM" not in args or args[args.index("FROM") + 1].strip('"') in m["From"]]
                return "OK", [" ".join(found).encode()]
            if command == "FETCH":
                assert "PEEK" in args[1]
                return "OK", [(b"1 (BODY[]", self.mails[args[0]].as_bytes()), b")"]
            assert command == "COPY" and Fake.readonly is False
            Fake.copies.append(args)
            return "OK", []

        def logout(self):
            pass

    Fake.mails, Fake.copies = {}, []
    monkeypatch.setattr(imaplib, "IMAP4_SSL", Fake)

    def add(uid, sender, subject, body="Hello", attachments=()):
        m = EmailMessage()
        m["From"], m["To"], m["Subject"], m["Date"] = sender, "me@test.example", subject, "Mon, 28 Dec 2026 10:00:00 +0000"
        m.set_content(body)
        for name, data in attachments:
            m.add_attachment(data, maintype="application", subtype="octet-stream", filename=name)
        Fake.mails[str(uid)] = m

    Fake.add = staticmethod(add)
    return Fake


@pytest.fixture(scope="session")
def pg():
    import psycopg
    subprocess.run([str(ROOT / "scripts/test-db.sh")], check=True)
    for name in ("tpl_a", "tpl_b"):
        with psycopg.connect(PG, autocommit=True) as c:
            c.execute(f"drop database if exists {name} with (force)")
            c.execute(f"create database {name}")
    base = PG.rsplit("/", 1)[0]
    return base + "/tpl_a", base + "/tpl_b"
