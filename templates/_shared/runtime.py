"""Shared helpers for every automation: config, secrets, HTTP, state, logging.

This file is copied next to main.py at deployment time, so a deployed automation
has no dependency on the platform that generated it.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable

import requests

BASE = Path(os.environ.get("AUTOMATION_DIR") or Path(__file__).resolve().parent)
OUTPUT = BASE / "output"


class AutomationError(Exception):
    """A problem the user can fix. Shown as one clear line, without a traceback."""


def _secret_values() -> list[str]:
    values = []
    for name, value in os.environ.items():
        if not name.startswith("SECRET_"):
            continue
        # Multi-line secrets (service account keys) are masked line by line too.
        values += [value, *[line.strip() for line in value.splitlines()]]
    return sorted({v for v in values if len(v) >= 6}, key=len, reverse=True)


def redact(text: Any) -> str:
    out = str(text)
    for value in _secret_values():
        out = out.replace(value, "***")
    return out


def log(message: Any) -> None:
    print(redact(message), flush=True)


def config() -> dict[str, Any]:
    path = BASE / "config.json"
    if not path.exists():
        raise AutomationError("config.json is missing. Redeploy the automation or copy config.example.json.")
    try:
        data = json.loads(path.read_text("utf-8"))
    except json.JSONDecodeError as exc:
        raise AutomationError(f"config.json is not valid JSON: {exc}") from exc
    return data


def need(cfg: dict[str, Any], key: str) -> Any:
    value = cfg.get(key)
    if value is None or value == "" or value == []:
        raise AutomationError(f"The setting '{key}' is empty. Edit the configuration and redeploy.")
    return value


def secret(key: str, required: bool = True) -> str:
    value = os.environ.get("SECRET_" + key.upper(), "").strip()
    if required and not value:
        raise AutomationError(f"The secret '{key}' is not set. Add it in the automation's configuration.")
    return value


def run_identity() -> tuple[str, str]:
    """The site that deployed this automation, and GitHub's signed statement about this run, made out to that site."""
    ask, proof, site = (os.environ.get(k, "") for k in ("ACTIONS_ID_TOKEN_REQUEST_URL", "ACTIONS_ID_TOKEN_REQUEST_TOKEN", "LOGIN_URL"))
    if not (ask and proof and site):
        raise AutomationError("Account login works only in an automation deployed to GitHub Actions. Redeploy it, or use your own key.")
    return site, request("GET", ask, params={"audience": site}, headers={"Authorization": f"Bearer {proof}"}, what="GitHub identity").json()["value"]


def login_token(setting: str = "use_login") -> str:
    """A short-lived token for the account the owner logged in to, or "" when they use their own key.

    GitHub signs a statement about this run, and the site that deployed it checks the signature. So the
    repository holds no password for the account, and the token stops working by itself.
    """
    if not config().get(setting):
        return ""
    site, signed = run_identity()
    template = json.loads((BASE / "automation.json").read_text("utf-8"))
    res = request("GET", f"{site}/api/connections/token", params={"service": template["logins"][setting]}, headers={"Authorization": f"Bearer {signed}"},
                  ok=(401, 403, 409, 429, 503), what="The account login")
    if not res.ok:
        raise AutomationError(str(res.json().get("error", "The account login failed")))
    token = res.json()["access_token"]
    os.environ["SECRET_" + setting.upper()] = token  # from here on it is removed from everything we print
    if os.environ.get("GITHUB_ACTIONS"):
        print(f"::add-mask::{token}", flush=True)
    return token


def lines(value: Any) -> list[str]:
    """Turn a textarea value into a clean list, ignoring blanks and # comments."""
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    return [s.strip() for s in str(value or "").splitlines() if s.strip() and not s.strip().startswith("#")]


def request(method: str, url: str, *, retries: int = 3, session: Any = None, ok: tuple[int, ...] = (),
            what: str = "", **kwargs: Any) -> requests.Response:
    """HTTP with a timeout, bounded retries, and errors that never contain the full URL.

    Retries happen on 429 for every method (the server did not process the call) and on
    network errors or 5xx only for methods that are safe to repeat.
    """
    if not url.lower().startswith(("https://", "http://")):
        raise AutomationError(f"'{url[:60]}' is not a web address. It must start with https://")
    kwargs.setdefault("timeout", 60)
    client = session or requests
    label = what or re.sub(r"^https?://([^/:?]+).*$", r"\1", url)
    repeatable = method.upper() in {"GET", "HEAD", "PUT", "DELETE"}
    for attempt in range(1, retries + 1):
        try:
            res = client.request(method, url, **kwargs)
        except requests.RequestException as exc:
            if repeatable and attempt < retries:
                time.sleep(min(2 ** attempt, 10) * _speed())
                continue
            raise AutomationError(f"Could not reach {label}: {type(exc).__name__}") from exc
        if res.ok or res.status_code in ok:
            return res
        if attempt < retries and (res.status_code == 429 or (repeatable and res.status_code >= 500)):
            wait = res.headers.get("Retry-After", "")
            time.sleep(min(int(wait) if wait.isdigit() else 2 ** attempt, 60) * _speed())
            continue
        raise AutomationError(f"{label} answered with HTTP {res.status_code}: {redact(res.text[:300])}")
    raise AutomationError(f"{label} did not answer after {retries} attempts")


def _speed() -> float:
    return float(os.environ.get("AUTOMATION_BACKOFF", "1"))


def download(url: str, max_mb: int = 50) -> bytes:
    res = request("GET", url, stream=True)
    data = b""
    for chunk in res.iter_content(65536):
        data += chunk
        if len(data) > max_mb * 1024 * 1024:
            raise AutomationError(f"The file is larger than {max_mb} MB")
    return data


def source_bytes(cfg: dict[str, Any], file_key: str, url_key: str) -> tuple[bytes, str]:
    """Read input from an uploaded file (files/...) or, when that is empty, from a URL."""
    name = cfg.get(file_key)
    if name:
        path = (BASE / str(name)).resolve()
        if not path.is_relative_to((BASE / "files").resolve()) or not path.is_file():
            raise AutomationError(f"The uploaded file '{name}' was not found in the files folder")
        return path.read_bytes(), path.name
    if cfg.get(url_key):
        url = str(cfg[url_key])
        return download(url), url.split("?")[0].rstrip("/").split("/")[-1] or "input"
    raise AutomationError("Upload a file or enter a file URL in the configuration")


def safe_name(name: str, fallback: str = "file") -> str:
    """A file name that cannot leave the output folder."""
    clean = re.sub(r"[^\w.\- ]+", "_", str(name).replace("\\", "/").split("/")[-1]).strip(" .")
    return clean[:120] or fallback


def write_output(name: str, data: str | bytes) -> Path:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / safe_name(name)
    path.write_bytes(data.encode("utf-8") if isinstance(data, str) else data)
    return path


class State:
    """Small memory between runs, saved to state.json (for example: item ids already handled)."""

    def __init__(self) -> None:
        self.path = BASE / "state.json"
        try:
            self.data = json.loads(self.path.read_text("utf-8"))
        except FileNotFoundError:
            self.data = {}
        except json.JSONDecodeError as exc:
            raise AutomationError("state.json is damaged. Delete it to start fresh.") from exc

    @property
    def is_new(self) -> bool:
        return not self.path.exists()

    def seen(self, item: str) -> bool:
        return str(item) in self.data.get("seen", [])

    def mark(self, item: str) -> None:
        seen = self.data.setdefault("seen", [])
        if str(item) not in seen:
            seen.append(str(item))
        self.data["seen"] = seen[-5000:]
        self.save()

    def save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=1, ensure_ascii=False), "utf-8")
        tmp.replace(self.path)


def summary(markdown: str) -> None:
    """Show a result in the log and on the GitHub Actions run page."""
    log(markdown)
    target = os.environ.get("GITHUB_STEP_SUMMARY")
    if target:
        with open(target, "a", encoding="utf-8") as handle:
            handle.write(redact(markdown) + "\n")


def run(main: Callable[[], Any]) -> None:
    try:
        main()
    except AutomationError as exc:
        log(f"Failed: {exc}")
        if os.environ.get("GITHUB_ACTIONS"):
            log("::error::" + str(exc).replace("%", "%25").replace("\n", "%0A").replace("\r", ""))
        sys.exit(1)
    except Exception:  # unexpected: keep the traceback, without secrets
        log(traceback.format_exc())
        sys.exit(1)
