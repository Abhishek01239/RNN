"""Google Sheets with the owner's login, or with a service account that only sees sheets you share with it."""
from __future__ import annotations

import json
import os
import re
from typing import Any
from urllib.parse import quote

import requests
from google.auth.transport.requests import AuthorizedSession
from google.oauth2 import service_account

from runtime import AutomationError, login_token, need, request, secret

SCOPE = "https://www.googleapis.com/auth/spreadsheets"


class Sheet:
    def __init__(self, cfg: dict[str, Any]) -> None:
        token = login_token()
        if token:
            self.http = requests.Session()
            self.http.headers["Authorization"] = f"Bearer {token}"
        else:
            self.http = self._service_account()
        raw = str(need(cfg, "spreadsheet_id"))
        match = re.search(r"/d/([\w-]+)", raw)
        self.id = match.group(1) if match else raw.strip()
        self.tab = str(need(cfg, "worksheet_name"))
        self.root = os.environ.get("SHEETS_API", "https://sheets.googleapis.com") + f"/v4/spreadsheets/{quote(self.id)}"

    @staticmethod
    def _service_account() -> AuthorizedSession:
        try:
            info = json.loads(secret("google_service_account"))
            creds = service_account.Credentials.from_service_account_info(info, scopes=[SCOPE])
        except (ValueError, KeyError) as exc:
            raise AutomationError("The Google service account key is not a valid JSON key file") from exc
        return AuthorizedSession(creds)

    def _range(self, cells: str = "") -> str:
        name = "'" + self.tab.replace("'", "''") + "'"
        return quote(name + (f"!{cells}" if cells else ""), safe="")

    def _call(self, method: str, path: str, **kw: Any) -> Any:
        return request(method, self.root + path, session=self.http, what="Google Sheets", **kw).json()

    def rows(self) -> list[list[str]]:
        data = self._call("GET", f"/values/{self._range()}", params={"valueRenderOption": "FORMULA"})
        return data.get("values", [])

    def append(self, rows: list[list[Any]]) -> None:
        # RAW keeps text from strangers as text: "=IMPORTDATA(...)" is never run as a formula
        if rows:
            self._call("POST", f"/values/{self._range()}:append",
                       params={"valueInputOption": "RAW", "insertDataOption": "INSERT_ROWS"}, json={"values": rows})

    def ensure_header(self, header: list[str]) -> list[str]:
        existing = self.rows()[:1]
        if existing and any(str(c).strip() for c in existing[0]):
            return [str(c) for c in existing[0]]
        self.append([header])
        return header

    def delete_rows(self, indexes: list[int]) -> None:
        """Delete rows by zero-based index, bottom first so that indexes stay correct."""
        meta = self._call("GET", "", params={"fields": "sheets.properties(sheetId,title)"})
        sheet_id = next((s["properties"]["sheetId"] for s in meta["sheets"] if s["properties"]["title"] == self.tab), None)
        if sheet_id is None:
            raise AutomationError(f"The spreadsheet has no tab named '{self.tab}'")
        reqs = [{"deleteDimension": {"range": {"sheetId": sheet_id, "dimension": "ROWS",
                 "startIndex": i, "endIndex": i + 1}}} for i in sorted(indexes, reverse=True)]
        if reqs:
            self._call("POST", ":batchUpdate", json={"requests": reqs})
