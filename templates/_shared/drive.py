"""Video files from one Google Drive folder. It only reads: nothing in Drive is changed or deleted."""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from runtime import AutomationError, log, login_token, request, secret

FOLDER = "application/vnd.google-apps.folder"
MOST_MINUTES, MOST_MB = 20, 1500


class Drive:
    def __init__(self) -> None:
        self.api = os.environ.get("DRIVE_API", "https://www.googleapis.com")

    def headers(self) -> dict[str, str]:
        """Asked for each time, because a token ends after an hour and a run can take longer."""
        token = login_token("use_drive_login")
        if not token:
            url = os.environ.get("GOOGLE_TOKEN_API", "https://oauth2.googleapis.com/token")
            token = request("POST", url, what="Google Drive sign-in", data={"client_id": secret("drive_client_id"), "client_secret": secret("drive_client_secret"),
                                                                            "refresh_token": secret("drive_refresh_token"), "grant_type": "refresh_token"}).json()["access_token"]
            os.environ["SECRET_DRIVE_ACCESS"] = token  # so it is removed from the log
        return {"Authorization": f"Bearer {token}"}

    def _get(self, path: str, params: dict[str, Any], headers: dict[str, str]) -> Any:
        res = request("GET", f"{self.api}/drive/v3/{path}", params={"supportsAllDrives": "true", **params}, headers=headers, ok=(403, 404), what="Google Drive")
        if res.status_code == 404:
            raise AutomationError("Google Drive has no such folder, or this Google account cannot open it. Check the folder link in the settings.")
        if res.status_code == 403:
            off = "accessNotConfigured" in res.text or "SERVICE_DISABLED" in res.text
            raise AutomationError("The Google Drive API is switched off in the Google Cloud project behind this login. Its owner must enable it." if off
                                  else "Google Drive refused access. Log in to Google Drive again and tick every box.")
        return res.json()

    def _list(self, folder: str, headers: dict[str, str]) -> list[dict[str, Any]]:
        out, page = [], ""
        for _ in range(10):
            data = self._get("files", {"q": f"'{folder}' in parents and trashed = false and (mimeType contains 'video/' or mimeType = '{FOLDER}')", "orderBy": "createdTime", "pageSize": 1000,
                                       "includeItemsFromAllDrives": "true", "fields": "nextPageToken,files(id,name,mimeType,size,createdTime,videoMediaMetadata(durationMillis),capabilities(canDownload))",
                                       **({"pageToken": page} if page else {})}, headers)
            out += data.get("files", [])
            page = data.get("nextPageToken") or ""
            if not page:
                break
        return out

    def videos(self, link: str, streamer: str) -> list[dict[str, Any]]:
        """The videos of the folder, and of the folders in it, which are named after a streamer. The oldest come first."""
        found = re.search(r"(?:/folders/|[?&]id=)([\w-]{10,})", link) or re.fullmatch(r"\s*([\w-]{10,})\s*", link)
        if not found:
            raise AutomationError("This is not a link to a Google Drive folder. Open the folder in Drive and copy its address.")
        headers = self.headers()
        if self._get(f"files/{found[1]}", {"fields": "mimeType"}, headers).get("mimeType") != FOLDER:
            raise AutomationError("This link opens a file. Use the link of the folder that holds your clips.")
        out = []
        for item in self._list(found[1], headers):
            if item["mimeType"] != FOLDER:
                out.append(item | {"streamer": streamer})
            elif re.fullmatch(r"@?\w{2,25}", item["name"].strip(), re.ASCII):
                out += [f | {"streamer": item["name"].strip().lstrip("@")} for f in self._list(item["id"], headers) if f["mimeType"] != FOLDER]
            else:
                log(f"Skipped the folder '{item['name']}': name it after the streamer's Twitch name.")
        ready = []
        for f in sorted(out, key=lambda f: f.get("createdTime", "")):
            seconds = int((f.get("videoMediaMetadata") or {}).get("durationMillis") or 0) / 1000
            if not f.get("capabilities", {}).get("canDownload", True):
                log(f"Skipped '{f['name']}': its owner does not allow downloads.")
            elif seconds > MOST_MINUTES * 60 or int(f.get("size") or 0) > MOST_MB * 1024 * 1024:
                log(f"Skipped '{f['name']}': use files of up to {MOST_MINUTES} minutes and {MOST_MB} MB.")
            elif 0 < seconds < 8:
                log(f"Skipped '{f['name']}': it is shorter than 8 seconds.")
            else:
                ready.append(f)
        return ready

    def save(self, file: dict[str, Any], path: Path) -> Path:
        with request("GET", f"{self.api}/drive/v3/files/{file['id']}", params={"alt": "media", "supportsAllDrives": "true"}, headers=self.headers(), stream=True, timeout=300, what="Google Drive") as res, path.open("wb") as out:
            for chunk in res.iter_content(1024 * 1024):
                out.write(chunk)
        return path
