"""YouTube uploads with the channel owner's login, or with their own Google project."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import IO, Any

from runtime import AutomationError, login_token, request, secret


def access_token() -> str:
    token = login_token()
    if token:
        return token
    url = os.environ.get("GOOGLE_TOKEN_API", "https://oauth2.googleapis.com/token")
    res = request("POST", url, what="Google sign-in", data={
        "client_id": secret("youtube_client_id"), "client_secret": secret("youtube_client_secret"),
        "refresh_token": secret("youtube_refresh_token"), "grant_type": "refresh_token"})
    return res.json()["access_token"]


def upload(token: str, video_url: str, *, title: str, description: str = "", tags: list[str] | None = None,
           privacy: str = "private", publish_at: str = "", made_for_kids: bool = False) -> str:
    """Copy a video from a URL to YouTube. Returns the video id."""
    with tempfile.TemporaryFile() as handle:
        with request("GET", video_url, stream=True, what="The video link") as src:
            if src.headers.get("Content-Type", "").startswith("text/html"):
                raise AutomationError("The video link opens a web page. Use a direct link to the video file.")
            for chunk in src.iter_content(1024 * 1024):
                handle.write(chunk)
        return _send(token, handle, title, description, tags, privacy, publish_at, made_for_kids)


def upload_file(token: str, path: Path, *, title: str, description: str = "", tags: list[str] | None = None, category: str = "",
                privacy: str = "private", publish_at: str = "", made_for_kids: bool = False) -> str:
    """Upload a video file. Returns the video id."""
    with path.open("rb") as handle:
        handle.seek(0, os.SEEK_END)
        return _send(token, handle, title, description, tags, privacy, publish_at, made_for_kids, category)


def _send(token: str, handle: IO[bytes], title: str, description: str, tags: list[str] | None, privacy: str, publish_at: str, made_for_kids: bool, category: str = "") -> str:
    if not title or len(title) > 100 or "<" in title or ">" in title:
        raise AutomationError("A YouTube title needs 1 to 100 characters and cannot contain < or >")
    status: dict[str, Any] = {"privacyStatus": privacy, "selfDeclaredMadeForKids": made_for_kids}
    if publish_at:
        status |= {"privacyStatus": "private", "publishAt": publish_at}
    size = handle.tell()
    if not size:
        raise AutomationError("The video file is empty")
    handle.seek(0)
    root = os.environ.get("YOUTUBE_API", "https://www.googleapis.com")
    start = request("POST", f"{root}/upload/youtube/v3/videos", what="YouTube",
                    params={"uploadType": "resumable", "part": "snippet,status"},
                    headers={"Authorization": f"Bearer {token}", "X-Upload-Content-Length": str(size),
                             "X-Upload-Content-Type": "video/*"},
                    json={"snippet": {"title": title, "description": description[:5000], "tags": tags or [], **({"categoryId": category} if category else {})},
                          "status": status})
    # retries=1: repeating a finished upload would publish the video twice
    done = request("PUT", start.headers["Location"], what="YouTube", retries=1, timeout=1800, data=handle,
                   headers={"Authorization": f"Bearer {token}", "Content-Type": "video/*", "Content-Length": str(size)})
    return done.json()["id"]
