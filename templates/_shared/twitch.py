"""Twitch clips through Twitch's own API: your channel, or channels where the streamer made you an Editor."""
from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from typing import Any

from runtime import AutomationError, log, login_token, request, secret


class Twitch:
    def __init__(self) -> None:
        self.api = os.environ.get("TWITCH_API", "https://api.twitch.tv")
        sign_in = os.environ.get("TWITCH_ID_API", "https://id.twitch.tv")
        token = login_token("use_twitch_login")
        if not token:
            token = request("POST", f"{sign_in}/oauth2/token", what="Twitch sign-in", data={
                "client_id": secret("twitch_client_id"), "client_secret": secret("twitch_client_secret"),
                "refresh_token": secret("twitch_refresh_token"), "grant_type": "refresh_token"}).json()["access_token"]
            os.environ["SECRET_TWITCH_ACCESS"] = token  # so it is removed from the log
        # Twitch asks apps to check a token before using it. The answer also names the app and the user.
        me = request("GET", f"{sign_in}/oauth2/validate", what="Twitch sign-in", headers={"Authorization": f"OAuth {token}"}).json()
        if not {"editor:manage:clips", "channel:manage:clips"} & set(me.get("scopes") or []):
            raise AutomationError("The Twitch login has no permission to download clips. Log in to Twitch again.")
        self.user, self.name = me["user_id"], me["login"]
        self.headers = {"Authorization": f"Bearer {token}", "Client-Id": me["client_id"]}

    def get(self, path: str, params: Any, **kw: Any) -> Any:
        return request("GET", f"{self.api}/helix/{path}", params=params, headers=self.headers, what="Twitch", **kw)

    def channels(self, names: list[str]) -> list[dict[str, Any]]:
        wanted = [n.lower().removeprefix("https://").removeprefix("www.").removeprefix("twitch.tv/").strip("/@ ") for n in names] or [self.name]
        found = self.get("users", [("login", n) for n in dict.fromkeys(wanted)][:100]).json()["data"]
        missing = set(wanted) - {u["login"] for u in found}
        if missing:
            log(f"Not found on Twitch: {', '.join(sorted(missing))}")
        if not found:
            raise AutomationError("None of these Twitch channels exist. Check the names in the settings.")
        return found

    def games(self, names: list[str]) -> dict[str, str]:
        """Game ids to names. Twitch needs the name exactly as in its own directory."""
        if not names:
            return {}
        found = self.get("games", [("name", n) for n in names[:100]]).json()["data"]
        missing = {n.lower() for n in names} - {g["name"].lower() for g in found}
        if missing:
            raise AutomationError(f"Twitch has no game with this name: {', '.join(sorted(missing))}. Copy the name from the game's page on Twitch.")
        return {g["id"]: g["name"] for g in found}

    def clips(self, channel: str, days: int) -> list[dict[str, Any]]:
        now, out, cursor = datetime.now(timezone.utc), [], ""
        for _ in range(5):
            page = self.get("clips", {"broadcaster_id": channel, "first": 100, "started_at": f"{now - timedelta(days=days):%Y-%m-%dT%H:%M:%SZ}",
                                      "ended_at": f"{now:%Y-%m-%dT%H:%M:%SZ}", **({"after": cursor} if cursor else {})}).json()
            out += page["data"]
            cursor = (page.get("pagination") or {}).get("cursor") or ""
            if not cursor:
                break
        return out

    def link(self, clip: dict[str, Any]) -> str:
        """A temporary download link, "" when Twitch has no file. Raises PermissionError when the streamer has not given access."""
        res = self.get("clips/downloads", {"broadcaster_id": clip["broadcaster_id"], "editor_id": self.user, "clip_id": clip["id"]}, ok=(403,))
        if res.status_code == 403:
            raise PermissionError(clip["broadcaster_name"])
        data = res.json()["data"]
        return (data[0].get("landscape_download_url") or "") if data else ""
