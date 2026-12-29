"""Save website form submissions to Google Sheets."""
import hashlib
import json
import os

from runtime import AutomationError, State, config, lines, need, request, run, secret, summary
from sheets import Sheet


def from_api(cfg: dict) -> list:
    token = secret("api_token", required=False)
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    data = request("GET", need(cfg, "api_url"), headers=headers, what="The submissions API").json()
    for key in filter(None, str(cfg.get("items_path") or "").split(".")):
        if not isinstance(data, dict) or key not in data:
            raise AutomationError(f"The API response has no '{key}'. Check where the list is in the response.")
        data = data[key]
    if not isinstance(data, list):
        raise AutomationError("The API response is not a list of submissions")
    return data


def from_event() -> list:
    path = os.environ.get("GITHUB_EVENT_PATH")
    if not path:
        raise AutomationError("This automation waits for an event from your server")
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle).get("client_payload")
    if not payload:
        print("No submission in this run. Send a repository_dispatch event with a client_payload.")
        return []
    return payload if isinstance(payload, list) else [payload]


def main() -> None:
    cfg = config()
    columns = lines(need(cfg, "columns"))
    items = from_event() if cfg.get("source") == "event" else from_api(cfg)
    state, id_field = State(), str(cfg.get("id_field") or "id")
    rows, keys = [], []
    for item in items:
        if not isinstance(item, dict):
            continue
        fallback = hashlib.sha256(json.dumps(item, sort_keys=True).encode()).hexdigest()
        key = str(item.get(id_field) or fallback)
        if not state.seen(key) and key not in keys:
            keys.append(key)
            rows.append(item)
    if rows:
        sheet = Sheet(cfg)
        header = sheet.ensure_header(columns)
        missing = [c for c in columns if c not in header]
        if missing:
            raise AutomationError(f"Add these headings to the first row of the sheet: {', '.join(missing)}")
        cell = lambda v: "" if v is None else v if isinstance(v, (str, int, float)) else json.dumps(v)
        sheet.append([[cell(item.get(h)) if h in columns else "" for h in header] for item in rows])
        for key in keys:
            state.mark(key)
    summary(f"Added {len(rows)} new submission(s). Skipped {len(items) - len(rows)} already saved.")


if __name__ == "__main__":
    run(main)
