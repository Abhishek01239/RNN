"""Check websites and send an alert when one goes down or recovers."""
import time

import requests

from notify import send
from runtime import AutomationError, State, config, lines, need, run, summary


def check(url: str, timeout: float) -> tuple[bool, str]:
    if not url.startswith(("http://", "https://")):
        raise AutomationError(f"'{url}' must start with https://")
    problem = ""
    for attempt in range(2):  # a second try avoids alerts for a single lost packet
        started = time.monotonic()
        try:
            res = requests.get(url, timeout=timeout, headers={"User-Agent": "uptime-monitor/1.0"}, stream=True)
            res.close()
            ms = int((time.monotonic() - started) * 1000)
            if res.status_code < 400:
                return True, f"HTTP {res.status_code} in {ms} ms"
            problem = f"HTTP {res.status_code}"
        except requests.RequestException as exc:
            problem = type(exc).__name__
    return False, problem


def main() -> None:
    cfg = config()
    urls = lines(need(cfg, "urls"))[:50]
    state = State()
    before = state.data.get("status", {})
    after, alerts, table = {}, [], ["| Website | Status | Detail |", "| --- | --- | --- |"]
    for url in urls:
        up, detail = check(url, float(cfg.get("timeout_seconds") or 15))
        after[url] = up
        table.append(f"| {url} | {'Up' if up else 'Down'} | {detail} |")
        if up != before.get(url, True):
            alerts.append(f"{'Recovered' if up else 'Down'}: {url} ({detail})")
    summary("\n".join(table))
    channel = cfg.get("channel") or "none"
    if alerts and channel != "none":
        send(channel, "\n".join(alerts), str(cfg.get("telegram_chat_id") or ""))
    # Saved after the alert: if sending fails, the next run tries again.
    state.data["status"] = after
    state.save()


if __name__ == "__main__":
    run(main)
