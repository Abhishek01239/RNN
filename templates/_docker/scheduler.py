"""Runs main.py on the schedule in SCHEDULE_CRON, or once when it is empty."""
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

from croniter import croniter


def job() -> int:
    print(f"[{datetime.now().isoformat(timespec='seconds')}] Starting", flush=True)
    try:
        code = subprocess.run([sys.executable, "main.py"], timeout=1800, check=False).returncode
    except subprocess.TimeoutExpired:
        code = 124
    print(f"Finished: {'successful' if code == 0 else f'failed with code {code}'}", flush=True)
    return code


def main() -> None:
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    cron = os.environ.get("SCHEDULE_CRON", "").strip()
    if not cron:
        sys.exit(job())
    zone = ZoneInfo(os.environ.get("TZ") or "UTC")
    print(f"Waiting for the schedule {cron} ({zone})", flush=True)
    while True:
        due = croniter(cron, datetime.now(zone)).get_next(datetime)
        while (left := (due - datetime.now(zone)).total_seconds()) > 0:
            time.sleep(min(left, 30))  # short sleeps notice clock changes
        job()


if __name__ == "__main__":
    main()
