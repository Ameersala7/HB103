from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import pandas as pd

from hb102.storage import AppStorage


ROOT = Path(__file__).resolve().parent
STORAGE = AppStorage(ROOT)
OUTPUT_DIR = STORAGE.output_dir
LOG_PATH = OUTPUT_DIR / "worker_guard.log"


def log(message: str) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    line = f"{pd.Timestamp.now(tz='UTC').strftime('%Y-%m-%d %H:%M:%S')} | {message}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def load_worker_state() -> dict:
    settings = STORAGE.load_settings()
    STORAGE.set_active_settings(settings)
    return STORAGE.load_worker_state().to_dict()


def heartbeat_age_seconds(state: dict) -> float | None:
    raw = state.get("heartbeat_at") or state.get("updated_at") or ""
    timestamp = pd.to_datetime(raw, utc=True, errors="coerce")
    if pd.isna(timestamp):
        return None
    return float((pd.Timestamp.now(tz="UTC") - timestamp).total_seconds())


def process_exists(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform.startswith("win"):
        result = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            capture_output=True,
            text=True,
            check=False,
        )
        output = (result.stdout or "").strip().lower()
        return bool(output) and "no tasks are running" not in output
    try:
        import os

        os.kill(pid, 0)
        return True
    except OSError:
        return False


def kill_process(pid: int) -> None:
    if pid <= 0:
        return
    if sys.platform.startswith("win"):
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], check=False, capture_output=True, text=True)
        return
    try:
        import os
        import signal

        os.kill(pid, signal.SIGTERM)
    except OSError:
        return


def start_worker() -> subprocess.Popen:
    log("Starting worker.")
    return subprocess.Popen([sys.executable, str(ROOT / "worker.py")], cwd=ROOT)


def main() -> None:
    parser = argparse.ArgumentParser(description="HB103 worker guard that restarts the worker if it exits or goes stale.")
    parser.add_argument("--check-seconds", type=int, default=15, help="How often to check worker health.")
    parser.add_argument("--stale-seconds", type=int, default=1800, help="Restart if heartbeat is older than this.")
    parser.add_argument("--startup-grace-seconds", type=int, default=300, help="Grace period after restart before stale checks apply.")
    args = parser.parse_args()

    child: subprocess.Popen | None = None
    last_start_monotonic = 0.0

    while True:
        state = load_worker_state()
        pid = int(state.get("pid") or 0)
        age = heartbeat_age_seconds(state)
        state_running = process_exists(pid)
        child_running = child is not None and child.poll() is None
        within_grace = (time.monotonic() - last_start_monotonic) < max(5, int(args.startup_grace_seconds))

        should_restart = False
        reason = ""

        if child is not None and child.poll() is not None:
            should_restart = True
            reason = f"Worker exited with code {child.returncode}."
            child = None
        elif not state_running and not child_running:
            should_restart = True
            reason = "Worker process not running."
        elif age is not None and age > max(30, int(args.stale_seconds)) and not within_grace:
            should_restart = True
            reason = f"Worker heartbeat stale for {int(age)}s."

        if should_restart:
            if state_running and pid > 0:
                log(f"{reason} Killing PID {pid} before restart.")
                kill_process(pid)
                time.sleep(2)
            else:
                log(reason)
            child = start_worker()
            last_start_monotonic = time.monotonic()

        time.sleep(max(5, int(args.check_seconds)))


if __name__ == "__main__":
    main()
