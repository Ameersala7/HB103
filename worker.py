from __future__ import annotations

import argparse
from pathlib import Path

from hb102.worker_service import ExecutorWorker


ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description="HB103 standalone MT5 executor worker")
    parser.add_argument("--once", action="store_true", help="Run a single worker cycle and exit.")
    args = parser.parse_args()

    worker = ExecutorWorker(ROOT)
    if args.once:
        worker.run_once()
    else:
        worker.run_forever()


if __name__ == "__main__":
    main()
