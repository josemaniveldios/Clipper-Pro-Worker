"""Command-line interface for Clipper Pro Worker (cloud-paired GPU worker)."""
from __future__ import annotations

import argparse
import sys

from .capture import cmd_pair, cmd_worker
from .doctor import cmd_doctor
from .utils import ClipError

DOC = """Clipper Pro Worker: cloud-paired local GPU worker for Clipper Pro Studio.

  python clipper_worker.py pair --token <WORKER_TOKEN> --api https://clipper-pro-studio.vercel.app
  python clipper_worker.py worker
  python clipper_worker.py doctor
"""


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=DOC, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)

    sp.add_parser("doctor", help="Run environment checks and create a test vertical clip")

    pr = sp.add_parser("pair", help="Pair this local worker with your Clipper Pro Studio dashboard")
    pr.add_argument("--token", required=True, help="Worker pairing token generated in Settings")
    pr.add_argument("--api", default="https://clipper-pro-studio.vercel.app", help="Web dashboard base URL")
    pr.add_argument("--name", help="Optional friendly name for this PC/GPU worker")

    wk = sp.add_parser("worker", help="Start the paired cloud worker daemon")
    wk.add_argument("--api", help="Optional API URL override")
    wk.add_argument("--token", help="Optional worker token override")
    wk.add_argument("--interval", type=int, default=5, help="Job poll & heartbeat interval in seconds")

    return ap


def main(argv: list[str] | None = None) -> None:
    ap = build_parser()
    a = ap.parse_args(argv)
    dispatch = {
        "doctor": cmd_doctor,
        "pair": cmd_pair,
        "worker": cmd_worker,
    }
    try:
        dispatch[a.cmd](a)
    except (ClipError, ValueError, RuntimeError) as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
