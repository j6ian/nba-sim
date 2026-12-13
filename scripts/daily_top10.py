"""Daily top-10 agent: grade the model's past top 10 props, then score tonight's slate.

One run a day does everything, in this order:
  1. scripts/score_top_picks.py  locks every finished day's top 10 (highest Value Score),
     grades them from the box scores and rewrites data/top10_tracker.md. Free.
  2. scripts/run_slate.py        pulls tonight's prop lines and scores every game that hasn't
     tipped off, which saves tonight's candidates for tomorrow's grading. Costs Odds API credits,
     so it's capped: the night is skipped (nothing spent) if it would cost more than --max-credits
     or leave fewer than --reserve credits.

Missed a day (computer off)? Nothing breaks: that day just has no card, and the next run grades
everything still pending.

Usage:
  python scripts/daily_top10.py                       # run now
  python scripts/daily_top10.py --grade-only          # free: grade and update the tracker only
  python scripts/daily_top10.py --install --time 17:30   # Windows: run every day at 5:30 PM
  python scripts/daily_top10.py --uninstall           # Windows: remove the daily task

Output is appended to data/daily_top10.log.
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TASK_NAME = "NBA sim daily top 10"
DEFAULT_MARKETS = "PTS,REB"


def data_dir() -> str:
    return os.environ.get("NBASIM_DATA_DIR") or os.path.join(ROOT, "data")


def run(cmd: list[str], logf) -> int:
    logf.write(f"\n$ {' '.join(cmd)}\n")
    logf.flush()
    return subprocess.call(cmd, cwd=ROOT, stdout=logf, stderr=subprocess.STDOUT)


def install(args) -> None:
    if os.name != "nt":
        sys.exit("--install sets up Windows Task Scheduler. On macOS/Linux add a cron line instead:\n"
                 f"  30 17 * * * cd {ROOT} && {sys.executable} scripts/daily_top10.py")
    me = os.path.abspath(__file__)
    extra = f" --markets {args.markets} --max-credits {args.max_credits} --reserve {args.reserve}"
    cmd = ["schtasks", "/Create", "/F", "/SC", "DAILY", "/ST", args.time, "/TN", TASK_NAME,
           "/TR", f'"{sys.executable}" "{me}"{extra}']
    sys.exit(subprocess.call(cmd))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--markets", default=DEFAULT_MARKETS, help="Prop types to pull for tonight")
    ap.add_argument("--max-credits", type=int, default=20, help="Skip tonight if it costs more")
    ap.add_argument("--reserve", type=int, default=75, help="Never go below this many credits")
    ap.add_argument("--sims", type=int, default=3000)
    ap.add_argument("--grade-only", action="store_true", help="Don't pull lines (free)")
    ap.add_argument("--install", action="store_true", help="Windows: run this every day")
    ap.add_argument("--uninstall", action="store_true", help="Windows: remove the daily task")
    ap.add_argument("--time", default="17:30", help="Daily run time for --install, HH:MM local")
    args = ap.parse_args()

    if args.install:
        install(args)
    if args.uninstall:
        sys.exit(subprocess.call(["schtasks", "/Delete", "/F", "/TN", TASK_NAME]))

    os.makedirs(data_dir(), exist_ok=True)
    py = sys.executable
    with open(os.path.join(data_dir(), "daily_top10.log"), "a", encoding="utf-8") as logf:
        logf.write(f"\n===== {dt.datetime.now():%Y-%m-%d %H:%M} =====\n")
        rc = run([py, "scripts/score_top_picks.py"], logf)
        if not args.grade_only:
            rc = run([py, "scripts/run_slate.py", "--markets", args.markets, "--no-game-lines",
                      "--max-credits", str(args.max_credits), "--reserve", str(args.reserve),
                      "--sims", str(args.sims)], logf) or rc
    tracker = os.path.join(data_dir(), "top10_tracker.md")
    print(f"Done. Tracker: {tracker}" if os.path.exists(tracker) else "Done (no tracker yet).")
    sys.exit(rc)


if __name__ == "__main__":
    main()
