"""Grade the model's daily top 10 props and report how the model is doing over time.

Free to run (no Odds API credits): it reads NBA.com box scores only.

Steps: load game logs -> lock the report card for every finished day (its 10 highest Value
Scores, nbasim/reportcard.py) -> grade every pending pick from the box scores -> also grade the
full scored-lines log -> write a Markdown tracker and print a JSON summary.

Candidates come from scoring a slate before tip-off (scripts/run_slate.py, or the app's
Player Props / Report Card tabs), so run the slate each day and this script the day after.
A daily run of both, in that order, is enough: this locks yesterday and the slate feeds today.

Usage:
  python scripts/score_top_picks.py                  # writes <data dir>/top10_tracker.md
  NBASIM_DATA_DIR=/some/folder python scripts/score_top_picks.py
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import warnings

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")

from nbasim import data as nbadata  # noqa: E402
from nbasim import linelog  # noqa: E402
from nbasim import picks as favs  # noqa: E402
from nbasim import reportcard as rc  # noqa: E402

MARK = {"win": "✅", "loss": "❌", "push": "➖", "void": "🚫", "pending": "⏳"}


def log(msg: str):
    print(msg, file=sys.stderr, flush=True)


def summary(df: pd.DataFrame) -> dict:
    """Record, hit rate and units of the graded picks in df."""
    s = favs.record(df)
    n = s["Wins"] + s["Losses"]
    return {"record": s["Record"], "wins": s["Wins"], "losses": s["Losses"], "pushes": s["Pushes"],
            "hit_rate": round(s["Wins"] / n, 3) if n else None,
            "units": round(float(s["Units"]), 2), "roi": s["ROI"]}


def fmt_summary(s: dict) -> str:
    if s["hit_rate"] is None:
        return "no graded picks"
    return f"{s['record']} · {s['hit_rate']:.1%} hit · {s['units']:+.2f} units"


def table(rows: list[list], head: list[str]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def group_rows(df: pd.DataFrame, col: str) -> list[list]:
    rows = []
    for k, g in df.groupby(col, sort=True):
        s = summary(g)
        if s["hit_rate"] is not None:
            rows.append([k, s["record"], f"{s['hit_rate']:.1%}", f"{s['units']:+.2f}"])
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--today", help="Treat this as today, YYYY-MM-DD (default: today, US Eastern)")
    ap.add_argument("--out", help="Markdown tracker path (default: <data dir>/top10_tracker.md)")
    ap.add_argument("--days", type=int, default=14, help="Days listed in the daily table")
    args = ap.parse_args()
    today = dt.date.fromisoformat(args.today) if args.today else pd.Timestamp.now(tz=rc.ET).date()

    log("Loading box scores (falls back to the last saved copy if NBA.com can't be reached)...")
    ds = nbadata.load_dataset(nbadata.current_season(today), prior_games=20)
    warnings_ = []
    if nbadata.STALE:
        warnings_.append(f"NBA.com couldn't be reached; box scores only go through {ds.logs_through}.")
    locked, graded = rc.update(ds.logs, today)
    try:
        lines_graded = linelog.grade(ds.logs)
    except Exception as exc:  # the line log is a bonus; never fail the card over it
        lines_graded = 0
        warnings_.append(f"Scored-lines log not graded: {exc}")
    log(f"Locked {locked} picks, graded {graded} (plus {lines_graded} scored lines). "
        f"Box scores through {ds.logs_through}.")

    card = rc.with_rank(rc.load_card())
    out_path = args.out or os.path.join(favs.DATA_DIR, "top10_tracker.md")
    res = {"today": str(today), "box_scores_through": ds.logs_through, "locked": locked,
           "graded": graded, "days_tracked": 0, "tracker": out_path, "warnings": warnings_}
    if not len(card):
        res["note"] = "No locked days yet: score a slate before tip-off, then run this the next day."
        print(json.dumps(res, indent=1))
        return

    card["game_date"] = card["game_date"].astype(str)
    d = pd.to_datetime(card["game_date"]).dt.date
    windows = {"all_time": card, "last_7_days": card[d >= today - dt.timedelta(days=7)],
               "last_30_days": card[d >= today - dt.timedelta(days=30)],
               "top_3_only": card[card["rank"] <= 3], "picks_4_to_10": card[card["rank"] > 3]}
    res.update({k: summary(v) for k, v in windows.items()})
    res["days_tracked"] = int(card["game_date"].nunique())
    res["pending"] = int((card["result"] == "pending").sum())

    # The most recent day that has any graded pick: the "last night" card.
    done = card[card["result"] != "pending"]
    last = None
    if len(done):
        day = done["game_date"].max()
        g = card[card["game_date"] == day].sort_values("rank")
        last = {"date": day, **summary(g), "picks": [
            {"rank": int(r.rank), "bet": f"{r.player} {r.side.lower()} {r.line:g} {r.stat}",
             "odds": f"{int(r.odds):+d}" if pd.notna(r.odds) else "", "book": r.book,
             "score": round(float(r.value_score)), "actual": None if pd.isna(r.actual) else float(r.actual),
             "result": r.result} for r in g.itertuples()]}
    res["last_day"] = last

    md = [f"# Model top 10 tracker", "",
          f"Updated {pd.Timestamp.now(tz=rc.ET):%b %-d, %Y %-I:%M %p} ET · box scores through "
          f"{ds.logs_through} · {res['days_tracked']} days tracked, {res['pending']} picks pending.", "",
          "Each day the model's 10 highest Value Score props (real sportsbook lines, scored before "
          "tip-off) are locked and graded as 1-unit bets at the saved odds. At -110 you need 52.4% "
          "to break even. Void (player sat) doesn't count.", ""]
    if warnings_:
        md += ["**Warnings:** " + " ".join(warnings_), ""]
    md += ["## How it's doing", "",
           table([[k.replace("_", " ").capitalize(), fmt_summary(v)] for k, v in
                  ((k, res[k]) for k in windows)], ["Window", "Result"]), ""]
    if last:
        md += [f"## Last graded day: {last['date']} ({fmt_summary(last)})", "",
               table([[p["rank"], MARK.get(p["result"], ""), p["bet"], p["odds"], p["book"], p["score"],
                       "" if p["actual"] is None else f"{p['actual']:g}"] for p in last["picks"]],
                     ["#", "", "Bet", "Odds", "Book", "Score", "Actual"]), ""]
    days = []
    for day, g in card.groupby("game_date", sort=False):
        s = summary(g)
        days.append([day, s["record"] if s["hit_rate"] is not None else "—",
                     f"{s['hit_rate']:.0%}" if s["hit_rate"] is not None else "—",
                     f"{s['units']:+.2f}", int((g["result"] == "pending").sum())])
    days.sort(key=lambda r: r[0], reverse=True)
    md += ["## Daily", "", table(days[:args.days], ["Date", "Record", "Hit %", "Units", "Pending"]), ""]
    for col, title, head in (("stat", "By stat", "Stat"), ("side", "Over vs under", "Side"),
                             ("grade", "By grade", "Grade")):
        rows = group_rows(card, col)
        if rows:
            md += [f"## {title}", "", table(rows, [head, "Record", "Hit %", "Units"]), ""]
    md += ["Model output, not betting advice."]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
