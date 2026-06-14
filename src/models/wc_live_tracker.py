"""
World Cup live by-market tracker  (IMPLEMENTATION_PLAN §7.5, Phase 7.5)
======================================================================

The early-warning dashboard that runs BEFORE there is enough data for a full
tune (calibration/tune.py). Appends one row per completed fixture — the model's
lean per market scored hit/miss/na, plus clean/down-weight and low_block flags —
and prints rolling per-market hit rates, stratified by low_block so the dampener's
effect is visible separately from the rest.

Each market column is one of:
    hit | miss | push | na   (push == void/stake-back, e.g. an AH push; excluded
                              from the hit rate. na == no genuine lean / not bet)

Every row is stratified two ways so the two corrective terms are visible
separately (plan §7.5):
  - low_block (yes/no)        — the dampener's target (low-block suppression)
  - gap (minnow/competitive)  — the quality-gap boost's target (blowouts/minnows)

Watch conditions (plan §7.5):
  (a) does Over/Under climb out of 4/10 once the dampener + the two new terms tune;
  (b) do Top-score / Result / AH stay strong (if they fall, a coefficient change
      has overfit);
  (c) does BTTS ever leave the 41-55% (~coin-flip) band — until it does, BTTS is
      treated as no-signal and the pick selector will not choose it (wc_select).

Seeded state after the first 10 completed games (Mexico, Korea, Canada, Qatar,
USA, Brazil, Germany, Netherlands, Haiti, Australia): Result 6/10, Top-score
7/10, AH 4W/3L/1push of 8, O/U 4/10 (the leak), BTTS 5/10 (uninformative).
Honest Result rate is 4/8 after down-weighting the two low-information games
(Mexico — 3 red cards; Australia–Türkiye — ~30 shots lost to heroic keeping).
Every Result miss is a draw (Canada, Qatar, Brazil, Netherlands); two were open
games (Brazil 50.6%, Netherlands 49.2%) → the draw is under-counted even outside
low-block, a matrix-level (Dixon-Coles rho) issue, not a λ term (Task 7.6).
Update every matchday:

    python -m src.models.wc_live_tracker report
    python -m src.models.wc_live_tracker add 2026-06-15 "Brazil vs Serbia" \
        --low-block no --gap competitive --quality clean \
        --topscore hit --result hit --asian-handicap push --btts na --over-under miss
"""

from __future__ import annotations

import argparse
import csv
import os
from typing import Dict, List, Optional

CSV_PATH = os.path.join(os.path.dirname(__file__), "wc_live_results.csv")

MARKETS = ["topscore", "result", "asian_handicap", "btts", "over_under"]
MARKET_LABELS = {
    "topscore": "Top-score cluster",
    "result": "Result (1X2)",
    "asian_handicap": "Asian handicap",
    "btts": "BTTS",
    "over_under": "Over/Under 2.5",
}
VALID = {"hit", "miss", "push", "na"}
GAPS = ["minnow", "competitive"]
FIELDNAMES = ["date", "match", "low_block", "gap", "quality"] + MARKETS


# ------------------------------------------------------------------ persistence
def load_rows(path: str = CSV_PATH) -> List[Dict[str, str]]:
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _append_row(row: Dict[str, str], path: str = CSV_PATH) -> None:
    exists = os.path.exists(path)
    with open(path, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if not exists:
            w.writeheader()
        w.writerow(row)


def add_row(
    date: str,
    match: str,
    low_block: str = "no",
    gap: str = "competitive",
    quality: str = "clean",
    *,
    path: str = CSV_PATH,
    **markets: str,
) -> Dict[str, str]:
    """Append one fixture's per-market scoring. `markets` keys are the MARKETS
    names; any omitted market defaults to 'na'."""
    if gap not in GAPS:
        raise ValueError(f"gap={gap!r} must be one of {GAPS}")
    row = {"date": date, "match": match,
           "low_block": low_block, "gap": gap, "quality": quality}
    for m in MARKETS:
        v = markets.get(m, "na")
        if v not in VALID:
            raise ValueError(f"{m}={v!r} must be one of {sorted(VALID)}")
        row[m] = v
    _append_row(row, path)
    return row


# --------------------------------------------------------------------- scoring
def _rate(rows: List[Dict[str, str]], market: str) -> Optional[str]:
    """hit/(hit+miss) over rows with a genuine lean; pushes are void (shown but
    excluded from the denominator), 'na' rows ignored entirely."""
    vals = [r[market] for r in rows if r.get(market) in ("hit", "miss", "push")]
    scored = [v for v in vals if v in ("hit", "miss")]
    if not scored:
        return None
    hits = sum(1 for v in scored if v == "hit")
    pushes = sum(1 for v in vals if v == "push")
    out = f"{hits}/{len(scored)} = {hits / len(scored):.0%}"
    if pushes:
        out += f" ({pushes} push)"
    return out


def _table(rows: List[Dict[str, str]], title: str) -> None:
    if not rows:
        print(f"  {title}: (no fixtures)")
        return
    print(f"  {title}  (n={len(rows)})")
    for m in MARKETS:
        rate = _rate(rows, m)
        print(f"    {MARKET_LABELS[m]:<20} {rate if rate else '— (no leans)'}")


def report(path: str = CSV_PATH) -> None:
    rows = load_rows(path)
    if not rows:
        print("No fixtures logged yet. Add some with `... add DATE \"A vs B\" ...`.")
        return

    print("=" * 66)
    print(f"WORLD CUP LIVE BY-MARKET TRACKER — {len(rows)} fixture(s)")
    print("=" * 66)

    _table(rows, "ALL fixtures")
    print()
    clean = [r for r in rows if r.get("quality") == "clean"]
    _table(clean, "CLEAN only (down-weighted games excluded)")
    print()
    print("  Stratified by low_block (the dampener's target):")
    _table([r for r in rows if r.get("low_block") == "yes"], "  low_block = YES")
    _table([r for r in rows if r.get("low_block") == "no"], "  low_block = NO")
    print()
    print("  Stratified by gap size (the quality-gap boost's target):")
    _table([r for r in rows if r.get("gap") == "minnow"], "  gap = MINNOW")
    _table([r for r in rows if r.get("gap") == "competitive"], "  gap = COMPETITIVE")
    print("=" * 66)
    if len(rows) < 15:
        print(f"  NOTE: only {len(rows)} games — early-warning signal, not a verdict.")


# --------------------------------------------------------------------------- CLI
def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="World Cup live by-market tracker")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("report", help="print rolling per-market hit rates")

    a = sub.add_parser("add", help="append one completed fixture")
    a.add_argument("date")
    a.add_argument("match")
    a.add_argument("--low-block", default="no", choices=["yes", "no"])
    a.add_argument("--gap", default="competitive", choices=GAPS)
    a.add_argument("--quality", default="clean", choices=["clean", "downweight"])
    for m in MARKETS:
        a.add_argument(f"--{m.replace('_', '-')}", dest=m,
                       default="na", choices=sorted(VALID))
    return p


def main(argv: Optional[List[str]] = None) -> None:
    args = _build_parser().parse_args(argv)
    if args.cmd == "report":
        report()
    elif args.cmd == "add":
        markets = {m: getattr(args, m) for m in MARKETS}
        row = add_row(args.date, args.match, args.low_block, args.gap,
                      args.quality, **markets)
        print(f"Logged: {row['match']} ({row['quality']}, "
              f"low_block={row['low_block']}, gap={row['gap']})")
        report()


if __name__ == "__main__":
    main()
