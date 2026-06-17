"""
martj42/international_results data layer
=======================================

Every men's international match 1872->present (friendlies, qualifiers, Nations
League, continental + World Cup), from the community dataset at
https://github.com/martj42/international_results (results.csv). Free, no API key,
no rate limit; updated within days of each match — so it carries BOTH:

  * recent national-team form  -> the right corpus for draw_proneness
    (wc_context.derive_draw_proneness), which WC-only history could not give, and
  * live 2026 World Cup results as they are played (e.g. Canada 1-1 Bosnia,
    2026-06-12) -> fresher than the openfootball snapshot.

Normalises into the SAME row shape the engine/predictor consume:
    {date, home, away, hs, as_, tournament, neutral, played, host}

results.csv columns: date, home_team, away_team, home_score, away_score,
tournament, city, country, neutral  (scores are "NA" until played).

Stdlib-only (urllib, csv). Response caches under /tmp/martj42.

CLI:
    python -m src.fetchers.fetch_martj42 --team "Bosnia and Herzegovina" --years 2
    python -m src.fetchers.fetch_martj42 --source local:/path/to/results.csv
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import io
import os
import urllib.request
from typing import Dict, List, Optional

RESULTS_URL = ("https://raw.githubusercontent.com/martj42/international_results/"
               "master/results.csv")
CACHE_PATH = "/tmp/martj42/results.csv"
HOSTS_2026 = {"USA", "Canada", "Mexico"}

# martj42 spelling -> engine/openfootball spelling (wc_elo_ratings.json keys).
TEAM_ALIASES = {
    "United States": "USA",
    "South Korea": "Korea Republic",
    "Czech Republic": "Czechia",
    "Curaçao": "Curacao",
    "IR Iran": "Iran",
}


def _alias(name: str) -> str:
    return TEAM_ALIASES.get(name, name)


def _fetch_text(source: Optional[str]) -> str:
    if source and source.startswith("local:"):
        with open(source[len("local:"):], "r", encoding="utf-8") as f:
            return f.read()
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH, "r", encoding="utf-8") as f:
            return f.read()
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    req = urllib.request.Request(RESULTS_URL, headers={"User-Agent": "football-analysts"})
    with urllib.request.urlopen(req, timeout=45) as resp:
        text = resp.read().decode("utf-8")
    with open(CACHE_PATH, "w", encoding="utf-8") as f:
        f.write(text)
    return text


def _score(v) -> Optional[int]:
    v = (v or "").strip()
    if v in ("", "NA"):
        return None
    try:
        return int(v)
    except ValueError:
        return None


def fetch_martj42_results(
    source: Optional[str] = None,
    min_date: Optional[str] = None,
) -> List[Dict]:
    """All internationals (optionally on/after `min_date` ISO), normalised. Team
    names aliased to the engine's spellings; `host` set for the 2026 co-hosts."""
    rows: List[Dict] = []
    for r in csv.DictReader(io.StringIO(_fetch_text(source))):
        date = (r.get("date") or "").strip()
        if min_date and date < min_date:
            continue
        home, away = _alias(r["home_team"]), _alias(r["away_team"])
        hs, as_ = _score(r.get("home_score")), _score(r.get("away_score"))
        host = home if home in HOSTS_2026 else (away if away in HOSTS_2026 else None)
        rows.append({
            "date": date, "home": home, "away": away,
            "hs": hs, "as_": as_,
            "tournament": r.get("tournament", ""),
            "neutral": str(r.get("neutral", "")).strip().upper() == "TRUE",
            "played": hs is not None and as_ is not None,
            "host": host,
        })
    rows.sort(key=lambda r: r["date"])
    return rows


def recent_international_results(
    years_back: int = 4,
    as_of: Optional[str] = None,
    source: Optional[str] = None,
) -> List[Dict]:
    """Played internationals within the last `years_back` years (relative to
    `as_of`, default today) — the corpus for draw_proneness / recent form."""
    as_of = as_of or _dt.date.today().isoformat()
    y, m, d = (int(x) for x in as_of.split("-"))
    try:
        cutoff = _dt.date(y - years_back, m, d).isoformat()
    except ValueError:  # e.g. Feb 29 -> use Mar 1
        cutoff = _dt.date(y - years_back, m, d - 1).isoformat()
    return [r for r in fetch_martj42_results(source=source, min_date=cutoff)
            if r["played"] and r["date"] <= as_of]


def played_results(matches: List[Dict]) -> List[Dict]:
    return [m for m in matches if m["played"]]


def _cli() -> None:
    ap = argparse.ArgumentParser(description="martj42 international results.")
    ap.add_argument("--source", default=None, help="local:<path> to results.csv")
    ap.add_argument("--team", default=None, help="filter to one team")
    ap.add_argument("--years", type=int, default=2, help="recent window (years)")
    args = ap.parse_args()
    rows = recent_international_results(years_back=args.years, source=args.source)
    if args.team:
        rows = [r for r in rows if args.team in (r["home"], r["away"])]
    print(f"{len(rows)} played internationals in the last {args.years}y"
          f"{f' for {args.team}' if args.team else ''}:")
    for r in rows[-20:]:
        d = "draw" if r["hs"] == r["as_"] else ""
        print(f"  {r['date']}  {r['home']} {r['hs']}-{r['as_']} {r['away']}"
              f"  ({r['tournament']}) {d}")


if __name__ == "__main__":
    _cli()
