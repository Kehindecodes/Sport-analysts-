"""
rezarahiminia/worldcup2026 data layer
=====================================

Secondary 2026 source: the structured-CSV dataset at
https://github.com/rezarahiminia/worldcup2026 (worldcup2026.games.csv +
worldcup2026.teams.csv, the latter mapping integer team-ids -> names).

Normalises into the SAME row shape the engine/predictor consume as
`fetch_openfootball`:
    {date, home, away, hs, as_, stage, knockout, played, neutral, host}

⚠ COVERAGE NOTE (validated 2026-06-14): this dataset is a *fixtures* snapshot
(generated 2026-02-07). Every game is `finished=FALSE` / `notstarted` with a
0-0 placeholder score, and some group slots are TBD placeholders
("UEFA Path D Winner"). So it carries **zero played results** and does NOT, on
its own, fix live-result staleness — it is a schedule/fixtures source. Use it to
cross-check or back-fill fixtures; for live results you still need a feed that
actually carries finished scores (football-data.org with a key, openfootball as
it updates, or a live-scores API). `played_results()` here returns whatever is
marked finished, so it lights up automatically if the upstream starts filling
scores.

Stdlib-only (urllib, csv). Responses cache under /tmp/rezarahiminia.

CLI:
    python -m src.fetchers.fetch_rezarahiminia                 # raw GitHub
    python -m src.fetchers.fetch_rezarahiminia --source local:/path/to/games.csv
"""

from __future__ import annotations

import argparse
import csv
import io
import os
import urllib.request
from typing import Dict, List, Optional

RAW_BASE = "https://raw.githubusercontent.com/rezarahiminia/worldcup2026/main"
GAMES_URL = f"{RAW_BASE}/worldcup2026.games.csv"
TEAMS_URL = f"{RAW_BASE}/worldcup2026.teams.csv"
CACHE_DIR = "/tmp/rezarahiminia"
HOSTS_2026 = {"USA", "Canada", "Mexico"}

# Reconcile this dataset's team names with the engine/openfootball spellings.
TEAM_ALIASES = {
    "South Korea": "Korea Republic",
    "USA": "USA",
    "United States": "USA",
    "IR Iran": "Iran",
    "Bosnia & Herzegovina": "Bosnia and Herzegovina",
}


def _alias(name: str) -> str:
    return TEAM_ALIASES.get(name, name)


def _is_tbd(name: str) -> bool:
    """Unresolved playoff slots ('UEFA Path D Winner', 'TBD', ...) aren't teams."""
    n = (name or "").strip()
    return (not n) or "TBD" in n.upper() or "WINNER" in n.upper() or "PATH" in n.upper()


def _fetch_text(url: str, cache_name: str) -> str:
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache = os.path.join(CACHE_DIR, cache_name)
    if os.path.exists(cache):
        with open(cache, "r", encoding="utf-8") as f:
            return f.read()
    req = urllib.request.Request(url, headers={"User-Agent": "football-analysts"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        text = resp.read().decode("utf-8")
    with open(cache, "w", encoding="utf-8") as f:
        f.write(text)
    return text


def _load(source: Optional[str]):
    """Return (games_rows, id->name map). `source=local:<dir-or-games-csv>` reads
    local files; otherwise pulls (and caches) the raw GitHub CSVs."""
    if source and source.startswith("local:"):
        path = source[len("local:"):]
        gdir = os.path.dirname(path) if path.endswith(".csv") else path
        with open(os.path.join(gdir, "worldcup2026.games.csv"), "r", encoding="utf-8") as f:
            games_text = f.read()
        with open(os.path.join(gdir, "worldcup2026.teams.csv"), "r", encoding="utf-8") as f:
            teams_text = f.read()
    else:
        games_text = _fetch_text(GAMES_URL, "games.csv")
        teams_text = _fetch_text(TEAMS_URL, "teams.csv")

    id_to_name = {row["id"]: row["name_en"]
                  for row in csv.DictReader(io.StringIO(teams_text))}
    games = list(csv.DictReader(io.StringIO(games_text)))
    return games, id_to_name


def _to_int(v) -> Optional[int]:
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def fetch_rezarahiminia_matches(source: Optional[str] = None) -> List[Dict]:
    """Normalised 2026 fixtures (+ any finished scores) in the engine match shape."""
    games, id_to_name = _load(source)
    out: List[Dict] = []
    for g in games:
        home = _alias(id_to_name.get(g.get("home_team_id"), ""))
        away = _alias(id_to_name.get(g.get("away_team_id"), ""))
        finished = str(g.get("finished", "")).strip().upper() == "TRUE"
        hs = _to_int(g.get("home_score")) if finished else None
        as_ = _to_int(g.get("away_score")) if finished else None
        gtype = (g.get("type") or "group").strip().lower()
        date = (g.get("date") or "")[:10]  # ISO -> YYYY-MM-DD
        host = home if home in HOSTS_2026 else (away if away in HOSTS_2026 else None)
        out.append({
            "date": date, "home": home, "away": away,
            "hs": hs, "as_": as_,
            "stage": g.get("group") or gtype,
            "knockout": gtype != "group",
            "played": finished,
            "neutral": host is None, "host": host,
            "tbd": _is_tbd(home) or _is_tbd(away),
        })
    out.sort(key=lambda r: (r["date"] or "",))
    return out


def played_results(matches: List[Dict]) -> List[Dict]:
    """Finished, non-TBD fixtures with both scores — feeds engine.apply_results."""
    return [m for m in matches
            if m["played"] and not m["tbd"]
            and m["hs"] is not None and m["as_"] is not None]


def _cli() -> None:
    ap = argparse.ArgumentParser(description="Fetch rezarahiminia/worldcup2026 fixtures.")
    ap.add_argument("--source", default=None, help="local:<dir> to read cached CSVs")
    args = ap.parse_args()
    matches = fetch_rezarahiminia_matches(source=args.source)
    played = played_results(matches)
    tbd = sum(1 for m in matches if m["tbd"])
    print(f"{len(matches)} fixtures | {len(played)} finished | {tbd} with TBD slots")
    for m in matches[:12]:
        score = (f"{m['hs']}-{m['as_']}" if m["played"] else "vs")
        flag = "  [TBD]" if m["tbd"] else ""
        print(f"  {m['date']}  {m['home']} {score} {m['away']}  ({m['stage']}){flag}")
    if not played:
        print("\nNOTE: 0 finished results in this snapshot — fixtures only "
              "(see module docstring). Not a live-result source yet.")


if __name__ == "__main__":
    _cli()
