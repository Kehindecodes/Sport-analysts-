"""
openfootball World Cup data layer
=================================

Parses the canonical openfootball/worldcup plain-text dataset (1930-2026) into
the row shape the engine/backtest consume. This is the *right* source for two
things the API plan couldn't give us:

  * real historical World Cup results across every edition  -> Elo history +
    calibration on actual tournament football (not Nations League),
  * the 2026 fixtures/groups/bracket with real qualified teams.

Sources (raw GitHub, no key needed):
  https://github.com/openfootball/worldcup   <year>--<host>/cup.txt + cup_finals.txt
  (rezarahiminia/worldcup2026 is a structured-CSV alternative for 2026, but its
   playoff slots are still TBD placeholders, so openfootball is preferred.)

Stdlib-only (urllib). Responses cache under /tmp/openfootball.

Row shape: {date, home, away, hs, as_, stage, knockout, aet, edition}
where hs/as_ are the REGULATION (90') score (a.e.t./penalty games use the
90-minute result, parsed from the parenthetical).

CLI:
    python -m src.fetchers.fetch_openfootball --year 2022
    python -m src.fetchers.fetch_openfootball --year 2026
"""

from __future__ import annotations

import argparse
import os
import re
import urllib.error
import urllib.request
from typing import Dict, List, Optional

try:
    from src.fetchers.fetch_worldcup import is_knockout
except ImportError:
    from fetch_worldcup import is_knockout

RAW = "https://raw.githubusercontent.com/openfootball/worldcup/master/{slug}/{file}"
CACHE_DIR = "/tmp/openfootball"

# year -> directory slug in the repo
EDITIONS = {
    1930: "1930--uruguay", 1934: "1934--italy", 1938: "1938--france",
    1950: "1950--brazil", 1954: "1954--switzerland", 1958: "1958--sweden",
    1962: "1962--chile", 1966: "1966--england", 1970: "1970--mexico",
    1974: "1974--west-germany", 1978: "1978--argentina", 1982: "1982--spain",
    1986: "1986--mexico", 1990: "1990--italy", 1994: "1994--usa",
    1998: "1998--france", 2002: "2002--south-korea-n-japan", 2006: "2006--germany",
    2010: "2010--south-africa", 2014: "2014--brazil", 2018: "2018--russia",
    2022: "2022--qatar", 2026: "2026--usa",
}

# openfootball spellings -> wc_elo_ratings keys
TEAM_ALIASES = {
    "South Korea": "Korea Republic",
    "Czech Republic": "Czechia",
    "Bosnia & Herzegovina": "Bosnia and Herzegovina",
    "Cape Verde Islands": "Cape Verde",
    "Curaçao": "Curacao",
    "Côte d'Ivoire": "Ivory Coast",
    "IR Iran": "Iran",
    "China PR": "China",
}

_MONTHS = {m: i for i, m in enumerate(
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
     "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], start=1)}

# Month may be abbreviated (Nov) or full (November) -> key on first 3 letters.
_DATE_RE = re.compile(
    r"^(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)\s+([A-Z][a-z]{2})[a-z]*\s+(\d{1,2})\b")
# HOME  <score-block>  AWAY   (>=2 spaces separate the three; time already stripped)
_SCORE = (r"\d+-\d+(?:\s*a\.e\.t\.?)?(?:\s*\([^)]*\))?"
          r"(?:\s*,?\s*\d+-\d+\s*pen\.?)?")
# >=1 space delimits the three parts: some lines (2nd match of a day, no time
# prefix) use a single space between team and score.
_MATCH_RE = re.compile(rf"^(?P<home>.+?)\s+(?P<score>{_SCORE})\s+(?P<away>.+)$")
# Upcoming (unplayed) fixture: "HOME v AWAY"
_VS_RE = re.compile(r"^(?P<home>.+?)\s+v\s+(?P<away>.+)$")
# Optional match-number prefix in finals files: "(73) 12:00 UTC-7 ..."
_MATCHNUM_RE = re.compile(r"^\(\d+\)\s*")
# Strip leading time, plus an optional UTC offset (2026 files carry "13:00 UTC-6").
_TIME_RE = re.compile(r"^\d{1,2}[:.]\d{2}\s+(?:UTC[+-]?\d+\s+)?")
_REG_AET_RE = re.compile(r"a\.e\.t\.?\s*\((\d+)-(\d+)")
_REG_RE = re.compile(r"^(\d+)-(\d+)")


def alias(name: str) -> str:
    return TEAM_ALIASES.get(name.strip(), name.strip())


def _fetch_text(slug: str, file: str) -> Optional[str]:
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f"{slug}__{file}")
    if os.path.exists(path):
        return open(path, encoding="utf-8").read()
    url = RAW.format(slug=slug, file=file)
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            text = r.read().decode("utf-8")
    except urllib.error.HTTPError:
        return None  # cup_finals.txt may not exist for some editions
    open(path, "w", encoding="utf-8").write(text)
    return text


def _regulation_score(score_block: str):
    """90' score from a score block; a.e.t./pen games use the parenthetical."""
    if "a.e.t" in score_block:
        m = _REG_AET_RE.search(score_block)
        if m:
            return int(m.group(1)), int(m.group(2))
    m = _REG_RE.match(score_block)
    return (int(m.group(1)), int(m.group(2))) if m else (None, None)


def parse_cup_txt(text: str, year: int) -> List[Dict]:
    rows: List[Dict] = []
    stage = None
    cur_date = None
    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        if not line.strip():
            continue
        if line.startswith("▪"):  # stage / matchday header
            stage = line.lstrip("▪").split("|")[0].strip()
            continue
        stripped = line.strip()
        if stripped.startswith(("#", "=", "Group ")):
            continue
        # Skip goalscorer/note lines "(Name 10' ...)" but NOT match numbers "(73)".
        if stripped.startswith("(") and not _MATCHNUM_RE.match(stripped):
            continue
        dm = _DATE_RE.match(stripped)
        if dm:
            mon, day = _MONTHS[dm.group(1)], int(dm.group(2))
            cur_date = f"{year:04d}-{mon:02d}-{day:02d}"
            continue

        body = _MATCHNUM_RE.sub("", stripped)  # drop "(73)" prefix if present
        body = _TIME_RE.sub("", body)
        body = body.split(" @ ")[0]  # drop venue
        m = _MATCH_RE.match(body)
        if m:
            hs, as_ = _regulation_score(m.group("score"))
            if hs is None:
                continue
            rows.append({
                "date": cur_date, "home": alias(m.group("home")),
                "away": alias(m.group("away")), "hs": hs, "as_": as_,
                "stage": stage, "knockout": is_knockout(stage),
                "aet": "a.e.t" in m.group("score"), "edition": year,
                "played": True,
            })
            continue
        vm = _VS_RE.match(body)  # upcoming fixture (no score yet)
        if vm:
            rows.append({
                "date": cur_date, "home": alias(vm.group("home")),
                "away": alias(vm.group("away")), "hs": None, "as_": None,
                "stage": stage, "knockout": is_knockout(stage),
                "aet": False, "edition": year, "played": False,
            })
    return rows


def fetch_edition(year: int) -> List[Dict]:
    """All matches (group + knockout) for one World Cup, chronologically."""
    if year not in EDITIONS:
        raise ValueError(f"Unknown edition {year}. Known: {sorted(EDITIONS)}")
    slug = EDITIONS[year]
    rows: List[Dict] = []
    for f in ("cup.txt", "cup_finals.txt"):
        text = _fetch_text(slug, f)
        if text:
            rows += parse_cup_txt(text, year)
    rows.sort(key=lambda r: (r["date"] or "", r["stage"] or ""))
    return rows


def fetch_history(years: List[int]) -> List[Dict]:
    """Concatenated, chronologically-sorted matches across editions."""
    out: List[Dict] = []
    for y in years:
        out += fetch_edition(y)
    out.sort(key=lambda r: (r["date"] or "",))
    return out


def _cli() -> None:
    ap = argparse.ArgumentParser(description="Parse openfootball World Cup data.")
    ap.add_argument("--year", type=int, default=2022)
    args = ap.parse_args()
    rows = fetch_edition(args.year)
    g = sum(1 for r in rows if not r["knockout"])
    k = sum(1 for r in rows if r["knockout"])
    print(f"World Cup {args.year}: {len(rows)} matches ({g} group, {k} knockout)")
    for r in rows[:5] + rows[-6:]:
        ko = " [KO]" if r["knockout"] else ""
        aet = " a.e.t." if r["aet"] else ""
        print(f"  {r['date']} [{r['stage']}]{ko} "
              f"{r['home']} {r['hs']}-{r['as_']} {r['away']}{aet}")


if __name__ == "__main__":
    _cli()
