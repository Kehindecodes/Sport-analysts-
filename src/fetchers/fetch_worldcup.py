"""
World Cup data layer  (IMPLEMENTATION_PLAN §5 item 2)
=====================================================

Pulls World Cup fixtures + results from football-data.org (free tier) and
normalises them into the shape the WorldCupLambdaEngine consumes. This is the
'current state' source: finished matches feed `engine.apply_results` (Elo walks
forward), scheduled matches are what we predict.

Stdlib-only (urllib) so it runs in either venv with no extra deps.

Auth: free football-data.org token in `FOOTBALL_DATA_API_KEY` (or pass api_key).
Get one at https://www.football-data.org/client/register.

Sources:
    live   -> GET https://api.football-data.org/v4/competitions/WC/matches
    local  -> read a saved JSON in the same shape (offline / testing)

CLI:
    python -m src.fetchers.fetch_worldcup --source local:src/fetchers/sample_worldcup_matches.json
    python -m src.fetchers.fetch_worldcup --date 2026-06-15           # live, needs key
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.request
from typing import Dict, List, Optional

API_URL = "https://api.football-data.org/v4/competitions/{comp}/matches"

# Where build_style_ratings writes — alongside the Elo file the engine reads.
STYLE_PATH = os.path.join(
    os.path.dirname(__file__), "..", "models", "wc_style_ratings.json"
)

# football-data.org spellings -> wc_elo_ratings.json keys. Extend as needed.
TEAM_ALIASES = {
    "United States": "USA",
    "USA": "USA",
    "South Korea": "Korea Republic",
    "Korea Republic": "Korea Republic",
    "Czech Republic": "Czechia",
    "Czechia": "Czechia",
    "Côte d'Ivoire": "Ivory Coast",
    "Cote d'Ivoire": "Ivory Coast",
    "Ivory Coast": "Ivory Coast",
    "IR Iran": "Iran",
    "Iran": "Iran",
    "Cape Verde Islands": "Cape Verde",
    "Cabo Verde": "Cape Verde",
    "Curaçao": "Curacao",
    "Türkiye": "Turkey",
    "Turkiye": "Turkey",
    "Turkey": "Turkey",
    "Korea DPR": "North Korea",
}

# 2026 co-hosts — a match where one of these plays is treated as non-neutral.
DEFAULT_HOSTS = {"USA", "Canada", "Mexico"}


def normalize_team(name: Optional[str]) -> Optional[str]:
    if name is None:
        return None
    return TEAM_ALIASES.get(name.strip(), name.strip())


def is_knockout(stage: Optional[str]) -> bool:
    """Classify a fixture's stage as knockout (no draws) vs group.

    Handles football-data.org codes (GROUP_STAGE, LAST_16, QUARTER_FINALS,
    SEMI_FINALS, THIRD_PLACE, FINAL) and API-Football round strings
    ("Group Stage - 1", "Round of 16", "Quarter-finals", "Final", ...).
    Unknown / missing stage defaults to group (the safe, draw-allowed case).
    """
    if not stage:
        return False
    s = stage.strip().lower()
    if "group" in s:
        return False
    knockout_markers = (
        "last", "round of", "16", "quarter", "semi", "final", "third", "3rd",
        "knockout", "playoff", "play-off",
    )
    return any(m in s for m in knockout_markers)


def _load_raw(source: Optional[str], competition: str, api_key: Optional[str]) -> dict:
    """Return the raw football-data.org `{matches: [...]}` payload."""
    if source and source.startswith("local:"):
        path = source[len("local:"):]
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    key = api_key or os.environ.get("FOOTBALL_DATA_API_KEY")
    if not key:
        raise RuntimeError(
            "No FOOTBALL_DATA_API_KEY set and no local source given. "
            "Either export a free football-data.org token, or pass "
            "source='local:<path-to-json>'."
        )
    url = API_URL.format(comp=competition)
    req = urllib.request.Request(url, headers={"X-Auth-Token": key})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise RuntimeError(
            f"football-data.org returned {e.code}: {e.reason}. "
            f"(403 = competition not on your plan; 429 = rate limited.)"
        ) from e


def fetch_worldcup_matches(
    competition: str = "WC",
    source: Optional[str] = None,
    api_key: Optional[str] = None,
    hosts: Optional[set] = None,
) -> List[Dict]:
    """
    Normalised match list. Each item:
        {date, time, home, away, status, home_score, away_score,
         stage, group, neutral, host, played}
    Team names are aliased to engine keys. `status` is the raw API status
    (FINISHED / SCHEDULED / TIMED / IN_PLAY / PAUSED ...); `played` is True only
    for FINISHED with both scores present.
    """
    hosts = DEFAULT_HOSTS if hosts is None else hosts
    raw = _load_raw(source, competition, api_key)

    out: List[Dict] = []
    for m in raw.get("matches", []):
        home = normalize_team((m.get("homeTeam") or {}).get("name"))
        away = normalize_team((m.get("awayTeam") or {}).get("name"))
        if not home or not away:
            continue  # bracket placeholder (e.g. "Winner Group A") — skip
        ft = (m.get("score") or {}).get("fullTime") or {}
        hs, as_ = ft.get("home"), ft.get("away")
        status = m.get("status", "SCHEDULED")
        played = status == "FINISHED" and hs is not None and as_ is not None

        utc = m.get("utcDate") or ""
        date, time = (utc.split("T") + [""])[:2]
        time = time.rstrip("Z")

        host = home if home in hosts else (away if away in hosts else None)
        stage = m.get("stage")

        out.append({
            "date": date,
            "time": time,
            "home": home,
            "away": away,
            "status": status,
            "home_score": hs,
            "away_score": as_,
            "stage": stage,
            "group": m.get("group"),
            "knockout": is_knockout(stage),
            "neutral": host is None,
            "host": host,
            "played": played,
        })
    out.sort(key=lambda r: (r["date"], r["time"]))
    return out


def played_results(matches: List[Dict]) -> List[Dict]:
    """Finished matches in chronological order, shaped for engine.apply_results."""
    return [
        {"home": m["home"], "away": m["away"],
         "home_score": m["home_score"], "away_score": m["away_score"],
         "neutral": m["neutral"], "host": m["host"]}
        for m in matches if m["played"]
    ]


def upcoming(matches: List[Dict], date: Optional[str] = None) -> List[Dict]:
    """Not-yet-played matches, optionally restricted to a single YYYY-MM-DD."""
    fixtures = [m for m in matches if not m["played"]]
    if date is not None:
        fixtures = [m for m in fixtures if m["date"] == date]
    return fixtures


def build_style_ratings(
    matches: List[Dict],
    shrink_k: float = 5.0,
    iterations: int = 8,
    clamp: tuple = (0.4, 2.5),
    out_path: Optional[str] = STYLE_PATH,
) -> Dict[str, Dict[str, float]]:
    """
    Estimate per-team attack/defense multipliers from played matches and (if
    `out_path` is given) write them to wc_style_ratings.json for the engine.

    Method — opponent-adjusted, shrunk goal rates:
      * A team's attack = goals it scores relative to the tournament average,
        *divided by each opponent's defensive leakiness*; defense is the dual.
        We solve this fixed point by iterating (atk/dfn renormalised to mean 1.0
        each pass so the scale stays pinned).
      * Each team's raw estimate is then shrunk toward 1.0 by games/(games+k),
        so a side with 2 games barely moves off neutral while one with 7 moves
        most of the way. This is what stops tiny early-tournament samples from
        producing absurd multipliers.

    Returns {team: {atk, dfn, games}}. `matches` may be the normalised match
    list (uses the `played` ones) or a pre-filtered list of result dicts with
    home/away/home_score/away_score — so you can also feed qualifier results to
    seed styles before the tournament's own games exist (cold start).
    """
    results = [m for m in matches if m.get("played")] if matches and "played" in matches[0] else matches
    games = [
        (r["home"], r["away"], r["home_score"], r["away_score"])
        for r in results
        if r.get("home_score") is not None and r.get("away_score") is not None
    ]
    if not games:
        return {}

    teams = sorted({t for h, a, _, _ in games for t in (h, a)})
    counts = {t: 0 for t in teams}
    for h, a, _, _ in games:
        counts[h] += 1
        counts[a] += 1

    total_goals = sum(hs + as_ for _, _, hs, as_ in games)
    mu_g = total_goals / (2 * len(games)) or 1.0   # avg goals per team per game

    lo, hi = clamp
    atk = {t: 1.0 for t in teams}
    dfn = {t: 1.0 for t in teams}
    for _ in range(iterations):
        gf = {t: [] for t in teams}   # goals-for ratios (-> attack)
        ga = {t: [] for t in teams}   # goals-against ratios (-> defense)
        for h, a, hs, as_ in games:
            gf[h].append(hs / (mu_g * dfn[a]))
            ga[h].append(as_ / (mu_g * atk[a]))
            gf[a].append(as_ / (mu_g * dfn[h]))
            ga[a].append(hs / (mu_g * atk[h]))
        for t in teams:
            atk[t] = min(hi, max(lo, sum(gf[t]) / len(gf[t])))
            dfn[t] = min(hi, max(lo, sum(ga[t]) / len(ga[t])))
        # Renormalise to mean 1.0 so the attack/defense scale doesn't drift.
        ma = sum(atk.values()) / len(atk)
        md = sum(dfn.values()) / len(dfn)
        for t in teams:
            atk[t] /= ma
            dfn[t] /= md

    out: Dict[str, Dict[str, float]] = {}
    for t in teams:
        shrink = counts[t] / (counts[t] + shrink_k)
        out[t] = {
            "atk": round(1.0 + (atk[t] - 1.0) * shrink, 4),
            "dfn": round(1.0 + (dfn[t] - 1.0) * shrink, 4),
            "games": counts[t],
        }

    if out_path:
        payload = {
            "_meta": {
                "source": "build_style_ratings (opponent-adjusted, shrunk goal rates)",
                "n_matches": len(games),
                "avg_goals_per_team": round(mu_g, 3),
                "shrink_k": shrink_k,
                "note": "Multipliers centered on 1.0; atk>1 scores more, dfn>1 leakier. "
                        "Shrunk toward 1.0 by sample size. Refresh after each matchday.",
            },
            "style": out,
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
    return out


def _cli() -> None:
    ap = argparse.ArgumentParser(description="Fetch + normalise World Cup matches.")
    ap.add_argument("--competition", default="WC")
    ap.add_argument("--source", default=None,
                    help="local:<path> to read a saved JSON instead of the live API")
    ap.add_argument("--date", default=None, help="filter upcoming to this YYYY-MM-DD")
    ap.add_argument("--build-style", action="store_true",
                    help="compute attack/defense style ratings from played "
                         "matches and write wc_style_ratings.json")
    args = ap.parse_args()

    matches = fetch_worldcup_matches(args.competition, source=args.source)

    if args.build_style:
        style = build_style_ratings(matches)
        print(f"Wrote {len(style)} style ratings to {STYLE_PATH}")
        for t, s in sorted(style.items(), key=lambda kv: -kv[1]["atk"]):
            print(f"  {t:<16} atk {s['atk']:.2f}  dfn {s['dfn']:.2f}  ({s['games']}g)")
        return

    done = played_results(matches)
    up = upcoming(matches, args.date)
    print(f"Fetched {len(matches)} matches: {len(done)} played, "
          f"{len(matches) - len(done)} upcoming.")
    if done:
        print("\nLast results:")
        for m in matches:
            if m["played"]:
                print(f"  {m['date']}  {m['home']} {m['home_score']}-"
                      f"{m['away_score']} {m['away']}")
    print(f"\nUpcoming{f' on {args.date}' if args.date else ''}:")
    for m in up[:20]:
        venue = f" (host {m['host']})" if m["host"] else ""
        print(f"  {m['date']} {m['time']}  {m['home']} vs {m['away']}{venue}")


if __name__ == "__main__":
    _cli()
