"""
Full 2026 World Cup Monte-Carlo on the REAL bracket.

The generic `engine.simulate_tournament` assumes uniform top-N -> power-of-two.
2026 is different: 48 teams, 12 groups of 4, top-2 (24) + 8 best third-placed
teams = 32, fed into a FIXED Round-of-32 -> Final tree. This module reads that
exact bracket from openfootball (slots like `1A`, `2B`, `3A/B/C/D/F`, `W74`) and
simulates it.

  groups (12x4)  ->  simulate group games  ->  standings + tiebreakers
        |                                            |
        |                                     top 2 per group +
        |                                     8 best third-placed
        v                                            v
  openfootball R32..Final tree  <--- slot resolution (incl. thirds matching)
        |
        v   knockout (ET + penalties) x N sims  ->  per-team stage probabilities

Best-thirds note: each `3.../...` slot lists the groups whose third-placed team
is eligible. FIFA has a fixed lookup assigning the 8 qualifying thirds to slots;
we instead solve a valid eligibility-respecting bipartite matching (one of the
admissible assignments). Marginal advancement probabilities are robust to which
admissible assignment is used.

    python -m src.models.wc_tournament_2026 --sims 20000
"""

from __future__ import annotations

import argparse
import random
import re
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from src.fetchers.fetch_openfootball import EDITIONS, _fetch_text, alias
from src.models.wc_lambda_engine import WorldCupLambdaEngine

HOSTS = {"USA", "Canada", "Mexico"}

_GROUP_RE = re.compile(r"^Group ([A-L])\s*\|\s*(.+)$")
_BRACKET_RE = re.compile(
    r"^\((\d+)\)\s+(?:[\d:]+\s+)?(?:UTC[+-]?\d+\s+)?(\S+)\s+v\s+(\S+)")
# entrant-level per knockout match id -> furthest round a team in it has reached
_ROUND_LEVEL = {**{i: 1 for i in range(73, 89)},   # R32
                **{i: 2 for i in range(89, 97)},   # R16
                **{i: 3 for i in range(97, 101)},  # QF
                101: 4, 102: 4,                    # SF
                104: 5}                            # Final
_LEVEL_NAME = {1: "reach_r32", 2: "reach_r16", 3: "reach_qf",
               4: "reach_sf", 5: "reach_final", 6: "champion"}


def parse_groups(text: str) -> Dict[str, List[str]]:
    groups: Dict[str, List[str]] = {}
    for line in text.splitlines():
        m = _GROUP_RE.match(line.strip())
        if m:
            teams = [alias(t) for t in re.split(r"\s{2,}", m.group(2).strip()) if t]
            groups[m.group(1)] = teams
    return groups


def parse_bracket(text: str) -> List[Tuple[int, str, str]]:
    """[(match_id, home_slot, away_slot)] in id order."""
    out = []
    for line in text.splitlines():
        m = _BRACKET_RE.match(line.strip())
        if m:
            out.append((int(m.group(1)), m.group(2), m.group(3)))
    out.sort(key=lambda x: x[0])
    return out


def load_2026(year: int = 2026):
    slug = EDITIONS[year]
    groups = parse_groups(_fetch_text(slug, "cup.txt") or "")
    bracket = parse_bracket(_fetch_text(slug, "cup_finals.txt") or "")
    return groups, bracket


def _host_of(a: str, b: str) -> Optional[str]:
    return a if a in HOSTS else (b if b in HOSTS else None)


def _match_thirds(thirds: List[Dict], slots: List[Tuple[int, set]],
                  rng: random.Random) -> Dict[int, str]:
    """Bijective assignment of qualifying thirds to `3...` slots respecting each
    slot's eligible group set. Backtracking; returns {slot_id: team}."""
    slots = sorted(slots, key=lambda s: len(s[1]))  # most-constrained first
    result: Dict[int, str] = {}
    used = set()
    order = list(range(len(thirds)))

    def bt(i: int) -> bool:
        if i == len(slots):
            return True
        slot_id, eligible = slots[i]
        rng.shuffle(order)
        for j in order:
            if j in used:
                continue
            if thirds[j]["group"] in eligible:
                used.add(j); result[slot_id] = thirds[j]["team"]
                if bt(i + 1):
                    return True
                used.discard(j); del result[slot_id]
        return False

    if not bt(0):  # no perfect matching (shouldn't happen) -> fill arbitrarily
        rem_t = [t for j, t in enumerate(thirds) if j not in used]
        for (slot_id, _), t in zip([s for s in slots if s[0] not in result], rem_t):
            result[slot_id] = t["team"]
    return result


def simulate_once(engine: WorldCupLambdaEngine, groups: Dict[str, List[str]],
                  bracket: List[Tuple[int, str, str]],
                  rng: random.Random) -> Tuple[Dict[str, int], str]:
    """One full tournament. Returns (team->furthest level, champion)."""
    # --- groups -> standings ---
    slot_team: Dict[str, str] = {}      # "1A","2A" -> team
    thirds: List[Dict] = []
    for g, teams in groups.items():
        host = next((t for t in teams if t in HOSTS), None)
        ranked = engine.simulate_group(teams, host=host, rng=rng)
        slot_team[f"1{g}"] = ranked[0]["team"]
        slot_team[f"2{g}"] = ranked[1]["team"]
        thirds.append({"team": ranked[2]["team"], "group": g,
                       "pts": ranked[2]["pts"], "gd": ranked[2]["gd"],
                       "gf": ranked[2]["gf"]})

    # --- 8 best third-placed teams ---
    thirds.sort(key=lambda r: (r["pts"], r["gd"], r["gf"], rng.random()),
                reverse=True)
    qualifying_thirds = thirds[:8]

    # third-eligibility slots come from R32 away/home tokens like "3A/B/C/D/F"
    third_slots = []
    for mid, h, a in bracket:
        for slot in (h, a):
            if slot.startswith("3") and "/" in slot:
                groups_set = set(slot[1:].split("/"))
                third_slots.append((mid, slot, groups_set))
    # map (mid, slot-token) -> team via matching keyed by mid+side
    matched = _match_thirds(qualifying_thirds,
                            [(i, s) for i, (_, s) in enumerate(
                                [(t[0], t[2]) for t in third_slots])], rng)
    third_assign = {third_slots[i][0:2]: team for i, team in matched.items()}

    levels: Dict[str, int] = defaultdict(int)
    winner: Dict[int, str] = {}
    loser: Dict[int, str] = {}

    def resolve(slot: str, mid: int) -> str:
        if slot.startswith("W"):
            return winner[int(slot[1:])]
        if slot.startswith("L"):
            return loser[int(slot[1:])]
        if slot.startswith("3") and "/" in slot:
            return third_assign[(mid, slot)]
        return slot_team[slot]

    for mid, hs, as_ in bracket:
        home, away = resolve(hs, mid), resolve(as_, mid)
        lvl = _ROUND_LEVEL.get(mid)
        if lvl:
            levels[home] = max(levels[home], lvl)
            levels[away] = max(levels[away], lvl)
        host = _host_of(home, away)
        res = engine.simulate_match(home, away, neutral=host is None, host=host,
                                    knockout=True, rng=rng)
        w = res["winner"]
        l = away if w == home else home
        winner[mid], loser[mid] = w, l

    champ = winner[104]
    levels[champ] = 6
    return levels, champ


def simulate_tournament_2026(engine: WorldCupLambdaEngine, n_sims: int = 10000,
                             seed: Optional[int] = None,
                             year: int = 2026) -> Dict[str, Dict[str, float]]:
    groups, bracket = load_2026(year)
    rng = random.Random(seed)
    teams = [t for ts in groups.values() for t in ts]
    tally = {t: defaultdict(int) for t in teams}
    for _ in range(n_sims):
        levels, _ = simulate_once(engine, groups, bracket, rng)
        for team, lvl in levels.items():
            # level loop already credits 'champion' (level 6) via _LEVEL_NAME
            for L in range(1, lvl + 1):
                tally[team][_LEVEL_NAME[L]] += 1
    return {t: {k: v / n_sims for k, v in d.items()} for t, d in tally.items()}


def _cli() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--top", type=int, default=20)
    args = ap.parse_args()

    engine = WorldCupLambdaEngine.from_ratings_file()
    # ingest any 2026 results already played so the sim starts from current state
    from src.fetchers.fetch_openfootball import fetch_edition
    played = [{"home": r["home"], "away": r["away"], "home_score": r["hs"],
               "away_score": r["as_"], "neutral": r["home"] not in HOSTS
               and r["away"] not in HOSTS,
               "host": _host_of(r["home"], r["away"])}
              for r in fetch_edition(2026) if r["played"]]
    if played:
        engine.apply_results(played)

    res = simulate_tournament_2026(engine, n_sims=args.sims, seed=args.seed)
    ranked = sorted(res.items(), key=lambda kv: kv[1].get("champion", 0), reverse=True)
    print(f"2026 WORLD CUP — {args.sims} sims on the real bracket "
          f"({len(played)} result(s) ingested)\n")
    print(f"{'Team':<22}{'Champ':>7}{'Final':>7}{'SF':>7}{'QF':>7}{'R16':>7}{'R32':>7}")
    for team, d in ranked[:args.top]:
        print(f"{team:<22}{d.get('champion',0):>7.1%}{d.get('reach_final',0):>7.1%}"
              f"{d.get('reach_sf',0):>7.1%}{d.get('reach_qf',0):>7.1%}"
              f"{d.get('reach_r16',0):>7.1%}{d.get('reach_r32',0):>7.1%}")
    print(f"\n(title probabilities sum to {sum(d.get('champion',0) for _,d in ranked):.3f})")


if __name__ == "__main__":
    _cli()
