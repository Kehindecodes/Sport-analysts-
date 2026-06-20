"""
MatchContext factory  (IMPLEMENTATION_PLAN §2 Task 2.5, Phase 2)
================================================================

Computes the INPUTS to the two prediction-time context features (which are
already implemented in the engine's lambda layer) and assembles a `MatchContext`
so they fire automatically in the default prediction path. The two features have
DIFFERENT data needs — do not assume event data for both:

draw_proneness  (∈ [0,1])  — DATA-DRIVEN, batch from historical FINAL SCORES,
  zero event-data dependency. Preferred definition: *excess draws vs the model's
  own expectation* — for each of a team's recent internationals, take the draw
  probability the λ engine implies and sum to get expected draws, then compare to
  actual draws and normalise the gap into [0,1]. A simpler v1 (no engine) is the
  raw draw share over the last N games (noisier, not opponent-adjusted). Computed
  once at ingestion, refreshed as results land — NOT accrued during the tournament.

low_block  — TIERED (the precise version needs paid event data):
  1. **Manual seed** (guaranteed fallback): hand-labelled in wc_team_profiles.json.
  2. **Box-score proxy** (cheap data): low possession + many shots conceded + few
     goals/xG conceded. Needs possession/shots-against (API-Football tier) which
     is NOT ingested yet — `low_block_box_score_proxy` returns None until it is.
  3. **Event-data version** (upgrade): opponent shot volume vs xG/shot, PPDA,
     line height (Sportmonks/StatsBomb/Opta). Not implemented; hook documented.
  Live in-tournament results are ADJUSTMENT ONLY (a team plays 3 group games — you
  cannot learn its style here): they may strengthen/relax a SEEDED flag, never
  DISCOVER a new low_block team. This is the USA-Paraguay guard rail.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

try:  # normal package import
    from src.models.wc_lambda_engine import MatchContext
except ImportError:  # fallback when run from within src/models
    from wc_lambda_engine import MatchContext

PROFILES_PATH = os.path.join(os.path.dirname(__file__), "wc_team_profiles.json")
HOSTS_2026 = {"USA", "Canada", "Mexico"}

# ⚠ UNFITTED GUESSES — TODO(Phase 7): tune against held-out results / the live
#   tracker. Not data-derived; only shape the normalisations sensibly.
DRAW_PRONENESS_N_RECENT = 20       # window of a team's most recent internationals
DRAW_PRONENESS_PRIOR_GAMES = 5.0   # shrink toward 0 when the sample is small
DRAW_EXCESS_FULLSCALE = 0.18       # excess-draw gap (preferred) mapped to dp == 1
BASELINE_DRAW_RATE = 0.26          # v1: typical international draw rate
DRAW_SHARE_FULLSCALE = 0.60        # v1: draw share mapped to dp == 1
LOW_BLOCK_RELAX_AVG_GA = 2.0       # live adjust: relax a seeded block shipping >2 GA/game
FORM_WINDOW = 5                    # Term 3: short-window form lookback (internationals)
FORM_PRIOR_GAMES = 3.0             # Term 3: shrink the form ratio toward 1.0 for
                                   # small samples (only ~5 games -> do not over-react)
# Task 1.1 — form-gated low_block classification.
LOW_BLOCK_DEFENCE_COLLAPSE_RATIO = 1.4  # a reputation block whose recent defence_form
                                   # (Term-3 ratio) spikes above this is conceding far
                                   # more than expected -> no longer a LIVE block; veto
                                   # the seed (Tunisia 5-0 to Belgium, leaking all over).
LOW_BLOCK_XGPS_MAX = 0.09          # box-score fingerprint: a true low block denies
                                   # shot QUALITY -> opponent xG-per-shot <= ~0.09 even
                                   # while conceding shot VOLUME (Cape Verde 0.085).
# Agent->model interface (LAMBDA_CORRECTIONS_PLAN Task I.2/I.5). A tactical_read is
# only allowed to OVERRIDE the proxy ladder when the agent is confident enough; a
# low-confidence read (thin-coverage minnow) falls back to the proxy ladder — the
# graceful-degradation guard rail. The model DETECTS nothing here: it just RESPONDS
# to the agent's pre-match web read by populating the existing MatchContext fields.
TACTICAL_READ_MIN_CONFIDENCE = {"medium", "high"}

_profiles_cache: Optional[Dict] = None


# ------------------------------------------------------------------ profiles file
def load_profiles(path: str = PROFILES_PATH) -> Dict:
    """Load (and cache) the curated profiles file. Missing file -> neutral
    defaults, so the factory degrades to no-op context."""
    global _profiles_cache
    fallback = {"profiles": {}, "defaults": {"low_block": False, "high_line": False}}
    if path != PROFILES_PATH:
        if not os.path.exists(path):
            return fallback
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    if _profiles_cache is None:
        if not os.path.exists(path):
            return fallback
        with open(path, "r", encoding="utf-8") as f:
            _profiles_cache = json.load(f)
    return _profiles_cache


def _profile_for(team: str, profiles: Dict) -> Dict:
    """Merge a team's profile over the defaults (absent fields -> neutral)."""
    defaults = profiles.get("defaults", {})
    float_keys = ("draw_proneness", "attack_form", "defence_form")
    bool_keys = ("low_block", "high_line")
    merged = {
        "draw_proneness": float(defaults.get("draw_proneness", 0.0)),
        "attack_form": float(defaults.get("attack_form", 1.0)),
        "defence_form": float(defaults.get("defence_form", 1.0)),
        "low_block": bool(defaults.get("low_block", False)),
        "high_line": bool(defaults.get("high_line", False)),
    }
    p = profiles.get("profiles", {}).get(team)
    if p:
        for k in float_keys + bool_keys:
            if k in p:
                merged[k] = float(p[k]) if k in float_keys else bool(p[k])
    # Provenance (Task 1.1 §A.3). A computed profiles dict (build_profiles) carries
    # an explicit low_block_source; a raw FILE profile does not, so derive it from
    # the seed (a True flag in the file is a manual reputation seed -> cold-start).
    src = (p or {}).get("low_block_source")
    if src is None:
        src = "seed_coldstart" if merged["low_block"] else "default_open"
    merged["low_block_source"] = src
    return merged


# ----------------------------------------------------- draw_proneness (data-driven)
def _scores(r: Dict):
    """Pull a (home, away) final score out of either match row shape
    (openfootball uses hs/as_; the normalized/football-data shape uses
    home_score/away_score). Returns (None, None) for unplayed rows."""
    hs = r.get("hs", r.get("home_score"))
    as_ = r.get("as_", r.get("away_score"))
    return hs, as_


def derive_draw_proneness(
    team: str,
    results: List[Dict],
    engine=None,
    n_recent: int = DRAW_PRONENESS_N_RECENT,
) -> float:
    """draw_proneness in [0,1] from a team's recent FINAL SCORES.

    With an `engine`, uses the preferred opponent-adjusted definition (excess
    draws vs the λ engine's implied draw probability). Without one, falls back to
    the v1 raw-draw-share heuristic. Either way the result is shrunk toward 0 for
    small samples. Zero event-data dependency."""
    rows = []
    for r in results:
        if team not in (r.get("home"), r.get("away")):
            continue
        hs, as_ = _scores(r)
        if hs is None or as_ is None:
            continue
        rows.append(r)
    rows.sort(key=lambda r: r.get("date") or "")
    if n_recent:
        rows = rows[-n_recent:]
    g = len(rows)
    if g == 0:
        return 0.0

    draws = sum(1 for r in rows if _scores(r)[0] == _scores(r)[1])

    if engine is not None:
        # Preferred: excess draws over what the model expected.
        expected = 0.0
        for r in rows:
            try:
                p = engine.match_probabilities(r["home"], r["away"])
                expected += float(p["p_draw"])
            except Exception:
                expected += draws / g  # neutral contribution if a team is unrated
        gap = (draws - expected) / g
        dp = gap / DRAW_EXCESS_FULLSCALE
    else:
        # v1: raw draw share, re-based on the typical international draw rate.
        share = draws / g
        dp = (share - BASELINE_DRAW_RATE) / (DRAW_SHARE_FULLSCALE - BASELINE_DRAW_RATE)

    dp = max(0.0, dp)
    shrink = g / (g + DRAW_PRONENESS_PRIOR_GAMES)
    return float(min(1.0, dp * shrink))


# ----------------------------------------------------- short-window form (Term 3)
def derive_form(
    team: str,
    results: List[Dict],
    engine=None,
    n_recent: int = FORM_WINDOW,
) -> "tuple[float, float]":
    """Opponent-adjusted (attack_form, defence_form) ratios for a team over its
    last `n_recent` internationals, each centred on 1.0 (LAMBDA_CORRECTIONS_PLAN
    Term 3, Task 3.1).

    attack_form  = recent goals SCORED / the λ the team *should* have scored given
                   its opponents (the engine's rating-driven base λ for that side);
    defence_form = recent goals CONCEDED / the λ it *should* have conceded.
    <1 => misfiring / tight, >1 => hot / leaky.

    Needs an `engine` to compute the opponent-adjusted expectation; without one
    (or with no usable history) it returns the neutral (1.0, 1.0) — a Term-3
    no-op, which is also what preserves the ctx=None == pure-rating contract.
    Ratios are shrunk toward 1.0 for small samples (FORM_PRIOR_GAMES) so a single
    fluke result cannot swing λ. Zero event-data dependency (final scores only)."""
    atk, dfn, _ = _form_ratios(team, results, engine=engine, n_recent=n_recent)
    return atk, dfn


def _form_ratios(
    team: str,
    results: List[Dict],
    engine=None,
    n_recent: int = FORM_WINDOW,
) -> "tuple[float, float, int]":
    """Core of `derive_form`, but also returns `used` — the number of historical
    games that produced a usable opponent-adjusted expectation. `used == 0` means
    the (1.0, 1.0) ratios are a DEFAULT (no data), not a COMPUTED 1.0 — the Task
    8.3 input-completeness guard relies on this distinction to tell a genuinely
    neutral team from one that silently fell back to the base model."""
    if engine is None:
        return 1.0, 1.0, 0

    rows = []
    for r in results:
        if team not in (r.get("home"), r.get("away")):
            continue
        hs, as_ = _scores(r)
        if hs is None or as_ is None:
            continue
        rows.append(r)
    rows.sort(key=lambda r: r.get("date") or "")
    if n_recent:
        rows = rows[-n_recent:]
    g = len(rows)
    if g == 0:
        return 1.0, 1.0, 0

    gf = ga = exp_gf = exp_ga = 0.0
    used = 0
    for r in rows:
        home, away = r.get("home"), r.get("away")
        hs, as_ = _scores(r)
        try:
            lam_h, lam_a = engine.expected_goals(home, away)
        except Exception:
            continue  # unrated opponent -> no usable expectation, skip this game
        if home == team:
            gf += hs; ga += as_; exp_gf += lam_h; exp_ga += lam_a
        else:
            gf += as_; ga += hs; exp_gf += lam_a; exp_ga += lam_h
        used += 1

    if used == 0 or exp_gf <= 0.0 or exp_ga <= 0.0:
        return 1.0, 1.0, 0

    atk = gf / exp_gf
    dfn = ga / exp_ga
    shrink = used / (used + FORM_PRIOR_GAMES)
    atk = 1.0 + shrink * (atk - 1.0)
    dfn = 1.0 + shrink * (dfn - 1.0)
    return float(atk), float(dfn), used


# --------------------------------------------------------------- low_block (tiered)
def low_block_box_score_proxy(stats: Optional[Dict]) -> Optional[bool]:
    """Tier 2: approximate low_block from cheap box-score data — the deep-block
    FINGERPRINT (Task 1.1 confirm): low own possession, high opponent shot VOLUME
    but low opponent shot QUALITY and few goals conceded. A minnow can fit this and
    be a live block DESPITE a big Elo gap (Cape Verde: 5-man block, 0.085 xG/shot),
    so this confirms the flag independently of reputation/Elo.

    Returns None when the required stats are absent (the case today: possession/
    shots-against are NOT ingested), so callers fall back to the manual seed.
    `stats` keys: possession (%), shots_against, goals_against, games, and the
    optional `xg_against` (when present, opponent xG-per-shot must be <= the
    fingerprint threshold — the shot-QUALITY-denial signal)."""
    if not stats:
        return None
    needed = ("possession", "shots_against", "goals_against", "games")
    if any(stats.get(k) is None for k in needed):
        return None
    g = stats["games"] or 1
    poss = stats["possession"]
    shots_against = stats["shots_against"]
    sa = shots_against / g
    ga = stats["goals_against"] / g
    fingerprint = poss < 45.0 and sa >= 13.0 and ga <= 1.2
    # Shot-QUALITY denial: if an xG-against feed exists, require a low opponent
    # xG-per-shot too (volume conceded, quality denied). Absent xG -> volume proxy.
    xg_against = stats.get("xg_against")
    if xg_against is not None and shots_against:
        fingerprint = fingerprint and (xg_against / shots_against) <= LOW_BLOCK_XGPS_MAX
    return bool(fingerprint)


def recent_defence_collapse(defence_form: Optional[float]) -> bool:
    """Task 1.1 veto: a reputation low block whose recent defence has spiked is no
    longer a LIVE block. Reuses the Term-3 defence_form ratio (>1 = conceding more
    than expected); above LOW_BLOCK_DEFENCE_COLLAPSE_RATIO the seed is deactivated.
    `None` (no usable recent form) means no veto — fall back to the seed."""
    return defence_form is not None and defence_form > LOW_BLOCK_DEFENCE_COLLAPSE_RATIO


def _adjust_low_block(seeded: bool, team: str, current_results: Optional[List[Dict]]) -> bool:
    """Live = adjustment only. May RELAX a seeded block that is shipping goals in
    the current tournament; NEVER promotes an unseeded team to low_block."""
    if not seeded or not current_results:
        return bool(seeded)
    ga = games = 0
    for r in current_results:
        if team not in (r.get("home"), r.get("away")):
            continue
        hs, as_ = _scores(r)
        if hs is None or as_ is None:
            continue
        ga += as_ if r.get("home") == team else hs
        games += 1
    if games and (ga / games) > LOW_BLOCK_RELAX_AVG_GA:
        return False  # block isn't holding -> relax
    return True


def resolve_low_block_with_source(
    team: str,
    profiles: Dict,
    boxscore: Optional[Dict] = None,
    current_results: Optional[List[Dict]] = None,
    defence_form: Optional[float] = None,
) -> "tuple[bool, str]":
    """Like `resolve_low_block`, but also returns the PROVENANCE of the flag
    (LAMBDA_CORRECTIONS_PLAN Task 1.1 §A.3) ∈ {computed, seed_coldstart,
    default_open}:

    - ``computed``      — box-score shot-quality data was available and drove the
                          flag (the mature, opponent-relative, self-updating path);
    - ``seed_coldstart``— no computed signal, so the manual reputation seed was used
                          (cold-start fallback for a thin-data / first-match team);
    - ``default_open``  — neither: an unseeded, un-computed underdog is OPEN.

    The audit line on each prediction surfaces this so a reader can tell whether the
    flag came from data or from the fallback list. The boolean is computed exactly
    as `resolve_low_block` (the source is orthogonal to the value)."""
    seed = _profile_for(team, profiles)["low_block"]
    proxy = low_block_box_score_proxy(boxscore.get(team) if boxscore else None)
    if proxy is not None:
        source = "computed"
    elif seed:
        source = "seed_coldstart"
    else:
        source = "default_open"

    flag = bool(seed) or (proxy is True)
    if not flag:
        return False, source
    if recent_defence_collapse(defence_form):
        return False, source  # form veto: a leaking "block" is not a live block
    return _adjust_low_block(flag, team, current_results), source


def resolve_low_block(
    team: str,
    profiles: Dict,
    boxscore: Optional[Dict] = None,
    current_results: Optional[List[Dict]] = None,
    defence_form: Optional[float] = None,
) -> bool:
    """Task 1.1: a team is a LIVE low block iff it is confirmed by reputation/
    box-score AND its recent defence has not collapsed —
    `is_live_low_block = (seed OR box-score fingerprint) AND NOT recent_defence_collapse`.

    The seed/proxy are the discovery sources (a minnow CAN be a block — most are
    vs elite sides, so the box-score fingerprint confirms it even at a big Elo
    gap). The form veto (`defence_form`, the Term-3 ratio) overrides the seed when
    a reputation block is leaking (Tunisia 5-0 to Belgium): form can deactivate
    the flag, which is what stops Term 1 from dampening the wrong favourite. This
    veto is resolved at context-build time, i.e. BEFORE the engine applies Term
    1/2/3 (LAMBDA_CORRECTIONS_PLAN Task 1.2 order of operations). Finally a live
    downgrade-only adjustment relaxes a block shipping goals in-tournament.
    Guaranteed to resolve from the manual seed alone when no box-score/form data
    exists. See `resolve_low_block_with_source` for the flag's provenance tag."""
    return resolve_low_block_with_source(
        team, profiles, boxscore=boxscore,
        current_results=current_results, defence_form=defence_form)[0]


# ---------------------------------------------------------------- profile assembly
def build_profiles(
    history: Optional[List[Dict]] = None,
    *,
    engine=None,
    current_results: Optional[List[Dict]] = None,
    boxscore: Optional[Dict] = None,
    teams: Optional[set] = None,
    profiles_path: str = PROFILES_PATH,
    form_window: int = FORM_WINDOW,
) -> Dict:
    """Batch-compute a full profiles dict (same shape as the file) from data:
    data-driven draw_proneness over `history` (+ current_results), tiered
    low_block. Pass `teams` to restrict the (potentially expensive) computation
    to a known set — e.g. just the current fixtures' sides; the seeded teams are
    always included. `form_window` is the Term-3 lookback (a tunable discrete
    hyperparameter, default FORM_WINDOW) — how many recent internationals
    `derive_form` averages. Pass the result to `build_match_context(..., profiles=...)`."""
    base = load_profiles(profiles_path)
    history = list(history or [])
    pooled = history + list(current_results or [])

    want = set(base.get("profiles", {}).keys())  # always include manual seeds
    if teams is not None:
        want |= set(teams)
    else:
        for r in pooled:
            want.add(r.get("home"))
            want.add(r.get("away"))
    want.discard(None)

    out = {}
    for t in want:
        # Task 1.2 order of operations: resolve the form-gated low_block FIRST (the
        # defence_form ratio vetoes a leaking seed), so the flag the engine reads is
        # already form-corrected before it applies Term 1/2, then Term 3.
        atk_form, dfn_form, used = _form_ratios(t, pooled, engine=engine,
                                                n_recent=form_window)
        low_block, low_block_source = resolve_low_block_with_source(
            t, base, boxscore=boxscore, current_results=current_results,
            defence_form=dfn_form)
        out[t] = {
            "draw_proneness": derive_draw_proneness(t, pooled, engine=engine),
            "attack_form": atk_form,
            "defence_form": dfn_form,
            "low_block": low_block,
            # Task 1.1 §A.3 provenance: {computed, seed_coldstart, default_open}.
            "low_block_source": low_block_source,
            "high_line": _profile_for(t, base)["high_line"],
            # Task 8.3 provenance: "computed" means form was derived from real
            # games; "defaulted" means it fell back to the neutral 1.0 because no
            # usable history existed (engine missing / unrated opponents). The
            # input-completeness guard treats defaulted form as INCOMPLETE so a
            # fixture can never silently ship the base model (Sweden–Tunisia bug).
            "form_source": "computed" if used > 0 else "defaulted",
            # Whether this team is a MANUAL low-block seed (hard-gated case): an
            # unresolved flag on a seeded block is an error, not a warning.
            "low_block_seeded": bool(_profile_for(t, base)["low_block"]),
        }
    return {"profiles": out, "defaults": base.get("defaults", {})}


# ----------------------------------------------------- Task 8.3: input-completeness
def _slug(team: str) -> str:
    """Compact identifier for an input_warnings entry, e.g. 'tunisia'."""
    return (team or "?").strip().lower().replace(" ", "_")


def check_input_completeness(home: str, away: str, profiles: Optional[Dict]) -> Dict:
    """Task 8.3 guard. Before a prediction is emitted, verify each side's
    correction INPUTS are resolved from real data rather than silently defaulted —
    the failure that let Sweden–Tunisia and Ivory Coast–Ecuador run as the base
    model on exactly the fixtures the corrections were built for.

    Returns ``{"warnings": [...], "errors": [...]}``:
    - WARNING — a side's form is `defaulted` (no usable history), so Term 3 (and
      the form-veto on low_block) silently no-op'd for it.
    - ERROR (hard-gate) — a side that is a MANUAL low-block seed has defaulted
      form: its low_block flag could not be form-vetoed, so Term 1 would dampen
      the favourite on an UNVERIFIED block. The caller should block/flag rather
      than ship the number.

    A profiles dict from the FILE (no `form_source`) is treated as defaulted, so
    the no-data emit path also surfaces warnings instead of shipping silently."""
    profiles = profiles if profiles is not None else load_profiles()
    warnings: List[str] = []
    errors: List[str] = []
    for team, side in ((home, "home"), (away, "away")):
        p = profiles.get("profiles", {}).get(team, {})
        form_source = p.get("form_source", "defaulted")
        seeded = bool(p.get("low_block_seeded", p.get("low_block", False)))
        slug = _slug(team)
        if form_source != "computed":
            warnings.append(f"{slug}.form defaulted")
            if seeded:
                errors.append(
                    f"{slug}.low_block unresolved "
                    f"(seeded block, form defaulted — veto untested)"
                )
    return {"warnings": warnings, "errors": errors}


def apply_tactical_read(
    ctx: MatchContext,
    home: str,
    away: str,
    tactical_read: Optional[Dict],
) -> "tuple[MatchContext, List[str]]":
    """Overlay an agent Pass-0 `tactical_read` onto a proxy-ladder MatchContext
    (LAMBDA_CORRECTIONS_PLAN agent interface I.1/I.2/I.5). The agent DETECTS (reads
    pre-match web text); the model RESPONDS — this only re-sources the EXISTING
    MatchContext fields, it adds no new pathway.

    Schema (Task I.1):
        {"low_block_likelihood": 0.20,          # underdog's deep-block PROBABILITY
         "attack_form":  {"Canada": 1.00, ...}, # per-team form ratios (centred 1.0)
         "defence_form": {"Canada": 1.00, ...},
         "confidence": "low|medium|high",
         "sources": [...]}

    Precedence (Task I.2 — EXCLUSIVE, one owner per fixture): a confident read
    (confidence >= medium) OVERRIDES the proxy ladder; the proxy/computed path does
    NOT also fire. A low-confidence read falls back to the proxy ladder untouched
    (Task I.5 graceful degradation). Returns (ctx, notes); `notes` is the audit
    trail (what was overridden, or why the read was ignored)."""
    notes: List[str] = []
    if not tactical_read:
        notes.append("tactical_read: none (proxy ladder)")
        return ctx, notes

    conf = str(tactical_read.get("confidence", "")).lower()
    if conf not in TACTICAL_READ_MIN_CONFIDENCE:
        # Never force an override on a guess — fall back to the proxy ladder.
        notes.append(f"tactical_read: confidence '{conf or '?'}' < medium -> proxy ladder")
        return ctx, notes

    # low_block: the read's likelihood is the UNDERDOG's deep-block probability.
    # Set it on BOTH sides — the engine reads only the underdog's, so the favourite's
    # copy is inert; this avoids threading Elo/supremacy into the context builder.
    ll = tactical_read.get("low_block_likelihood")
    if ll is not None:
        ll = float(min(max(float(ll), 0.0), 1.0))
        ctx.low_block_likelihood_a = ll
        ctx.low_block_likelihood_b = ll
        ctx.low_block_source_a = "agent"
        ctx.low_block_source_b = "agent"
        notes.append(f"low_block_likelihood={ll:.2f} (agent, conf={conf})")

    # form: agent ratios replace the computed-from-history ratios for any named side.
    atk = tactical_read.get("attack_form") or {}
    dfn = tactical_read.get("defence_form") or {}
    for team, set_atk, set_dfn in (
        (home, lambda v: setattr(ctx, "attack_form_a", v),
               lambda v: setattr(ctx, "defence_form_a", v)),
        (away, lambda v: setattr(ctx, "attack_form_b", v),
               lambda v: setattr(ctx, "defence_form_b", v)),
    ):
        if team in atk:
            set_atk(float(atk[team]))
        if team in dfn:
            set_dfn(float(dfn[team]))
    if atk or dfn:
        notes.append(f"form overridden (agent): {sorted(set(atk) | set(dfn))}")
    return ctx, notes


def build_match_context(
    home: str,
    away: str,
    *,
    stage: str = "group",
    knockout: bool = False,
    host: Optional[str] = None,
    must_win_home: bool = False,
    must_win_away: bool = False,
    profiles: Optional[Dict] = None,
    tactical_read: Optional[Dict] = None,
) -> MatchContext:
    """Assemble a MatchContext for `home` (axis A) vs `away` (axis B). Pass a
    `profiles` dict from `build_profiles` for data-driven draw_proneness; omitting
    it uses the file (manual low_block seeds; draw_proneness 0 until computed).

    An optional `tactical_read` (agent Pass-0 output) is overlaid LAST via
    `apply_tactical_read` — a confident read overrides the proxy-ladder low_block /
    form; a low-confidence or absent read leaves the proxy values intact."""
    profiles = profiles if profiles is not None else load_profiles()
    pa = _profile_for(home, profiles)
    pb = _profile_for(away, profiles)

    ctx = MatchContext(
        low_block_a=pa["low_block"],
        low_block_b=pb["low_block"],
        low_block_source_a=pa["low_block_source"],
        low_block_source_b=pb["low_block_source"],
        draw_proneness_a=pa["draw_proneness"],
        draw_proneness_b=pb["draw_proneness"],
        high_line_a=pa["high_line"],
        high_line_b=pb["high_line"],
        must_win_a=must_win_home,
        must_win_b=must_win_away,
        attack_form_a=pa["attack_form"],
        attack_form_b=pb["attack_form"],
        defence_form_a=pa["defence_form"],
        defence_form_b=pb["defence_form"],
        stage="knockout" if knockout else stage,
    )
    if tactical_read is not None:
        ctx, _ = apply_tactical_read(ctx, home, away, tactical_read)
    return ctx
