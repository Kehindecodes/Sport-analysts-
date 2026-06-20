"""
World Cup Lambda (λ) Engine
===========================

A self-contained goal-expectancy engine for international tournament football.

The club pipeline (raw.db -> preprocessing -> MatchOutcomePredictor) cannot be
used for the World Cup: there are no international fixtures in raw.db, matches are
played at neutral venues, and knockout games cannot draw. This engine is instead
**rating-driven** — feed it each national team's World-Football-Elo and it returns
calibrated Poisson lambdas (expected goals) for any fixture, then derives every
market and simulates the bracket.

Pipeline (see IMPLEMENTATION_PLAN(world-cup).md):

    Elo(a), Elo(b)  ->  expected_goals  ->  (lambda_a, lambda_b)
                                              |
                                              v
                        DixonColesModel.generate_score_matrix  (reused)
                                              |
              +-------------------------------+-------------------------------+
              v                               v                               v
        1X2 / BTTS / O-U            knockout P(advance)              MC tournament
        (regulation)               (extra time + penalties)         (groups -> bracket)

Run as a module for a demo:

    python -m src.models.wc_lambda_engine
"""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# Reuse the existing Dixon-Coles score-matrix math rather than duplicating it.
try:  # normal package import (python -m src.models.wc_lambda_engine)
    from src.models.correct_score_model import DixonColesModel
except ImportError:  # fallback when run from within src/models
    from correct_score_model import DixonColesModel


RATINGS_PATH = os.path.join(os.path.dirname(__file__), "wc_elo_ratings.json")
STYLE_PATH = os.path.join(os.path.dirname(__file__), "wc_style_ratings.json")


def load_ratings(path: str = RATINGS_PATH) -> Dict[str, float]:
    """Load the seed Elo ratings dict ({team: elo})."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {k: float(v) for k, v in data["ratings"].items()}


@dataclass
class MatchContext:
    """
    Prediction-time context layer (IMPLEMENTATION_PLAN §2.3, Phase 2.5).

    A thin warp on top of the stable rating-driven lambdas for one specific WC
    fixture. Every field defaults to the neutral "no information" state, so an
    omitted context (`ctx=None`) reproduces the pure rating-driven lambdas
    *exactly* — the engine never special-cases its absence.

    Fields map to the two empirically-added features the June-2026 openers
    motivated (see plan §7.4):

    - `low_block_{a,b}` — the side parks a deep, compact block (concedes shot
      COUNT but not shot QUALITY). When the *underdog* is low_block, the engine
      dampens the FAVOURITE's lambda (`low_block_fav_lambda_mult`); it never
      touches the underdog. Evidence: Canada 13 shots / 1.25 xG vs Bosnia.
    - `draw_proneness_{a,b}` in [0,1] — a team's excess draw tendency. Compresses
      the supremacy tilt toward a level game. Evidence: Bosnia on 6 straight draws.

    `high_line_{a,b}` / `must_win_{a,b}` feed the BTTS openness overlay (Phase 4).

    `attack_form_{a,b}` / `defence_form_{a,b}` are the short-window form ratios
    (LAMBDA_CORRECTIONS_PLAN Term 3), each centred on 1.0: a side's recent goals
    scored / conceded vs the λ it *should* have, opponent-adjusted and shrunk
    toward 1.0 for small samples. <1 = misfiring / tight, >1 = hot / leaky. They
    fade each team's attack λ toward its current form; all-1.0 (the default) is an
    exact no-op, so an omitted/neutral context never changes the rating λ.

    `low_block_likelihood_{a,b}` ∈ [0,1] (LAMBDA_CORRECTIONS_PLAN Task 1.3 / agent
    interface I.1) is the PROBABILITY the side sets up a deep block in THIS match —
    the honest, soft form of the boolean above. When set (not None) it OVERRIDES the
    boolean and blends the two mutually-exclusive corrections: Term 1 dampens the
    favourite × likelihood, Term 2 boosts × (1 − likelihood). `None` falls back to
    the boolean (True == 1.0, False == 0.0). `low_block_source_{a,b}` is an audit
    tag for where the flag came from ({computed, seed_coldstart, default_open,
    agent}); it never affects the math.
    """
    low_block_a: bool = False
    low_block_b: bool = False
    low_block_likelihood_a: Optional[float] = None
    low_block_likelihood_b: Optional[float] = None
    low_block_source_a: str = "default_open"
    low_block_source_b: str = "default_open"
    draw_proneness_a: float = 0.0
    draw_proneness_b: float = 0.0
    high_line_a: bool = False
    high_line_b: bool = False
    must_win_a: bool = False
    must_win_b: bool = False
    attack_form_a: float = 1.0
    attack_form_b: float = 1.0
    defence_form_a: float = 1.0
    defence_form_b: float = 1.0
    stage: str = "group"


def load_style_ratings(path: str = STYLE_PATH) -> Dict[str, Dict[str, float]]:
    """
    Load per-team attack/defense multipliers ({team: {atk, dfn, games}}).

    Returns {} if the file is absent — the engine then falls back to pure
    Elo-only goal expectancy (every team's style defaults to 1.0/1.0, which
    reproduces the original Elo-only lambdas exactly). Built by
    `src.fetchers.fetch_worldcup.build_style_ratings`.
    """
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {k: dict(v) for k, v in data.get("style", {}).items()}


@dataclass
class WorldCupLambdaEngine:
    """
    Converts national-team Elo ratings into Poisson goal-expectancy (lambda)
    and derives match markets + tournament outcomes.

    All knobs are constructor args so the engine can be re-calibrated against a
    real international results set without touching the math (see plan §5).
    """

    base_total: float = 2.6          # avg total goals: neutral, evenly matched
    goal_supremacy_scale: float = 0.40  # goal supremacy per 100 Elo of edge
    mismatch_bonus: float = 0.18     # extra total goals per unit of |supremacy|
    host_elo_bonus: float = 80.0     # Elo added to the host at its own venue
    home_field_elo: float = 65.0     # generic home edge (non-host, non-neutral)
    rho: float = -0.11               # Dixon-Coles low-score correlation
    lambda_min: float = 0.15
    lambda_max: float = 5.0
    max_goals: int = 8
    penalty_tilt: float = 0.20       # how much Elo tilts a shootout off 50/50

    # ---- Phase 2.5 / Phase 4 context + market knobs.
    # ⚠ UNFITTED GUESSES — TODO(Phase 7): replace every value below with a tuned
    #   coefficient (calibration/tune.py, minimising held-out log-loss against
    #   StatsBomb WC-2018 + the 2026 openers). They are NOT empirically derived;
    #   they are placeholders chosen only to give the features a sane direction
    #   and magnitude so the pipeline + acceptance tests can run end to end.
    low_block_fav_lambda_mult: float = 0.88   # GUESS: cut the FAVOURITE's lambda
                                              # ~12% vs a low-block underdog.
    low_block_activation_threshold: float = 0.5  # CALIBRATE (Task 1.3): a low block
                                              # is matchup behaviour, not a team trait —
                                              # the flag is only ACTIVE when the side is
                                              # a significant underdog (|supremacy| above
                                              # this, in goals). Below it the flag is
                                              # DORMANT (treated as open): Cape Verde
                                              # bunkers vs Spain (gap 2.4), not vs a
                                              # near-peer (Saudi, gap 0.46). Seeded at
                                              # 0.5 — keeps the documented true-positive
                                              # Canada–Bosnia (0.56) live while killing
                                              # near-peers; the plan's 0.8 guess would
                                              # wrongly deactivate Canada–Bosnia.
    draw_proneness_supremacy_compression: float = 0.35  # GUESS: shrink supremacy
                                              # up to 35% at draw_proneness == 1.
    first_half_lambda_fraction: float = 0.43  # within the plan's stated empirical
                                              # ~0.42-0.45 band; still CALIBRATE.
    btts_openness_weight: float = 0.35        # GUESS: small logit bump per unit
                                              # of game-openness in the BTTS overlay.
    knockout_total_mult: float = 0.92         # GUESS: knockouts are tighter/lower-
                                              # scoring than group games -> scale
                                              # the total down when ctx.stage is a
                                              # knockout (STAGE_GOAL_MULT, Appendix C).

    # ---- LAMBDA_CORRECTIONS_PLAN Term 2: non-linear quality-gap boost.
    # ⚠ UNFITTED GUESSES — TODO(Phase 7): fit JOINTLY with goal_supremacy_scale /
    #   mismatch_bonus (Task 2.4 — Term 2 and the linear Elo->goals map overlap;
    #   tuning either alone double-counts). Convex amplification of the supremacy
    #   (and, more mildly, the total) once the rating gap clears the threshold —
    #   blowouts scale faster than the linear map (Germany 7-1 Curaçao).
    gap_boost_threshold: float = 1.0   # GUESS: goal-supremacy above which a gap is
                                       # a minnow mismatch (~1.0 goals of edge).
    gap_boost_coef: float = 0.35       # GUESS: amplification strength.
    gap_boost_convexity: float = 1.5   # GUESS: >1 => super-linear in the excess gap.

    # ---- LAMBDA_CORRECTIONS_PLAN Term 3: short-window form weight.
    # ⚠ UNFITTED GUESS — TODO(Phase 7): fit JOINTLY with the rating recency decay
    #   (Task 3.4). How hard recent form bends λ; small, because the rating prior
    #   must still dominate — this is a nudge, not a takeover. The form RATIOS
    #   themselves are computed at ingestion (wc_context.derive_form, FORM_WINDOW).
    form_weight: float = 0.25          # GUESS: per-unit-of-form λ nudge.

    ratings: Dict[str, float] = field(default_factory=dict)
    style_ratings: Dict[str, Dict[str, float]] = field(default_factory=dict)
    _dc: DixonColesModel = field(init=False, repr=False)
    _matrix_cache: Dict[Tuple[float, float], np.ndarray] = field(
        init=False, repr=False, default_factory=dict)

    def __post_init__(self) -> None:
        self._dc = DixonColesModel(max_goals=self.max_goals)

    # ------------------------------------------------------------------ ratings
    @classmethod
    def from_ratings_file(
        cls,
        path: str = RATINGS_PATH,
        style_path: str = STYLE_PATH,
        **kwargs,
    ) -> "WorldCupLambdaEngine":
        """Build from the Elo file, auto-loading style ratings if present
        (absent => Elo-only behaviour)."""
        return cls(
            ratings=load_ratings(path),
            style_ratings=load_style_ratings(style_path),
            **kwargs,
        )

    @staticmethod
    def _underdog_low_block_likelihood(
        ctx: Optional["MatchContext"], underdog_is_a: bool
    ) -> float:
        """Resolve the UNDERDOG's low-block likelihood ∈ [0,1] (Task 1.3 blend).

        Prefers the soft `low_block_likelihood_{a,b}` probability when the context
        carries it (the agent-interface I.1 path / honest long-term form), otherwise
        falls back to the boolean flag (True == 1.0, False == 0.0). `ctx=None` => 0.0,
        so the rating-only path is untouched."""
        if ctx is None:
            return 0.0
        if underdog_is_a:
            ll, flag = ctx.low_block_likelihood_a, ctx.low_block_a
        else:
            ll, flag = ctx.low_block_likelihood_b, ctx.low_block_b
        if ll is not None:
            return float(min(max(ll, 0.0), 1.0))
        return 1.0 if flag else 0.0

    def elo(self, team: str) -> float:
        """Look up a team's Elo, defaulting to 1500 for unknown sides."""
        if team not in self.ratings:
            return 1500.0
        return self.ratings[team]

    def style(self, team: str) -> Tuple[float, float]:
        """
        Attack/defense multipliers for a team, each centered on 1.0.

        atk > 1 => scores more than an average side; dfn > 1 => concedes more
        (leakier). Unknown/unrated teams return (1.0, 1.0), so the goal model
        collapses to the pure Elo formula — no special-casing needed downstream.
        """
        s = self.style_ratings.get(team)
        if not s:
            return 1.0, 1.0
        return float(s.get("atk", 1.0)), float(s.get("dfn", 1.0))

    # --------------------------------------------------------- state from results
    @staticmethod
    def _goal_margin_multiplier(goal_diff: int) -> float:
        """World Football Elo goal-difference weighting (capped to tame blowouts)."""
        d = abs(goal_diff)
        if d <= 1:
            mult = 1.0
        elif d == 2:
            mult = 1.5
        else:
            mult = (11 + d) / 8.0
        return min(mult, 2.5)

    def apply_results(
        self,
        results: Sequence[Dict],
        k_factor: float = 60.0,
    ) -> Dict[str, float]:
        """
        Walk played matches through the World Football Elo update, mutating
        `self.ratings` in place so the engine reflects the tournament so far.
        This is how the engine 'knows the current state': it ingests results
        already played and carries each team's rating forward.

        `results` is an ordered iterable (oldest first) of dicts with keys:
            home, away, home_score, away_score,
            optional `neutral` (default True for the World Cup),
            optional `host` (team name that gets the host edge).
        `k_factor` is the WFE weight; 60 is standard for World Cup finals.

        Unknown teams are seeded at 1500 on first appearance. Matches missing a
        score are skipped (treated as not-yet-played). Returns the updated dict.
        """
        invalidate = False
        for r in results:
            home, away = r["home"], r["away"]
            hs, as_ = r.get("home_score"), r.get("away_score")
            if hs is None or as_ is None:
                continue  # not played yet

            # Ensure both teams exist so updates persist (elo() only reads).
            self.ratings.setdefault(home, self.elo(home))
            self.ratings.setdefault(away, self.elo(away))
            h_elo, a_elo = self.ratings[home], self.ratings[away]

            adv = 0.0
            if not r.get("neutral", True):
                adv += self.home_field_elo
            host = r.get("host")
            if host == home:
                adv += self.host_elo_bonus
            elif host == away:
                adv -= self.host_elo_bonus

            expected_home = 1.0 / (1.0 + 10 ** ((a_elo - (h_elo + adv)) / 400.0))
            if hs > as_:
                actual_home = 1.0
            elif hs < as_:
                actual_home = 0.0
            else:
                actual_home = 0.5

            eff_k = k_factor * self._goal_margin_multiplier(hs - as_)
            delta = eff_k * (actual_home - expected_home)
            self.ratings[home] = h_elo + delta
            self.ratings[away] = a_elo - delta
            invalidate = True

        if invalidate:
            self._matrix_cache.clear()  # ratings changed -> cached matrices are stale
        return self.ratings

    # -------------------------------------------------------------- core lambda
    def expected_goals(
        self,
        team_a: str,
        team_b: str,
        neutral: bool = True,
        host: Optional[str] = None,
        ctx: Optional[MatchContext] = None,
        apply_low_block: bool = True,
    ) -> Tuple[float, float]:
        """
        Calibrated Poisson lambdas for `team_a` and `team_b`.

        `neutral=True` (the World Cup default) applies no home edge. If `host` is
        given and equals one of the teams, that side gets `host_elo_bonus`. If
        `neutral=False`, `team_a` is treated as the home side. An optional
        `ctx` (MatchContext) applies the Phase 2.5 prediction-time warp
        (low-block dampener, draw-proneness compression); `ctx=None` reproduces
        the pure rating-driven lambdas exactly.

        `apply_low_block=False` skips ONLY the Term-1 low-block dampener (all other
        corrections still fire). This is how `match_probabilities` derives BTTS
        from an UN-dampened λ: the dampener is a shot-QUALITY denial that lowers
        the total (an Under signal), but a low-block 1-1 is simultaneously BTTS-Yes
        — the two are anti-correlated, so dampening the favourite's λ drags BTTS to
        the wrong side. Keeping BTTS on the un-dampened λ preserves the dampener's
        Over/Under win without that BTTS regression.
        """
        elo_a = self.elo(team_a)
        elo_b = self.elo(team_b)

        home_field = 0.0
        if not neutral:
            home_field += self.home_field_elo  # team_a is home
        if host is not None:
            if host == team_a:
                home_field += self.host_elo_bonus
            elif host == team_b:
                home_field -= self.host_elo_bonus

        atk_a, dfn_a = self.style(team_a)
        atk_b, dfn_b = self.style(team_b)
        return self.lambdas_from_elo(
            elo_a, elo_b, home_field, atk_a, dfn_a, atk_b, dfn_b, ctx=ctx,
            apply_low_block=apply_low_block,
        )

    def lambdas_from_elo(
        self,
        elo_a: float,
        elo_b: float,
        home_field: float = 0.0,
        atk_a: float = 1.0,
        dfn_a: float = 1.0,
        atk_b: float = 1.0,
        dfn_b: float = 1.0,
        ctx: Optional[MatchContext] = None,
        apply_low_block: bool = True,
    ) -> Tuple[float, float]:
        """The raw Elo -> (lambda_a, lambda_b) map, independent of team-name
        lookups. `home_field` is any Elo edge already applied to team_a. Kept
        separate so the calibrator can fit params directly against (elo, score)
        rows without going through the ratings table.

        Elo sets *who* is stronger (the supremacy tilt); the attack/defense
        multipliers set *how many* goals (the level), so two equal-Elo-gap games
        no longer get identical totals. With all four multipliers at their 1.0
        default and `ctx=None` this is byte-identical to the original Elo-only
        formula, which is why the calibrator can keep calling it with just
        (elo, elo, home_field).

        When a `ctx` is supplied the Phase 2.5 features fire:
        - **draw_proneness** compresses the supremacy tilt toward a level game;
        - **low_block** dampens the FAVOURITE's lambda only (never the underdog),
          and only when the *underdog* is the side flagged low_block — this is
          the USA-Paraguay guard rail (an OPEN underdog must not trip it).

        LAMBDA_CORRECTIONS_PLAN adds two more:
        - **Term 2 (gap boost)** convexly amplifies a large rating gap (the linear
          Elo->goals map under-projects blowouts). It is rating-driven, so it fires
          even with no/empty ctx — its only ctx dependency is the low_block GUARD:
          a deep-block underdog earns Term 1, not Term 2 (the two are mutually
          exclusive on the low_block axis).
        - **Term 3 (form)** fades each side's attack λ toward its recent
          opponent-adjusted scoring (and its opponent's recent leakiness). Always
          on when ctx carries form ratios; all-1.0 form is an exact no-op."""
        elo_diff_eff = (elo_a - elo_b) + home_field
        supremacy = self.goal_supremacy_scale * elo_diff_eff / 100.0

        # Task 1.3 — resolve the UNDERDOG's low-block likelihood, FIXTURE-ACTIVATED.
        # A low block is a matchup behaviour, not a team trait: the flag only matters
        # when the side is a SIGNIFICANT underdog in THIS match (|base supremacy| over
        # the activation threshold). Below it the flag is DORMANT (treated as open) —
        # Cape Verde bunkers vs Spain, not vs a near-peer. The resulting likelihood
        # ∈ [0,1] then BLENDS the two mutually-exclusive corrections below: Term 1
        # dampens × ll, Term 2 boosts × (1 − ll). A hard boolean is just ll ∈ {0,1}.
        fav_is_a = supremacy >= 0
        underdog_ll = self._underdog_low_block_likelihood(ctx, underdog_is_a=not fav_is_a)
        if abs(supremacy) <= self.low_block_activation_threshold:
            underdog_ll = 0.0  # dormant: not a significant-enough underdog this match

        # Term 2: non-linear quality-gap boost. Triggered off the BASE (rating-driven)
        # supremacy so no Elo needs threading into MatchContext. Fires on a clear
        # mismatch; a deep-block underdog earns Term 1, not Term 2, so the boost is
        # faded out by the block likelihood (ll == 1 fully suppresses it — the old
        # boolean skip; ll == 0 leaves the full boost). Convex in the excess gap;
        # lifts the total more mildly than the margin. Rating-driven => fires even
        # when ctx is None (then underdog_ll == 0, so nothing suppresses it).
        gap_boost_factor = 0.0
        if self.gap_boost_coef != 0.0:
            s = abs(supremacy)
            if s > self.gap_boost_threshold:
                excess = s - self.gap_boost_threshold
                raw = self.gap_boost_coef * (excess ** self.gap_boost_convexity)
                gap_boost_factor = raw * (1.0 - underdog_ll)
                supremacy *= (1.0 + gap_boost_factor)

        # Phase 2.5: a draw-prone team in the tie pulls the result toward level,
        # so shrink the supremacy magnitude (0 => no change, 1 => max shrink).
        if ctx is not None:
            dp = max(ctx.draw_proneness_a, ctx.draw_proneness_b)
            if dp > 0.0:
                supremacy *= (1.0 - self.draw_proneness_supremacy_compression * dp)

        mu = self.base_total / 2.0          # avg goals per side in an even game
        base_a = mu * atk_a * dfn_b          # A's attack vs B's leakiness
        base_b = mu * atk_b * dfn_a          # B's attack vs A's leakiness

        total = base_a + base_b + self.mismatch_bonus * abs(supremacy)
        # Term 2: blowouts raise the total too, but more mildly than the margin.
        total *= (1.0 + 0.5 * gap_boost_factor)
        # Phase 2.5: knockouts are tighter than group games — scale the total down.
        if ctx is not None and ctx.stage and ctx.stage.startswith("knockout"):
            total *= self.knockout_total_mult
        share_a = base_a / (base_a + base_b)  # style says who scores more...

        lambda_a = total * share_a + supremacy / 2.0          # ...Elo tilts on top
        lambda_b = total * (1.0 - share_a) - supremacy / 2.0

        # Term 3: short-window form. Fade each side's attack λ toward its recent
        # opponent-adjusted scoring, and toward the opponent's recent leakiness.
        # Orthogonal to the gap terms; applies to both teams every match. Neutral
        # form (1.0) is an exact no-op, so this never moves the rating λ unless the
        # context actually carries form ratios.
        if ctx is not None and self.form_weight != 0.0:
            w = self.form_weight
            lambda_a *= (1.0 + w * (ctx.attack_form_a - 1.0))   # A's attack form
            lambda_a *= (1.0 + w * (ctx.defence_form_b - 1.0))  # vs B's leaky/tight defence
            lambda_b *= (1.0 + w * (ctx.attack_form_b - 1.0))
            lambda_b *= (1.0 + w * (ctx.defence_form_a - 1.0))

        # Phase 2.5 / Task 1.3: low-block dampener. The favourite (higher-supremacy
        # side) dominates shot COUNT but not QUALITY against a deep block — cut its
        # lambda, scaled by the fixture-activated UNDERDOG low-block likelihood. An
        # open underdog (USA-Paraguay, ll == 0) leaves the favourite's lambda
        # untouched; a dormant flag (gap below the activation threshold) likewise. At
        # ll == 1 this is the original full dampener.
        if (apply_low_block and underdog_ll > 0.0
                and self.low_block_fav_lambda_mult != 1.0):
            dampen = 1.0 - (1.0 - self.low_block_fav_lambda_mult) * underdog_ll
            if fav_is_a:
                lambda_a *= dampen      # team_a favourite, B parks the bus
            else:
                lambda_b *= dampen      # team_b favourite, A parks the bus

        lambda_a = float(np.clip(lambda_a, self.lambda_min, self.lambda_max))
        lambda_b = float(np.clip(lambda_b, self.lambda_min, self.lambda_max))
        return lambda_a, lambda_b

    def _matrix_for_lambdas(self, lam_a: float, lam_b: float) -> np.ndarray:
        """Memoised score matrix. The Dixon-Coles build loops 64 scalar
        scipy.poisson.pmf calls; in a tournament sim the same fixture's lambdas
        recur thousands of times, so caching on rounded lambdas makes the Monte
        Carlo run tractable. Returns a read-only view (callers must not mutate)."""
        key = (round(lam_a, 3), round(lam_b, 3))
        m = self._matrix_cache.get(key)
        if m is None:
            m = self._dc.generate_score_matrix(lam_a, lam_b, rho=self.rho)
            m.setflags(write=False)
            self._matrix_cache[key] = m
        return m

    def score_matrix(
        self,
        team_a: str,
        team_b: str,
        neutral: bool = True,
        host: Optional[str] = None,
        ctx: Optional[MatchContext] = None,
    ) -> np.ndarray:
        lam_a, lam_b = self.expected_goals(team_a, team_b, neutral, host, ctx)
        return self._matrix_for_lambdas(lam_a, lam_b)

    # ------------------------------------------------------ Phase 4 derived markets
    def derive_total_goals_lines(
        self, matrix: np.ndarray, lines: Sequence[float] = (1.5, 2.5, 3.5),
    ) -> Dict[float, Dict[str, float]]:
        """Over/Under probabilities for each total-goals `line`, summed straight
        off the score matrix (sum cells where home+away > line)."""
        n = matrix.shape[0]
        out: Dict[float, Dict[str, float]] = {}
        for line in lines:
            over = 0.0
            for h in range(n):
                for a in range(n):
                    if (h + a) > line:
                        over += matrix[h, a]
            over = float(over)
            out[line] = {"over": over, "under": float(1.0 - over)}
        return out

    def _openness_logit_bump(self, ctx: Optional[MatchContext]) -> float:
        """Game-openness score -> a (non-negative) logit bump for the BTTS overlay.
        High-line vs high-line is the strongest opener; must-win adds a little.
        Returns 0 when there is no context (overlay becomes a no-op)."""
        if ctx is None or self.btts_openness_weight == 0.0:
            return 0.0
        openness = 0.0
        if ctx.high_line_a and ctx.high_line_b:
            openness += 1.0
        openness += 0.5 * (int(ctx.must_win_a) + int(ctx.must_win_b))
        return self.btts_openness_weight * openness

    @staticmethod
    def _apply_logit_bump(p: float, bump: float) -> float:
        """Shift a probability in logit space by `bump` and map back to [0,1].
        Monotonic in `bump`, so a non-negative bump never lowers `p`."""
        if bump == 0.0:
            return float(p)
        p = float(min(max(p, 1e-9), 1.0 - 1e-9))
        z = np.log(p / (1.0 - p)) + bump
        return float(1.0 / (1.0 + np.exp(-z)))

    def first_half_probabilities(
        self,
        team_a: str,
        team_b: str,
        neutral: bool = True,
        host: Optional[str] = None,
        ctx: Optional[MatchContext] = None,
    ) -> Dict[str, float]:
        """First-half 1X2 by rerunning the whole engine on first-half lambdas.
        1H lambda is `first_half_lambda_fraction` of the full-match lambda — NOT
        50% (empirically lower; cautious early phases). Returns home/draw/away."""
        lam_a, lam_b = self.expected_goals(team_a, team_b, neutral, host, ctx)
        f = self.first_half_lambda_fraction
        m = self._matrix_for_lambdas(lam_a * f, lam_b * f)
        o = self._dc.derive_match_outcome_probabilities(m)
        return {
            "home": float(o["home_win"]),
            "draw": float(o["draw"]),
            "away": float(o["away_win"]),
        }

    def derive_asian_handicap(
        self, matrix: np.ndarray, lam_a: float, lam_b: float
    ) -> Dict:
        """
        Asian-handicap cover probabilities derived from the score matrix.

        The line is auto-chosen as the half-line nearest the expected supremacy
        and expressed on team_a (negative => team_a is the favourite giving
        goals). Returns cover/push/lose probabilities for team_a at that line.
        """
        margin = lam_a - lam_b
        line = -round(margin * 2) / 2.0  # team_a's handicap, e.g. -1.0
        n = matrix.shape[0]
        cover_a = push = cover_b = 0.0
        for h in range(n):
            for a in range(n):
                adj = (h - a) + line
                if adj > 1e-9:
                    cover_a += matrix[h, a]
                elif adj < -1e-9:
                    cover_b += matrix[h, a]
                else:
                    push += matrix[h, a]
        return {
            "line_team_a": line,
            "predicted_margin": round(margin, 3),
            "team_a_cover_prob": float(cover_a),
            "push_prob": float(push),
            "team_b_cover_prob": float(cover_b),
        }

    # --------------------------------------------------------------- regulation
    def match_probabilities(
        self,
        team_a: str,
        team_b: str,
        neutral: bool = True,
        host: Optional[str] = None,
        ctx: Optional[MatchContext] = None,
    ) -> Dict:
        """
        Full regulation-time prediction: 1X2, BTTS (+ openness overlay),
        Over/Under, Asian handicap, first-half 1X2, expected goals, top
        scorelines. `team_a` is the 'home' axis of the matrix. An optional `ctx`
        applies the Phase 2.5 warp and feeds the Phase 4 BTTS overlay;
        `ctx=None` reproduces the original (pre-context) output, with the new
        `btts_overlay` simply equal to the raw `btts`.
        """
        lam_a, lam_b = self.expected_goals(team_a, team_b, neutral, host, ctx)
        matrix = self._matrix_for_lambdas(lam_a, lam_b)

        outcome = self._dc.derive_match_outcome_probabilities(matrix)
        goals = self._dc.derive_over_under_probabilities(matrix)
        # Refinement B: BTTS comes from the UN-dampened λ so the low-block
        # dampener's Under win on a 1-1 can't drag BTTS to the wrong side (the two
        # are anti-correlated). For every non-low-block game these λ are identical,
        # so this is a no-op except where the Term-1 dampener actually fired.
        btts_lam_a, btts_lam_b = self.expected_goals(
            team_a, team_b, neutral, host, ctx, apply_low_block=False)
        btts_matrix = (matrix if (btts_lam_a, btts_lam_b) == (lam_a, lam_b)
                       else self._matrix_for_lambdas(btts_lam_a, btts_lam_b))
        btts_raw = self._dc.derive_btts_probability(btts_matrix)
        btts_overlay = self._apply_logit_bump(btts_raw, self._openness_logit_bump(ctx))
        return {
            "team_a": team_a,
            "team_b": team_b,
            "elo_a": self.elo(team_a),
            "elo_b": self.elo(team_b),
            "style_a": {"atk": self.style(team_a)[0], "dfn": self.style(team_a)[1]},
            "style_b": {"atk": self.style(team_b)[0], "dfn": self.style(team_b)[1]},
            "lambda_a": lam_a,
            "lambda_b": lam_b,
            "p_a_win": outcome["home_win"],
            "p_draw": outcome["draw"],
            "p_b_win": outcome["away_win"],
            "btts": btts_raw,
            "btts_overlay": btts_overlay,
            "goals": goals,
            "total_goals_lines": self.derive_total_goals_lines(matrix),
            "asian_handicap": self.derive_asian_handicap(matrix, lam_a, lam_b),
            "first_half": self.first_half_probabilities(team_a, team_b, neutral, host, ctx),
            "expected_total_goals": goals["expected_total_goals"],
            "top_scorelines": self._dc.get_top_scorelines(matrix, top_n=5),
            "score_matrix": matrix,
        }

    # ----------------------------------------------------------------- knockout
    def knockout_win_probability(
        self,
        team_a: str,
        team_b: str,
        neutral: bool = True,
        host: Optional[str] = None,
    ) -> Tuple[float, float]:
        """
        Probability each side *advances* from a knockout tie. The draw mass is
        sent to extra time / penalties and split with a slight Elo tilt (shootouts
        are near coin-flips, the stronger side marginally favoured).
        Returns (p_a_advances, p_b_advances) which sum to 1.
        """
        probs = self.match_probabilities(team_a, team_b, neutral, host)
        p_a, p_draw, p_b = probs["p_a_win"], probs["p_draw"], probs["p_b_win"]

        elo_diff = self.elo(team_a) - self.elo(team_b)
        share_a = 0.5 + self.penalty_tilt * np.tanh(elo_diff / 400.0)
        share_a = float(np.clip(share_a, 0.05, 0.95))

        p_a_adv = p_a + p_draw * share_a
        p_b_adv = p_b + p_draw * (1.0 - share_a)
        # Normalise against any tiny matrix truncation error.
        tot = p_a_adv + p_b_adv
        return p_a_adv / tot, p_b_adv / tot

    # ------------------------------------------------------- simulation (Monte Carlo)
    def simulate_match(
        self,
        team_a: str,
        team_b: str,
        neutral: bool = True,
        host: Optional[str] = None,
        knockout: bool = False,
        rng: Optional[random.Random] = None,
    ) -> Dict:
        """
        Sample a single match result from the score matrix.

        Returns {'a': goals_a, 'b': goals_b, 'winner': team or None}.
        When `knockout=True`, a level score is resolved to a winner via
        knockout_win_probability (ET + penalties) and `winner` is never None.
        """
        rng = rng or random
        matrix = self.score_matrix(team_a, team_b, neutral, host)

        flat = matrix.flatten()
        flat = flat / flat.sum()
        idx = rng.choices(range(flat.size), weights=flat, k=1)[0]
        ga, gb = divmod(idx, self.max_goals)

        winner: Optional[str]
        if ga > gb:
            winner = team_a
        elif gb > ga:
            winner = team_b
        else:
            winner = None
            if knockout:
                p_a_adv, _ = self.knockout_win_probability(team_a, team_b, neutral, host)
                winner = team_a if rng.random() < p_a_adv else team_b

        return {"a": int(ga), "b": int(gb), "winner": winner}

    def simulate_group(
        self,
        teams: Sequence[str],
        host: Optional[str] = None,
        rng: Optional[random.Random] = None,
    ) -> List[Dict]:
        """
        Round-robin group (each pair plays once at a neutral venue). 3/1/0 points.
        Returns teams ranked by FIFA tiebreakers: points -> goal diff -> goals for
        -> random. Each entry: {team, pts, gd, gf, ga}.
        """
        rng = rng or random
        table = {t: {"team": t, "pts": 0, "gf": 0, "ga": 0} for t in teams}

        for i in range(len(teams)):
            for j in range(i + 1, len(teams)):
                a, b = teams[i], teams[j]
                res = self.simulate_match(a, b, neutral=True, host=host, rng=rng)
                table[a]["gf"] += res["a"]; table[a]["ga"] += res["b"]
                table[b]["gf"] += res["b"]; table[b]["ga"] += res["a"]
                if res["a"] > res["b"]:
                    table[a]["pts"] += 3
                elif res["b"] > res["a"]:
                    table[b]["pts"] += 3
                else:
                    table[a]["pts"] += 1; table[b]["pts"] += 1

        rows = list(table.values())
        for r in rows:
            r["gd"] = r["gf"] - r["ga"]
        rows.sort(key=lambda r: (r["pts"], r["gd"], r["gf"], rng.random()), reverse=True)
        return rows

    def simulate_tournament(
        self,
        groups: Dict[str, Sequence[str]],
        n_sims: int = 1000,
        advance_per_group: int = 2,
        host: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> Dict[str, Dict[str, float]]:
        """
        Monte-Carlo a group-stage-plus-knockout tournament.

        `groups` maps group name -> list of teams. The top `advance_per_group`
        from each group enter a single-elimination bracket, seeded by snaking
        winners against runners-up. Requires the number of qualifiers to be a
        power of two.

        Returns per-team frequencies: {'champion', 'final', 'last4', 'knockout'},
        each a probability across the sims.
        """
        rng = random.Random(seed)
        all_teams = [t for g in groups.values() for t in g]
        tally = {t: {"champion": 0, "final": 0, "last4": 0, "knockout": 0} for t in all_teams}

        for _ in range(n_sims):
            qualifiers: List[str] = []
            for gname in sorted(groups):
                ranked = self.simulate_group(groups[gname], host=host, rng=rng)
                advancing = [r["team"] for r in ranked[:advance_per_group]]
                qualifiers.extend(advancing)
                for t in advancing:
                    tally[t]["knockout"] += 1

            n = len(qualifiers)
            if n & (n - 1) != 0:
                raise ValueError(
                    f"Knockout needs a power-of-two field; got {n} qualifiers "
                    f"({len(groups)} groups x {advance_per_group})."
                )

            bracket = list(qualifiers)
            rng.shuffle(bracket)  # neutral random seeding for the demo bracket
            round_size = n
            while len(bracket) > 1:
                if len(bracket) == 4:
                    for t in bracket:
                        tally[t]["last4"] += 1
                if len(bracket) == 2:
                    for t in bracket:
                        tally[t]["final"] += 1

                next_round: List[str] = []
                for k in range(0, len(bracket), 2):
                    a, b = bracket[k], bracket[k + 1]
                    res = self.simulate_match(a, b, neutral=True, host=host,
                                              knockout=True, rng=rng)
                    next_round.append(res["winner"])
                bracket = next_round
                round_size //= 2

            tally[bracket[0]]["champion"] += 1

        return {
            t: {k: v / n_sims for k, v in counts.items()}
            for t, counts in tally.items()
        }


# --------------------------------------------------------------------------- demo
def _demo() -> None:
    engine = WorldCupLambdaEngine.from_ratings_file()

    print("=" * 64)
    print("WORLD CUP LAMBDA ENGINE — demo")
    print("=" * 64)

    a, b = "Brazil", "Switzerland"
    pred = engine.match_probabilities(a, b)
    print(f"\nGroup-stage fixture: {a} vs {b}  (neutral venue)")
    print(f"  Elo:    {pred['elo_a']:.0f} vs {pred['elo_b']:.0f}")
    print(f"  Lambda: {pred['lambda_a']:.2f} vs {pred['lambda_b']:.2f}")
    print(f"  1X2:    {a} {pred['p_a_win']:.1%} | Draw {pred['p_draw']:.1%} | "
          f"{b} {pred['p_b_win']:.1%}")
    print(f"  BTTS:   {pred['btts']:.1%}   Over 2.5: {pred['goals']['over_2.5']:.1%}   "
          f"xG total: {pred['expected_total_goals']:.2f}")
    print("  Top scorelines: " +
          ", ".join(f"{s} {p:.0%}" for s, p in pred["top_scorelines"]))
    s = pred["p_a_win"] + pred["p_draw"] + pred["p_b_win"]
    print(f"  (1X2 sums to {s:.4f})")

    print(f"\nKnockout tie: {a} vs {b}  (no draws allowed)")
    p_a_adv, p_b_adv = engine.knockout_win_probability(a, b)
    print(f"  Advances: {a} {p_a_adv:.1%} | {b} {p_b_adv:.1%}")

    # Tiny 8-team, two-group demo tournament.
    groups = {
        "A": ["Argentina", "Croatia", "Mexico", "Saudi Arabia"],
        "B": ["France", "Netherlands", "USA", "Qatar"],
    }
    print("\nMonte-Carlo tournament (2 groups of 4, top 2 advance, 2000 sims):")
    res = engine.simulate_tournament(groups, n_sims=2000, seed=42)
    champ = sorted(res.items(), key=lambda kv: kv[1]["champion"], reverse=True)
    total_title = sum(v["champion"] for v in res.values())
    for team, c in champ:
        print(f"  {team:<14} champion {c['champion']:5.1%}  "
              f"final {c['final']:5.1%}  R4 {c['last4']:5.1%}  "
              f"KO {c['knockout']:5.1%}")
    print(f"  (title probabilities sum to {total_title:.4f})")


if __name__ == "__main__":
    _demo()
