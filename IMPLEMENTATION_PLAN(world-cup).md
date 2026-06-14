# IMPLEMENTATION PLAN — World Cup Model

> Goal: a **working** `wc_lambda_engine.py` — a self-contained goal-expectancy
> (λ / Poisson) engine for international tournament football, plus tournament
> Monte-Carlo simulation. Mirrors the club-football Dixon-Coles approach in
> `src/models/correct_score_model.py` but adapts it to World-Cup realities.

## 1. Why a separate engine

The club pipeline (`raw.db` → preprocessing → `MatchOutcomePredictor`) is useless
for the World Cup:

- **No data.** `raw.db` only holds EPL / La Liga / Ligue 1 / Bundesliga club
  matches. There are zero international fixtures, so no team-level xG / form
  features exist for national sides.
- **Different physics.** World Cup matches are played at **neutral venues**
  (except the host), knockout games **cannot draw** (extra-time → penalties),
  and the field mixes wildly mismatched sides (e.g. a 2000-Elo side vs a
  1500-Elo debutant) far more than a domestic league does.
- **Different rating source.** National-team strength is best captured by
  **World Football Elo**, not club xG form.

So the engine is **rating-driven**: feed it each team's Elo, it returns
calibrated Poisson λ (expected goals) for any fixture, then derives every market
and simulates the bracket. It reuses the existing `DixonColesModel` for the
score-matrix → markets step so we don't duplicate that math.

## 2. Architecture

```
ratings (Elo JSON)  ─┐
                     ├─►  WorldCupLambdaEngine.expected_goals(a, b, neutral, host)
fixture (a vs b) ────┘            │
                                  ▼  (λ_a, λ_b)
                        DixonColesModel.generate_score_matrix
                                  │
              ┌───────────────────┼────────────────────┐
              ▼                   ▼                     ▼
        1X2 / BTTS / O-U    knockout P(win)       MC tournament
        (regulation)        (ET + penalties)      (groups → bracket)
```

### 2.1 Elo → λ mapping (the core)

We split a fixture into **total goals** and **supremacy**, then solve for the two λ:

```
elo_diff_eff = (elo_a - elo_b) + home_field            # home_field = 0 at neutral venue
supremacy    = goal_supremacy_scale * elo_diff_eff / 100
total        = base_total + mismatch_bonus * |supremacy|   # blowouts have more goals
λ_a = clip((total + supremacy) / 2, λ_min, λ_max)
λ_b = clip((total - supremacy) / 2, λ_min, λ_max)
```

Defaults (calibrated to historical World Cup scoring, ~2.6 goals/game, and to the
World-Football-Elo expectation that ~100 Elo ≈ ~0.35–0.40 goal supremacy):

| param | default | meaning |
|---|---|---|
| `base_total` | `2.6` | avg total goals at neutral, evenly-matched |
| `goal_supremacy_scale` | `0.40` | goal supremacy per 100 Elo |
| `mismatch_bonus` | `0.18` | extra total goals per unit supremacy |
| `host_elo_bonus` | `80` | Elo points added to the host at its venue |
| `rho` | `-0.11` | Dixon-Coles low-score correlation |
| `λ_min / λ_max` | `0.15 / 5.0` | clamp |

All are constructor args → tunable / future-calibratable against a real
international results set without touching the math.

### 2.2 Markets (regulation)

Hand `(λ_a, λ_b)` to `DixonColesModel` → score matrix → 1X2, BTTS, Over/Under
(0.5–4.5), expected goals, top scorelines. Pure reuse. **Asian handicap** is
derived from the same matrix (`derive_asian_handicap`): the half-line nearest the
expected supremacy, with cover/push/lose probabilities on `team_a`.

### 2.3 Knockout resolution

Knockout games can't end level. `knockout_win_probability(a, b)`:

1. Regulation matrix → `p_home`, `p_draw`, `p_away`.
2. The `p_draw` mass goes to extra time then penalties. Split it with a slight
   Elo tilt (shootouts are near-coin-flips but the better side is marginally
   favoured): `share_a = 0.5 + tilt * tanh(elo_diff/400)`.
3. `P(a advances) = p_home + p_draw * share_a`.

### 2.4 Tournament simulation (Monte Carlo)

- `simulate_match(..., knockout=False)` — sample a scoreline from the matrix.
  With `knockout=True`, a level score resolves via §2.3 and returns a winner.
- `simulate_group(teams)` — round-robin, 3/1/0 points, FIFA tiebreakers
  (points → goal difference → goals for → random), return ranked table.
- `simulate_tournament(groups, bracket)` — run all groups, seed the knockout
  bracket from group finishers, play it out; repeat `n_sims` times and aggregate
  per-team advancement / title probabilities.

## 3. Deliverables

| file | purpose |
|---|---|
| `src/models/wc_lambda_engine.py` | the engine + tournament sim + CLI demo |
| `src/models/wc_elo_ratings.json` | seed World-Football-Elo ratings for the field |
| `src/models/test_wc_lambda_engine.py` | sanity tests (sums-to-1, symmetry, monotonicity, knockout no-draw) |

## 4. Validation / done criteria

The engine is "working" when, run as a module, it:

1. Loads ratings and prints calibrated λ for a sample fixture.
2. Produces a 1X2 / BTTS / O-U breakdown whose probabilities sum to 1.
3. Resolves a knockout tie to a single winner (no draws leak through).
4. Runs an N-sim tournament and prints title probabilities that sum to ~100%.
5. Passes `test_wc_lambda_engine.py` (`python -m pytest` or direct run).

Sanity invariants that the tests assert:
- Score-matrix probabilities sum to 1.
- Equal Elo at a neutral venue ⇒ `λ_a == λ_b` and `p_home == p_away`.
- Higher Elo ⇒ higher win probability (monotonic).
- Knockout outcomes are exclusively win/lose, never draw.
- Title probabilities across the field sum to 1.

## 5. Phase 2 — live tournament use (IMPLEMENTED)

All three originally-deferred items are now built and verified offline.

### 5.1 Calibration — `src/models/wc_calibrate.py`
MLE-fit of `base_total`, `goal_supremacy_scale`, `mismatch_bonus`, `rho` against a
real results set, generalising `estimate_rho_from_history` to all four params.
Pipeline: `compute_pre_match_elo()` walks World-Football-Elo forward through
history to attach each match's pre-match ratings (reusing `engine.apply_results`
so calibration Elo and live Elo can't drift), then `calibrate()` minimises the
score-matrix NLL via `scipy.optimize`. A synthetic round-trip self-test
(`python -m src.models.wc_calibrate`) recovers known params (base_total 2.69 vs
2.70, scale 0.453 vs 0.45 on 4 000 matches) — verifiable with no external data.

To calibrate on real data: `calibrate_from_results(df)` where `df` has
`home_team, away_team, home_score, away_score[, neutral, date]`
(e.g. the `martj42/international_results` Kaggle set).

### 5.1b Historical data + real calibration — `src/fetchers/fetch_openfootball.py`
Parses the canonical **openfootball/worldcup** plain-text dataset (1930–2026) into
the engine's row shape — real results for every edition, plus the live 2026
fixtures/bracket with qualified teams. `src/models/wc_openfootball.py` uses it to
**calibrate on real World Cup history (1994–2018)** and backtest 2022 held out.

This fixed the domain-shift problem from §5.1: calibrating on actual tournament
football (vs Nations League) gives a *healthy* fit — `rho` recovers the correct
negative sign, `mismatch_bonus`→0 is a real finding (WC totals don't balloon in
mismatches), `base_total`≈2.56. On held-out WC 2022 it **improved the weak axes**
without regressing: O2.5 47%→53%, BTTS 50%→55%, log-loss 1.055→1.049 (accuracy
unchanged at 51.6%). openfootball is now the preferred data source; the
football-data.org / API-Football paths remain as alternates. The parser handles
both edition layouts (abbreviated vs full month names, `UTC±N` offsets, `(NN)`
match-number prefixes, a.e.t./penalty lines → regulation score, `v` for unplayed).

### 5.2 Live data + state — `src/fetchers/fetch_worldcup.py` + `engine.apply_results`
- **Data layer**: `fetch_worldcup_matches()` pulls fixtures/results from
  football-data.org (`FOOTBALL_DATA_API_KEY`), normalises team names to the
  ratings keys via `TEAM_ALIASES`, flags host/neutral, and exposes
  `played_results()` / `upcoming()`. `source="local:<path>"` reads a saved JSON
  for offline use/testing (`sample_worldcup_matches.json` bundled). Stdlib-only.
- **State mechanism**: `engine.apply_results(played)` walks each finished match
  through the World-Football-Elo update (K=60 for finals, neutral/host aware),
  mutating `self.ratings` and invalidating the matrix cache. *This is how the
  model knows the current state* — it ingests results already played.
- **Predictor**: `src/models/wc_predict.py` ties them together
  (fetch → apply_results → `match_probabilities` per upcoming fixture) with a CLI.

### 5.3 API — `/api/worldcup/*` in `src/app/api.py`
- `GET /api/worldcup/predict?home=&away=&neutral=&host=` — single fixture.
- `GET /api/worldcup/predictions?date=&source=&competition=` — upcoming fixtures
  with ratings advanced through all results so far (`results_ingested` in the
  payload). Both behind the existing `require_scout_api_key` dependency; lazy
  singleton engine; plain-float payloads.

### 5.4 Still open
- Run a real calibration pass and persist the fitted params (config/JSON) so the
  engine boots from them instead of the hand-tuned defaults.
- Refresh `wc_elo_ratings.json` from a live World-Football-Elo feed (currently a
  static seed; `apply_results` keeps it current *within* a tournament).
- Map the full 48-team / 12-group / best-third 2026 format in
  `simulate_tournament` (today it assumes uniform top-N → power-of-two bracket).

## 6. Phase 3 — live by-market tracking

### Task 7.5 — Live by-market tracking
Maintain `calibration/live_tracker.py` + `calibration/live_results.csv` that appends one
row per completed fixture (model lean per market + actual outcome + clean/down-weight
flag) and prints a rolling per-market hit rate. This is the **early-warning dashboard
that runs BEFORE there is enough data for a full tune.** Update it every matchday.

#### Seeded state (first 10 completed games)
Mexico, Korea, Canada, Qatar, USA, Brazil, Germany, Netherlands, Haiti, Australia:

| Market | Hit rate | Read |
|---|---|---|
| Result (1X2) | 6/10 | misses ALL draws (Canada, Qatar, Brazil, Netherlands) — see draw note |
| Top-score cluster | 7/10 | strong — all 3 misses were blowouts (USA 4-1, Germany 7-1, Aus 2-0) |
| Asian handicap | 4 W / 3 L / 1 push (of 8) | modestly positive; reads off supremacy |
| Over/Under 2.5 | 4/10 | **the leak** — 3 separate causes (see below) |
| BTTS | 5/10 | uninformative — every lean 41–55% (≈ coin flip), no signal |

#### Misses cluster with suspicious neatness — each cause maps to a fix
- **Result misses = draws, every one** (Canada, Qatar, Brazil, Netherlands). Two are
  blind-spot low-block (Canada, Qatar → Term 1 territory); two are open games the model
  nearly called (Brazil 50.6%, Netherlands 49.2% — appropriately uncertain, still leaned
  favourite). That second pair is the tell: the draw is being under-counted even in
  non-suppressed games, which points to a **matrix-level issue, not a λ term** — likely
  too-thin diagonal mass (recalibrate the Dixon-Coles rho / draw inflation in
  `engine/scoreline.py`), tracked separately from the three λ corrections (see Task 7.6).
- **Top-score misses = blowouts.** Scoreline distribution too tight / draw-centred to
  anticipate a rout — the same gap the non-linear quality-gap boost addresses.
- **O/U has THREE causes** (not one bug — three, pulling in two directions):
  1. low-block suppression (Canada, Qatar → model too high)
  2. minnow under-projection (Germany: model 2.89, actual 8 → too low)
  3. underdog finishing / form (Haiti, Brazil → too high)

#### Honest adjustment
Two of the ten are low-information games to down-weight — Mexico (3 red cards) and
Australia–Türkiye (Türkiye ~30 shots, lost to heroic goalkeeping). Both were Result ✓,
so trimming them lowers the honest Result rate to **4/8**.

#### Watch conditions
- (a) Does O/U climb out of 4/10 once the dampener + the two new terms are tuned?
- (b) Do Top-score / Result / AH stay strong? If they fall, a coefficient change has
  overfit.
- (c) Does BTTS ever leave the 41–55% band? Until it does, treat BTTS as **no-signal**
  and never let the pick selector choose BTTS as a headline bet.

Stratify hit rates by `low_block` (yes/no) **AND** by gap size (minnow / competitive) so
the dampener and the quality-gap boost are visible separately.

### Task 7.6 — Draw-underweighting diagnostic (MATRIX-LEVEL — not a λ term)
The result market's only losses are draws (Canada, Qatar, Brazil, Netherlands), and two of
them were open, non-suppressed games the model nearly called (Brazil 50.6%, Netherlands
49.2%). That the draw is under-counted even outside low-block spots points to the
**scoreline matrix, not λ**: the diagonal (X-X) mass is likely too thin. Diagnose and fix
separately from the three λ corrections:

- **Measure** predicted vs actual draw frequency across the backtest (is P(draw)
  systematically below realised?).
- **If so, recalibrate the Dixon-Coles rho** (the low-score dependency that governs
  0-0/1-1 mass) rather than touching λ — λ controls who scores how much, rho / diagonal
  mass controls how often it ends level at equal λ. Adding draw-proneness or shrinking
  supremacy to "fix" this would wrongly punish the favourite; the right lever is the matrix.
- **Guard:** the fix must lift draw calibration WITHOUT lowering the 7/10 Top-score rate —
  over-inflating the diagonal would smear the scoreline distribution. Tune rho against draw
  log-loss with Top-score cluster accuracy as a constraint.
