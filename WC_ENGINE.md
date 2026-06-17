# Running the World Cup λ-Engine

Every entry point into `WorldCupLambdaEngine` (the rating-driven goal-expectancy
engine in [src/models/wc_lambda_engine.py](src/models/wc_lambda_engine.py)).
The engine is **not** part of the club pipeline — it's seeded from
World-Football-Elo (`src/models/wc_elo_ratings.json`), maps Elo → Poisson λ, and
reuses the Dixon-Coles matrix for every market.

All `python -m ...` commands run from the repo root with `.venv` active
(`source .venv/bin/activate`). Scrapers/refreshers use `.venv_scraper`.

See [IMPLEMENTATION_PLAN(world-cup).md](IMPLEMENTATION_PLAN%28world-cup%29.md) for
the design. ⚠ The correction coefficients are **unfitted guesses** on N≈10 games —
treat tuned numbers as directional, not final.

---

## 1. Predict fixtures (the live hot path)

[src/models/wc_predict.py](src/models/wc_predict.py) — advances Elo through every
result played so far, then prices upcoming fixtures.

```bash
# Live slate for a date — openfootball is the default source, no API key needed
python -m src.models.wc_predict --date 2026-06-15

# Offline, from the bundled sample
python -m src.models.wc_predict --source local:src/fetchers/sample_worldcup_matches.json
python -m src.models.wc_predict --source local:src/fetchers/sample_worldcup_matches.json --date 2026-06-15

# One-off fixture (no tournament state advanced)
python -m src.models.wc_predict --home Argentina --away Mexico
python -m src.models.wc_predict --home Spain --away France --knockout --host USA
```

Flags: `--source` (`local:<path>` or omit for openfootball), `--date YYYY-MM-DD`,
`--home`/`--away` (one-off), `--host` (venue edge), `--knockout` (adds ET/penalty
advance probs), `--competition` (default `WC`).

### Ad-hoc hand-supplied fixtures
[src/models/_predict_user_matches.py](src/models/_predict_user_matches.py) — edit
the `FIXTURES` list in the file, then run. Uses the **full** model (Elo advanced
through played results + data-driven form/draw-proneness profiles) and holds any
already-played target fixture out of all result-fed inputs.

```bash
python -m src.models._predict_user_matches
```

---

## 2. HTTP API (`/api/worldcup/*`)

Served by the FastAPI app in [src/app/api.py:1686](src/app/api.py#L1686). Engine
is a lazy singleton seeded from `wc_elo_ratings.json`. All routes require the
`X-API-Key` header when `SCOUT_AI_API_KEY` is set.

```bash
uvicorn src.app.api:app --reload          # start the API on :8000
```

| Endpoint | Purpose |
|---|---|
| `GET /api/worldcup/predict?home=&away=&neutral=&host=&knockout=` | Single fixture, all markets, from current ratings. |
| `GET /api/worldcup/predictions?date=&source=&year=2026` | Upcoming slate; ratings advanced through results so far (default source openfootball). |
| `GET /api/worldcup/agent?home=&away=&stage=&...context flags` | SCOUT_AI agent payload (Appendix B). Optional `low_block_*`, `draw_proneness_*`, `high_line_*`, `must_win_*`, `dead_rubber` query params strengthen the auto-derived context. |

```bash
curl "localhost:8000/api/worldcup/predict?home=Argentina&away=Mexico&host=USA"
curl "localhost:8000/api/worldcup/predictions?date=2026-06-15"
```

---

## 3. Tournament simulation

[src/models/wc_tournament_2026.py](src/models/wc_tournament_2026.py) — Monte-Carlo
over the **real** 2026 bracket (48 teams, 12 groups, 8 best thirds → fixed
R32→Final tree from openfootball).

```bash
python -m src.models.wc_tournament_2026 --sims 20000
python -m src.models.wc_tournament_2026 --sims 10000 --seed 42 --top 20
```

Flags: `--sims` (default 10000), `--seed` (default 42), `--top` (teams shown,
default 20).

> The generic `engine.simulate_tournament` (uniform top-N → power-of-two) is
> library-only and not the 2026 bracket — use this module for 2026.

---

## 4. Calibrate / tune the goal model

| Script | What it fits | Run |
|---|---|---|
| [wc_calibrate.py](src/models/wc_calibrate.py) | Goal-map params (`base_total`, `goal_supremacy_scale`, `mismatch_bonus`, `rho`) by MLE. Bare run is an **offline self-test** (synthetic, no network). | `python -m src.models.wc_calibrate` |
| [wc_fit_and_eval.py](src/models/wc_fit_and_eval.py) | Calibrate on UEFA Nations League, test OOS on WC 2022 + Euro 2024. Needs `API_FOOTBALL_KEY`. | `API_FOOTBALL_KEY=... python -m src.models.wc_fit_and_eval` |
| [wc_openfootball.py](src/models/wc_openfootball.py) | End-to-end: calibrate on WC 1994–2018, backtest 2022, predict live 2026. No key. | `python -m src.models.wc_openfootball` |
| [wc_tune_group_games.py](src/models/wc_tune_group_games.py) | Jointly tune the 6 λ-correction coefficients (+ FORM_WINDOW grid) on the real 2026 group games. Regularised toward neutral (anti-overfit on N≈10). | `python -m src.models.wc_tune_group_games` |

---

## 5. Validate / backtest

| Script | What it checks | Run |
|---|---|---|
| [wc_validate_group_games.py](src/models/wc_validate_group_games.py) | Walk-forward, leakage-free check of the 3 λ corrections on real 2026 group games — WITH vs WITHOUT corrections on the same pre-match Elo. | `python -m src.models.wc_validate_group_games` |
| [wc_backtest.py](src/models/wc_backtest.py) | Walk-forward eval on a past, completed World Cup (API-Football). | `python -m src.models.wc_backtest --season 2022 --ratings src/models/wc_elo_ratings_2022.json --host Qatar` |

`wc_backtest` flags: `--season` (2022), `--league` (1), `--ratings`, `--host`,
`--key` (or `API_FOOTBALL_KEY` env), `--openers`.

---

## 6. Live logging & tracking (per matchday)

| Script | Purpose | Run |
|---|---|---|
| [wc_results_log.py](src/models/wc_results_log.py) | Freeze each fixture's pre-match prediction + actual score; report running log-loss / Brier. | see below |
| [wc_live_tracker.py](src/models/wc_live_tracker.py) | Per-market hit-rate dashboard, stratified by low_block / gap (early-warning before a full tune). | see below |

```bash
# Results log
python -m src.models.wc_results_log add "Mexico" "South Africa" 2 0 --host Mexico
python -m src.models.wc_results_log report
python -m src.models.wc_results_log list
python -m src.models.wc_results_log remove 3

# Live by-market tracker
python -m src.models.wc_live_tracker add 2026-06-15 "Mexico vs South Africa" \
    --low-block no --gap competitive --quality clean --result hit --top_score hit
python -m src.models.wc_live_tracker report
```

---

## 7. Demo / internal modules

```bash
python -m src.models.wc_lambda_engine     # engine self-demo (prints a sample fixture)
```

Not stand-alone CLIs (imported by the above): `wc_context.py` (MatchContext
factory), `wc_serialize.py` (agent payload builder), `wc_select.py` (headline-pick
selector), `wc_openfootball.py` data helpers.

---

## 8. Data refresh helpers

```bash
# Club schedules incl. unplayed future fixtures (scraper venv) — NOT the WC engine,
# but lives alongside it in this branch
.venv_scraper/bin/python -m src.fetchers.refresh_schedule
.venv_scraper/bin/python -m src.fetchers.refresh_schedule --league ENG_Premier_League
```

WC result/Elo state lives in `src/models/wc_elo_ratings.json` (current),
`wc_elo_ratings_2022.json` (frozen backtest seed), `wc_results_log.json`,
`wc_live_results.csv`, `wc_team_profiles.json` (low_block seeds).
