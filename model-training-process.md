# Football Model Training Process Flow

This document outlines the standard procedure for updating data and retraining the football prediction models.

## 1. Data Fetching

New data is fetched per league using scripts in `src/fetchers/`.

- **Weekly Updates**: Run `src/fetchers/update_weekly_data.py`.
- **Robust Fetching**: Use `src/fetchers/fetch_all_data_robust.py --league "LEAGUE_NAME"` for comprehensive season data.
- **Raw Storage**: Data is saved to `data/raw/[LEAGUE_NAME]/` (e.g., `ENG_Premier_League`, `ITA_Serie_A`).

---

## 2. Data Preprocessing

Raw data must be converted into structured training formats. This is split into two main flows:

### Standard Statistical Preprocessing

The orchestrator `src/preprocessing/preprocess_all.py` handles most category-specific stats:

- **Shots & Positions**: `preprocessing.py`
- **Passing**: `preprocessing_passes.py`
- **BTTS**: `preprocessing_btts.py`
- **Goals (O/U)**: `preprocessing_goals.py`
- **Corners**: `preprocessing_corners.py`

### Match Outcome (1X2) & ELO Flow

The 1X2 model requires a specific sequence due to ELO dependencies:

1.  **Generate Base Matches**: Run `src/preprocessing/preprocessing_match_outcome.py`.
2.  **Enrich with ELO/Rest**: Run `src/preprocessing/add_elo_to_training.py`.
    - _Note: This script calculates current ELO ratings and merges them with the match outcome data._

---

## 3. Model Retraining

Once preprocessing is complete, models are retrained using scripts in `src/training/`.

### Automated Retraining

Use `src/training/train_all_models.py` to retrain the core statistical models:

- Shot Prediction (`model.py`)
- Pass Prediction (`train_pass_model.py`)
- BTTS (`train_btts_model.py`)
- Goals (`train_goals_model.py`)
- Corners (`train_corners_model.py`)
- Match Outcome (`train_match_outcome_model.py`)
- Asian Handicap (`train_asian_handicap_model.py`)

---

## Summary Pipeline Diagram

```mermaid
graph TD
    A[Data Fetching] --> B[Standard Preprocessing]
    A --> C[Match Outcome Preprocessing]
    B --> D[Retrain Core Models]
    C --> E[Add ELO & Rest Stats]
    E --> F[Retrain 1X2 Model]

    subgraph "Core Models"
        D1[Shots]
        D2[Passes]
        D3[BTTS]
        D4[Goals]
        D5[Corners]
        D6[Asian Handicap]
    end
```
