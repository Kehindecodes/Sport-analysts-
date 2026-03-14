# Football Analyst - Project Context

A comprehensive sports analytics and prediction platform specializing in Football (Soccer), NBA, and NHL. The system leverages Machine Learning models to predict various match outcomes and identify "value bets" by comparing model probabilities with real-time market odds.

## 🚀 Project Overview

- **Core Goal**: Provide high-accuracy sports predictions and betting value analysis.
- **Primary Sports**: Football (EPL, La Liga, Serie A, Bundesliga, Ligue 1), NBA, and NHL.
- **Key Features**:
  - **Predictions**: 1X2 (Match Outcome), BTTS, Over/Under Goals, Corners, Asian Handicap, Player Shots/Passes.
  - **Performance Optimization**: Parallelized prediction engine and disk-based JSON caching to manage latency on resource-constrained environments (e.g., Render Free Tier).
  - **Automated Data Pipeline**: Robust fetchers for historical and live data, including ELO rating calculations.

## 🛠️ Technology Stack

### Backend (Python/FastAPI)
- **API Framework**: FastAPI with Pydantic for data validation.
- **Machine Learning**: `scikit-learn`, `XGBoost`, `joblib` for model persistence.
- **Data Handling**: `pandas`, `numpy`, `scipy`.
- **Database**: SQLite with `SQLAlchemy` ORM.
- **Concurrency**: `concurrent.futures.ThreadPoolExecutor` for parallel prediction processing.
- **Scraping/Data**: `requests`, `beautifulsoup4`, `soccerdata`, `nba_api`.

### Frontend (React/TypeScript)
- **Framework**: React 19 + Vite.
- **Language**: TypeScript.
- **Styling**: Vanilla CSS (modular) and modern UI patterns.
- **Routing**: `react-router-dom`.

### Infrastructure & DevOps
- **Deployment**: Docker, Render (Blueprint via `render.yaml`).
- **Caching**: Local JSON-based caching for API responses and external odds.

## 📂 Key Directory Structure

- `src/app/`: FastAPI application, API routes (`api.py`), database models, and inference logic (`inference.py`).
- `src/fetchers/`: Scripts for fetching data from external sources (fbref, NBA API, etc.).
- `src/preprocessing/`: Data transformation and feature engineering (e.g., ELO calculations).
- `src/training/`: Model training scripts and evaluation logic.
- `src/models/`: Serialized `.pkl` and `.json` model files.
- `data/`: Raw data storage, processed CSVs, and cache files.
- `web/`: React frontend source code and configuration.

## ⌨️ Essential Commands

### Environment Setup
```bash
# Backend
source .venv/bin/activate
pip install -r requirements.txt

# Frontend
cd web && npm install
```

### Data & Training Pipeline
```bash
# 1. Update Data (Weekly)
python -m src.fetchers.update_weekly_data

# 2. Preprocess All Stats
python -m src.preprocessing.preprocess_all

# 3. Match Outcome & ELO Flow (Must be run in order)
python -m src.preprocessing.preprocessing_match_outcome
python -m src.preprocessing.add_elo_to_training

# 4. Train All Models
python -m src.training.train_all_models
```

### Development Servers
```bash
# Start Backend API (Port 8000)
uvicorn src.app.api:app --reload

# Start Frontend (Port 5173)
cd web && npm run dev
```

## 🧠 Architectural Insights

### Latency Optimization
To fit within Render's Free Tier constraints (512MB RAM, strict timeouts), the system implements:
1. **Lazy Loading**: Models are only loaded into memory upon their first use to minimize startup overhead.
2. **Parallel Processing**: The `/api/matches` endpoint processes multiple match predictions concurrently using a `ThreadPoolExecutor` (limited to 5 workers).
3. **On-Demand Caching**: Predictions are cached in date-specific JSON files (`data/cache/matches_responses/`) to ensure instant load times for subsequent requests.

### Data Consistency
The 1X2 model depends heavily on ELO ratings. The `add_elo_to_training.py` script is the "source of truth" for ELO calculations, merging current ratings with historical match data to provide a relative strength feature for the models.

## 🚢 Deployment (Render)
The project is configured for Render via `render.yaml`.
- **Backend**: Built using the root `Dockerfile`.
- **Frontend**: Built from the `web/` directory and served as a static site or proxying through the backend in production.
- **Environment Variables**: Ensure `VITE_API_URL` is set on the frontend to point to the backend service.
