import asyncio
from fastapi import FastAPI, HTTPException, APIRouter, Depends, BackgroundTasks, Request, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional
import sys
import os
from .inference import ShotPredictor, MatchOutcomePredictor, NBAPredictor, NBATotalsPredictor

from sqlalchemy.orm import Session
import pandas as pd
import json
from datetime import datetime, date, timedelta
from .database import engine, Base, get_db
from .db_models import MatchResult
import concurrent.futures
from functools import partial
import threading

# Add src directory to sys.path to allow imports of the models package
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))



# Persistent cache file path (survives server restarts)
CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "cache")
os.makedirs(CACHE_DIR, exist_ok=True)
MATCHES_CACHE_DIR = os.path.join(CACHE_DIR, "matches_responses")
os.makedirs(MATCHES_CACHE_DIR, exist_ok=True)
FOOTBALL_ODDS_CACHE_FILE = os.path.join(CACHE_DIR, "football_odds_cache.json")
NBA_ODDS_CACHE_FILE = os.path.join(CACHE_DIR, "nba_odds_cache.json")

app = FastAPI(title="Football Predictions API")

# CORS for SCOUT_AI (browser consumer). Defaults to local file:// + localhost dev origins.
# Override with ALLOWED_ORIGINS env (comma-separated) or "*" to disable the allow-list.
_default_origins = "null,http://localhost:5173,http://localhost:8000,http://127.0.0.1:5173,http://127.0.0.1:8000"
_origins_env = os.environ.get("ALLOWED_ORIGINS", _default_origins)
if _origins_env.strip() == "*":
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
else:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in _origins_env.split(",") if o.strip()],
        allow_credentials=True,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

# Lazy loading: Don't initialize predictors at startup
# They will be loaded on first use to reduce memory footprint
_predictor = None
_match_outcome_predictor = None
_nba_predictor = None
_nba_totals_predictor = None
_load_lock = threading.Lock()

def get_predictor():
    """Lazy load ShotPredictor on first use (Thread-safe)"""
    global _predictor
    if _predictor is None:
        with _load_lock:
            if _predictor is None:
                print("Lazy loading ShotPredictor...")
                _predictor = ShotPredictor()
    return _predictor

def get_match_outcome_predictor():
    """Lazy load MatchOutcomePredictor on first use (Thread-safe)"""
    global _match_outcome_predictor
    if _match_outcome_predictor is None:
        with _load_lock:
            if _match_outcome_predictor is None:
                print("Lazy loading MatchOutcomePredictor...")
                _match_outcome_predictor = MatchOutcomePredictor()
    return _match_outcome_predictor

def get_nba_predictor():
    """Lazy load NBA predictor on first use (Thread-safe)"""
    global _nba_predictor
    if _nba_predictor is None:
        with _load_lock:
            if _nba_predictor is None:
                print("Lazy loading NBA predictor...")
                _nba_predictor = NBAPredictor()
    return _nba_predictor

def get_nba_totals_predictor():
    """Lazy load NBA Totals predictor on first use (Thread-safe)"""
    global _nba_totals_predictor
    if _nba_totals_predictor is None:
        with _load_lock:
            if _nba_totals_predictor is None:
                print("Lazy loading NBA Totals predictor...")
                _nba_totals_predictor = NBATotalsPredictor()
    return _nba_totals_predictor

# Lazy load ensemble predictor
_ensemble_predictor = None

def get_ensemble_predictor():
    """Lazy load EnsemblePredictor on first use (Thread-safe)"""
    global _ensemble_predictor
    if _ensemble_predictor is None:
        with _load_lock:
            if _ensemble_predictor is None:
                print("Lazy loading EnsemblePredictor...")
                from .inference import EnsemblePredictor
                _ensemble_predictor = EnsemblePredictor()
    return _ensemble_predictor

# Create API Router
api_router = APIRouter(prefix="/api")


class PredictionRequest(BaseModel):
    player: str
    team: str
    opponent: str
    date: str
    is_home: int = 1 # Default to 1 (Home) if not provided
    league: str = None # Optional league

class PredictionResponse(BaseModel):
    player: str
    predicted_shots: float
    lower_bound: int
    upper_bound: int
    prob_0: float
    prob_over_2_5: float
    prob_over_3_5: float
    prob_over_4_5: float

class PassPredictionResponse(BaseModel):
    player: str
    predicted_passes: float
    lower_bound: int
    upper_bound: int
    prob_over_30: float
    prob_over_50: float
    prob_over_70: float

class BTTSPredictionResponse(BaseModel):
    home_team: str
    away_team: str
    btts_prob: float
    btts_yes: bool

class GoalsPredictionResponse(BaseModel):
    predicted_goals: float
    prob_over_2_5: float
    prob_over_3_5: float
    lower_bound: int
    upper_bound: int

class CornersPredictionResponse(BaseModel):
    predicted_corners: float
    prob_over_5_5: float
    prob_over_8_5: float
    prob_over_9_5: float
    prob_over_10_5: float
    lower_bound: int
    upper_bound: int

class NBAMatchRequest(BaseModel):
    home_team: str
    away_team: str
    date: str
    home_pace: float = 0
    away_pace: float = 0
    home_off_rtg: float = 0
    away_off_rtg: float = 0
    home_def_rtg: float = 0
    away_def_rtg: float = 0
    home_tov: float = 0
    away_tov: float = 0
    home_reb: float = 0
    away_reb: float = 0
    home_rest: int = 3
    away_rest: int = 3

class NBASpreadPredictionResponse(BaseModel):
    home_team: str
    away_team: str
    predicted_margin: float
    vegas_spread: float = None
    edge: float = None
    recommendation: str = None
    projected_total: float = None
    total_recommendation: str = None
    totals_details: dict = None  # {pace_proj, eff_proj, fatigue, recent_combined}

from urllib.parse import unquote_plus

@api_router.get("/")
def read_root():
    return {"message": "Football Shot Predictor API is running"}

@api_router.get("/health")
def health_check():
    """Lightweight health check for Render"""
    return {"status": "ok"}

@api_router.post("/predict", response_model=PredictionResponse)
def predict_shots(request: PredictionRequest):
    try:
        # Decode inputs
        # Use unquote_plus to handle URL encoding and + -> space
        # Also explicitly replace + with space just in case unquote_plus didn't (e.g. if it wasn't encoded but had +)
        player = unquote_plus(request.player).replace('+', ' ')
        team = unquote_plus(request.team).replace('+', ' ')
        opponent = unquote_plus(request.opponent).replace('+', ' ')

        prediction = get_predictor().predict(
            player_name=player,
            team_name=team,
            opponent_name=opponent,
            date_str=request.date,
            is_home=request.is_home,
            league=request.league
        )

        if prediction is None:
            raise HTTPException(status_code=404, detail=f"Could not make prediction for player '{player}'. Player or Team data might be missing for the specified date.")

        return PredictionResponse(
            player=player,
            predicted_shots=prediction["mean_pred"],
            lower_bound=prediction["lower_bound"],
            upper_bound=prediction["upper_bound"],
            prob_0=prediction["prob_0"],
            prob_over_2_5=prediction["prob_over_2_5"],
            prob_over_3_5=prediction["prob_over_3_5"],
            prob_over_4_5=prediction["prob_over_4_5"]
        )
    except Exception as e:
        if isinstance(e, HTTPException):
            raise e
        raise HTTPException(status_code=500, detail=str(e))

@api_router.post("/predict_passes", response_model=PassPredictionResponse)
def predict_passes(request: PredictionRequest):
    try:
        # Decode inputs
        player = unquote_plus(request.player)
        team = unquote_plus(request.team)
        opponent = unquote_plus(request.opponent)

        prediction = get_predictor().predict_passes(
            player_name=player,
            team_name=team,
            opponent_name=opponent,
            date_str=request.date,
            is_home=request.is_home,
            expected_mins=90,
            league=request.league
        )

        if prediction is None:
            raise HTTPException(status_code=404, detail=f"Could not make pass prediction for player '{player}'. Data might be missing.")

        return PassPredictionResponse(
            player=player,
            predicted_passes=prediction["mean_pred"],
            lower_bound=prediction["lower_bound"],
            upper_bound=prediction["upper_bound"],
            prob_over_30=prediction["prob_over_30"],
            prob_over_50=prediction["prob_over_50"],
            prob_over_70=prediction["prob_over_70"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@api_router.get("/teams")
def get_teams(league: str = None):
    try:
        teams = get_predictor().get_teams(season="2526", league=league)
        return {"teams": teams}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@api_router.get("/player_team")
def get_player_team(player: str):
    try:
        player_decoded = unquote_plus(player)
        team = get_predictor().get_player_team(player_decoded)
        if team:
            return {"team": team}
        else:
            raise HTTPException(status_code=404, detail=f"Player '{player_decoded}' not found")
    except Exception as e:
        if isinstance(e, HTTPException):
            raise e
        raise HTTPException(status_code=500, detail=str(e))

@api_router.post("/predict_btts", response_model=BTTSPredictionResponse)
def predict_btts(request: PredictionRequest):
    try:
        # Decode inputs
        team = unquote_plus(request.team)
        opponent = unquote_plus(request.opponent)

        if request.is_home:
            home_team = team
            away_team = opponent
        else:
            home_team = opponent
            away_team = team

        prediction = get_predictor().predict_btts(
            home_team=home_team,
            away_team=away_team,
            date_str=request.date,
            league=request.league
        )

        if prediction is None:
             raise HTTPException(status_code=404, detail="Prediction failed. Check inputs or data availability.")

        return BTTSPredictionResponse(
            home_team=home_team,
            away_team=away_team,
            btts_prob=prediction['btts_prob'],
            btts_yes=bool(prediction['btts_yes'])
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@api_router.post("/predict_corners", response_model=CornersPredictionResponse)
async def predict_corners(request: PredictionRequest):
    try:
        # Decode inputs
        team = unquote_plus(request.team)
        opponent = unquote_plus(request.opponent)

        prediction = get_predictor().predict_corners(
            team=team,
            opponent=opponent,
            is_home=request.is_home,
            date=request.date,
            league=request.league
        )
        return CornersPredictionResponse(
            predicted_corners=prediction['predicted_corners'],
            prob_over_5_5=prediction['prob_over_5_5'],
            prob_over_8_5=prediction['prob_over_8_5'],
            prob_over_9_5=prediction['prob_over_9_5'],
            prob_over_10_5=prediction['prob_over_10_5'],
            lower_bound=prediction['lower_bound'],
            upper_bound=prediction['upper_bound']
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@api_router.post("/predict_goals", response_model=GoalsPredictionResponse)
def predict_goals(request: PredictionRequest):
    try:
        # Decode inputs
        team = unquote_plus(request.team)
        opponent = unquote_plus(request.opponent)

        if request.is_home:
            home_team = team
            away_team = opponent
        else:
            home_team = opponent
            away_team = team

        prediction = get_predictor().predict_goals(
            home_team=home_team,
            away_team=away_team,
            date_str=request.date,
            league=request.league
        )

        if prediction is None:
             raise HTTPException(status_code=404, detail="Prediction failed. Check inputs or data availability.")

        return GoalsPredictionResponse(
            predicted_goals=prediction['predicted_goals'],
            prob_over_2_5=prediction['prob_over_2_5'],
            prob_over_3_5=prediction['prob_over_3_5'],
            lower_bound=prediction['lower_bound'],
            upper_bound=prediction['upper_bound']
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Lazy load correct score model
_correct_score_model = None

def get_correct_score_model():
    global _correct_score_model
    if _correct_score_model is None:
        import joblib
        model_path = os.path.join(base_dir, "models", "correct_score_model.pkl")
        if os.path.exists(model_path):
            bundle = joblib.load(model_path)
            _correct_score_model = bundle['model']
        else:
            from src.models.correct_score_model import DixonColesModel
            _correct_score_model = DixonColesModel()
    return _correct_score_model


class CorrectScoreRequest(BaseModel):
    home_team: str
    away_team: str
    home_xg: float = 1.3
    away_xg: float = 1.1
    league: str = None


class CorrectScoreResponse(BaseModel):
    home_team: str
    away_team: str
    top_scorelines: list  # [(score, prob), ...]
    btts_prob: float
    over_25_prob: float
    under_25_prob: float
    expected_goals: float
    home_win_prob: float
    draw_prob: float
    away_win_prob: float


@api_router.post("/predict/correct-score", response_model=CorrectScoreResponse)
def predict_correct_score(request: CorrectScoreRequest):
    """
    Predict correct score probabilities using Dixon-Coles model.

    Returns:
    - Top 5 most likely scorelines
    - Derived BTTS probability
    - Derived Over/Under 2.5 probabilities
    - Derived Match Outcome (1X2) probabilities
    """
    try:
        model = get_correct_score_model()

        prediction = model.predict_match(
            home_xg=request.home_xg,
            away_xg=request.away_xg,
            league=request.league
        )

        return CorrectScoreResponse(
            home_team=request.home_team,
            away_team=request.away_team,
            top_scorelines=prediction['top_scorelines'],
            btts_prob=prediction['btts'],
            over_25_prob=prediction['goals']['over_2.5'],
            under_25_prob=prediction['goals']['under_2.5'],
            expected_goals=prediction['goals']['expected_total_goals'],
            home_win_prob=prediction['outcome']['home_win'],
            draw_prob=prediction['outcome']['draw'],
            away_win_prob=prediction['outcome']['away_win']
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


Base.metadata.create_all(bind=engine)

# Match outcome predictor is now lazy loaded via get_match_outcome_predictor()


@api_router.post("/predict_match_outcome")
async def predict_match_outcome(request: Request):
    try:
        data = await request.json()
        home_team = data.get("home_team")
        away_team = data.get("away_team")
        date = data.get("date")

        if not home_team or not away_team:
            return JSONResponse(content={"error": "Missing home_team or away_team"}, status_code=400)

        prediction = get_match_outcome_predictor().predict_match(home_team, away_team, date)

        if "error" in prediction:
             return JSONResponse(content=prediction, status_code=500)

        return JSONResponse(content=prediction)
    except Exception as e:
        print(f"Error predicting match outcome: {e}")
        return JSONResponse(content={"error": str(e)}, status_code=500)

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# League Directory Mapping
LEAGUE_DIRS = {
    "ENG_Premier_League": "Premier League",
    "ESP_La_Liga": "La Liga",
    "FRA_Ligue_1": "Ligue 1",
    "GER_Bundesliga": "Bundesliga",
    "ITA_Serie_A": "Serie A"
}

def _process_match_parallel(match_data, date, odds_data):
    """Helper function to process a single match prediction in a separate thread."""
    home_team = match_data['home_team']
    away_team = match_data['away_team']
    league_name = match_data['league_name']
    match_time = match_data['time']
    row_date = match_data['row_date']

    # Safeguard for column shift issues (especially EPL) where venue name is in away_team
    stadium_keywords = ['Stadium', 'Park', 'Ground', 'Trafford', 'Anfield', 'Bridge', 'Cottage', 'Meadow', 'Road', 'Lane']
    if league_name == "Premier League" and any(kw in str(away_team) for kw in stadium_keywords):
        # Check if the 'score' field (which we often don't have for future matches in raw data)
        # or another field might have the real away team.
        # In our corrupted schedule.csv, the team name was in the 'score' column.
        # match_data passed from get_matches includes the raw 'row' data
        potential_team = match_data.get('raw_score')
        if potential_team and not any(char.isdigit() for char in str(potential_team)):
            away_team = potential_team
            print(f"Corrected shifted away team for {home_team}: {away_team}")

    try:
        predictor = get_predictor()
        match_outcome_predictor = get_match_outcome_predictor()

        try:
            btts_pred = predictor.predict_btts(home_team, away_team, date, league_name)
        except Exception as e:
            btts_pred = None

        try:
            goals_pred = predictor.predict_goals(home_team, away_team, date, league_name)
        except Exception as e:
            goals_pred = None

        try:
            corners_home = predictor.predict_corners(home_team, away_team, 1, date, league_name)
            corners_away = predictor.predict_corners(away_team, home_team, 0, date, league_name)
        except Exception as e:
            corners_home = corners_away = None

        try:
            match_outcome_pred = match_outcome_predictor.predict_match(home_team, away_team, date)
        except Exception as e:
            match_outcome_pred = None

        # If any essential prediction fails, we still return the match but with None for that prediction
        # instead of discarding the whole match by returning None.

        # Get Odds from match_data instead of shared odds_data which had scope issues
        value_bets = []
        match_odds = match_data.get('odds', {})
        if not match_odds:
            # Fallback to fuzzy match if odds weren't found by exact string in get_matches
            import difflib
            matches = difflib.get_close_matches(home_team, odds_data.keys(), n=1, cutoff=0.6) if odds_data else []
            if matches:
                match_odds = odds_data[matches[0]]

        # Asian Handicap
        handicap_line = match_odds.get('handicap_line', 0) if match_odds else 0
        asian_handicap_pred = predictor.predict_asian_handicap(home_team, away_team, date, handicap_line, league_name)

        # Build unified candidate list (model_prob always present; odds optional).
        # Drives value_bets, best_pick, and best_edge so the three stay consistent.
        candidates = []

        if match_outcome_pred:
            for key, prob in [('home_win', match_outcome_pred.get('home_win', 0)),
                              ('draw',     match_outcome_pred.get('draw', 0)),
                              ('away_win', match_outcome_pred.get('away_win', 0))]:
                candidates.append({
                    "market": "Match Winner",
                    "selection": home_team if key == 'home_win' else (away_team if key == 'away_win' else "Draw"),
                    "model_prob": float(prob),
                    "odds": match_odds.get(key) if match_odds else None,
                })

        if goals_pred:
            p_over = float(goals_pred.get('prob_over_2_5', 0))
            candidates.append({
                "market": "Goals",
                "selection": "Over 2.5",
                "model_prob": p_over,
                "odds": match_odds.get('over_2_5') if match_odds else None,
            })
            candidates.append({
                "market": "Goals",
                "selection": "Under 2.5",
                "model_prob": 1 - p_over,
                "odds": match_odds.get('under_2_5') if match_odds else None,
            })

        if btts_pred:
            p_btts = float(btts_pred.get('btts_prob', 0))
            candidates.append({
                "market": "BTTS",
                "selection": "Yes",
                "model_prob": p_btts,
                "odds": match_odds.get('btts_yes') if match_odds else None,
            })
            candidates.append({
                "market": "BTTS",
                "selection": "No",
                "model_prob": 1 - p_btts,
                "odds": match_odds.get('btts_no') if match_odds else None,
            })

        # Group by market for per-market de-vigging and ranking.
        # Expected outcome counts per market (used to detect full coverage for de-vig).
        MARKET_OUTCOMES = {"Match Winner": 3, "Goals": 2, "BTTS": 2}
        by_market = {}
        for c in candidates:
            by_market.setdefault(c["market"], []).append(c)

        # De-vig odds per market: when we have all sides priced, normalise so
        # implied probs sum to 1 (strips the bookie's over-round). edge = model_prob - fair_implied.
        # If the market is only partially priced, fall back to raw 1/odds.
        for market_name, market_cands in by_market.items():
            priced = [c for c in market_cands if c["odds"]]
            full_coverage = len(priced) == MARKET_OUTCOMES.get(market_name, len(market_cands))
            overround = sum(1 / c["odds"] for c in priced) if priced else 0

            for c in market_cands:
                if not c["odds"]:
                    c["fair_implied"] = None
                    c["edge"] = None
                elif full_coverage and overround > 0:
                    c["fair_implied"] = (1 / c["odds"]) / overround
                    c["edge"] = c["model_prob"] - c["fair_implied"]
                else:
                    c["fair_implied"] = 1 / c["odds"]
                    c["edge"] = c["model_prob"] - c["fair_implied"]

        # value_bets: anything with positive de-vigged edge >= 3%.
        # Threshold lowered from 5% because de-vigging removes the vig component
        # that the old 5% floor was implicitly absorbing.
        value_bets = [
            {
                "market": c["market"],
                "selection": c["selection"],
                "odds": c["odds"],
                "edge": round(c["edge"] * 100, 1),
                "model_prob": round(c["model_prob"] * 100, 1),
            }
            for c in candidates
            if c["edge"] is not None and c["edge"] >= 0.03
        ]

        # best_picks: one pick PER MARKET — highest model_prob within each market,
        # gated by a market-specific floor. 1X2 candidates sit near 33% by nature,
        # so a global floor would exclude them and bias picks toward binary markets.
        PICK_FLOORS = {"Match Winner": 0.40, "Goals": 0.55, "BTTS": 0.55}
        best_picks = {}
        market_keys = {"Match Winner": "match_winner", "Goals": "goals", "BTTS": "btts"}
        for market_name, market_cands in by_market.items():
            floor = PICK_FLOORS.get(market_name, 0.50)
            qualified = [c for c in market_cands if c["model_prob"] >= floor]
            key = market_keys.get(market_name, market_name.lower().replace(" ", "_"))
            if not qualified:
                best_picks[key] = None
                continue
            top = max(qualified, key=lambda c: c["model_prob"])
            best_picks[key] = {
                "market": top["market"],
                "selection": top["selection"],
                "model_prob": round(top["model_prob"] * 100, 1),
                "odds": top["odds"],
            }

        # best_edge: highest de-vigged edge across all markets, gated to keep longshots out.
        edge_pool = [
            c for c in candidates
            if c["edge"] is not None and c["edge"] >= 0.03 and c["model_prob"] >= 0.40
        ]
        best_edge = None
        if edge_pool:
            top = max(edge_pool, key=lambda c: c["edge"])
            best_edge = {
                "market": top["market"],
                "selection": top["selection"],
                "model_prob": round(top["model_prob"] * 100, 1),
                "odds": top["odds"],
                "fair_odds": round(1 / top["fair_implied"], 2) if top["fair_implied"] else None,
                "edge": round(top["edge"] * 100, 1),
                "ev": round((top["model_prob"] * top["odds"] - 1) * 100, 1),
            }

        predictions = {
            "match_outcome": {
                "home_win": match_outcome_pred['home_win'] if match_outcome_pred else 0,
                "draw": match_outcome_pred['draw'] if match_outcome_pred else 0,
                "away_win": match_outcome_pred['away_win'] if match_outcome_pred else 0,
                "odds": match_odds,
                "value_bets": value_bets
            },
            "btts": {
                "home_team": home_team,
                "away_team": away_team,
                "btts_prob": float(btts_pred['btts_prob']) if btts_pred else 0,
                "btts_yes": bool(btts_pred['btts_yes']) if btts_pred else False
            },
            "goals": {
                "predicted_goals": goals_pred['predicted_goals'] if goals_pred else 0,
                "home_xg": goals_pred['home_xg'] if goals_pred else 1.3,
                "away_xg": goals_pred['away_xg'] if goals_pred else 1.1,
                "prob_over_2_5": goals_pred['prob_over_2_5'] if goals_pred else 0,
                "prob_over_3_5": goals_pred['prob_over_3_5'] if goals_pred else 0,
                "lower_bound": goals_pred['lower_bound'] if goals_pred else 0,
                "upper_bound": goals_pred['upper_bound'] if goals_pred else 0,
                "xg_source": goals_pred.get('xg_source', 'unknown') if goals_pred else 'unknown'
            },
            "corners": {
                "home_predicted": corners_home['predicted_corners'] if corners_home else 0,
                "away_predicted": corners_away['predicted_corners'] if corners_away else 0,
                "total_predicted": (corners_home['predicted_corners'] if corners_home else 0) + (corners_away['predicted_corners'] if corners_away else 0)
            },
            "asian_handicap": {
                "predicted_margin": asian_handicap_pred['predicted_margin'] if asian_handicap_pred else 0,
                "handicap_line": asian_handicap_pred['handicap_line'] if asian_handicap_pred else 0,
                "edge": asian_handicap_pred['edge'] if asian_handicap_pred else 0,
                "recommendation": asian_handicap_pred['recommendation'] if asian_handicap_pred else "N/A",
                "confidence": asian_handicap_pred['confidence'] if asian_handicap_pred else 0
            }
        }

        # Score Matrix and Final Ensemble
        try:
            ensemble_predictor = get_ensemble_predictor()
            ensemble_result = ensemble_predictor.get_final_predictions(
                home_team=home_team,
                away_team=away_team,
                date_str=date,
                league=league_name
            )

            # Map the results to the old front-end structure to avoid breaking UI,
            # but provide the new robust numbers
            top_scoreline = ensemble_result['top_scorelines'][0] if ensemble_result['top_scorelines'] else ("0-0", 0)

            predictions["score_matrix"] = {
                "top_score": top_scoreline[0],
                "top_score_prob": top_scoreline[1],
                "home_win_prob": ensemble_result['final_probabilities']['match_outcome'] == 'home_win', # API wants string? No wait, old API wanted floats here. We'll give the old matrix ones to not break strict types if expected, or give final ones.
                # Actually, old code:
                # home_win_prob = score_pred['outcome']['home_win']
                "home_win_prob": ensemble_result['matrix_probabilities']['match_outcome']['home_win'],
                "draw_prob": ensemble_result['matrix_probabilities']['match_outcome']['draw'],
                "away_win_prob": ensemble_result['matrix_probabilities']['match_outcome']['away_win'],
                "btts_prob": ensemble_result['matrix_probabilities']['btts'],
                "over_25_prob": ensemble_result['matrix_probabilities']['over_2_5'],
                "top_scorelines": ensemble_result['top_scorelines'][:5],
                "picks": {
                    "outcome": {"home_win": "Home", "draw": "Draw", "away_win": "Away"}.get(ensemble_result['final_probabilities']['match_outcome'], "Draw"),
                    "goals": "Over 2.5" if ensemble_result['final_probabilities']['over_2_5'] >= 0.5 else "Under 2.5",
                    "btts": "Yes" if ensemble_result['final_probabilities']['btts'] >= 0.5 else "No"
                },
                "ensemble_probabilities": ensemble_result['final_probabilities'], # Export the new pure ensemble for the UI to use if it wants
                "model_components": {
                    "model_probabilities": ensemble_result.get('model_probabilities'),
                    "matrix_probabilities": ensemble_result.get('matrix_probabilities'),
                }
            }
        except Exception as e:
            print(f"Error computing ensemble for {home_team} vs {away_team}: {e}")
            predictions["score_matrix"] = None

        return {
            "league": league_name,
            "home_team": home_team,
            "away_team": away_team,
            "date": row_date,
            "time": match_time,
            "status": "NS",
            "score": None,
            "predictions": predictions,
            "best_picks": best_picks,
            "best_edge": best_edge,
        }
    except Exception as e:
        print(f"Error processing match in thread: {e}")
        return None

@api_router.get("/matches")
def get_matches(date: str):
    try:
        # Strip potential quotation marks from URL
        date = date.strip('"').strip("'")

        # 1. Check Cache
        cache_path = os.path.join(MATCHES_CACHE_DIR, f"matches_{date}.json")
        if os.path.exists(cache_path):
            try:
                with open(cache_path, 'r') as f:
                    cached_data = json.load(f)
                return cached_data
            except Exception as e:
                print(f"Cache read error for {date}: {e}")

        target_date = datetime.strptime(date, "%Y-%m-%d").date()
        all_matches_to_process = []

        # 2. Collect all matches across leagues from schedule.csv files.
        # CSV is the source of truth for upcoming fixtures because raw.db drops
        # rows without a fbref game_id (only minted post-match).
        schedules_root = os.path.join(base_dir, "data", "raw")
        league_key_map = {
            "ENG_Premier_League": "soccer_epl",
            "ESP_La_Liga": "soccer_spain_la_liga",
            "FRA_Ligue_1": "soccer_france_ligue_one",
            "GER_Bundesliga": "soccer_germany_bundesliga",
            "ITA_Serie_A": "soccer_italy_serie_a",
        }

        for dir_name, league_name in LEAGUE_DIRS.items():
            schedule_path = os.path.join(schedules_root, dir_name, "schedule.csv")
            if not os.path.exists(schedule_path):
                continue
            try:
                df = pd.read_csv(schedule_path)
                df["date"] = pd.to_datetime(df["date"], format="ISO8601", errors="coerce").dt.date
                df = df[df["date"] == target_date]
                if df.empty:
                    continue

                api_league_key = league_key_map.get(dir_name)
                try:
                    odds_data = fetch_football_odds(api_league_key) if api_league_key else {}
                except Exception as e:
                    print(f"Error fetching odds for {dir_name}: {e}")
                    odds_data = {}

                for _, row in df.iterrows():
                    all_matches_to_process.append({
                        "home_team": row["home_team"],
                        "away_team": row["away_team"],
                        "league_name": league_name,
                        "time": row["time"] if pd.notna(row.get("time")) else "00:00",
                        "row_date": str(row["date"]),
                        "odds_data": odds_data,
                        "raw_score": row.get("score") if pd.notna(row.get("score")) else None,
                    })
            except Exception as e:
                print(f"Error reading schedule for {league_name}: {e}")

        if not all_matches_to_process:
            result = {"matches": [], "status": "no_matches", "message": f"No matches scheduled for {date}."}
            # Still cache empty results to avoid repeated disk hits for dead dates
            with open(cache_path, 'w') as f:
                json.dump(result, f)
            return result

        # 3. Predictors are lazy-loaded via get_predictor() and get_match_outcome_predictor()
        # No pre-warming needed with SQLite as data is fetched on-demand.
        get_predictor()
        get_match_outcome_predictor()

        # 4. Process matches in parallel
        # Note: We use ThreadPoolExecutor because the heaviest part is I/O and model predictions.
        # Reduced max_workers from 10 to 5 to avoid OOM crashes on Render free tier (512MB RAM).
        processed_matches = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            # Prepare tasks
            future_to_match = {
                executor.submit(_process_match_parallel, m, date, m['odds_data']): m
                for m in all_matches_to_process
            }

            for future in concurrent.futures.as_completed(future_to_match):
                res = future.result()
                if res:
                    processed_matches.append(res)

        result = {
            "matches": processed_matches,
            "status": "ready" if processed_matches else "no_matches",
            "message": "Matches found." if processed_matches else f"No matches scheduled for {date}."
        }

        # 4. Save to Cache
        try:
            with open(cache_path, 'w') as f:
                json.dump(result, f)
        except Exception as e:
            print(f"Cache write error: {e}")

        return result

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

def require_scout_api_key(x_api_key: str = Header(None)):
    """Shared-secret auth for SCOUT_AI endpoints. No-op if SCOUT_AI_API_KEY is unset (dev)."""
    expected = os.environ.get("SCOUT_AI_API_KEY")
    if expected and x_api_key != expected:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")


_COMPETITION_LABELS = {
    "Premier League": "Premier League",
    "La Liga": "La Liga",
    "Serie A": "Serie A",
    "Bundesliga": "Bundesliga",
    "Ligue 1": "Ligue 1",
}

_OUTCOME_LABEL = {"home_win": "Home Win", "draw": "Draw", "away_win": "Away Win"}


def _spread(*values):
    """Max-min of provided floats, ignoring None. Returns None if <2 values."""
    nums = [v for v in values if v is not None]
    if len(nums) < 2:
        return None
    return round(max(nums) - min(nums), 4)


def _shape_for_scout(match):
    """Reshape a /api/matches row into SCOUT_AI's JSON-input schema."""
    preds = match.get("predictions") or {}
    score_matrix = preds.get("score_matrix") or {}
    ensemble = score_matrix.get("ensemble_probabilities") or {}
    components = score_matrix.get("model_components") or {}
    model_probs = (components.get("model_probabilities") or {}).get("match_outcome") or {}
    matrix_probs = (components.get("matrix_probabilities") or {}).get("match_outcome") or {}

    triplet = ensemble.get("match_outcome_probs") or {}
    picked_key = ensemble.get("match_outcome")

    btts_ens = ensemble.get("btts")
    over_ens = ensemble.get("over_2_5")
    btts_model = (components.get("model_probabilities") or {}).get("btts")
    btts_matrix = (components.get("matrix_probabilities") or {}).get("btts")
    over_model = (components.get("model_probabilities") or {}).get("over_2_5")
    over_matrix = (components.get("matrix_probabilities") or {}).get("over_2_5")

    goals = preds.get("goals") or {}
    corners = preds.get("corners") or {}
    ah = preds.get("asian_handicap") or {}

    return {
        "match": f"{match.get('home_team')} vs {match.get('away_team')}",
        "kickoff_date": match.get("date"),
        "kickoff_time": match.get("time"),
        "competition": _COMPETITION_LABELS.get(match.get("league"), match.get("league")),
        "model_pick": _OUTCOME_LABEL.get(picked_key),
        "model_confidence": round(triplet.get(picked_key, 0), 4) if picked_key else None,
        "model_probabilities": {
            "home_win": round(triplet.get("home_win", 0), 4),
            "draw": round(triplet.get("draw", 0), 4),
            "away_win": round(triplet.get("away_win", 0), 4),
        },
        "derived_markets": {
            "btts_yes_prob": round(btts_ens, 4) if btts_ens is not None else None,
            "over_2_5_prob": round(over_ens, 4) if over_ens is not None else None,
            "predicted_goals": goals.get("predicted_goals"),
            "predicted_corners_total": corners.get("total_predicted"),
            "asian_handicap": {
                "line": ah.get("handicap_line"),
                "predicted_margin": ah.get("predicted_margin"),
            },
        },
        "model_agreement": {
            "home_win_spread": _spread(model_probs.get("home_win"), matrix_probs.get("home_win")),
            "draw_spread": _spread(model_probs.get("draw"), matrix_probs.get("draw")),
            "away_win_spread": _spread(model_probs.get("away_win"), matrix_probs.get("away_win")),
            "btts_spread": _spread(btts_model, btts_matrix),
            "over_2_5_spread": _spread(over_model, over_matrix),
        },
        "player_props": [],
        "assumed_lineups": {"home": [], "away": []},
    }


@api_router.get("/scout/predictions", dependencies=[Depends(require_scout_api_key)])
def get_scout_predictions(date: str, league: str = None):
    """SCOUT_AI-shaped prediction feed for a given date.

    Optional `league` filter accepts a LEAGUE_DIRS key (e.g. ESP_La_Liga). Unknown
    keys return 400. The underlying get_matches cache is date-keyed and computes
    all leagues; this filter narrows the response post-hoc.
    """
    try:
        date = date.strip('"').strip("'")

        league_display = None
        if league is not None:
            if league not in LEAGUE_DIRS:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unknown league '{league}'. Valid keys: {sorted(LEAGUE_DIRS)}",
                )
            league_display = LEAGUE_DIRS[league]

        all_matches_data = get_matches(date)

        if all_matches_data.get("status") == "no_matches":
            return {"date": date, "count": 0, "matches": [], "message": all_matches_data.get("message")}

        shaped = []
        for m in all_matches_data.get("matches", []):
            if league_display is not None and m.get("league") != league_display:
                continue
            if (m.get("predictions") or {}).get("score_matrix"):
                shaped.append(_shape_for_scout(m))

        return {"date": date, "count": len(shaped), "matches": shaped}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# get single match by match team and date for example(chelsea vs man city on 2025-10-20)
@api_router.get("/scout/predictions/{league}/{match_team}/{date}", dependencies=[Depends(require_scout_api_key)])
def get_scout_prediction(match_team: str, date: str, league: str):
    """Get a single match prediction by match team and date."""
    try:
        match = get_match_by_team_and_date(match_team, date, league)
        if not match:
            raise HTTPException(status_code=404, detail="Match not found")
        return _shape_for_scout(match)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def get_match_by_team_and_date(team: str, date: str, league: str):
    """Get a single predicted match by team and date — reuses get_matches so inference + cache are shared."""
    date = date.strip('"').strip("'")
    home_team, away_team = [t.strip() for t in team.split("vs", 1)]

    if league not in LEAGUE_DIRS:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown league '{league}'. Valid keys: {sorted(LEAGUE_DIRS)}",
        )
    league_display = LEAGUE_DIRS[league]

    a, b = home_team.lower(), away_team.lower()
    all_matches_data = get_matches(date) or {}
    for m in all_matches_data.get("matches", []):
        if m.get("league") != league_display:
            continue
        mh, ma = m.get("home_team", "").lower(), m.get("away_team", "").lower()
        if (a in mh and b in ma) or (a in ma and b in mh):
            return m
    return None

# @api_router.post("/update-results")
# def update_results(date: str, db: Session = Depends(get_db)):
#     try:
#         target_date = datetime.strptime(date, "%Y-%m-%d").date()

#         # This is a placeholder for fetching actual results from an external API
#         # For now, we will just simulate updating scores if they are missin
#         # In a real scenario, you would fetch from an API like Football-Data.org or API-Football

#         matches = db.query(MatchResult).filter(MatchResult.date == target_date).all()

#         updated_count = 0
#         for match in matches:
#             # Simulate fetching result (replace with actual API call)
#             # For demonstration, we'll check if we have data in schedule.csv that might have been updated
#             # But since schedule.csv is static in this context, we'll just leave it as a placeholder
#             # or potentially implement a manual update payload if needed.

#             # For now, let's just say we successfully "checked"
#             pass

#         return {"message": f"Checked {len(matches)} matches for updates", "updated": updated_count}

#     except Exception as e:
#         raise HTTPException(status_code=500, detail=str(e))

# NBA Endpoints
# @api_router.post("/nba/predict", response_model=NBASpreadPredictionResponse)
# def predict_nba_spread(request: NBAMatchRequest):
    """Predict NBA point spread"""
    try:
        predictor = get_nba_predictor()

        # Calculate spread (now uses team names only, looks up stats internally)
        predicted_margin = predictor.predict_spread(
            home_team=request.home_team,
            away_team=request.away_team
        )

        # Calculate Totals
        totals_predictor = get_nba_totals_predictor()
        total_result = totals_predictor.predict_total(request.home_team, request.away_team)

        projected_total = None
        total_rec = None

        if total_result:
            projected_total = total_result.get("projected_total")
            total_rec = total_result.get("recommendation")

        if predicted_margin is None:
             raise HTTPException(status_code=500, detail="Failed to generate prediction (resources missing)")

        # Calculate edge if vegas spread provided (for future use)
        edge = None
        recommendation = None

        return NBASpreadPredictionResponse(
            home_team=request.home_team,
            away_team=request.away_team,
            predicted_margin=predicted_margin,
            vegas_spread=None,
            edge=edge,
            recommendation=recommendation,
            projected_total=projected_total,
            total_recommendation=total_rec
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# def predict_handicap_outcome(predicted_margin, vegas_spread):
    """
    Determines purely which side is statistically likely to win the handicap.
    Ignores odds/value.

    predicted_margin: Positive = Home Win by X. Negative = Away Win by X.
    vegas_spread: Negative = Home Favored (e.g., -5.5). Positive = Away Favored.
    """
    if vegas_spread is None:
        return None

    # 1. Normalize the spread to a target margin
    # If Vegas says -5.5, the 'Hurdle' is +5.5 for Home to clear.
    hurdle = abs(vegas_spread)

    # 2. Logic for HOME FAVORITE (Spread is Negative, e.g., -6.5)
    if vegas_spread < 0:
        if predicted_margin > hurdle:
            # Model says home covers easily
            return f"👉 PREDICTION: Home Team {vegas_spread} (Likely to Cover)"
        else:
            # Model says home doesn't cover the spread
            # KEY FIX: Check if model predicts AWAY WIN outright
            if predicted_margin < 0:
                return f"🔥 UPSET ALERT: Away Team +{hurdle} (Model predicts AWAY WIN by {abs(predicted_margin):.1f})"
            else:
                return f"👉 PREDICTION: Away Team +{hurdle} (Home wins by {predicted_margin:.1f}, doesn't cover)"

    # 3. Logic for AWAY FAVORITE (Spread is Positive, e.g., +4.5 means Home gets points)
    # Note: Usually spreads are listed relative to home.
    # If spread is +4.5, Home is Underdog. Away is favored by -4.5.
    elif vegas_spread > 0:
        # If model thinks Home loses by LESS than hurdle or wins (+), Home covers.
        if predicted_margin > -hurdle:
            # KEY FIX: Check if model predicts HOME WIN outright
            if predicted_margin > 0:
                return f"🔥 UPSET ALERT: Home Team +{hurdle} (Model predicts HOME WIN by {predicted_margin:.1f})"
            else:
                return f"👉 PREDICTION: Home Team +{hurdle} (Loses by {abs(predicted_margin):.1f}, covers spread)"
        else:
            return f"👉 PREDICTION: Away Team -{hurdle} (Likely to Win Big)"

    return "No clear prediction (Push likely)"


# -------------------------------------------------------------------
# ODDS API INTEGRATION
# -------------------------------------------------------------------

# _odds_cache = {
#     "data": None,
#     "last_fetched": None
# }

def _load_nba_odds_cache():
    """Load NBA odds cache from disk on startup."""
    global _odds_cache
    if os.path.exists(NBA_ODDS_CACHE_FILE):
        try:
            with open(NBA_ODDS_CACHE_FILE, 'r') as f:
                disk_cache = json.load(f)
            if disk_cache.get("last_fetched"):
                disk_cache["last_fetched"] = datetime.fromisoformat(disk_cache["last_fetched"])
            _odds_cache = disk_cache
            print(f"✓ Loaded NBA odds cache from disk")
        except Exception as e:
            print(f"Warning: Could not load NBA odds cache from disk: {e}")

def _save_nba_odds_cache():
    """Save NBA odds cache to disk."""
    try:
        serializable_cache = {
            "data": _odds_cache.get("data"),
            "last_fetched": _odds_cache["last_fetched"].isoformat() if _odds_cache.get("last_fetched") else None
        }
        with open(NBA_ODDS_CACHE_FILE, 'w') as f:
            json.dump(serializable_cache, f)
    except Exception as e:
        print(f"Warning: Could not save NBA odds cache to disk: {e}")

# Load NBA cache from disk on module import
_load_nba_odds_cache()

def fetch_nba_odds():
    """
    Fetches NBA odds from The Odds API (spreads AND totals).
    Caches results to respect the 500 requests/month limit.
    Persists to disk to survive server restarts.
    """
    global _odds_cache

    API_KEY = os.environ.get("ODDS_API_KEY", "")
    if not API_KEY:
        print("Warning: ODDS_API_KEY not set; NBA odds disabled.")
        return _odds_cache["data"] or {"spreads": {}, "totals": {}}
    SPORT = "basketball_nba"
    REGIONS = "us" # us | uk | eu | au
    MARKETS = "spreads,totals"  # Fetch BOTH spreads and totals
    ODDS_FORMAT = "decimal"
    DATE_FORMAT = "iso"

    # Check Cache
    now = datetime.now()
    if _odds_cache["data"] and _odds_cache["last_fetched"]:
        elapsed = (now - _odds_cache["last_fetched"]).total_seconds()
        if elapsed < 86400: # 24 hours
            print(f"Using cached NBA odds (fetched {int(elapsed/60)}m ago, from disk).")
            return _odds_cache["data"]

    print("Fetching fresh odds from The Odds API (spreads + totals)...")
    url = f"https://api.the-odds-api.com/v4/sports/{SPORT}/odds"
    params = {
        "api_key": API_KEY,
        "regions": REGIONS,
        "markets": MARKETS,
        "oddsFormat": ODDS_FORMAT,
        "dateFormat": DATE_FORMAT,
    }

    try:
        import requests
        response = requests.get(url, params=params)
        response.raise_for_status()
        data = response.json()

        spreads_map = {}
        totals_map = {}

        for game in data:
            home_team = game.get('home_team')

            bookmakers = game.get('bookmakers', [])
            selected_book = None
            for b in bookmakers:
                if b['key'] == 'draftkings':
                    selected_book = b
                    break
            if not selected_book and bookmakers:
                selected_book = bookmakers[0]

            if selected_book:
                for market in selected_book.get('markets', []):
                    # SPREADS
                    if market['key'] == 'spreads':
                        for outcome in market['outcomes']:
                            team_name = outcome['name']
                            spread = outcome['point']
                            spreads_map[team_name] = spread

                    # TOTALS
                    if market['key'] == 'totals':
                        for outcome in market['outcomes']:
                            if outcome['name'] == 'Over':
                                total_line = outcome['point']
                                # Store by home team for easy lookup
                                if home_team:
                                    totals_map[home_team] = total_line

        # Combined result
        result = {
            "spreads": spreads_map,
            "totals": totals_map
        }

        # Update Cache
        _odds_cache["data"] = result
        _odds_cache["last_fetched"] = now
        _save_nba_odds_cache()  # Persist to disk
        print(f"Cached {len(spreads_map)} spreads, {len(totals_map)} totals.")
        return result

    except Exception as e:
        print(f"Error fetching odds: {e}")
        # Return cached data if available even if expired, else empty structure
        return _odds_cache["data"] or {"spreads": {}, "totals": {}}


_football_odds_cache = {}

def _load_football_odds_cache():
    """Load football odds cache from disk on startup."""
    global _football_odds_cache
    if os.path.exists(FOOTBALL_ODDS_CACHE_FILE):
        try:
            with open(FOOTBALL_ODDS_CACHE_FILE, 'r') as f:
                disk_cache = json.load(f)
            # Convert timestamp strings back to datetime
            for league_key, cache_data in disk_cache.items():
                if cache_data.get("last_fetched"):
                    cache_data["last_fetched"] = datetime.fromisoformat(cache_data["last_fetched"])
                _football_odds_cache[league_key] = cache_data
            print(f"✓ Loaded football odds cache from disk ({len(_football_odds_cache)} leagues)")
        except Exception as e:
            print(f"Warning: Could not load odds cache from disk: {e}")
            _football_odds_cache = {}

def _save_football_odds_cache():
    """Save football odds cache to disk."""
    try:
        # Convert datetime to ISO string for JSON serialization
        serializable_cache = {}
        for league_key, cache_data in _football_odds_cache.items():
            serializable_cache[league_key] = {
                "data": cache_data.get("data"),
                "last_fetched": cache_data["last_fetched"].isoformat() if cache_data.get("last_fetched") else None
            }
        with open(FOOTBALL_ODDS_CACHE_FILE, 'w') as f:
            json.dump(serializable_cache, f)
    except Exception as e:
        print(f"Warning: Could not save odds cache to disk: {e}")

# Load cache from disk on module import
_load_football_odds_cache()

def fetch_football_odds(league_key="soccer_epl"):
    """
    Fetches Football odds (H2H and Totals).
    Caches results for 90 mins. Persists to disk to survive server restarts.
    """
    global _football_odds_cache

    API_KEY = os.environ.get("ODDS_API_KEY", "")
    if not API_KEY:
        print(f"Warning: ODDS_API_KEY not set; football odds disabled for {league_key}.")
        return league_cache["data"] or {}
    SPORT = league_key # e.g. 'soccer_epl'
    REGIONS = "uk,us,eu" # Need multiple regions for spreads data availability
    MARKETS = "h2h,totals,spreads,btts" # Match Winner, Over/Under, Asian Handicap, Both Teams To Score
    ODDS_FORMAT = "decimal"

    now = datetime.now()

    # Initialize cache for this league if not present
    if league_key not in _football_odds_cache:
        _football_odds_cache[league_key] = {
            "data": None,
            "last_fetched": None
        }

    league_cache = _football_odds_cache[league_key]

    # Check Cache (League specific)
    if (league_cache["data"] and league_cache["last_fetched"]):
        elapsed = (now - league_cache["last_fetched"]).total_seconds()
        if elapsed < 86400: # 24 hours
            print(f"Using cached football odds for {league_key} (from disk).")
            return league_cache["data"]

    print(f"Fetching fresh football odds for {league_key}...")
    url = f"https://api.the-odds-api.com/v4/sports/{SPORT}/odds"
    params = {
        "api_key": API_KEY,
        "regions": REGIONS,
        "markets": MARKETS,
        "oddsFormat": ODDS_FORMAT,
    }

    try:
        import requests
        response = requests.get(url, params=params)
        print(f"Odds API Response: {response.status_code}")
        response.raise_for_status()
        data = response.json()
        print(f"Odds API Data Items: {len(data)}")

        odds_map = {}

        for game in data:
            # Map by Home Team Name
            home_team = game.get('home_team')

            # Find best bookmaker (e.g. Unibet, William Hill, Betfair)
            # We take the first one available in UK region
            bookmakers = game.get('bookmakers', [])
            if not bookmakers:
                continue

            game_odds = {}

            # Iterate through ALL bookmakers to fill incompatible/missing markets
            # e.g. Bookie A has H2H but no Spreads. Bookie B has Spreads.
            for bookie in bookmakers:
                # If we have all our key metrics, we can stop (optimization)
                if 'home_win' in game_odds and 'over_2_5' in game_odds and 'handicap_line' in game_odds:
                    break

                for market in bookie.get('markets', []):
                    # H2H (Match Outcome)
                    if market['key'] == 'h2h' and 'home_win' not in game_odds:
                        for outcome in market['outcomes']:
                            name = outcome['name']
                            price = outcome['price']
                            if name == home_team:
                                game_odds['home_win'] = price
                            elif name == 'Draw':
                                game_odds['draw'] = price
                            else:
                                game_odds['away_win'] = price

                    # Totals (Over/Under) -> Usually 2.5 is the main line
                    elif market['key'] == 'totals' and 'over_2_5' not in game_odds:
                        for outcome in market['outcomes']:
                            # We specifically want Over 2.5
                            if outcome.get('point') == 2.5:
                                if outcome['name'] == 'Over':
                                    game_odds['over_2_5'] = outcome['price']
                                elif outcome['name'] == 'Under':
                                    game_odds['under_2_5'] = outcome['price']

                    # BTTS (Both Teams To Score)
                    elif market['key'] == 'btts' and 'btts_yes' not in game_odds:
                        for outcome in market['outcomes']:
                            if outcome['name'] == 'Yes':
                                game_odds['btts_yes'] = outcome['price']
                            elif outcome['name'] == 'No':
                                game_odds['btts_no'] = outcome['price']

                    # Spreads (Asian Handicap)
                    elif market['key'] == 'spreads' and 'handicap_line' not in game_odds:
                        for outcome in market['outcomes']:
                            point = outcome.get('point', 0)
                            name = outcome['name']
                            price = outcome['price']
                            # Home team spread
                            if name == home_team:
                                game_odds['handicap_line'] = point  # e.g. -1.5 (home favorite)
                                game_odds['handicap_home_odds'] = price
                            else:
                                game_odds['handicap_away_odds'] = price

            if game_odds:
                # Store under multiple name variations for better matching
                odds_map[home_team] = game_odds

                # Also store under abbreviated/alternative names
                abbrev_map = {
                    'Nottingham Forest': "Nott'ham Forest",
                    'West Ham United': 'West Ham',
                    'Newcastle United': 'Newcastle Utd',
                    'Manchester United': 'Manchester Utd',
                    'Brighton and Hove Albion': 'Brighton',
                    'Wolverhampton Wanderers': 'Wolves',
                    'Tottenham Hotspur': 'Tottenham',
                    'Athletic Club': 'Athletic',
                    'Paris Saint-Germain': 'Paris S-G',
                    'Paris Saint Germain': 'Paris S-G',
                    'Borussia Dortmund': 'Dortmund',
                    'Borussia Monchengladbach': "M'gladbach",
                    'Bayer Leverkusen': 'Leverkusen',
                    'RB Leipzig': 'RB Leipzig',
                    'Eintracht Frankfurt': 'Eint Frankfurt',
                }
                if home_team in abbrev_map:
                    odds_map[abbrev_map[home_team]] = game_odds

        # Update Cache
        print(f"Mapped Odds Keys: {list(odds_map.keys())[:5]}")
        _football_odds_cache[league_key]["data"] = odds_map
        _football_odds_cache[league_key]["last_fetched"] = now
        _save_football_odds_cache()  # Persist to disk
        return odds_map

    except Exception as e:
        print(f"Error fetching football odds: {e}")
        import traceback
        traceback.print_exc()
        # Return cached data if available, else empty dict
        if league_key in _football_odds_cache:
             return _football_odds_cache[league_key]["data"] or {}
        return {}

@api_router.get("/nba/matches")
def get_nba_matches(date: str):
    """Get NBA matches for a specific date (GMT+1)"""
    try:
        from nba_api.stats.endpoints import scoreboardv2
        from nba_api.stats.static import teams

        target_date = datetime.strptime(date, "%Y-%m-%d").date()

        dates_to_fetch = [
            target_date - timedelta(days=1),
            target_date
        ]

        all_games = []

        # Load Predictor Once
        predictor = get_nba_predictor()
        stats = predictor.stats or {}

        # Fetch Odds (Cached) - Now returns {'spreads': {...}, 'totals': {...}}
        odds_data = fetch_nba_odds()
        spreads_map = odds_data.get("spreads", {})
        totals_map = odds_data.get("totals", {})

        # Static Team Map
        nba_teams = teams.get_teams()
        id_to_full_name = {t['id']: t['full_name'] for t in nba_teams}
        id_to_abbr = {t['id']: t['abbreviation'] for t in nba_teams}

        print(f"Fetching NBA schedule around {date} for GMT+1 adjustment...")

        for d in dates_to_fetch:
            d_str = d.strftime('%Y-%m-%d')
            try:
                board = scoreboardv2.ScoreboardV2(game_date=d_str)
                games = board.game_header.get_data_frame()
                if not games.empty:
                    # attach the source US date for reference
                    games['SOURCE_DATE'] = d
                    all_games.append(games)
            except Exception as e:
                print(f"Error fetching {d_str}: {e}")

        if not all_games:
             return {
                "matches": [],
                "status": "no_matches",
                "message": f"No NBA games found around {date}."
            }

        combined_games = pd.concat(all_games, ignore_index=True)

        matches = []

        for _, row in combined_games.iterrows():
            game_status_text = row.get('GAME_STATUS_TEXT', '')
            source_date = row['SOURCE_DATE']

            game_gmt_plus_1 = None
            is_match = False

            try:
                # Cleaning "7:00 pm ET"
                clean_time = str(game_status_text).replace(' ET', '').replace(' est', '').replace(' pt', '').strip()
                # Parse 12-hour time
                if 'pm' in clean_time.lower() or 'am' in clean_time.lower():
                     t_dt = datetime.strptime(clean_time, "%I:%M %p").time()
                     # Combine with source date
                     full_et = datetime.combine(source_date, t_dt)

                     # Add 6 hours for ET -> GMT+1
                     full_gmt_plus_1 = full_et + timedelta(hours=6)

                     if full_gmt_plus_1.date() == target_date:
                         is_match = True
                         game_gmt_plus_1 = full_gmt_plus_1
            except Exception as e:
                pass

            if is_match and game_gmt_plus_1:
                home_id = row['HOME_TEAM_ID']
                away_id = row['VISITOR_TEAM_ID']

                home_name = id_to_full_name.get(home_id, f"ID_{home_id}")
                away_name = id_to_full_name.get(away_id, f"ID_{away_id}")

                home_abbr = id_to_abbr.get(home_id, '')
                away_abbr = id_to_abbr.get(away_id, '')

                # Predict
                prediction_data = None

                if home_abbr in stats and away_abbr in stats:
                     h_stats = stats[home_abbr]
                     a_stats = stats[away_abbr]

                     try:
                         pred_margin = predictor.predict_spread(
                             home_team=home_abbr,
                             away_team=away_abbr
                         )

                         vegas_spread = None
                         recommendation = None

                         if home_name in spreads_map:
                             vegas_spread = spreads_map[home_name]
                         elif home_name.replace("LA ", "Los Angeles ") in spreads_map:
                             vegas_spread = spreads_map[home_name.replace("LA ", "Los Angeles ")]

                         if vegas_spread is not None:
                             recommendation = predict_handicap_outcome(pred_margin, vegas_spread)

                         vegas_totals_line = None
                         if home_name in totals_map:
                             vegas_totals_line = totals_map[home_name]
                         elif home_name.replace("LA ", "Los Angeles ") in totals_map:
                             vegas_totals_line = totals_map[home_name.replace("LA ", "Los Angeles ")]

                         totals_predictor = get_nba_totals_predictor()
                         total_res = totals_predictor.predict_total(home_abbr, away_abbr, vegas_line=vegas_totals_line)

                         proj_total = None
                         total_rec = None
                         totals_details = None
                         vegas_totals_line_val = None
                         totals_edge = None
                         if total_res:
                             proj_total = total_res.get("projected_total")
                             total_rec = total_res.get("recommendation")
                             totals_details = total_res.get("details")
                             vegas_totals_line_val = total_res.get("vegas_line")
                             totals_edge = total_res.get("diff")

                         prediction_data = {
                             "predicted_margin": pred_margin,
                             "vegas_spread": vegas_spread,
                             "recommendation": recommendation,
                             "projected_total": proj_total,
                             "total_recommendation": total_rec,
                             "vegas_totals_line": vegas_totals_line_val,
                             "totals_edge": totals_edge,
                             "totals_details": totals_details,
                             "home_stats": h_stats,
                             "away_stats": a_stats,
                             "differentials": {
                                 "pace": h_stats['AVG_PACE'] - a_stats['AVG_PACE'],
                                 "off_rtg": h_stats['AVG_OFF_RTG'] - a_stats['AVG_OFF_RTG'],
                                 "def_rtg": h_stats['AVG_DEF_RTG'] - a_stats['AVG_DEF_RTG']
                             }
                         }
                     except Exception as e:
                         print(f"Prediction error for {home_name}: {e}")

                matches.append({
                    "home_team": home_name,
                    "away_team": away_name,
                    "date": date,
                    "time": game_gmt_plus_1.strftime("%H:%M GMT+1"),
                    "prediction": prediction_data,
                    "sort_time": game_gmt_plus_1.timestamp()
                })

        matches.sort(key=lambda x: x.get('sort_time', 0))

        return {
            "matches": matches,
            "status": "ready",
            "message": f"Found {len(matches)} games for {date} (GMT+1)."
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# --------------------------------------------------------------------------- #
# World Cup endpoints (IMPLEMENTATION_PLAN(world-cup) §5 item 3)
# Rating-driven international model; independent of the club raw.db pipeline.
# --------------------------------------------------------------------------- #
_wc_engine = None
_wc_lock = threading.Lock()


def _get_wc_engine():
    """Lazy singleton engine seeded from wc_elo_ratings.json (no tournament
    state). The /predictions route layers played results on a fresh copy so a
    stateless single-fixture query never mutates the shared ratings."""
    global _wc_engine
    if _wc_engine is None:
        with _wc_lock:
            if _wc_engine is None:
                from ..models.wc_lambda_engine import WorldCupLambdaEngine
                _wc_engine = WorldCupLambdaEngine.from_ratings_file()
    return _wc_engine


@api_router.get("/worldcup/predict", dependencies=[Depends(require_scout_api_key)])
def worldcup_predict(home: str, away: str, neutral: bool = True,
                     host: str = None, knockout: bool = False):
    """Single-fixture World Cup prediction (1X2 / BTTS / O-U / Asian handicap /
    top scorelines) from current engine ratings. Neutral venue by default.
    Set `knockout=true` for a knockout tie — adds ET/penalty advance probs."""
    try:
        from ..models.wc_predict import predict_fixture
        return predict_fixture(_get_wc_engine(), home, away,
                               neutral=neutral, host=host, knockout=knockout)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@api_router.get("/worldcup/predictions", dependencies=[Depends(require_scout_api_key)])
def worldcup_predictions(date: str = None, source: str = None,
                         competition: str = "WC", year: int = 2026):
    """Predict upcoming World Cup fixtures with ratings advanced through every
    result played so far.

    Default source is **openfootball** (edition `year`) — no key needed, carries
    live results. `date` filters to one YYYY-MM-DD. Pass `source=local:<path>` or
    set FOOTBALL_DATA_API_KEY to use the football-data.org feed instead."""
    try:
        from ..models.wc_predict import (
            build_engine_with_state, build_engine_openfootball, predict_fixture,
            is_placeholder_team,
        )
        from ..fetchers.fetch_worldcup import upcoming
        if source is not None:
            engine, matches = build_engine_with_state(source=source, competition=competition)
            src_name = source
        else:
            engine, matches = build_engine_openfootball(year=year)
            src_name = f"openfootball:{year}"
        fixtures = upcoming(matches, date)
        # Drop unresolved knockout bracket slots ("2A v 2B") — not real teams yet.
        fixtures = [m for m in fixtures
                    if not is_placeholder_team(m["home"])
                    and not is_placeholder_team(m["away"])]
        played = sum(1 for m in matches if m["played"])
        return {
            "source": src_name,
            "date": date,
            "results_ingested": played,
            "count": len(fixtures),
            "matches": [
                predict_fixture(engine, m["home"], m["away"],
                                neutral=m["neutral"], host=m["host"],
                                knockout=m.get("knockout", False))
                for m in fixtures
            ],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@api_router.get("/worldcup/agent", dependencies=[Depends(require_scout_api_key)])
def worldcup_agent(home: str, away: str, neutral: bool = True, host: str = None,
                   knockout: bool = False, stage: str = "group_1",
                   low_block_home: bool = False, low_block_away: bool = False,
                   draw_proneness_home: float = 0.0, draw_proneness_away: float = 0.0,
                   high_line_home: bool = False, high_line_away: bool = False,
                   must_win_home: bool = False, must_win_away: bool = False,
                   home_needs: str = None, away_needs: str = None,
                   dead_rubber: bool = False):
    """SCOUT_AI agent payload for one World Cup fixture (Appendix B contract:
    model_pick + model_probabilities + expected_goals + markets +
    tournament_context; player_props always []). The Phase 2.5 context features
    (low_block / draw_proneness) and Phase 4 BTTS-openness inputs
    (high_line / must_win) are optional query params; omitting them reproduces
    the pure rating-driven prediction."""
    try:
        from ..models.wc_serialize import build_agent_payload
        from ..models.wc_context import build_match_context
        # Auto-derive context from the curated profiles, then let explicit query
        # flags STRENGTHEN it (flags can add low_block / raise draw_proneness;
        # they never silently weaken the data-driven base).
        ctx = build_match_context(home, away, knockout=knockout, host=host, stage=stage)
        ctx.low_block_a = ctx.low_block_a or low_block_home
        ctx.low_block_b = ctx.low_block_b or low_block_away
        ctx.draw_proneness_a = max(ctx.draw_proneness_a, draw_proneness_home)
        ctx.draw_proneness_b = max(ctx.draw_proneness_b, draw_proneness_away)
        ctx.high_line_a = ctx.high_line_a or high_line_home
        ctx.high_line_b = ctx.high_line_b or high_line_away
        ctx.must_win_a = must_win_home
        ctx.must_win_b = must_win_away
        return build_agent_payload(
            _get_wc_engine(), home, away, neutral=neutral, host=host,
            knockout=knockout, ctx=ctx, stage=stage,
            home_needs=home_needs, away_needs=away_needs, dead_rubber=dead_rubber,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


class WorldCupAgentRequest(BaseModel):
    """POST body for the agent->model interface (LAMBDA_CORRECTIONS_PLAN I.3).

    Backward-compatible: the GET /worldcup/agent route is unchanged and still
    falls back to the proxy ladder. This POST variant additionally accepts the
    agent's Pass-0 `tactical_read` (interface I.1). A confident read drives the
    MatchContext (low_block likelihood / form); a low-confidence or absent read
    degrades gracefully to the proxy ladder."""
    home: str
    away: str
    neutral: bool = True
    host: Optional[str] = None
    knockout: bool = False
    stage: str = "group_1"
    must_win_home: bool = False
    must_win_away: bool = False
    home_needs: Optional[str] = None
    away_needs: Optional[str] = None
    dead_rubber: bool = False
    tactical_read: Optional[dict] = None
    # Task O.4: SCOUT_AI sets this when its Pass-0 agent HARD-FAILED (retries
    # exhausted) and it is asking the model to price on the proxy ladder anyway.
    # The model ships the prediction but tags dampening_source.low_block as
    # FAILED_fallback_proxy and adds a LOUD input_warnings entry (degrade, not block).
    degraded: bool = False


@api_router.post("/worldcup/agent", dependencies=[Depends(require_scout_api_key)])
def worldcup_agent_post(req: WorldCupAgentRequest):
    """Agent payload for one World Cup fixture, accepting an optional Pass-0
    `tactical_read` (interface I.1/I.3). The agent DETECTS the low block / form
    from pre-match web text; the model RESPONDS — the read only re-sources the
    existing MatchContext fields, the calibrated suppression math is unchanged.

    A confident read (confidence >= medium) drives the MatchContext and therefore
    every market; a low-confidence or absent read leaves the proxy-ladder numbers
    intact. `degraded=true` (Pass-0 hard fail) ships the proxy ladder but tags it
    FAILED_fallback_proxy with a loud input_warnings entry (Task O.4)."""
    try:
        from ..models.wc_serialize import build_agent_payload
        from ..models.wc_context import build_match_context
        # Build the proxy-ladder context first (incl. must_win), WITHOUT the read —
        # build_agent_payload overlays a confident tactical_read onto it.
        ctx = build_match_context(
            req.home, req.away, knockout=req.knockout, host=req.host,
            stage=req.stage, must_win_home=req.must_win_home,
            must_win_away=req.must_win_away)
        return build_agent_payload(
            _get_wc_engine(), req.home, req.away,
            neutral=req.neutral, host=req.host, knockout=req.knockout,
            stage=req.stage, ctx=ctx, home_needs=req.home_needs,
            away_needs=req.away_needs, dead_rubber=req.dead_rubber,
            tactical_read=req.tactical_read,
            expect_tactical_read=True, degraded=req.degraded,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


app.include_router(api_router)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
