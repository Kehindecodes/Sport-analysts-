import asyncio
from fastapi import FastAPI, HTTPException, APIRouter, Depends, BackgroundTasks, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
import sys
import os
# Add current directory to sys.path to allow imports if running directly
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from .inference import ShotPredictor, MatchOutcomePredictor
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
import pandas as pd
import json
from datetime import datetime, date, timedelta
from .database import engine, Base, get_db
from .models import MatchResult

# Global Status for Predictions


PREDICTION_STATUS = {
    "status": "idle", # idle, processing, ready, no_matches
    "message": ""
}

app = FastAPI(title="Football Shot Predictor API")

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins for development
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Lazy loading: Don't initialize predictors at startup
# They will be loaded on first use to reduce memory footprint
_predictor = None
_match_outcome_predictor = None
_nba_predictor = None

def get_predictor():
    """Lazy load ShotPredictor on first use"""
    global _predictor
    if _predictor is None:
        print("Lazy loading ShotPredictor...")
        _predictor = ShotPredictor()
    return _predictor

def get_match_outcome_predictor():
    """Lazy load MatchOutcomePredictor on first use"""
    global _match_outcome_predictor
    if _match_outcome_predictor is None:
        print("Lazy loading MatchOutcomePredictor...")
        _match_outcome_predictor = MatchOutcomePredictor()
    return _match_outcome_predictor

def get_nba_predictor():
    """Lazy load NBA predictor on first use"""
    global _nba_predictor
    if _nba_predictor is None:
        print("Lazy loading NBA predictor...")
        import xgboost as xgb
        import joblib
        model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "nba_spread_model.json")
        scaler_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "nba_scaler.pkl")
        stats_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "latest_nba_stats.json")

        model = xgb.XGBRegressor()
        # Suppress XGBoost warning about pickled models if needed, but best is to just load
        model.load_model(model_path)
        scaler = joblib.load(scaler_path)

        # Load stats
        latest_stats = {}
        if os.path.exists(stats_path):
            with open(stats_path, 'r') as f:
                latest_stats = json.load(f)
        else:
            print("Warning: latest_nba_stats.json not found. Predictions will require manual input.")

        _nba_predictor = {"model": model, "scaler": scaler, "stats": latest_stats}
    return _nba_predictor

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

from urllib.parse import unquote_plus

@api_router.get("/")
def read_root():
    return {"message": "Football Shot Predictor API is running"}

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

@api_router.get("/matches")
def get_matches(date: str):
    try:
        target_date = datetime.strptime(date, "%Y-%m-%d").date()

        all_matches = []
        status = "no_matches"
        message = f"No matches scheduled for {date}."

        for dir_name, league_name in LEAGUE_DIRS.items():
            schedule_path = os.path.join(base_dir, "data", "raw", dir_name, "schedule.csv")

            if not os.path.exists(schedule_path):
                continue

            try:
                league_fixtures = pd.read_csv(schedule_path)

                # Filter for the requested date
                league_fixtures['date_obj'] = pd.to_datetime(league_fixtures['date'], errors='coerce').dt.date
                day_fixtures = league_fixtures[league_fixtures['date_obj'] == target_date]

                if day_fixtures.empty:
                    continue

                # Fetch Odds for this league
                # Map directory name to Odds API key
                league_key_map = {
                    "ENG_Premier_League": "soccer_epl",
                    "ESP_La_Liga": "soccer_spain_la_liga",
                    "FRA_Ligue_1": "soccer_france_ligue_one",
                    "GER_Bundesliga": "soccer_germany_bundesliga",
                    "ITA_Serie_A": "soccer_italy_serie_a",
                    "ENG_Championship": "soccer_efl_champ"
                }

                odds_data = {}
                api_league_key = league_key_map.get(dir_name)
                if api_league_key:
                    odds_data = fetch_football_odds(api_league_key)

                # If we found matches, update status
                status = "ready"
                message = "Matches found."

                for _, row in day_fixtures.iterrows():
                    home_team = row['home_team']
                    away_team = row['away_team']

                    try:
                        # Generate predictions for all categories
                        # print(f"Predicting for {home_team} vs {away_team}...")
                        predictor = get_predictor()
                        match_outcome_predictor = get_match_outcome_predictor()

                        btts_pred = predictor.predict_btts(home_team, away_team, date, league_name)
                        # print(f"  BTTS: {btts_pred}")

                        goals_pred = predictor.predict_goals(home_team, away_team, date, league_name)
                        # print(f"  Goals: {goals_pred}")

                        corners_home = predictor.predict_corners(home_team, away_team, 1, date, league_name)
                        corners_away = predictor.predict_corners(away_team, home_team, 0, date, league_name)

                        match_outcome_pred = match_outcome_predictor.predict_match(home_team, away_team, date)
                        # print(f"  MatchOutcome: {match_outcome_pred}")

                        # Skip if any prediction failed (or handle gracefully)
                        if not all([btts_pred, goals_pred, corners_home, corners_away, match_outcome_pred]):
                            # print(f"Skipping {home_team} vs {away_team} due to missing prediction data.")
                            continue

                        # --- VALUE BET CALCULATION ---
                        value_bets = []
                        match_odds = odds_data.get(home_team) # simplistic lookup

                        # Fuzzy lookup if exact match fails
                        if not match_odds:
                            import difflib
                            matches = difflib.get_close_matches(home_team, odds_data.keys(), n=1, cutoff=0.6)
                            if matches:
                                # print(f"Fuzzy matched {home_team} -> {matches[0]}")
                                match_odds = odds_data[matches[0]]

                        if match_odds:
                            # print(f"Odds found for {home_team}: {match_odds}")
                            # 1. Match Winner Value
                            # Home
                            home_prob = match_outcome_pred['home_win']
                            home_odd = match_odds.get('home_win')
                            if home_odd:
                                implied_prob = 1 / home_odd
                                edge = home_prob - implied_prob
                                # print(f"  {home_team} Win: Model={home_prob:.2f}, Odd={home_odd}, Implied={implied_prob:.2f}, Edge={edge:.2f}")
                                if edge > 0.05: # 5% edge threshold
                                    value_bets.append({
                                        "market": "Match Winner",
                                        "selection": home_team,
                                        "odds": home_odd,
                                        "edge": round(edge * 100, 1),
                                        "model_prob": round(home_prob * 100, 1)
                                    })

                            # Away
                            away_prob = match_outcome_pred['away_win']
                            away_odd = match_odds.get('away_win')
                            if away_odd:
                                implied_prob = 1 / away_odd
                                edge = away_prob - implied_prob
                                # print(f"  {away_team} Win: Model={away_prob:.2f}, Odd={away_odd}, Implied={implied_prob:.2f}, Edge={edge:.2f}")
                                if edge > 0.05:
                                    value_bets.append({
                                        "market": "Match Winner",
                                        "selection": away_team,
                                        "odds": away_odd,
                                        "edge": round(edge * 100, 1),
                                        "model_prob": round(away_prob * 100, 1)
                                    })

                            # Draw
                            draw_prob = match_outcome_pred['draw']
                            draw_odd = match_odds.get('draw')
                            if draw_odd:
                                implied_prob = 1 / draw_odd
                                edge = draw_prob - implied_prob
                                if edge > 0.05:
                                     value_bets.append({
                                        "market": "Match Winner",
                                        "selection": "Draw",
                                        "odds": draw_odd,
                                        "edge": round(edge * 100, 1),
                                        "model_prob": round(draw_prob * 100, 1)
                                    })

                            # 2. Goals (Over 2.5) Value
                            # Model prob for Over 2.5
                            if goals_pred:
                                prob_over_25 = goals_pred.get('prob_over_2_5', 0)
                                over_odd = match_odds.get('over_2_5')
                                if over_odd:
                                    implied_prob = 1 / over_odd
                                    edge = prob_over_25 - implied_prob
                                    if edge > 0.05:
                                         value_bets.append({
                                            "market": "Goals",
                                            "selection": "Over 2.5 Goals",
                                            "odds": over_odd,
                                            "edge": round(edge * 100, 1),
                                            "model_prob": round(prob_over_25 * 100, 1)
                                        })

                        predictions = {
                            "match_outcome": {
                                "home_win": match_outcome_pred['home_win'],
                                "draw": match_outcome_pred['draw'],
                                "away_win": match_outcome_pred['away_win'],
                                "odds": match_odds, # Pass raw odds to frontend too
                                "value_bets": value_bets
                            },
                            "btts": {
                                "home_team": home_team,
                                "away_team": away_team,
                                "btts_prob": btts_pred['btts_prob'],
                                "btts_yes": bool(btts_pred['btts_yes'])
                            },
                            "goals": {
                                "predicted_goals": goals_pred['predicted_goals'],
                                "prob_over_2_5": goals_pred['prob_over_2_5'],
                                "prob_over_3_5": goals_pred['prob_over_3_5'],
                                "lower_bound": goals_pred['lower_bound'],
                                "upper_bound": goals_pred['upper_bound']
                            },
                            "corners_home": {
                                "predicted_corners": corners_home['predicted_corners'],
                                "prob_over_5_5": corners_home['prob_over_5_5'],
                                "prob_over_8_5": corners_home['prob_over_8_5'],
                                "prob_over_9_5": corners_home['prob_over_9_5'],
                                "prob_over_10_5": corners_home['prob_over_10_5'],
                                "lower_bound": corners_home['lower_bound'],
                                "upper_bound": corners_home['upper_bound']
                            },
                            "corners_away": {
                                "predicted_corners": corners_away['predicted_corners'],
                                "prob_over_5_5": corners_away['prob_over_5_5'],
                                "prob_over_8_5": corners_away['prob_over_8_5'],
                                "prob_over_9_5": corners_away['prob_over_9_5'],
                                "prob_over_10_5": corners_away['prob_over_10_5'],
                                "lower_bound": corners_away['lower_bound'],
                                "upper_bound": corners_away['upper_bound']
                            }
                        }

                        all_matches.append({
                            "home_team": home_team,
                            "away_team": away_team,
                            "league": league_name,
                            "home_score": None,
                            "away_score": None,
                            "predictions": predictions
                        })

                    except Exception as e:
                        print(f"Error generating prediction for {home_team} vs {away_team} ({league_name}): {e}")
                        continue

            except Exception as e:
                print(f"Error processing schedule for {league_name}: {e}")
                continue

        return {"matches": all_matches, "status": status, "source": "generated", "message": message}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@api_router.post("/update-results")
def update_results(date: str, db: Session = Depends(get_db)):
    try:
        target_date = datetime.strptime(date, "%Y-%m-%d").date()

        # This is a placeholder for fetching actual results from an external API
        # For now, we will just simulate updating scores if they are missin
        # In a real scenario, you would fetch from an API like Football-Data.org or API-Football

        matches = db.query(MatchResult).filter(MatchResult.date == target_date).all()

        updated_count = 0
        for match in matches:
            # Simulate fetching result (replace with actual API call)
            # For demonstration, we'll check if we have data in schedule.csv that might have been updated
            # But since schedule.csv is static in this context, we'll just leave it as a placeholder
            # or potentially implement a manual update payload if needed.

            # For now, let's just say we successfully "checked"
            pass

        return {"message": f"Checked {len(matches)} matches for updates", "updated": updated_count}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# NBA Endpoints
@api_router.post("/nba/predict", response_model=NBASpreadPredictionResponse)
def predict_nba_spread(request: NBAMatchRequest):
    """Predict NBA point spread"""
    try:
        predictor = get_nba_predictor()

        # Calculate differentials
        pace_diff = request.home_pace - request.away_pace
        off_rtg_diff = request.home_off_rtg - request.away_off_rtg
        def_rtg_diff = request.home_def_rtg - request.away_def_rtg
        turnover_diff = request.home_tov - request.away_tov
        rebound_diff = request.home_reb - request.away_reb
        rest_diff = request.home_rest - request.away_rest
        home_bias = 1
        net_rtg_diff = off_rtg_diff - def_rtg_diff

        # Create feature vector
        features = [[pace_diff, off_rtg_diff, def_rtg_diff, turnover_diff,
                    rebound_diff, rest_diff, home_bias, net_rtg_diff]]

        # Scale and predict
        features_scaled = predictor["scaler"].transform(features)
        predicted_margin = float(predictor["model"].predict(features_scaled)[0])

        # Calculate edge if vegas spread provided (for future use)
        edge = None
        recommendation = None

        return NBASpreadPredictionResponse(
            home_team=request.home_team,
            away_team=request.away_team,
            predicted_margin=predicted_margin,
            vegas_spread=None,
            edge=edge,
            recommendation=recommendation
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def predict_handicap_outcome(predicted_margin, vegas_spread):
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
            return f"👉 PREDICTION: Home Team {vegas_spread} (Likely to Cover)"
        else:
            return f"👉 PREDICTION: Away Team +{hurdle} (Home wins, but not by enough)"

    # 3. Logic for AWAY FAVORITE (Spread is Positive, e.g., +4.5 means Home gets points)
    # Note: Usually spreads are listed relative to home.
    # If spread is +4.5, Home is Underdog. Away is favored by -4.5.
    elif vegas_spread > 0:
        # If model thinks Home loses by LESS than 4.5 (e.g. -2) or wins (+), Home covers.
        if predicted_margin > -hurdle:
            return f"👉 PREDICTION: Home Team +{hurdle} (Likely to Cover)"
        else:
            return f"👉 PREDICTION: Away Team -{hurdle} (Likely to Win Big)"

    return "No clear prediction (Push likely)"


# -------------------------------------------------------------------
# ODDS API INTEGRATION
# -------------------------------------------------------------------

_odds_cache = {
    "data": None,
    "last_fetched": None
}

def fetch_nba_odds():
    """
    Fetches NBA odds from The Odds API.
    Caches results to respect the 500 requests/month limit.
    Strategy: Cache for 90 minutes (~16 req/day * 30 days = ~480 reqs).
    """
    global _odds_cache

    API_KEY = "f5a68831242bdbd0ff8455c73ca7cf06"
    SPORT = "basketball_nba"
    REGIONS = "us" # us | uk | eu | au
    MARKETS = "spreads" # h2h | spreads | totals
    ODDS_FORMAT = "decimal"
    DATE_FORMAT = "iso"

    # Check Cache
    now = datetime.now()
    if _odds_cache["data"] and _odds_cache["last_fetched"]:
        elapsed = (now - _odds_cache["last_fetched"]).total_seconds()
        if elapsed < 5400: # 90 minutes
            print(f"Using cached odds (fetched {int(elapsed/60)}m ago).")
            return _odds_cache["data"]

    print("Fetching fresh odds from The Odds API...")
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

        # Process Data into a Lookup Map: { "HomeTeam vs AwayTeam": spread }
        # or better: { "HomeTeam": spread } (Assuming spread is always relative to home?)
        # Actually, Odds API returns 'outcomes' with 'name' and 'point'.
        # point is the spread. e.g. "Celtics" point: -5.5.

        odds_map = {}

        for game in data:
            # We need to map Odd API Names to our Teams.
            # Ideally we match by names.
            # Create a simplified map: { "Celtics": -5.5, "Lakers": +5.5 }

            # Find the best bookmaker (e.g. DraftKings, FanDuel, or just the first)
            # Let's take 'draftkings' or fallback to the first one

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
                    if market['key'] == 'spreads':
                        for outcome in market['outcomes']:
                            team_name = outcome['name']
                            spread = outcome['point']
                            # Store in map
                            odds_map[team_name] = spread

        # Update Cache
        _odds_cache["data"] = odds_map
        _odds_cache["last_fetched"] = now
        print(f"Cached {len(odds_map)} odds lines.")
        return odds_map

    except Exception as e:
        print(f"Error fetching odds: {e}")
        # Return cached data if available even if expired, else empty
        return _odds_cache["data"] or {}


_football_odds_cache = {}

def fetch_football_odds(league_key="soccer_epl"):
    """
    Fetches Football odds (H2H and Totals).
    Caches results for 90 mins.
    """
    global _football_odds_cache

    API_KEY = "f5a68831242bdbd0ff8455c73ca7cf06"
    SPORT = league_key # e.g. 'soccer_epl'
    REGIONS = "uk"
    MARKETS = "h2h,totals" # Match Winner & Over/Under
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
        if elapsed < 5400: # 90 mins
            print(f"Using cached football odds for {league_key}.")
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

            bookie = bookmakers[0] # Take first available

            game_odds = {}

            for market in bookie.get('markets', []):
                # H2H (Match Outcome)
                if market['key'] == 'h2h':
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
                elif market['key'] == 'totals':
                    for outcome in market['outcomes']:
                        # We specifically want Over 2.5
                        if outcome.get('point') == 2.5:
                            if outcome['name'] == 'Over':
                                game_odds['over_2_5'] = outcome['price']
                            elif outcome['name'] == 'Under':
                                game_odds['under_2_5'] = outcome['price']

            if game_odds:
                odds_map[home_team] = game_odds

        # Update Cache
        print(f"Mapped Odds Keys: {list(odds_map.keys())[:5]}")
        _football_odds_cache[league_key]["data"] = odds_map
        _football_odds_cache[league_key]["last_fetched"] = now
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

        # GMT+1 Strategy:
        # A user selecting "Monday" (GMT+1) might be looking for:
        # - Sunday Night US games (e.g. 7pm ET Sun = 1am Mon GMT+1)
        # - Monday Afternoon US games (e.g. 1pm ET Mon = 7pm Mon GMT+1)
        # They do NOT want:
        # - Sunday Afternoon US games (e.g. 1pm ET Sun = 7pm Sun GMT+1 -> Sunday)
        # - Monday Night US games (e.g. 7pm ET Mon = 1am Tue GMT+1 -> Tuesday)
        #
        # So we fetch:
        # 1. Target Date (US)
        # 2. Previous Date (US)

        dates_to_fetch = [
            target_date - timedelta(days=1),
            target_date
        ]

        all_games = []


        # Load Predictor Once
        predictor = get_nba_predictor()
        stats = predictor.get("stats", {})

        # Fetch Odds (Cached)
        odds_map = fetch_nba_odds()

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
                else:
                    # Logic for "Final" games if needed, for now skip if time not parseable for strict date filtering
                    pass

            except Exception as e:
                # print(f"Time parse error: {e}")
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

                     pace_diff = h_stats['AVG_PACE'] - a_stats['AVG_PACE']
                     off_rtg_diff = h_stats['AVG_OFF_RTG'] - a_stats['AVG_OFF_RTG']
                     def_rtg_diff = h_stats['AVG_DEF_RTG'] - a_stats['AVG_DEF_RTG']
                     turnover_diff = h_stats['AVG_TOV'] - a_stats['AVG_TOV']
                     rebound_diff = h_stats['AVG_REB'] - a_stats['AVG_REB']

                     h_last = datetime.strptime(h_stats.get('LAST_GAME_DATE', '2000-01-01'), '%Y-%m-%d').date()
                     a_last = datetime.strptime(a_stats.get('LAST_GAME_DATE', '2000-01-01'), '%Y-%m-%d').date()

                     h_rest = (target_date - h_last).days
                     a_rest = (target_date - a_last).days
                     h_rest = min(h_rest, 7)
                     a_rest = min(a_rest, 7)
                     rest_diff = h_rest - a_rest

                     features = [[pace_diff, off_rtg_diff, def_rtg_diff, turnover_diff,
                                rebound_diff, rest_diff, 1, off_rtg_diff - def_rtg_diff]]

                     features_scaled = predictor["scaler"].transform(features)
                     pred_margin = float(predictor["model"].predict(features_scaled)[0])

                     # ODDS & RECOMMENDATION
                     vegas_spread = None
                     recommendation = None

                     # Look up Home Team spread
                     # Odds API names match nba_api full_names usually?
                     # Try exact match first
                     if home_name in odds_map:
                         vegas_spread = odds_map[home_name]
                     elif home_name.replace("LA ", "Los Angeles ") in odds_map: # Handle common edge case
                         vegas_spread = odds_map[home_name.replace("LA ", "Los Angeles ")]

                     if vegas_spread is not None:
                         recommendation = predict_handicap_outcome(pred_margin, vegas_spread)

                     prediction_data = {
                         "predicted_margin": pred_margin,
                         "vegas_spread": vegas_spread,
                         "recommendation": recommendation,
                         "home_stats": h_stats,
                         "away_stats": a_stats,
                         "differentials": {
                             "pace": pace_diff,
                             "off_rtg": off_rtg_diff,
                             "def_rtg": def_rtg_diff
                         }
                     }

                matches.append({
                    "home_team": home_name,
                    "away_team": away_name,
                    "date": date,
                    "time": game_gmt_plus_1.strftime("%H:%M GMT+1"), # Display time
                    "prediction": prediction_data,
                    "sort_time": game_gmt_plus_1.timestamp()
                })

        # Sort by time
        matches.sort(key=lambda x: x.get('sort_time', 0))

        return {
            "matches": matches,
            "status": "ready",
            "message": f"Found {len(matches)} games for {date} (GMT+1)."
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

app.include_router(api_router)

# Serve Static Files (Frontend)
# Check if static directory exists (for local dev vs docker)
static_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "static")
if not os.path.exists(static_dir):
    # Fallback for Docker where we copy to /app/static
    static_dir = "/app/static"

if os.path.exists(static_dir):
    app.mount("/assets", StaticFiles(directory=os.path.join(static_dir, "assets")), name="assets")

    @app.get("/{full_path:path}")
    async def serve_spa(full_path: str):
        # Check if file exists in static root (e.g. vite.svg)
        file_path = os.path.join(static_dir, full_path)
        if os.path.isfile(file_path):
            return FileResponse(file_path)
        # Otherwise serve index.html
        return FileResponse(os.path.join(static_dir, "index.html"))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
