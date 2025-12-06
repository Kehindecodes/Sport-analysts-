import asyncio
from fastapi import FastAPI, HTTPException, APIRouter, Depends, BackgroundTasks, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
import sys
import os
# Add current directory to sys.path to allow imports if running directly
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from inference import ShotPredictor, MatchOutcomePredictor
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
import pandas as pd
import json
from datetime import datetime, date
from database import engine, Base, get_db
from models import MatchResult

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

                # If we found matches, update status
                status = "ready"
                message = "Matches found."

                for _, row in day_fixtures.iterrows():
                    home_team = row['home_team']
                    away_team = row['away_team']

                    try:
                        # Generate predictions for all categories
                        predictor = get_predictor()
                        match_outcome_predictor = get_match_outcome_predictor()
                        btts_pred = predictor.predict_btts(home_team, away_team, date, league_name)
                        goals_pred = predictor.predict_goals(home_team, away_team, date, league_name)
                        corners_home = predictor.predict_corners(home_team, away_team, 1, date, league_name)
                        corners_away = predictor.predict_corners(away_team, home_team, 0, date, league_name)
                        match_outcome_pred = match_outcome_predictor.predict_match(home_team, away_team, date)

                        # Skip if any prediction failed (or handle gracefully)
                        if not all([btts_pred, goals_pred, corners_home, corners_away, match_outcome_pred]):
                            print(f"Skipping {home_team} vs {away_team} due to missing prediction data.")
                            continue

                        predictions = {
                            "match_outcome": {
                                "home_win": match_outcome_pred['home_win'],
                                "draw": match_outcome_pred['draw'],
                                "away_win": match_outcome_pred['away_win']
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
