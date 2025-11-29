from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import sys
import os

# Add current directory to sys.path to allow imports if running directly
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from inference import ShotPredictor
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="Football Shot Predictor API")

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins for development
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize predictor
# We initialize it once at startup
predictor = ShotPredictor()

class PredictionRequest(BaseModel):
    player: str
    team: str
    opponent: str
    date: str
    date: str
    is_home: int = 1 # Default to 1 (Home) if not provided

class PredictionResponse(BaseModel):
    player: str
    predicted_shots: float

@app.get("/")
def read_root():
    return {"message": "Football Shot Predictor API is running"}

@app.post("/predict", response_model=PredictionResponse)
def predict_shots(request: PredictionRequest):
    try:
        # Call the predictor
        # Note: predictor.predict returns None if data is missing, we should handle that
        prediction = predictor.predict(
            player_name=request.player,
            team_name=request.team,
            opponent_name=request.opponent,
            date_str=request.date,
            is_home=request.is_home
        )


        if prediction is None:
            raise HTTPException(status_code=404, detail="Could not make prediction. Player or Team data might be missing for the specified date.")

        return PredictionResponse(
            player=request.player,
            predicted_shots=prediction
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/teams")
def get_teams():
    try:
        # Get teams for the current season (25/26)
        teams = predictor.get_teams(season="2526")
        return {"teams": teams}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
