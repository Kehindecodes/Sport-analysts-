
import os
import sys
import json
import traceback

# Mimic the environment
base_dir = "/Users/0xkehinde/kehinde-workspace/football-analysts"
sys.path.append(os.path.join(base_dir, "src"))

print("Testing get_nba_predictor...")
try:
    # Mimic get_nba_predictor logic
    import xgboost as xgb
    import joblib

    model_path = os.path.join(base_dir, "models", "nba_spread_model.json")
    scaler_path = os.path.join(base_dir, "models", "nba_scaler.pkl")
    stats_path = os.path.join(base_dir, "data", "latest_nba_stats.json")

    print(f"Loading model from {model_path}")
    model = xgb.XGBRegressor()
    model.load_model(model_path)
    print("Model loaded.")

    print(f"Loading scaler from {scaler_path}")
    scaler = joblib.load(scaler_path)
    print("Scaler loaded.")

    print(f"Loading stats from {stats_path}")
    if os.path.exists(stats_path):
        with open(stats_path, 'r') as f:
            latest_stats = json.load(f)
        print(f"Stats loaded: {len(latest_stats)} teams.")
    else:
        print("Stats file not found.")

except Exception:
    traceback.print_exc()

print("\nTesting nba_api scoreboardv2...")
try:
    from nba_api.stats.endpoints import scoreboardv2
    # Use a known date
    board = scoreboardv2.ScoreboardV2(game_date="2025-12-07")
    print("Scoreboard fetched.")
    games = board.game_header.get_data_frame()
    print(f"Games found: {len(games) if not games.empty else 0}")
except Exception:
    traceback.print_exc()
