
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.linear_model import Ridge
from sklearn.ensemble import VotingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import StandardScaler
import joblib
import os

DATA_PATH = 'src/data/processed/nba/nba_data.csv'
# Get absolute path to src/models
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, 'models')
os.makedirs(MODEL_DIR, exist_ok=True)

def train_totals_model():
    print("Loading data...")
    if not os.path.exists(DATA_PATH):
        print(f"Error: {DATA_PATH} not found.")
        return

    df = pd.read_csv(DATA_PATH)
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])

    # Sort by date for proper time-series split
    df = df.sort_values('GAME_DATE')

    # -------------------------------------------------
    # 1. FEATURE SELECTION - USER'S REFINED 8-FEATURE SET
    # -------------------------------------------------
    print("Selecting features...")

    # REFINED TOTALS FEATURES (ordered by expected importance)
    feature_cols = [
        # --- THE DRIVERS (Scoring & Speed) ---
        'Combined_PTS',        # ~25-28% - Current Form (#1 Predictor, absorbs Off_Eff_Proj)
        'Pace_Proj',           # ~14-15% - Game Speed (#2 Predictor for possessions)

        # --- THE BARRIERS (Defense & Chaos) ---
        'Combined_Def_RTG',    # ~12% - Defense Strength ("Under" engine)
        'Combined_TOV',        # ~7% - Volatility/Fast Breaks

        # --- THE PHYSICS (Clock) ---
        'Combined_FT_Rate',    # ~9% - Free Throws stop clock, add points

        # --- THE CONTEXT (Risk & Fatigue) ---
        'Combined_Rest_Days',  # ~15-16% - Fatigue (absorbs B2B importance)
        'Pace_STD_Combined',   # ~9% - Predictability/Risk
        'Pace_Clash',          # ~8% - Fast vs Slow team friction
    ]
    target_col = 'Total_Points'

    # Filter NaNs
    train_df = df.dropna(subset=feature_cols + [target_col])

    # Filter out likely incomplete games (NBA totals are rarely under 140)
    train_df = train_df[train_df[target_col] > 140]

    print(f"Training set: {len(train_df)} games")
    print(f"Features ({len(feature_cols)}): {feature_cols}")

    X = train_df[feature_cols]
    y = train_df[target_col]

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    joblib.dump(scaler, os.path.join(MODEL_DIR, 'nba_totals_scaler.pkl'))

    # Time-series split (80/20)
    split_idx = int(len(X_scaled) * 0.8)
    X_train, X_test = X_scaled[:split_idx], X_scaled[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    print(f"Training set: {len(X_train)}, Test set: {len(X_test)}")

    # -------------------------------------------------
    # 2. MODEL TRAINING - VotingRegressor Ensemble
    # -------------------------------------------------
    print("Training VotingRegressor Ensemble (Ridge + XGBoost)...")

    # Define the Experts
    model_ridge = Ridge(alpha=10.0)  # The Mathematician
    model_xgb = xgb.XGBRegressor(    # The Pattern Spotter
        n_estimators=150,
        max_depth=4,
        learning_rate=0.05,
        objective='reg:squarederror',
        random_state=42,
        n_jobs=-1
    )

    # Create the Committee (Voting) - 50/50 weights
    ensemble = VotingRegressor(
        estimators=[('ridge', model_ridge), ('xgb', model_xgb)],
        weights=[0.5, 0.5]
    )

    # Train the ensemble
    ensemble.fit(X_train, y_train)

    # Save the ensemble model
    joblib.dump(ensemble, os.path.join(MODEL_DIR, 'nba_totals_ensemble.pkl'))

    # Access fitted estimators from ensemble for saving individually
    fitted_ridge = ensemble.estimators_[0]
    fitted_xgb = ensemble.estimators_[1]

    joblib.dump(fitted_ridge, os.path.join(MODEL_DIR, 'nba_totals_ridge.pkl'))
    fitted_xgb.save_model(os.path.join(MODEL_DIR, 'nba_totals_xgb.json'))

    # -------------------------------------------------
    # 3. EVALUATION
    # -------------------------------------------------
    final_pred = ensemble.predict(X_test)

    # Also get individual predictions for comparison
    pred_ridge = fitted_ridge.predict(X_test)
    pred_xgb = fitted_xgb.predict(X_test)

    mae_ridge = mean_absolute_error(y_test, pred_ridge)
    mae_xgb = mean_absolute_error(y_test, pred_xgb)
    mae_ensemble = mean_absolute_error(y_test, final_pred)

    print(f"\n--- Model Evaluation (MAE) ---")
    print(f"Ridge:    {mae_ridge:.2f} points")
    print(f"XGBoost:  {mae_xgb:.2f} points")
    print(f"Ensemble: {mae_ensemble:.2f} points")

    # Feature Importance
    print("\n--- XGBoost Feature Importance ---")
    importances = pd.DataFrame({
        'Feature': feature_cols,
        'Importance': fitted_xgb.feature_importances_
    }).sort_values(by='Importance', ascending=False)
    print(importances)

    # Test on recent samples
    print("\n--- Recent Game Predictions ---")
    last_games = train_df.tail(5)
    X_last = scaler.transform(last_games[feature_cols])

    preds = ensemble.predict(X_last)

    for i, (idx, row) in enumerate(last_games.iterrows()):
        print(f"Match: {row['HOME_TEAM']} vs {row['AWAY_TEAM']} | Actual: {row['Total_Points']:.0f} | Pred: {preds[i]:.1f} | Error: {abs(row['Total_Points']-preds[i]):.1f}")

if __name__ == "__main__":
    train_totals_model()
