
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import StandardScaler
import joblib
import sys
import os

# Add src to path to import from fetchers
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from fetchers.nba_fetcher import game_df_to_team_stats

DATA_PATH = 'data/processed/nba/nba_data.csv'
MODEL_DIR = 'models/'

def train_totals_model():
    print("Loading data...")
    if not os.path.exists(DATA_PATH):
        print(f"Error: {DATA_PATH} not found.")
        return

    df = pd.read_csv(DATA_PATH)
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])

    # -------------------------------------------------
    # 1. FEATURE ENGINEERING
    # -------------------------------------------------
    print("Engineering features...")

    # Needs: Pace_Proj, Off_Eff_Proj, Fatigue_Index, Recent_Combined_Score

    # A. Recent Form (Rolling 5 Game Points)
    # We need to reconstruct team-level stats to calculate rolling average of raw POINTS
    # The existing dataset has rolling stats for ratings, but maybe not raw PTS?
    # It has AVG_OFF_RTG. Let's calculate Rolling PTS specifically as requested.

    # Re-stack to team level
    # We need columns: GAME_DATE, TEAM, PTS (HOME_PTS or AWAY_PTS)
    home_pts = df[['GAME_ID', 'GAME_DATE', 'HOME_TEAM', 'HOME_PTS']].rename(columns={'HOME_TEAM': 'TEAM', 'HOME_PTS': 'PTS'})
    away_pts = df[['GAME_ID', 'GAME_DATE', 'AWAY_TEAM', 'AWAY_PTS']].rename(columns={'AWAY_TEAM': 'TEAM', 'AWAY_PTS': 'PTS'})

    team_stack = pd.concat([home_pts, away_pts]).sort_values(['TEAM', 'GAME_DATE'])

    # Calculate Rolling 5 PTS (shifted)
    team_stack['Recent_PTS'] = team_stack.groupby('TEAM')['PTS'].transform(
        lambda x: x.shift(1).rolling(window=5, min_periods=1).mean()
    )

    # Merge back
    df = df.merge(team_stack[['GAME_ID', 'TEAM', 'Recent_PTS']],
                  left_on=['GAME_ID', 'HOME_TEAM'], right_on=['GAME_ID', 'TEAM'],
                  suffixes=('', '_Home'))
    df = df.rename(columns={'Recent_PTS': 'Home_Recent_PTS'})
    df = df.drop(columns=['TEAM']) # Drop extra join col

    df = df.merge(team_stack[['GAME_ID', 'TEAM', 'Recent_PTS']],
                  left_on=['GAME_ID', 'AWAY_TEAM'], right_on=['GAME_ID', 'TEAM'],
                  suffixes=('', '_Away'))
    df = df.rename(columns={'Recent_PTS': 'Away_Recent_PTS'})
    df = df.drop(columns=['TEAM'])

    # 1. Pace_Proj (Avg of Season Avgs)
    df['Pace_Proj'] = (df['HOME_AVG_PACE'] + df['AWAY_AVG_PACE']) / 2

    # 2. Off_Eff_Proj (Sum of Season Avgs)
    # Note: Using OFF_RTG. Off Rtg ~ Points per 100 poss.
    df['Off_Eff_Proj'] = df['HOME_AVG_OFF_RTG'] + df['AWAY_AVG_OFF_RTG']

    # 3. Fatigue_Index
    # Map Rest Days: 0 -> 2 (High), 1 -> 1 (Med), 2+ -> 0 (Low)
    def calculate_fatigue(rest_days):
        if pd.isna(rest_days): return 0
        if rest_days == 0: return 2
        if rest_days == 1: return 1
        return 0

    df['Home_Fatigue'] = df['HOME_REST'].apply(calculate_fatigue)
    df['Away_Fatigue'] = df['AWAY_REST'].apply(calculate_fatigue)
    df['Fatigue_Index'] = df['Home_Fatigue'] + df['Away_Fatigue']

    # 4. Recent_Combined_Score (Feature 10)
    df['Recent_Combined_Score'] = df['Home_Recent_PTS'] + df['Away_Recent_PTS']

    # Target
    df['Total_Points'] = df['HOME_PTS'] + df['AWAY_PTS']

    # Filter columns
    feature_cols = ['Pace_Proj', 'Off_Eff_Proj', 'Fatigue_Index', 'Recent_Combined_Score']
    target_col = 'Total_Points'

    # Drop NaNs (first few games of season / rolling window)
    train_df = df.dropna(subset=feature_cols + [target_col])

    print(f"Training set: {len(train_df)} games")

    X = train_df[feature_cols]
    y = train_df[target_col]

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    joblib.dump(scaler, os.path.join(MODEL_DIR, 'nba_totals_scaler.pkl'))

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, shuffle=False) # Time series split better? Random for now as per script.

    # -------------------------------------------------
    # 2. MODEL TRAINING
    # -------------------------------------------------
    print("Training Ridge Model...")
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train, y_train)
    joblib.dump(ridge, os.path.join(MODEL_DIR, 'nba_totals_ridge.pkl'))

    print("Training XGBoost Model...")
    xgb_model = xgb.XGBRegressor(
        n_estimators=150,
        max_depth=4,
        learning_rate=0.05,
        objective='reg:squarederror',
        random_state=42,
        n_jobs=-1
    )
    xgb_model.fit(X_train, y_train)
    xgb_model.save_model(os.path.join(MODEL_DIR, 'nba_totals_xgb.json'))

    # -------------------------------------------------
    # 3. EVALUATION
    # -------------------------------------------------
    pred_ridge = ridge.predict(X_test)
    pred_xgb = xgb_model.predict(X_test)
    final_pred = (pred_ridge + pred_xgb) / 2

    mae = mean_absolute_error(y_test, final_pred)
    print(f"\nModel Evaluation (MAE): {mae:.2f} points")

    # Feature Importance
    print("\n--- XGBoost Feature Importance ---")
    importances = pd.DataFrame({
        'Feature': feature_cols,
        'Importance': xgb_model.feature_importances_
    }).sort_values(by='Importance', ascending=False)
    print(importances)

    # Test on recent samples
    print("\n--- Recent Game Predictions ---")
    last_games = train_df.tail(5)
    X_last = scaler.transform(last_games[feature_cols])

    p_ridge = ridge.predict(X_last)
    p_xgb = xgb_model.predict(X_last)
    preds = (p_ridge + p_xgb) / 2

    for i, (idx, row) in enumerate(last_games.iterrows()):
        print(f"Match: {row['HOME_TEAM']} vs {row['AWAY_TEAM']} | Actual: {row['Total_Points']} | Pred: {preds[i]:.1f} | Error: {abs(row['Total_Points']-preds[i]):.1f}")

if __name__ == "__main__":
    train_totals_model()
