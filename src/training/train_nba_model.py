import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib
import json

# -------------------------------------------------
# 1. LOAD DATA
# -------------------------------------------------
# Setup absolute paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, 'models')
os.makedirs(MODEL_DIR, exist_ok=True)
DATA_PATH = os.path.join(BASE_DIR, 'data', 'processed', 'nba', 'nba_data.csv')

try:
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df)} games from {DATA_PATH}")
except FileNotFoundError:
    print(f"Error: {DATA_PATH} not found. Please run src/nba_fetcher.py first.")
    exit(1)

# -------------------------------------------------
# 2. PREPROCESSING & SPLIT
# -------------------------------------------------
# USER'S REFINED 10-FEATURE SET FOR SPREAD MODEL
# Note: ATS_Streak_Diff requires historical Vegas data - using Win_Streak_Diff as proxy

# Create 'Net_Rtg_Diff' derived from Off and Def (interaction feature)
df['Net_Rtg_Diff'] = df['Off_Rtg_Diff'] - df['Def_Rtg_Diff']

# NEW: Create 3P_Dependency feature (3PA / FGA) for both teams
# This measures how reliant each team is on 3-point shooting
if 'HOME_FG3A' in df.columns and 'HOME_FGA' in df.columns:
    df['HOME_3P_DEP'] = df['HOME_FG3A'] / df['HOME_FGA'].clip(lower=1)
    df['AWAY_3P_DEP'] = df['AWAY_FG3A'] / df['AWAY_FGA'].clip(lower=1)
    df['3P_Dep_Diff'] = df['HOME_3P_DEP'] - df['AWAY_3P_DEP']
    has_3p_dep = True
    print("Added 3P_Dependency feature: 3P_Dep_Diff")
else:
    # Fall back - calculate from rolling averages if available
    df['3P_Dep_Diff'] = 0  # Will be recalculated after data refetch
    has_3p_dep = False
    print("Warning: FG3A not available. 3P_Dependency set to 0. Re-fetch data to include.")

# REFINED SPREAD FEATURES (ordered by expected importance)
training_features = [
    'Net_Rtg_Diff',          # ~25-30% - Best single measure of team strength (pace-adjusted)
    'EFG_Diff',              # ~15-20% - Shooting efficiency is #1 factor in basketball wins
    'ATS_Streak_Diff',       # ~10% - Synthetic ATS (Performance vs Expectation)
    'Rest_Diff',             # ~8% - Fatigue is biggest "hidden" factor in NBA spreads
    'Turnover_Diff',         # ~8% - Ball security. High turnovers kill spread covers.
    'OREB_Diff',             # ~6% - Second-chance points. Critical for close spreads.
    'FT_Rate_Diff',          # ~6% - Free throws stop the clock and add efficient points
    'Off_RTG_STD_Combined',  # ~5% - Volatility tells model team is unpredictable
    'B2B_Combined',          # ~5% - Extreme fatigue flag (3rd game in 4 nights)
    'Pace_Diff',             # ~4% - Fast vs slow clash. Helps predict game flow.
    '3P_Dep_Diff',           # NEW: 3-point dependency difference
]

# Filter out any NaNs just in case
df_clean = df.dropna(subset=training_features + ['Home_Margin'])

X = df_clean[training_features]
y = df_clean['Home_Margin']

print(f"Training on {len(X)} samples with {len(training_features)} features.")
print(f"Features: {training_features}")

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Save scaler for inference later
joblib.dump(scaler, os.path.join(MODEL_DIR, 'nba_scaler.pkl'))

# Use time-series split (not random) for proper validation
# Sort by date first
df_clean = df_clean.sort_values('GAME_DATE')
X = df_clean[training_features]
y = df_clean['Home_Margin']
X_scaled = scaler.fit_transform(X)

# 80/20 split ordered by time
split_idx = int(len(X_scaled) * 0.8)
X_train, X_test = X_scaled[:split_idx], X_scaled[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

print(f"Training set: {len(X_train)}, Test set: {len(X_test)}")

# -------------------------------------------------
# 3. MODEL TRAINING (Optimized Params)
# -------------------------------------------------
# Using specific objectives for regression
# We stick to the user's params as a starting point
xgb_reg = xgb.XGBRegressor(
    objective='reg:squarederror',
    n_estimators=100,
    learning_rate=0.05,
    max_depth=4,
    random_state=42,
    n_jobs=-1
)

xgb_reg.fit(X_train, y_train)

# Save model
xgb_reg.save_model(os.path.join(MODEL_DIR, 'nba_spread_model.json'))
print(f"Model saved to {os.path.join(MODEL_DIR, 'nba_spread_model.json')}")

# -------------------------------------------------
# 4. EVALUATION
# -------------------------------------------------
preds = xgb_reg.predict(X_test)
mae = mean_absolute_error(y_test, preds)
mse = mean_squared_error(y_test, preds)
rmse = np.sqrt(mse)

print(f"\nModel Evaluation:")
print(f"MAE: {mae:.2f} points")
print(f"RMSE: {rmse:.2f} points")

# Feature Importance
print("\nFeature Importance:")
importances = xgb_reg.feature_importances_
for i, col in enumerate(training_features):
    print(f"{col}: {importances[i]:.4f}")

# -------------------------------------------------
# 5. TEST ON RECENT GAME (Visual check)
# -------------------------------------------------
# Check a recent game in the test set
test_indices = y_test.head(5).index
for idx in test_indices:
    row = df_clean.loc[idx]
    actual = row['Home_Margin']
    # Predict
    # Need to scale single sample
    sample_scaled = scaler.transform([row[training_features]])
    pred = xgb_reg.predict(sample_scaled)[0]

    print(f"\nGame: {row['HOME_TEAM']} vs {row['AWAY_TEAM']} (Date: {row['GAME_DATE']})")
    print(f"Actual Margin: {actual}")
    print(f"Predicted:     {pred:.2f}")
    print(f"Error:         {abs(pred - actual):.2f}")
