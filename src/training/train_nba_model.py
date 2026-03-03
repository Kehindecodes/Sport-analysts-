import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib
import json
import os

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
# We now use the improved features engineered in nba_fetcher.py

# REFINED SPREAD FEATURES (Targeting Professional Benchmarks)
training_features = [
    'Net_Form_Diff',         # ~25%
    'SOS_Adj_Diff',          # ~15%
    'Venue_Off_Rtg_Diff',    # ~10%
    'EMA_EFG_Diff',          # ~15% - Shooting efficiency (EMA)
    'EMA_TOV_Diff',          # ~10% - Ball security (EMA)
    'EMA_REB_Diff',          # ~5%  - Rebounding (EMA)
    'EMA_FT_Rate_Diff',      # ~5%  - Free throw rate (EMA)
    'Rest_Diff',             # ~8%
    'Form_Volatility',       # ~5%
    'B2B_Combined',          # ~2%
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
# 3. MODEL TRAINING (Optimized Stacked Ensemble)
# -------------------------------------------------
print("Training Stacked Ensemble (XGBoost + Ridge)...")

from sklearn.linear_model import Ridge
from sklearn.ensemble import VotingRegressor

xgb_reg = xgb.XGBRegressor(
    objective='reg:squarederror',
    n_estimators=150,
    learning_rate=0.03, # Slower for better generalization
    max_depth=5,
    random_state=42,
    n_jobs=-1
)

ridge_reg = Ridge(alpha=10.0)

model = VotingRegressor(
    estimators=[('xgb', xgb_reg), ('ridge', ridge_reg)],
    weights=[0.7, 0.3] # Lean on XGB for non-linear, Ridge for baseline
)

model.fit(X_train, y_train)

# Save model
# Note: VotingRegressor doesn't have save_model for JSON, use joblib
joblib.dump(model, os.path.join(MODEL_DIR, 'nba_spread_model.pkl'))
print(f"Model saved to {os.path.join(MODEL_DIR, 'nba_spread_model.pkl')}")

# -------------------------------------------------
# 4. EVALUATION
# -------------------------------------------------
preds = model.predict(X_test)
mae = mean_absolute_error(y_test, preds)
mse = mean_squared_error(y_test, preds)
rmse = np.sqrt(mse)

print(f"\nModel Evaluation:")
print(f"MAE: {mae:.2f} points")
print(f"RMSE: {rmse:.2f} points")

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
    pred = model.predict(sample_scaled)[0]

    print(f"\nGame: {row['HOME_TEAM']} vs {row['AWAY_TEAM']} (Date: {row['GAME_DATE']})")
    print(f"Actual Margin: {actual}")
    print(f"Predicted:     {pred:.2f}")
    print(f"Error:         {abs(pred - actual):.2f}")
