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
try:
    df = pd.read_csv('data/processed/nba/nba_data.csv')
    print(f"Loaded {len(df)} games from data/processed/nba/nba_data.csv")
except FileNotFoundError:
    print("Error: data/processed/nba/nba_data.csv not found. Please run src/nba_fetcher.py first.")
    exit(1)

# -------------------------------------------------
# 2. PREPROCESSING & SPLIT
# -------------------------------------------------
# Features from the user's request/script
# We calculated these exact columns in fetcher
features_cols = ['Pace_Diff', 'Off_Rtg_Diff', 'Def_Rtg_Diff', 'Turnover_Diff', 'Rebound_Diff', 'Rest_Diff', 'Home_Bias']

# Create 'Net_Rtg_Diff' derived from Off and Def (interaction feature)
# Note: Off_Rtg_Diff in our data is (Home Off - Away Off)
# Def_Rtg_Diff is (Home Def - Away Def).
# Net Rtg Diff = (Home Off - Home Def) - (Away Off - Away Def)?
# Or just (Home Net) - (Away Net).
# Home Net = Home Off - Home Def.
# Away Net = Away Off - Away Def.
# Diff = (Home Off - Home Def) - (Away Off - Away Def) = (Home Off - Away Off) - (Home Def - Away Def)
#      = Off_Rtg_Diff - Def_Rtg_Diff.
# This matches the user's script formula: data['Net_Rtg_Diff'] = data['Off_Rtg_Diff'] - data['Def_Rtg_Diff']

df['Net_Rtg_Diff'] = df['Off_Rtg_Diff'] - df['Def_Rtg_Diff']

# Add Net_Rtg_Diff to features
training_features = features_cols + ['Net_Rtg_Diff']

# Filter out any NaNs just in case
df_clean = df.dropna(subset=training_features + ['Home_Margin'])

X = df_clean[training_features]
y = df_clean['Home_Margin']

print(f"Training on {len(X)} samples.")

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Save scaler for inference later
joblib.dump(scaler, 'models/nba_scaler.pkl')

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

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
xgb_reg.save_model("models/nba_spread_model.json")
print("Model saved to models/nba_spread_model.json")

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
