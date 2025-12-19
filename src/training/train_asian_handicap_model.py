"""
Asian Handicap Model Training - XGBoost with Poisson + Elo Features
Predicts goal difference (Home - Away).
Includes ATS (Against The Spread) betting evaluation.
"""

import pandas as pd
import numpy as np
from scipy.stats import norm
from xgboost import XGBRegressor
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
import joblib
import os

def train_asian_handicap_model():
    print("=" * 60)
    print("ASIAN HANDICAP MODEL - POISSON + ELO + XGBOOST")
    print("=" * 60)

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, "data", "processed", "training_data_asian_handicap.csv")
    model_path = os.path.join(base_dir, "models", "asian_handicap_model.pkl")

    print("\nLoading training data...")
    if not os.path.exists(data_path):
        print(f"Data file not found at {data_path}. Please run preprocessing first.")
        return

    df = pd.read_csv(data_path)
    print(f"Total matches: {len(df)}")
    print(f"\nGoal Difference Distribution:")
    print(f"  Mean: {df['goal_difference'].mean():.2f}")
    print(f"  Std: {df['goal_difference'].std():.2f}")
    print(f"  Min/Max: {df['goal_difference'].min():.0f} / {df['goal_difference'].max():.0f}")

    # POISSON + ELO FEATURES (No league one-hot encoding)
    features = [
        # 1. Poisson Expected Margin (THE KEY FEATURE)
        'poisson_margin',

        # 2. Elo-based expected margin (non-linear, more accurate)
        'elo_expected_margin',

        # REMOVED: 'elo_diff' - redundant with elo_expected_margin

        # 3. xG Difference (combined)
        'xg_diff_combined',

        # 4. Goal Difference recent form
        'gd_combined',

        # 5. Form difference
        'form_diff',

        # 6. Attack difference
        'attack_diff',

        # 7. Defense difference
        'defense_diff',

        # 8. Volatility
        'combined_volatility',

        # 9. League average margin
        'league_avg_margin',
    ]

    target = 'goal_difference'

    # Check for missing columns
    missing_cols = [col for col in features if col not in df.columns]
    if missing_cols:
        print(f"Missing columns: {missing_cols}")
        return

    # Sort by date for time-based split
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'], format='mixed', errors='coerce')
        df = df.sort_values('date')

    X = df[features]
    y = df[target]

    # Preprocessing Pipeline (All numerical)
    preprocessor = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', StandardScaler())
    ])

    # Time-based split (last 20% for testing)
    split_idx = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    print(f"\nTrain: {len(X_train)}, Test: {len(X_test)}")
    print(f"Train avg margin: {y_train.mean():.2f}")
    print(f"Test avg margin: {y_test.mean():.2f}")

    # Transform features
    X_train_scaled = preprocessor.fit_transform(X_train)
    X_test_scaled = preprocessor.transform(X_test)

    # XGBoost Model with hyperparameter tuning
    print("\nRunning Hyperparameter Optimization...")

    param_dist = {
        'n_estimators': [100, 200, 300],
        'max_depth': [3, 4, 5, 6],
        'learning_rate': [0.01, 0.05, 0.1],
        'subsample': [0.6, 0.8, 1.0],
        'colsample_bytree': [0.6, 0.8, 1.0],
        'min_child_weight': [1, 3, 5],
        'reg_alpha': [0, 0.01, 0.1],
        'reg_lambda': [1, 5, 10]
    }

    base_model = XGBRegressor(
        random_state=42,
        n_jobs=-1,
        objective='reg:squarederror'
    )

    search = RandomizedSearchCV(
        base_model,
        param_distributions=param_dist,
        n_iter=30,
        cv=3,
        scoring='neg_mean_absolute_error',
        random_state=42,
        n_jobs=-1,
        verbose=1
    )

    search.fit(X_train_scaled, y_train)

    print(f"\nBest Parameters: {search.best_params_}")
    print(f"Best CV MAE: {-search.best_score_:.3f}")

    model = search.best_estimator_

    # Evaluate
    y_pred = model.predict(X_test_scaled)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"\n**MAE: {mae:.3f} goals**")
    print(f"**RMSE: {rmse:.3f} goals**")
    print(f"**R²: {r2:.3f}**")

    # Baseline comparison
    baseline_mae = mean_absolute_error(y_test, [y_train.mean()] * len(y_test))
    print(f"\nBaseline MAE (always predict mean): {baseline_mae:.3f}")
    print(f"Improvement over baseline: {(baseline_mae - mae) / baseline_mae * 100:.1f}%")

    # Feature Importances
    print("\nFeature Importances:")
    importances = model.feature_importances_
    feature_imp = sorted(zip(features, importances), key=lambda x: x[1], reverse=True)

    for i, (name, imp) in enumerate(feature_imp, 1):
        bar = '█' * int(imp * 50)
        print(f"  {i:2}. {name:25} {imp:.4f} ({imp*100:.1f}%) {bar}")

    # === ATS (Against The Spread) BETTING EVALUATION ===
    print("\n" + "=" * 60)
    print("ATS BETTING EVALUATION")
    print("=" * 60)

    # Create evaluation dataframe
    eval_df = pd.DataFrame({
        'Predicted_Margin': y_pred,
        'Actual_Margin': y_test.values
    })

    # Simulate common handicap lines: -0.5, -1.0, -1.5, +0.5, +1.0, +1.5
    # For home team perspective
    handicaps = [-1.5, -1.0, -0.5, 0.5, 1.0, 1.5]

    print("\n--- ATS Performance by Handicap Line ---")
    avg_odds = 1.90  # Standard -110 odds
    stake = 10

    total_bets = 0
    total_pnl = 0

    for hc in handicaps:
        # Model's prediction on whether home covers the spread
        # Home covers if: Actual_Margin > Handicap (for negative HC) or Actual_Margin > -Handicap (for positive HC given)
        # Simplified: Home covers if Actual_Margin + Handicap > 0

        # Bet on home if model predicts they'll cover
        # Model says home covers if: Predicted_Margin + Handicap > 0.25 (with some buffer)
        buffer = 0.25
        eval_df[f'Bet_Home_{hc}'] = (eval_df['Predicted_Margin'] + hc) > buffer
        eval_df[f'Home_Covers_{hc}'] = (eval_df['Actual_Margin'] + hc) > 0

        bets = eval_df[eval_df[f'Bet_Home_{hc}'] == True]
        wins = bets[bets[f'Home_Covers_{hc}'] == True]

        if len(bets) > 0:
            win_rate = len(wins) / len(bets) * 100
            pnl = len(wins) * (avg_odds - 1) * stake - (len(bets) - len(wins)) * stake
            roi = pnl / (len(bets) * stake) * 100
            print(f"  HC {hc:+.1f}: {len(bets):4d} bets, {len(wins):4d} wins ({win_rate:.1f}%), P&L: ${pnl:+.0f}, ROI: {roi:+.1f}%")
            total_bets += len(bets)
            total_pnl += pnl

    if total_bets > 0:
        print(f"\n  TOTAL: {total_bets} bets, P&L: ${total_pnl:.0f}, ROI: {total_pnl/(total_bets*stake)*100:.1f}%")

    # Simple accuracy: predicting winner correctly
    eval_df['Predicted_Winner'] = np.where(eval_df['Predicted_Margin'] > 0, 1,
                                           np.where(eval_df['Predicted_Margin'] < 0, -1, 0))
    eval_df['Actual_Winner'] = np.where(eval_df['Actual_Margin'] > 0, 1,
                                         np.where(eval_df['Actual_Margin'] < 0, -1, 0))

    winner_acc = accuracy_score(eval_df['Actual_Winner'], eval_df['Predicted_Winner'])
    print(f"\n--- Winner Prediction (1X2) ---")
    print(f"Accuracy: {winner_acc*100:.1f}%")

    # Save model with preprocessor
    model_bundle = {
        'model': model,
        'preprocessor': preprocessor,
        'features': features
    }
    joblib.dump(model_bundle, model_path, compress=3)
    print(f"\nModel saved to {model_path}")

if __name__ == "__main__":
    train_asian_handicap_model()
