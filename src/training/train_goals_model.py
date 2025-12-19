"""
Goals Model Training - XGBoost with Poisson Features
Predicts total goals in a match.
"""

import pandas as pd
import numpy as np
from scipy.stats import poisson
from xgboost import XGBRegressor
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import joblib
import os

def train_goals_model():
    print("=" * 60)
    print("GOALS MODEL - POISSON + XGBOOST")
    print("=" * 60)

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, "data", "processed", "training_data_goals.csv")
    model_path = os.path.join(base_dir, "models", "goals_model.pkl")

    print("\nLoading training data...")
    if not os.path.exists(data_path):
        print(f"Data file not found at {data_path}. Please run preprocessing first.")
        return

    df = pd.read_csv(data_path)
    print(f"Total matches: {len(df)}")
    print(f"\nTotal Goals Distribution:")
    print(f"  Mean: {df['total_goals'].mean():.2f}")
    print(f"  Std: {df['total_goals'].std():.2f}")
    print(f"  Min: {df['total_goals'].min()}, Max: {df['total_goals'].max()}")

    # POISSON + ADVANCED FEATURES
    features = [
        # 1. Poisson Expected Total Goals (THE KEY FEATURE)
        'poisson_total_goals',

        # 2. Poisson Over 2.5 Probability
        'poisson_over25_prob',

        # 3. Combined xG (attack power)
        'combined_xg',

        # 4. Combined xGA (defense weakness)
        'combined_xga',

        # 5. Recent total goals involvement
        'combined_total_L5',

        # 6. Volatility (unpredictability)
        'combined_volatility',

        # 7. Clean sheet rate (low goals indicator)
        'combined_cs_rate',

        # 8. League average
        'league_avg_goals',

        # 9. Elo mismatch
        'elo_diff',

        # 10. Match quality
        'elo_sum',
    ]

    target = 'total_goals'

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
    print(f"Train avg goals: {y_train.mean():.2f}")
    print(f"Test avg goals: {y_test.mean():.2f}")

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

    # === BETTING VALUE EVALUATION ===
    print("\n" + "=" * 60)
    print("BETTING VALUE EVALUATION")
    print("=" * 60)

    # Create evaluation dataframe
    eval_df = pd.DataFrame({
        'Predicted_Total_Goals': y_pred,
        'Total_Goals': y_test.values
    })

    # Convert predicted goals to Over/Under probabilities using Poisson CDF
    # P(Under 2.5) = P(0 goals) + P(1 goal) + P(2 goals)
    eval_df['Prob_Under_2.5'] = poisson.cdf(2, eval_df['Predicted_Total_Goals'])
    eval_df['Prob_Over_2.5'] = 1 - eval_df['Prob_Under_2.5']

    # Determine bet: Only bet if model says > 55% probability
    eval_df['Bet_Over_2.5'] = eval_df['Prob_Over_2.5'] > 0.55
    eval_df['Bet_Under_2.5'] = eval_df['Prob_Under_2.5'] > 0.55

    # Actual outcome
    eval_df['Actual_Over_2.5'] = eval_df['Total_Goals'] > 2.5

    # Calculate P&L (assume odds of 1.90 and $10 stakes)
    avg_odds = 1.90
    stake = 10

    # Over 2.5 bets
    over_bets = eval_df[eval_df['Bet_Over_2.5'] == True]
    over_wins = over_bets[over_bets['Actual_Over_2.5'] == True]
    over_pnl = len(over_wins) * (avg_odds - 1) * stake - (len(over_bets) - len(over_wins)) * stake

    # Under 2.5 bets
    under_bets = eval_df[eval_df['Bet_Under_2.5'] == True]
    under_wins = under_bets[under_bets['Actual_Over_2.5'] == False]
    under_pnl = len(under_wins) * (avg_odds - 1) * stake - (len(under_bets) - len(under_wins)) * stake

    total_bets = len(over_bets) + len(under_bets)
    total_pnl = over_pnl + under_pnl
    roi = (total_pnl / (total_bets * stake)) * 100 if total_bets > 0 else 0

    print(f"\n--- Betting Simulation (55% threshold) ---")
    print(f"Over 2.5 Bets: {len(over_bets)} (Wins: {len(over_wins)}, P&L: ${over_pnl:.2f})")
    print(f"Under 2.5 Bets: {len(under_bets)} (Wins: {len(under_wins)}, P&L: ${under_pnl:.2f})")
    print(f"Total Bets: {total_bets}")
    print(f"Total P&L: ${total_pnl:.2f}")
    print(f"**ROI: {roi:.2f}%**")

    # Classification metrics (binary Over/Under)
    acc = accuracy_score(eval_df['Actual_Over_2.5'], eval_df['Prob_Over_2.5'] > 0.50)
    try:
        auc = roc_auc_score(eval_df['Actual_Over_2.5'], eval_df['Prob_Over_2.5'])
    except:
        auc = 0.5

    print(f"\n--- Classification Metrics (Over 2.5) ---")
    print(f"Accuracy: {acc*100:.2f}%")
    print(f"ROC AUC: {auc:.3f}")

    # Save model with preprocessor
    model_bundle = {
        'model': model,
        'preprocessor': preprocessor,
        'features': features
    }
    joblib.dump(model_bundle, model_path, compress=3)
    print(f"\nModel saved to {model_path}")

if __name__ == "__main__":
    train_goals_model()
