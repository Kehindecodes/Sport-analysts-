import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import mean_absolute_error
from scipy.stats import poisson
import joblib
import os

def train_corners_model():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, "data", "processed", "training_data_corners.csv")
    model_path = os.path.join(base_dir, "models", "corners_model.pkl")

    print("Loading training data...")
    if not os.path.exists(data_path):
        print(f"Data file not found at {data_path}. Please run preprocessing first.")
        return

    df = pd.read_csv(data_path)

    # Features as requested
    features = [
        'opp_corners_conceded',      # Rank 2
        'team_shots_on_target',      # Rank 3
        'implied_total_goals',       # Rank 4
        'goal_supremacy',            # Rank 5 (absolute value for balance? No, keep sign)
        'team_possession',           # Rank 6
        'team_crosses',              # Rank 9
        'is_home',                   # Rank 8
    ]

    target = 'team_corners'

    # Check for missing columns
    missing_cols = [col for col in features if col not in df.columns]
    if missing_cols:
        print(f"Missing columns: {missing_cols}")
        return

    # Sort by date
    if 'date' in df.columns:
        df = df.sort_values('date')

    X = df[features]
    y = df[target]

    # Split (Time-based 80/20)
    split_idx = int(0.8 * len(df))
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    print(f"Train: {len(X_train)} | Test: {len(X_test)}")

    # -------------------------------------------------
    # HYPERPARAMETER TUNING (RandomizedSearchCV)
    # -------------------------------------------------
    print("\nTuning Random Forest...")
    rf = RandomForestRegressor(random_state=42, n_jobs=-1)

    param_dist = {
        'n_estimators': [200, 400, 600],
        'max_depth': [10, 15, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2],
        'max_features': ['sqrt', 0.8]
    }

    search = RandomizedSearchCV(
        rf, param_dist, n_iter=30, cv=5,
        scoring='neg_mean_absolute_error',
        random_state=42, n_jobs=-1, verbose=0
    )
    search.fit(X_train, y_train)

    best_model = search.best_estimator_
    print(f"Best params: {search.best_params_}")
    print(f"Best CV MAE: {-search.best_score_:.2f}")

    # -------------------------------------------------
    # EVALUATION
    # -------------------------------------------------
    preds = best_model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    print(f"\nTest MAE: {mae:.2f} corners")

    # Importances
    importances = pd.DataFrame({
        'feature': features,
        'importance': best_model.feature_importances_
    }).sort_values('importance', ascending=False)
    print("\nFeature Importances:")
    print(importances.head(10))

    # Save model
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(best_model, model_path, compress=3)
    print(f"\nModel saved to {model_path}")

if __name__ == "__main__":
    train_corners_model()
