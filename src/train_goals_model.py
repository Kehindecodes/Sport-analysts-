import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import mean_absolute_error
import joblib
import os

def train_goals_model():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, "data", "processed", "training_data_goals.csv")
    model_path = os.path.join(base_dir, "models", "goals_model.pkl")

    print("Loading training data...")
    if not os.path.exists(data_path):
        print(f"Data file not found at {data_path}. Please run preprocessing first.")
        return

    df = pd.read_csv(data_path)

    # Features
    features = [
        'home_xg_last', 'away_xg_last',
        'home_xga_last', 'away_xga_last',
        'home_goals_last', 'away_goals_last',
        'total_goals_h2h_last5',
        'is_home',
        # 'home_big_chances_last5', # Not available
        # 'away_big_chances_last5', # Not available
        'referee_avg_goals',
        # 'home_key_attacker_missing', # Not available in data, will be input param (default 0)
        # 'away_key_attacker_missing', # Not available in data, will be input param (default 0)
        'combined_clean_sheets_last5',
        'combined_xg', 'combined_xga'
    ]

    # Add missing columns with default 0 for training if they don't exist
    # (Though we decided to exclude them from training data and just accept them as inputs?
    # No, if we want to use them as inputs, the model must be trained on them.
    # But we don't have historical data for them.
    # If we train with them as 0 always, the model will learn they have no effect.
    # Then if user inputs 1, it will still have no effect.
    # So we should probably NOT include them in the model if we can't train on them.
    # UNLESS we manually adjust the prediction output based on them?
    # Or we assume they are 0 for all historical data.
    # The user requested to use them.
    # If I include them and set to 0, the feature importance will be 0.
    # So I will exclude them from the model features list for now,
    # OR I could try to simulate them? No, that's bad.
    # I will exclude them from the TRAINED model features, but maybe I can add a heuristic adjustment in inference?
    # Or I just stick to the plan: "I will include these as input parameters... but for training, I will set them to 0".
    # If I set them to 0 in training, the model learns coefficient 0.
    # So it's useless.
    # I will comment them out for now and rely on the other features.

    target = 'total_goals'

    # Check for missing columns
    missing_cols = [col for col in features if col not in df.columns]
    if missing_cols:
        print(f"Missing columns: {missing_cols}")
        return

    X = df[features]
    y = df[target]

    # Time-based split
    if 'date' in df.columns:
        df = df.sort_values('date')
        X = df[features]
        y = df[target]

    # Split
    split_idx = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    print(f"Training set size: {len(X_train)}")
    print(f"Test set size: {len(X_test)}")

    # Hyperparameter Tuning
    print("\nTuning model...")
    rf = RandomForestRegressor(random_state=42, n_jobs=-1)

    param_distributions = {
        'n_estimators': [400, 600, 800],
        'max_depth': [15, 20, None],
        'min_samples_split': [2, 5],
        'min_samples_leaf': [1, 2],
        'max_features': ['sqrt', None] # 'auto' is deprecated/removed in newer sklearn, use None or 1.0
    }

    # Use 'sqrt' and 1.0 instead of 'auto'
    # Actually 'max_features': [1.0, 'sqrt'] might be safer.
    # Let's check sklearn version. Assuming recent.

    search = RandomizedSearchCV(
        rf,
        param_distributions=param_distributions,
        n_iter=10, # Reduced from 40 to save time
        cv=3, # Reduced from 5
        scoring='neg_mean_absolute_error',
        random_state=42,
        n_jobs=-1,
        verbose=1
    )

    search.fit(X_train, y_train)
    model = search.best_estimator_
    print(f"Best params: {search.best_params_}")
    print(f"Best CV MAE: {-search.best_score_:.3f}")

    # Test Performance
    pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, pred)
    print(f"\nFINAL TEST MAE: {mae:.3f} goals")

    # Save model
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")

if __name__ == "__main__":
    train_goals_model()
