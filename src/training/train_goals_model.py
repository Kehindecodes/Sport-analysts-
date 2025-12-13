import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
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

    # Features - IMPROVED with volatility and efficiency
    features = [
        # Core xG features
        'home_xg_last', 'away_xg_last',
        'home_xga_last', 'away_xga_last',

        # Goals features
        'home_goals_last', 'away_goals_last',
        'total_goals_h2h_last5',

        # Context
        'is_home',
        'referee_avg_goals',
        'combined_clean_sheets_last5',
        'combined_xg', 'combined_xga',

        # NEW: Volatility (how unpredictable are the teams)
        'match_volatility',

        # NEW: Efficiency (goals / xG ratio - over/underperformance)
        'home_efficiency',
        'away_efficiency',

        # League context
        'league'
    ]

    target = 'total_goals'

    # Check for missing columns
    missing_cols = [col for col in features if col not in df.columns]
    if missing_cols:
        print(f"Missing columns: {missing_cols}")
        # If league is missing (e.g. old data), fill with default?
        print("Warning: 'league' column missing. Filling with 'ENG-Premier League'.")
        df['league'] = 'ENG-Premier League'
        missing_cols.remove('league')
    if missing_cols:
        print(f"Cannot proceed. Still missing required columns: {missing_cols}")
        return

    X = df[features]
    y = df[target]

    # Time-based split
    if 'date' in df.columns:
        df = df.sort_values('date')
        X = df[features]
        y = df[target]

    # Preprocessing Pipeline
    categorical_features = ['league']
    numerical_features = [f for f in features if f not in categorical_features]

    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='mean'))
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numerical_features),
            ('cat', categorical_transformer, categorical_features)
        ])

    # Model Pipeline
    rf = RandomForestRegressor(random_state=42, n_jobs=-1)
    model = Pipeline(steps=[('preprocessor', preprocessor),
                            ('regressor', rf)])

    # Split
    split_idx = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    print(f"Training set size: {len(X_train)}")
    print(f"Test set size: {len(X_test)}")

    # Hyperparameter Tuning
    print("\nTuning model...")

    param_distributions = {
        'regressor__n_estimators': [400, 600, 800],
        'regressor__max_depth': [15, 20, None],
        'regressor__min_samples_split': [2, 5],
        'regressor__min_samples_leaf': [1, 2],
        'regressor__max_features': ['sqrt', None]
    }

    search = RandomizedSearchCV(
        model,
        param_distributions=param_distributions,
        n_iter=10,
        cv=3,
        scoring='neg_mean_absolute_error',
        random_state=42,
        n_jobs=-1,
        verbose=1
    )

    search.fit(X_train, y_train)
    best_model = search.best_estimator_
    print(f"Best params: {search.best_params_}")
    print(f"Best CV MAE: {-search.best_score_:.3f}")

    # Test Performance
    pred = best_model.predict(X_test)
    mae = mean_absolute_error(y_test, pred)
    print(f"\nFINAL TEST MAE: {mae:.3f} goals")

    # Save model
    joblib.dump(best_model, model_path, compress=3)
    print(f"Model saved to {model_path}")

if __name__ == "__main__":
    train_goals_model()
