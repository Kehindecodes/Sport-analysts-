"""
Training script for Asian Handicap prediction model.
Predicts the goal difference (margin) using XGBoost regression.
"""

import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.model_selection import cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib
import os
from pathlib import Path


def train_asian_handicap_model():
    base_dir = Path(__file__).parent.parent
    data_path = base_dir / "data" / "processed" / "training_data_asian_handicap.csv"
    model_path = base_dir / "models" / "asian_handicap_model.pkl"

    print("Loading training data...")
    if not data_path.exists():
        print(f"Data file not found at {data_path}. Please run preprocessing first.")
        return

    df = pd.read_csv(data_path)
    df = df.sort_values('date')

    print(f"Total rows: {len(df)}")

    # Features - Focus on DIFFERENCE metrics (home perspective)
    features = [
        # Core xG-based difference (The Engine)
        'xg_diff_rolling',

        # Form difference
        'form_diff',
        'goals_diff_rolling',

        # Attack vs Defense matchups
        'attack_diff',
        'defense_diff',

        # Volatility (risk factor)
        'volatility_combined',

        # Individual team metrics
        'home_xg_last6',
        'away_xg_last6',
        'home_goals_last5',
        'away_goals_last5',

        # Home advantage
        'is_home',

        # League context
        'league'
    ]

    # Target: Goal Difference (Home - Away)
    target = 'goal_difference'

    # Check for missing columns
    missing_cols = [col for col in features if col not in df.columns]
    if missing_cols:
        print(f"Missing columns: {missing_cols}")
        return

    X = df[features].copy()
    y = df[target]

    print(f"\nTarget distribution:")
    print(f"  Mean: {y.mean():.2f}")
    print(f"  Std: {y.std():.2f}")
    print(f"  Min/Max: {y.min():.0f} / {y.max():.0f}")

    # Time-based split (80/20)
    split_idx = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    print(f"\nTrain: {len(X_train)}, Test: {len(X_test)}")

    # Build Pipeline
    categorical_features = ['league']
    numerical_features = [f for f in features if f not in categorical_features]

    preprocessor = ColumnTransformer([
        ('num', SimpleImputer(strategy='mean'), numerical_features),
        ('cat', Pipeline([
            ('imputer', SimpleImputer(strategy='constant', fill_value='unknown')),
            ('onehot', OneHotEncoder(handle_unknown='ignore'))
        ]), categorical_features)
    ])

    model = Pipeline([
        ('preprocessor', preprocessor),
        ('regressor', XGBRegressor(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            min_child_weight=3,
            subsample=0.8,
            colsample_bytree=0.8,
            objective='reg:squarederror',
            random_state=42
        ))
    ])

    # Cross-validation
    print("\nCross-validating...")
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='neg_mean_absolute_error')
    print(f"CV MAE: {-cv_scores.mean():.3f} (+/- {cv_scores.std()*2:.3f})")

    # Fit model
    print("\nTraining final model...")
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    print(f"\nTest Results:")
    print(f"  MAE: {mae:.3f} goals")
    print(f"  RMSE: {rmse:.3f} goals")

    # Show prediction distribution
    print(f"\nPrediction distribution:")
    print(f"  Mean: {y_pred.mean():.2f}")
    print(f"  Std: {y_pred.std():.2f}")
    print(f"  Min/Max: {y_pred.min():.2f} / {y_pred.max():.2f}")

    # Feature importance
    try:
        xgb_model = model.named_steps['regressor']
        importances = xgb_model.feature_importances_

        # Get feature names after preprocessing
        cat_features_encoded = model.named_steps['preprocessor'].transformers_[1][1].named_steps['onehot'].get_feature_names_out(categorical_features)
        feature_names = list(numerical_features) + list(cat_features_encoded)

        print("\nTop Feature Importances:")
        for name, imp in sorted(zip(feature_names, importances), key=lambda x: -x[1])[:10]:
            print(f"  {name}: {imp:.3f}")
    except Exception as e:
        print(f"Could not extract feature importance: {e}")

    # Save model
    joblib.dump(model, model_path, compress=3)
    print(f"\nModel saved to {model_path}")


if __name__ == "__main__":
    train_asian_handicap_model()
