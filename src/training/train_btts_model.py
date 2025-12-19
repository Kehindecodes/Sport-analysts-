"""
BTTS Model Training - User's Refined Feature Set
11 Features (without h2h_btts_rate)
"""

import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score, classification_report
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
import joblib
import os
import numpy as np

def train_btts_model():
    print("=" * 60)
    print("BTTS MODEL - USER'S 11-FEATURE SET")
    print("=" * 60)

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, "data", "processed", "training_data_btts.csv")
    model_path = os.path.join(base_dir, "models", "btts_model.pkl")

    print("\nLoading training data...")
    df = pd.read_csv(data_path)
    print(f"Total matches: {len(df)}")
    print(f"\nBTTS Distribution:\n{df['btts'].value_counts()}")
    print(f"BTTS Rate: {df['btts'].mean():.1%}")

    # PURE POISSON BTTS MODEL - No H2H (realistic ~57% ROC AUC)
    features = [
        # 1. Hybrid BTTS Probability (Poisson-based, no leaky H2H)
        'hybrid_btts_prob',

        # 2. Poisson BTTS (physics-based)
        'poisson_btts_prob',

        # 3. Zero-Zero Risk (P(0-0) - negative signal for BTTS)
        'zero_zero_risk',

        # 4. Defense weakness (combined_xga)
        'combined_xga',

        # 5. Attack power (combined_xg)
        'combined_xg',

        # 6. League baseline (consolidated)
        'league_btts_avg',

        # 7. Combined Shots on Target
        'combined_sot',

        # 8. Home CS rate - L5 Overall
        'home_cs_rate_L5',

        # 9. Mismatch indicator
        'elo_diff',

        # 10. Form (combined BTTS rate)
        'recent_btts_rate',

        # 11. Match quality
        'elo_sum',

        # 12. Away finishing efficiency
        'away_goal_conversion',

        # 13. Fatigue
        'rest_days_combined',
    ]

    target = 'btts'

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

    # Preprocessing Pipeline (All numerical now - no league one-hot)
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', StandardScaler())
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, features)
        ])

    # Time-based split (last 20% for testing)
    split_idx = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    print(f"\nTrain: {len(X_train)}, Test: {len(X_test)}")
    print(f"Train BTTS rate: {y_train.mean():.2%}")
    print(f"Test BTTS rate: {y_test.mean():.2%}")

    # XGBoost with Hyperparameter Search
    print("\nRunning Hyperparameter Optimization...")

    param_dist = {
        'classifier__n_estimators': [100, 200, 300],
        'classifier__max_depth': [3, 4, 5, 6],
        'classifier__learning_rate': [0.01, 0.05, 0.1],
        'classifier__min_child_weight': [1, 3, 5],
        'classifier__subsample': [0.6, 0.8, 1.0],
        'classifier__colsample_bytree': [0.6, 0.8, 1.0],
        'classifier__reg_alpha': [0, 0.01, 0.1],
        'classifier__reg_lambda': [1, 5, 10],
    }

    base_model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', XGBClassifier(
            random_state=42,
            eval_metric='logloss'
        ))
    ])

    search = RandomizedSearchCV(
        base_model,
        param_distributions=param_dist,
        n_iter=30,
        cv=3,
        scoring='roc_auc',
        random_state=42,
        n_jobs=-1,
        verbose=1
    )

    search.fit(X_train, y_train)

    print(f"\nBest Parameters: {search.best_params_}")
    print(f"Best CV ROC AUC: {search.best_score_:.4f}")

    model = search.best_estimator_

    # Evaluate
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"\n**Accuracy: {accuracy_score(y_test, y_pred):.4f}**")
    print(f"**ROC AUC: {roc_auc_score(y_test, y_prob):.4f}**")
    print(f"Precision: {precision_score(y_test, y_pred):.4f}")
    print(f"Recall: {recall_score(y_test, y_pred):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['No BTTS', 'BTTS']))

    # Feature Importances (all numerical features)
    print("\nFeature Importances:")
    xgb_model = model.named_steps['classifier']

    importances = xgb_model.feature_importances_
    feature_imp = sorted(zip(features, importances), key=lambda x: x[1], reverse=True)

    for i, (name, imp) in enumerate(feature_imp, 1):
        bar = '█' * int(imp * 50)
        print(f"  {i:2}. {name:30} {imp:.4f} ({imp*100:.1f}%) {bar}")

    # Save model
    joblib.dump(model, model_path, compress=3)
    print(f"\nModel saved to {model_path}")

if __name__ == "__main__":
    train_btts_model()
