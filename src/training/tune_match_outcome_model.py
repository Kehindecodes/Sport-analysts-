import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

def tune_model():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, "data", "processed", "training_data_match_outcome.csv")

    print("Loading training data...")
    if not os.path.exists(data_path):
        print("Data not found. Run preprocessing first.")
        return

    df = pd.read_csv(data_path)
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date')

    # Encode teams
    le = LabelEncoder()
    all_teams = pd.concat([df['home_team'], df['away_team']]).unique()
    le.fit(all_teams)
    df['HomeTeam_Code'] = le.transform(df['home_team'])
    df['AwayTeam_Code'] = le.transform(df['away_team'])

    # Features
    feature_cols = [col for col in df.columns if 'Avg' in col or 'H2H' in col or 'Code' in col or 'Streak' in col or 'Venue' in col]
    print(f"Features: {feature_cols}")

    X = df[feature_cols]
    y = df['Target']

    # Time-based split for tuning
    # We use TimeSeriesSplit for CV
    tscv = TimeSeriesSplit(n_splits=3)

    # 1. Tune RandomForest
    print("\nTuning RandomForest...")
    rf_params = {
        'n_estimators': [100, 200, 300],
        'max_depth': [None, 10, 20, 30],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }
    rf = RandomForestClassifier(random_state=42)
    rf_search = RandomizedSearchCV(rf, rf_params, n_iter=10, cv=tscv, scoring='accuracy', n_jobs=-1, random_state=42)
    rf_search.fit(X, y)
    print(f"Best RF Params: {rf_search.best_params_}")
    print(f"Best RF Score: {rf_search.best_score_:.4f}")
    best_rf = rf_search.best_estimator_

    # 2. Tune XGBoost
    print("\nTuning XGBoost...")
    xgb_params = {
        'n_estimators': [100, 200, 300],
        'learning_rate': [0.01, 0.1, 0.2],
        'max_depth': [3, 5, 7],
        'subsample': [0.8, 1.0],
        'colsample_bytree': [0.8, 1.0]
    }
    xgb = XGBClassifier(eval_metric='mlogloss', random_state=42)
    xgb_search = RandomizedSearchCV(xgb, xgb_params, n_iter=10, cv=tscv, scoring='accuracy', n_jobs=-1, random_state=42)
    xgb_search.fit(X, y)
    print(f"Best XGB Params: {xgb_search.best_params_}")
    print(f"Best XGB Score: {xgb_search.best_score_:.4f}")
    best_xgb = xgb_search.best_estimator_

    # 3. Logistic Regression (usually less to tune, but C)
    print("\nTuning LogisticRegression...")
    lr_params = {
        'C': [0.1, 1.0, 10.0],
        'solver': ['lbfgs', 'liblinear']
    }
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr_search = RandomizedSearchCV(lr, lr_params, n_iter=5, cv=tscv, scoring='accuracy', n_jobs=-1, random_state=42)
    lr_search.fit(X, y)
    print(f"Best LR Params: {lr_search.best_params_}")
    print(f"Best LR Score: {lr_search.best_score_:.4f}")
    best_lr = lr_search.best_estimator_

    # 4. Create Ensemble with Best Models
    print("\nCreating Ensemble...")
    ensemble = VotingClassifier(
        estimators=[
            ('xgb', best_xgb),
            ('rf', best_rf),
            ('lr', best_lr)
        ],
        voting='soft'
    )

    # Train on full data (or split?)
    # Let's do a final train/test split to evaluate
    split_idx = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    ensemble.fit(X_train, y_train)

    print("\nEvaluating Ensemble...")
    y_pred = ensemble.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Ensemble Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred))

    # Save best models
    model_path = os.path.join(base_dir, "models", "match_outcome_model_tuned.pkl")
    joblib.dump(ensemble, model_path)
    print(f"Tuned model saved to {model_path}")

    # Also save the encoder
    encoder_path = os.path.join(base_dir, "models", "team_label_encoder.pkl")
    joblib.dump(le, encoder_path)

if __name__ == "__main__":
    tune_model()
