"""
Regulation Sniper - 1X2 Match Outcome Model
XGBoost Multi-Class Classifier for Home Win / Draw / Away Win prediction.
"""

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import accuracy_score, log_loss, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
import joblib
import os

def train_1x2_model():
    print("=" * 60)
    print("REGULATION SNIPER - 1X2 MODEL")
    print("XGBoost Multi-Class Classifier")
    print("=" * 60)

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, "data", "processed", "training_data_1x2.csv")
    model_path = os.path.join(base_dir, "models", "1x2_model.pkl")

    print("\nLoading training data...")
    if not os.path.exists(data_path):
        print(f"Data file not found at {data_path}. Please run preprocessing first.")
        return

    df = pd.read_csv(data_path)
    print(f"Total matches: {len(df)}")

    print(f"\nTarget Distribution:")
    target_counts = df['target_1x2'].value_counts().sort_index()
    labels = ['Home Win', 'Draw', 'Away Win']
    for i, label in enumerate(labels):
        count = target_counts.get(i, 0)
        print(f"  {label}: {count} ({count/len(df)*100:.1f}%)")

    # FEATURES - Ordered by expected importance
    features = [
        # 1. xG Dominance (THE KEY FEATURE - ~18%)
        'xg_diff_combined',

        # 2. Elo Win Probability (~15%)
        'elo_win_prob',

        # 3. Elo Difference (~12%)
        'elo_diff',

        # 4. Form Difference (Points L5) (~10%)
        'form_diff',

        # 5. Win Rate Difference (~10%)
        'win_rate_diff',

        # 6. Goal Diff Difference (~8%)
        'gd_diff',

        # 7. Draw Rate Combined (Draw predictor) (~8%)
        'draw_rate_combined',

        # 8. Clean Sheet Combined (Draw indicator) (~6%)
        'cs_rate_combined',

        # 9. Fail to Score Combined (~5%)
        'fts_combined',

        # 10. League Draw Rate (~5%)
        'league_draw_rate',

        # 11. Volatility (~3%)
        'volatility_combined',
    ]

    target = 'target_1x2'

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

    # Preprocessing Pipeline
    preprocessor = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', StandardScaler())
    ])

    # Time-based split (last 20% for testing)
    split_idx = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    print(f"\nTrain: {len(X_train)}, Test: {len(X_test)}")

    # Class balance in train/test
    print(f"\nTrain distribution:")
    for i, label in enumerate(labels):
        count = (y_train == i).sum()
        print(f"  {label}: {count} ({count/len(y_train)*100:.1f}%)")

    # Transform features
    X_train_scaled = preprocessor.fit_transform(X_train)
    X_test_scaled = preprocessor.transform(X_test)

    # XGBoost Multi-Class Classifier with hyperparameter tuning
    print("\nRunning Hyperparameter Optimization...")

    param_dist = {
        'n_estimators': [100, 200, 300, 500],
        'max_depth': [3, 4, 5, 6],
        'learning_rate': [0.01, 0.05, 0.1],
        'subsample': [0.6, 0.7, 0.8],
        'colsample_bytree': [0.6, 0.7, 0.8],
        'min_child_weight': [1, 3, 5],
        'reg_alpha': [0, 0.01, 0.1],
        'reg_lambda': [1, 5, 10]
    }

    base_model = xgb.XGBClassifier(
        objective='multi:softprob',
        num_class=3,
        eval_metric='mlogloss',
        random_state=42,
        n_jobs=-1,
        use_label_encoder=False
    )

    search = RandomizedSearchCV(
        base_model,
        param_distributions=param_dist,
        n_iter=30,
        cv=3,
        scoring='accuracy',
        random_state=42,
        n_jobs=-1,
        verbose=1
    )

    search.fit(X_train_scaled, y_train)

    print(f"\nBest Parameters: {search.best_params_}")
    print(f"Best CV Accuracy: {search.best_score_:.3f}")

    model = search.best_estimator_

    # Evaluate
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)

    acc = accuracy_score(y_test, y_pred)
    loss = log_loss(y_test, y_proba)

    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"\n**Accuracy: {acc:.1%}** (Baseline ~45%)")
    print(f"**Log Loss: {loss:.4f}** (Target < 1.05)")

    # Classification report
    print("\nClassification Report:")
    report = classification_report(y_test, y_pred, target_names=labels)
    print(report)

    # Confusion Matrix
    print("Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(f"              Home    Draw   Away")
    print(f"  Home Win   {cm[0][0]:5d}  {cm[0][1]:5d}  {cm[0][2]:5d}")
    print(f"  Draw       {cm[1][0]:5d}  {cm[1][1]:5d}  {cm[1][2]:5d}")
    print(f"  Away Win   {cm[2][0]:5d}  {cm[2][1]:5d}  {cm[2][2]:5d}")

    # Draw Recall (critical metric)
    draw_recall = classification_report(y_test, y_pred, output_dict=True)['1']['recall']
    print(f"\n**Draw Recall: {draw_recall:.1%}** (Key for value bets)")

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
        'Actual': y_test.values,
        'Predicted': y_pred,
        'Prob_Home': y_proba[:, 0],
        'Prob_Draw': y_proba[:, 1],
        'Prob_Away': y_proba[:, 2]
    })

    # Simulate betting on high-confidence predictions
    stake = 10

    # Home bets (when prob > 55%)
    home_bets = eval_df[eval_df['Prob_Home'] > 0.55]
    home_wins = home_bets[home_bets['Actual'] == 0]
    home_odds = 1.80  # Typical home odds
    home_pnl = len(home_wins) * (home_odds - 1) * stake - (len(home_bets) - len(home_wins)) * stake

    # Draw bets (when prob > 30% - draws are undervalued)
    draw_bets = eval_df[eval_df['Prob_Draw'] > 0.30]
    draw_wins = draw_bets[draw_bets['Actual'] == 1]
    draw_odds = 3.50  # Typical draw odds
    draw_pnl = len(draw_wins) * (draw_odds - 1) * stake - (len(draw_bets) - len(draw_wins)) * stake

    # Away bets (when prob > 50%)
    away_bets = eval_df[eval_df['Prob_Away'] > 0.50]
    away_wins = away_bets[away_bets['Actual'] == 2]
    away_odds = 2.50  # Typical away odds
    away_pnl = len(away_wins) * (away_odds - 1) * stake - (len(away_bets) - len(away_wins)) * stake

    print(f"\n--- Betting Simulation ---")
    print(f"Home Bets (>55%): {len(home_bets)} bets, {len(home_wins)} wins, P&L: ${home_pnl:.0f}")
    print(f"Draw Bets (>30%): {len(draw_bets)} bets, {len(draw_wins)} wins, P&L: ${draw_pnl:.0f}")
    print(f"Away Bets (>50%): {len(away_bets)} bets, {len(away_wins)} wins, P&L: ${away_pnl:.0f}")

    total_bets = len(home_bets) + len(draw_bets) + len(away_bets)
    total_pnl = home_pnl + draw_pnl + away_pnl
    if total_bets > 0:
        print(f"\nTotal: {total_bets} bets, P&L: ${total_pnl:.0f}, ROI: {total_pnl/(total_bets*stake)*100:.1f}%")

    # Save model with preprocessor
    model_bundle = {
        'model': model,
        'preprocessor': preprocessor,
        'features': features,
        'labels': labels
    }
    joblib.dump(model_bundle, model_path, compress=3)
    print(f"\nModel saved to {model_path}")

if __name__ == "__main__":
    train_1x2_model()
