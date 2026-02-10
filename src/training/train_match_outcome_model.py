"""
Improved Match Outcome Model Training Script
Uses refined feature set with Elo + Betting Odds as anchor
Includes confidence threshold for high-accuracy predictions
"""

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
import joblib
import os

def train_match_outcome_model():
    print("=" * 60)
    print("MATCH OUTCOME MODEL - REFINED 11-FEATURE SET")
    print("=" * 60)

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, "data", "processed", "training_data_match_outcome.csv")

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found at {data_path}. Please run preprocessing first.")

    df = pd.read_csv(data_path)
    df['date'] = pd.to_datetime(df['date']).dt.normalize()
    df = df.sort_values('date')

    print(f"\nTotal games: {len(df)}")
    print("\nClass Distribution:")
    print(df['Target'].value_counts().sort_index())

    # =========================================================
    # LOAD BETTING ODDS DATA
    # =========================================================
    odds_path = os.path.join(base_dir, "data", "processed", "betting_odds.csv")
    if os.path.exists(odds_path):
        print("\nLoading betting odds data...")
        odds_df = pd.read_csv(odds_path)
        odds_df['date'] = pd.to_datetime(odds_df['date']).dt.normalize()

        # Merge on date, home_team, away_team
        df = pd.merge(
            df,
            odds_df[['date', 'home_team', 'away_team', 'home_prob', 'draw_prob', 'away_prob', 'favorite_prob', 'odds_home_edge']],
            on=['date', 'home_team', 'away_team'],
            how='left'
        )
        odds_matched = df['home_prob'].notna().sum()
        print(f"Matched {odds_matched}/{len(df)} games with odds ({odds_matched/len(df)*100:.1f}%)")

        # Fill missing odds with neutral values
        df['home_prob'] = df['home_prob'].fillna(0.40)
        df['draw_prob'] = df['draw_prob'].fillna(0.28)
        df['away_prob'] = df['away_prob'].fillna(0.32)
        df['favorite_prob'] = df['favorite_prob'].fillna(0.40)
        df['odds_home_edge'] = df['odds_home_edge'].fillna(0.08)
    else:
        print("\nWARNING: Betting odds not found. Run fetch_betting_odds.py first!")
        df['home_prob'] = 0.40
        df['draw_prob'] = 0.28
        df['away_prob'] = 0.32
        df['favorite_prob'] = 0.40
        df['odds_home_edge'] = 0.08

    # =========================================================
    # FEATURE ENGINEERING - User's Refined 11-Feature Set
    # =========================================================
    print("\nEngineering refined feature set...")

    # --- 1. THE ANCHOR (Quality) ---
    # Elo_Diff should already be in data from preprocessing
    if 'Elo_Diff' not in df.columns:
        print("WARNING: Elo_Diff not found. Run add_elo_to_training.py first!")
        df['Elo_Diff'] = 0

    # --- 2. UNDERLYING PERFORMANCE (The Engine) ---
    df['xG_Diff'] = df['Home_Avg_xG_L5'] - df['Away_Avg_xG_L5']

    # xGA_Diff (proxy: use Goals Against as proxy for xGA)
    df['xGA_Diff'] = df['Home_Avg_GA_L5'] - df['Away_Avg_GA_L5']

    # Shots on Target difference
    df['SoT_Diff'] = df['Home_Avg_SoT_L5'] - df['Away_Avg_SoT_L5']

    # --- 3. ACTUAL RESULTS (The Scoreboard) ---
    # Net goals difference: (GF-GA)_home - (GF-GA)_away
    df['Home_Net_Goals'] = df['Home_Avg_GF_L5'] - df['Home_Avg_GA_L5']
    df['Away_Net_Goals'] = df['Away_Avg_GF_L5'] - df['Away_Avg_GA_L5']
    df['Net_Goals_Diff'] = df['Home_Net_Goals'] - df['Away_Net_Goals']

    # Streak difference
    df['Streak_Diff'] = df['Home_Streak'] - df['Away_Streak']

    # Points Per Game difference (From Preprocessing)
    if 'Points_Per_Game_L5_Diff' not in df.columns:
        print("WARNING: Points_Per_Game_L5_Diff not found (filling with 0)")
        df['Points_Per_Game_L5_Diff'] = 0


    # --- 4. CONTEXT & STYLE ---
    # Note: Rest_Diff removed from features (would require schedule data)

    # Possession difference
    df['Poss_Diff'] = df['Home_Avg_Poss_L5'] - df['Away_Avg_Poss_L5']

    # Conversion difference (shooting efficiency)
    df['Home_Conversion'] = df['Home_Avg_GF_L5'] / df['Home_Avg_Sh_L5'].replace(0, 1)
    df['Away_Conversion'] = df['Away_Avg_GF_L5'] / df['Away_Avg_Sh_L5'].replace(0, 1)
    df['Conversion_Diff'] = df['Home_Conversion'] - df['Away_Conversion']

    # --- 5. HISTORY ---
    # H2H ratios
    total_h2h = df['H2H_Home_Wins_L5'] + df['H2H_Away_Wins_L5'] + df['H2H_Draws_L5'] + 0.01
    df['H2H_Home_Dominance'] = df['H2H_Home_Wins_L5'] / total_h2h
    df['H2H_Draw_Rate'] = df['H2H_Draws_L5'] / total_h2h

    # =========================================================
    # FEATURE SELECTION - With Betting Odds Features
    # =========================================================
    feature_cols = [
        # 1. BETTING ODDS (Most Powerful Features!)
        'home_prob',        # Bookmaker implied home win probability
        'draw_prob',        # Bookmaker implied draw probability
        'away_prob',        # Bookmaker implied away win probability
        'favorite_prob',    # How strong is the favorite
        'odds_home_edge',   # Home advantage per bookmakers

        # 2. Anchor (Quality)
        'Elo_Diff',

        # 3. Performance Engine
        'xG_Diff',          # Attack quality (~15%)
        'xGA_Diff',         # Defense solidity (~10%)
        'SoT_Diff',         # Pressure/intensity (~8%)

        # 4. Form & Results
        'Points_Per_Game_L5_Diff', # Form Momentum
        'Net_Goals_Diff',   # Killer instinct (~12%)
        'Streak_Diff',      # Momentum (~5%)

        # 5. Context
        'Poss_Diff',        # Style/tempo (~5%)
        'Conversion_Diff',  # Finishing luck (~4%)

        # 6. History
        'H2H_Home_Dominance',  # (~6%)
        'H2H_Draw_Rate',       # Helps predict draws
    ]

    print(f"\nFeatures ({len(feature_cols)}):")
    for i, f in enumerate(feature_cols, 1):
        print(f"  {i}. {f}")

    # =========================================================
    # PREPARE DATA
    # =========================================================
    X = df[feature_cols].copy()
    y = df['Target']

    # Handle missing values
    if X.isnull().any().any():
        print(f"\nFilling {X.isnull().sum().sum()} missing values with 0")
        X = X.fillna(0)

    # Time-based split (80/20)
    split_idx = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    print(f"\nTrain: {len(X_train)}, Test: {len(X_test)}")
    print(f"Train distribution: {y_train.value_counts().sort_index().to_dict()}")
    print(f"Test distribution: {y_test.value_counts().sort_index().to_dict()}")

    # =========================================================
    # HYPERPARAMETER OPTIMIZATION
    # =========================================================
    print("\nRunning Hyperparameter Optimization (RandomizedSearch)...")

    # Define weighting strategy
    # "balanced" often helps, or we can let the search tune scale_pos_weight for binary,
    # but for multi-class XGBoost, weights are passed via fit()
    sample_weights_train = compute_sample_weight(class_weight='balanced', y=y_train)

    # Parameter grid
    param_dist = {
        'n_estimators': [100, 200, 300, 400],
        'max_depth': [3, 4, 5, 6],
        'learning_rate': [0.01, 0.03, 0.05, 0.1],
        'min_child_weight': [1, 3, 5, 7],
        'subsample': [0.6, 0.7, 0.8, 0.9],
        'colsample_bytree': [0.6, 0.7, 0.8, 0.9],
        'gamma': [0, 0.1, 0.2, 0.3],
        'reg_alpha': [0, 0.01, 0.1, 1],
        'reg_lambda': [0.1, 1, 3, 5]
    }

    xgb_clf = xgb.XGBClassifier(
        objective='multi:softprob',
        num_class=3,
        eval_metric='mlogloss',
        seed=42,
        n_jobs=-1
    )

    # Stratified K-Fold for better validation accuracy
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    random_search = RandomizedSearchCV(
        estimator=xgb_clf,
        param_distributions=param_dist,
        n_iter=20,  # 20 iterations to keep it reasonably fast
        scoring='accuracy',
        cv=cv,
        verbose=1,
        random_state=42,
        n_jobs=-1
    )

    # Fit search (We can't easily pass sample_weights to CV split in standard sklearn API
    # without fit_params for each split, but we can pass it globally if supported.
    # XGBClassifier supports sample_weight in fit. RandomizedSearch passes kwargs to fit.)

    random_search.fit(X_train, y_train, sample_weight=sample_weights_train)

    print("\nBest Parameters found:")
    print(random_search.best_params_)
    print(f"Best CV Accuracy: {random_search.best_score_:.4f}")

    # Use best model
    model = random_search.best_estimator_

    # =========================================================
    # EVALUATION
    # =========================================================
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"\n**Overall Accuracy: {accuracy:.4f}**")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Home Win', 'Draw', 'Away Win']))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    # Feature importance
    print("\nFeature Importances:")
    importances = pd.DataFrame({
        'Feature': feature_cols,
        'Importance': model.feature_importances_
    }).sort_values('Importance', ascending=False)

    for _, row in importances.iterrows():
        bar = '█' * int(row['Importance'] * 50)
        print(f"  {row['Feature']:25s} {row['Importance']:.3f} {bar}")

    # =========================================================
    # CONFIDENCE THRESHOLD EVALUATION
    # =========================================================
    print("\n" + "=" * 60)
    print("CONFIDENCE THRESHOLD ANALYSIS")
    print("=" * 60)

    y_prob = model.predict_proba(X_test)
    max_confidence = y_prob.max(axis=1)

    thresholds = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65]
    print("\n  Threshold | Matches | Accuracy | Coverage")
    print("  " + "-" * 45)

    for thresh in thresholds:
        mask = max_confidence >= thresh
        n_matches = mask.sum()
        if n_matches > 0:
            acc = accuracy_score(y_test[mask], y_pred[mask])
            coverage = n_matches / len(y_test) * 100
            print(f"    {thresh:.0%}     |  {n_matches:4d}   |  {acc:.1%}   |  {coverage:.1f}%")

    # Best threshold analysis
    print("\n--- High-Confidence Predictions (>55% conf) ---")
    high_conf_mask = max_confidence >= 0.55
    if high_conf_mask.sum() > 0:
        high_conf_acc = accuracy_score(y_test[high_conf_mask], y_pred[high_conf_mask])
        print(f"Matches: {high_conf_mask.sum()}")
        print(f"**Accuracy: {high_conf_acc:.1%}**")
    else:
        print("No high-confidence predictions found.")

    # =========================================================
    # SAVE MODEL
    # =========================================================
    models_dir = os.path.join(base_dir, "models")
    os.makedirs(models_dir, exist_ok=True)

    joblib.dump(model, os.path.join(models_dir, "match_outcome_model.pkl"), compress=3)
    print(f"\nModel saved to {models_dir}/match_outcome_model.pkl")


if __name__ == "__main__":
    train_match_outcome_model()
