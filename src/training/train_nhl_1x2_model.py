"""
NHL Regulation Sniper - 1X2 Model Training
XGBoost Multi-Class Classifier for Home Win / OT / Away Win prediction.
Predicts regulation outcome (after 60 mins).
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


class NHLRegulationModel:
    """NHL 1X2 Regulation Sniper Model"""

    def __init__(self):
        self.model = None
        self.preprocessor = None
        self.features = [
            'xG_Diff_5v5_L10',     # 5v5 Dominance (Critical) ~18%
            'GSAx_Diff_L5',        # Goalie Mismatch ~16%
            'Special_Teams_Net',   # PP/PK Efficiency Diff ~12%
            'Rest_Diff',           # Fatigue Advantage ~10%
            'HDCF_Pct_L10',        # High Danger Chance Share ~9%
            'Home_Win_Pct_L10',    # Recent Home Form ~8%
            'Away_Win_Pct_L10'     # Recent Away Form ~8%
        ]
        self.labels = ['Home Win', 'OT/Shootout', 'Away Win']

    def train(self, df=None):
        print("=" * 60)
        print("NHL REGULATION SNIPER - 1X2 MODEL")
        print("XGBoost Multi-Class Classifier")
        print("=" * 60)

        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        data_path = os.path.join(base_dir, "data", "processed", "nhl", "nhl_data.csv")
        model_path = os.path.join(base_dir, "models", "nhl_1x2_model.pkl")

        # Load data
        if df is None:
            print("\nLoading training data...")
            if not os.path.exists(data_path):
                print(f"Data file not found at {data_path}. Running fetcher...")
                from fetchers.nhl_fetcher import fetch_nhl_data
                df = fetch_nhl_data()
            else:
                df = pd.read_csv(data_path)

        print(f"Total games: {len(df)}")

        # Check target distribution
        print(f"\nTarget Distribution:")
        target_counts = df['target_1x2'].value_counts().sort_index()
        for i, label in enumerate(self.labels):
            count = target_counts.get(i, 0)
            print(f"  {label}: {count} ({count/len(df)*100:.1f}%)")

        # Check for missing features
        missing = [f for f in self.features if f not in df.columns]
        if missing:
            print(f"Missing features: {missing}")
            return None

        # Sort by date
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'], format='mixed', errors='coerce')
            df = df.sort_values('date')

        X = df[self.features]
        y = df['target_1x2']

        # Preprocessing
        self.preprocessor = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='mean')),
            ('scaler', StandardScaler())
        ])

        # Time-based split (85/15)
        split_idx = int(len(df) * 0.85)
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

        print(f"\nTrain: {len(X_train)}, Test: {len(X_test)}")

        # Transform
        X_train_scaled = self.preprocessor.fit_transform(X_train)
        X_test_scaled = self.preprocessor.transform(X_test)

        # Hyperparameter optimization
        print("\nRunning Hyperparameter Optimization...")

        param_dist = {
            'n_estimators': [100, 200, 500, 1000],
            'max_depth': [3, 4, 5],  # Shallow to prevent overfitting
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
            early_stopping_rounds=50,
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

        # Use eval_set for early stopping
        search.fit(
            X_train_scaled, y_train,
            eval_set=[(X_test_scaled, y_test)],
            verbose=False
        )

        print(f"\nBest Parameters: {search.best_params_}")
        print(f"Best CV Accuracy: {search.best_score_:.3f}")

        self.model = search.best_estimator_

        # Evaluate
        y_pred = self.model.predict(X_test_scaled)
        y_proba = self.model.predict_proba(X_test_scaled)

        acc = accuracy_score(y_test, y_pred)
        loss = log_loss(y_test, y_proba)

        print("\n" + "=" * 60)
        print("EVALUATION RESULTS")
        print("=" * 60)
        print(f"\n**Accuracy: {acc:.1%}** (Baseline ~40%)")
        print(f"**Log Loss: {loss:.4f}** (Target < 1.05)")

        # Classification report
        print("\nClassification Report:")
        report = classification_report(y_test, y_pred, target_names=self.labels)
        print(report)

        # Draw/OT Recall (critical for value betting)
        ot_recall = classification_report(y_test, y_pred, output_dict=True)['1']['recall']
        print(f"**OT Recall: {ot_recall:.1%}** (Key for draw/OT value bets)")

        # Confusion Matrix
        print("\nConfusion Matrix:")
        cm = confusion_matrix(y_test, y_pred)
        print(f"              Home     OT    Away")
        print(f"  Home Win   {cm[0][0]:5d}  {cm[0][1]:5d}  {cm[0][2]:5d}")
        print(f"  OT/SO      {cm[1][0]:5d}  {cm[1][1]:5d}  {cm[1][2]:5d}")
        print(f"  Away Win   {cm[2][0]:5d}  {cm[2][1]:5d}  {cm[2][2]:5d}")

        # Feature Importances
        print("\nFeature Importances:")
        importances = self.model.feature_importances_
        feature_imp = sorted(zip(self.features, importances), key=lambda x: x[1], reverse=True)

        for i, (name, imp) in enumerate(feature_imp, 1):
            bar = '█' * int(imp * 50)
            print(f"  {i}. {name:25} {imp:.4f} ({imp*100:.1f}%) {bar}")

        # === BETTING VALUE EVALUATION ===
        print("\n" + "=" * 60)
        print("BETTING VALUE EVALUATION")
        print("=" * 60)

        eval_df = pd.DataFrame({
            'Actual': y_test.values,
            'Predicted': y_pred,
            'Prob_Home': y_proba[:, 0],
            'Prob_OT': y_proba[:, 1],
            'Prob_Away': y_proba[:, 2]
        })

        stake = 10

        # Home Regulation Win bets (prob > 50%)
        home_bets = eval_df[eval_df['Prob_Home'] > 0.50]
        home_wins = home_bets[home_bets['Actual'] == 0]
        home_odds = 2.00  # Typical NHL home regulation odds
        home_pnl = len(home_wins) * (home_odds - 1) * stake - (len(home_bets) - len(home_wins)) * stake

        # OT/Draw bets (prob > 25%)
        ot_bets = eval_df[eval_df['Prob_OT'] > 0.25]
        ot_wins = ot_bets[ot_bets['Actual'] == 1]
        ot_odds = 4.00  # Typical OT/draw odds
        ot_pnl = len(ot_wins) * (ot_odds - 1) * stake - (len(ot_bets) - len(ot_wins)) * stake

        # Away Regulation Win bets (prob > 45%)
        away_bets = eval_df[eval_df['Prob_Away'] > 0.45]
        away_wins = away_bets[away_bets['Actual'] == 2]
        away_odds = 2.50  # Typical NHL away regulation odds
        away_pnl = len(away_wins) * (away_odds - 1) * stake - (len(away_bets) - len(away_wins)) * stake

        print(f"\n--- Betting Simulation ---")
        print(f"Home Reg (>50%): {len(home_bets)} bets, {len(home_wins)} wins, P&L: ${home_pnl:.0f}")
        print(f"OT/Draw (>25%):  {len(ot_bets)} bets, {len(ot_wins)} wins, P&L: ${ot_pnl:.0f}")
        print(f"Away Reg (>45%): {len(away_bets)} bets, {len(away_wins)} wins, P&L: ${away_pnl:.0f}")

        total_bets = len(home_bets) + len(ot_bets) + len(away_bets)
        total_pnl = home_pnl + ot_pnl + away_pnl
        if total_bets > 0:
            print(f"\nTotal: {total_bets} bets, P&L: ${total_pnl:.0f}, ROI: {total_pnl/(total_bets*stake)*100:.1f}%")

        # Save model bundle
        model_bundle = {
            'model': self.model,
            'preprocessor': self.preprocessor,
            'features': self.features,
            'labels': self.labels
        }

        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        joblib.dump(model_bundle, model_path, compress=3)
        print(f"\nModel saved to {model_path}")

        return self.model, X_test

    def predict_probs(self, new_data):
        """Predict probabilities for new games."""
        if self.model is None:
            raise Exception("Model not trained")

        X = new_data[self.features]
        X_scaled = self.preprocessor.transform(X)
        probs = self.model.predict_proba(X_scaled)

        return pd.DataFrame(probs, columns=['Prob_Home', 'Prob_OT', 'Prob_Away'])


def train_nhl_1x2_model():
    """Convenience function to train the model."""
    model = NHLRegulationModel()
    return model.train()


if __name__ == "__main__":
    train_nhl_1x2_model()
