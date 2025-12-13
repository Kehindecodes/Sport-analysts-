import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score, classification_report
import joblib
import os

def train_btts_model():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, "data", "processed", "training_data_btts.csv")
    model_path = os.path.join(base_dir, "models", "btts_model.pkl")

    print("Loading training data...")
    if not os.path.exists(data_path):
        print(f"Data file not found at {data_path}. Please run preprocessing first.")
        return

    df = pd.read_csv(data_path)

    # Features - IMPROVED VERSION with reverse metrics and fail-to-score
    features = [
        # Core features
        'is_home',
        'home_xg_last5_avg',          # Home Attack Strength
        'away_xga_last5_avg',         # Away Defense Weakness (how much they concede)
        'home_btts_last10_pct',       # Historical Trend
        'away_btts_last5_away_pct',   # Specific Context
        'home_possession_diff_last5',

        # NEW: Reverse Metrics (balancing the pitch)
        'home_xga_last5_avg',         # Home Defense Weakness
        'away_xg_last5_avg',          # Away Attack Strength

        # NEW: Fail to Score metrics
        'home_fts_last5_pct',         # How often Home blanks
        'away_fts_last5_pct',         # How often Away blanks

        # NEW: Combined scoring/conceding trends
        'home_goals_against_last5',   # Home conceding
        'away_goals_against_last5',   # Away conceding

        # League context
        'league'
    ]

    target = 'btts'

    # Check for missing columns
    missing_cols = [col for col in features if col not in df.columns]
    if missing_cols:
        print(f"Missing columns: {missing_cols}")
        return

    X = df[features]
    y = df[target]

    # Time-based split (assuming data is sorted by date)
    # Sort by date just in case
    if 'date' in df.columns:
        df = df.sort_values('date')
        X = df[features]
        y = df[target]

    # Preprocessing Pipeline
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline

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

    # Split
    # Use last 20% for testing
    split_idx = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    print(f"Training set size: {len(X_train)}")
    print(f"Test set size: {len(X_test)}")

    # Train RandomForest
    print("Training RandomForest model...")
    model = Pipeline(steps=[('preprocessor', preprocessor),
                            ('classifier', RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42))])

    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print("\nModel Evaluation:")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred):.4f}")
    print(f"Recall: {recall_score(y_test, y_pred):.4f}")
    print(f"ROC AUC: {roc_auc_score(y_test, y_prob):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Save model
    joblib.dump(model, model_path, compress=3)
    print(f"Model saved to {model_path}")

if __name__ == "__main__":
    train_btts_model()
