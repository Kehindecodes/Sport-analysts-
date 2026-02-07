import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import joblib
import os

def train_model():
    print("Loading training data...")

    # Determine project root
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, "data", "processed", "training_data.csv")

    try:
        df = pd.read_csv(data_path)
    except FileNotFoundError:
        print(f"Training data not found at {data_path}. Run preprocessing first.")
        return

    print(f"Data shape: {df.shape}")

    # Define features and target
    features = [
        'Avg_Shots_per_90_L5',
        'pos',
        'Is_Starter',
        'Team_xG_Avg_L5',
        'Team_Poss_Avg_L5',
        'Opponent_GA_Avg_L5',
        'Opponent_Pressing_Avg_L5',
        'Is_Home',
        'Is_Penalty_Taker',
        'league' # Added league
    ]
    target = 'Performance_Sh'

    # Filter for columns
    X = df[features]
    y = df[target]

    # Preprocessing Pipeline
    # Categorical features: 'pos', 'league'
    # Numerical features: Others

    categorical_features = ['pos', 'league']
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

    # Model Pipeline with RandomForest (will be tuned)
    base_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(random_state=42, n_jobs=-1))
    ])

    # Hyperparameter tuning
    param_dist = {
        'regressor__n_estimators': [100, 200, 300],
        'regressor__max_depth': [10, 15, 20, None],
        'regressor__min_samples_split': [2, 5, 10],
        'regressor__min_samples_leaf': [1, 2, 4],
    }

    # Split data (Time-based)
    # Ensure data is sorted by date
    if 'date' in df.columns:
        df = df.sort_values('date')

    # Split 80/20
    split_idx = int(len(df) * 0.8)
    X_train = X.iloc[:split_idx]
    X_test = X.iloc[split_idx:]
    y_train = y.iloc[:split_idx]
    y_test = y.iloc[split_idx:]

    print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

    print("Training model with hyperparameter tuning...")
    search = RandomizedSearchCV(
        base_pipeline,
        param_distributions=param_dist,
        n_iter=20,
        cv=3,
        scoring='neg_mean_absolute_error',
        random_state=42,
        n_jobs=-1,
        verbose=1
    )
    search.fit(X_train, y_train)

    print(f"\nBest Parameters: {search.best_params_}")
    print(f"Best CV MAE: {-search.best_score_:.4f}")

    model = search.best_estimator_

    # Predictions
    y_pred = model.predict(X_test)

    # Evaluation
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print("-" * 30)
    print("Model Evaluation:")
    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2 Score: {r2:.4f}")
    print("-" * 30)

    # Feature Importance (Extract from pipeline)
    regressor = model.named_steps['regressor']

    # Get feature names from preprocessor
    try:
        feature_names = model.named_steps['preprocessor'].get_feature_names_out()
    except AttributeError:
        # Fallback for older sklearn versions or if get_feature_names_out not available
        feature_names = numerical_features + list(model.named_steps['preprocessor'].named_transformers_['cat'].named_steps['onehot'].get_feature_names_out(categorical_features))


    importances = regressor.feature_importances_
    feature_importance_df = pd.DataFrame({'feature': feature_names, 'importance': importances})
    feature_importance_df = feature_importance_df.sort_values(by='importance', ascending=False)

    print("\nTop 10 Feature Importances:")
    print(feature_importance_df.head(10))

    # Save model
    models_dir = os.path.join(base_dir, "models")
    os.makedirs(models_dir, exist_ok=True)
    model_path = os.path.join(models_dir, "shot_prediction_model.pkl")
    joblib.dump(model, model_path, compress=3)
    print(f"\nModel saved to {model_path}")

if __name__ == "__main__":
    train_model()
