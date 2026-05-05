import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score, mean_absolute_percentage_error
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import FunctionTransformer

# Models
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge

import sys
from pathlib import Path
current_file = Path(__file__).resolve()
project_root = current_file.parent.parent.parent
# Add the project root to sys.path
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

# Import modules
from src.preprocessing.data_pipeline import RealEstateDataPipeline
from src.preprocessing.preprocessing import get_preprocessing_pipeline


def run_model_comparison(data_path):
    # 1. Load and Clean via your Pipeline Class
    raw_df = pd.read_csv(data_path, sep=';')
    dp = RealEstateDataPipeline(appreciation_rate=0.04)
    # Define the pipeline functions
    def pipe_clean_step(df):
        return dp._clean_strings(df)

    def pipe_engineer_step(df):
        return dp._engineer_features(df)
    X, y = dp.process_training_data(raw_df)

    # 2. Split Data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 3. Define the list of models to test
    models = [
        ("Random Forest", RandomForestRegressor(n_estimators=100, random_state=42)),
        ("XGBoost", XGBRegressor(n_estimators=200, learning_rate=0.05, random_state=42)),
        ("LightGBM", LGBMRegressor(n_estimators=200, learning_rate=0.05, verbose=-1)),
        ("Ridge Linear", Ridge())
    ]

    results = []

    print(f"{'Model':<20} | {'R2 Score':<10} | {'MAE':<12} | {'MAPE':<8}")
    print("-" * 60)

    # 4. Loop through models and evaluate
    for name, model in models:
        # Create a full pipeline: Preprocessor -> Current Model
        full_pipe = Pipeline(steps=[
            ('cleaning', FunctionTransformer(pipe_clean_step)),
            ('engineering', FunctionTransformer(pipe_engineer_step)),
            ('preprocessor', get_preprocessing_pipeline()),
            ('regressor', model)
        ])

        # Train
        full_pipe.fit(X_train, y_train)

        # # Predict
        # preds = full_pipe.predict(X_test)

        # # Metrics
        # r2 = r2_score(y_test, preds)
        # mae = mean_absolute_error(y_test, preds)
        # mape = mean_absolute_percentage_error(y_test, preds)

        preds_sqft = full_pipe.predict(X_test)
        
        # Convert back to TOTAL PRICE
        actual_total_price = y_test * X_test['sqft']
        predicted_total_price = preds_sqft * X_test['sqft']

        # Calculate metrics on the REAL TOTALS
        r2 = r2_score(actual_total_price, predicted_total_price)
        mae = mean_absolute_error(actual_total_price, predicted_total_price)
        mape = mean_absolute_percentage_error(actual_total_price, predicted_total_price)

        results.append({"model": name, "r2": r2, "mae": mae, "mape": mape})
        print(f"{name:<20} | {r2: <10.4f} | ${mae:<11,.2f} | {mape:<8.2%}")

        # 5-Fold Cross Validation for MAPE
        # We use 'neg_mean_absolute_percentage_error' because sklearn optimises for higher values
        # cv_scores = cross_val_score(full_pipe, X, y, cv=5, scoring='neg_mean_absolute_percentage_error')
        # mean_mape = -cv_scores.mean()

        # print(f"Model Robustness: Average MAPE is {mean_mape:.2%}")

    return results

if __name__ == "__main__":
    DATA_PATH = r"../../data/alloy_data.csv"
    run_model_comparison(DATA_PATH)
