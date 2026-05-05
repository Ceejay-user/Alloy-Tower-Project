import mlflow
import mlflow.sklearn
import pandas as pd
import shap
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, r2_score, mean_absolute_percentage_error
from sklearn.model_selection import train_test_split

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

dp = RealEstateDataPipeline(appreciation_rate=0.04)
# Define the pipeline functions
def pipe_clean_step(df):
    return dp._clean_strings(df)

def pipe_engineer_step(df):
    return dp._engineer_features(df)

DATA_PATH = r"../../data/alloy_data.csv"

# The training and logging function
def train_and_log():
    # 1. Setup MLflow
    mlflow.set_tracking_uri('http://127.0.0.1:5000')
    mlflow.set_experiment("Alloy_Tower_Valuation")
    
    with mlflow.start_run(run_name="RandomForest_Final_Production"):
        # 2. Data Preparation:
        # Use the class to get 'y' (The Adjusted Price)
        # Pass the RAW 'X' into the pipeline
        raw_df = pd.read_csv(DATA_PATH, sep=';')
        X, y = dp.process_training_data(raw_df)
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # 3. Build Full Pipeline (Preprocessor + Winning Model)
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        full_pipeline = Pipeline(steps=[
            ('cleaning', FunctionTransformer(pipe_clean_step)),
            ('engineering', FunctionTransformer(pipe_engineer_step)),
            ('preprocessor', get_preprocessing_pipeline()),
            ('regressor', model)
        ])

        # 4. Fit Model
        full_pipeline.fit(X_train, y_train)
        
        # 5. Log Metrics
        preds = full_pipeline.predict(X_test)
        metrics = {
            "r2": r2_score(y_test, preds),
            "mae": mean_absolute_error(y_test, preds),
            "mape": mean_absolute_percentage_error(y_test, preds)
        }
        mlflow.log_metrics(metrics)
        mlflow.log_param("model_type", "RandomForest")
        mlflow.log_param("Initial features", list(X.columns))

        # 6. SHAP Explainability
        # We need to explain the model using the TRANSFORMED data
        cleaning_step = full_pipeline.named_steps['cleaning']
        engineering_step = full_pipeline.named_steps['engineering']
        preprocessor = full_pipeline.named_steps['preprocessor']

        # 2. Manually "Flow" X_test through the first two baked-in steps
        # This creates the columns: 'living_ratio', 'age_bin', etc.
        X_test_cleaned = cleaning_step.transform(X_test)
        X_test_engineered = engineering_step.transform(X_test_cleaned)
        X_test_transformed = preprocessor.transform(X_test_engineered)
        
        # Get feature names after transformation for the plots
        numeric_cols = [
        'sqft', 'lot_size_sqft', 'bedrooms',
        'bathrooms', 'latitude', 'longitude', 
        'bath_per_bed', 'living_ratio', 'is_multi_unit_complex'
        ]
        target_encode_cols = ['zip_code', 'city', 'county']
        ohe_names = preprocessor.named_transformers_['one_hot'].get_feature_names_out()
        feature_names = (numeric_cols + target_encode_cols + list(ohe_names))
        mlflow.log_param("training_features_list", feature_names)

        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test_transformed)

        # Plot 1: Summary Plot
        plt.figure(figsize=(10, 6))
        shap.summary_plot(shap_values, X_test_transformed, feature_names=feature_names, show=False)
        plt.tight_layout()
        plt.savefig("shap_summary.png")
        mlflow.log_artifact("shap_summary.png")
        plt.close()

        # Plot 2: Feature Importance (Bar)
        plt.figure(figsize=(10, 6))
        shap.summary_plot(shap_values, X_test_transformed, feature_names=feature_names, plot_type="bar", show=False)
        plt.tight_layout()
        plt.savefig("shap_importance.png")
        mlflow.log_artifact("shap_importance.png")
        plt.close()

        # 7. Log the Model (The Pipeline)
        # This saves the cleaning logic AND the model in one artifact
        mlflow.sklearn.log_model(
            sk_model=full_pipeline, 
            artifact_path="valuation_pipeline"
        )
        
        print("Model, metrics, and SHAP plots successfully logged to MLflow.")

if __name__ == "__main__":
    train_and_log()
