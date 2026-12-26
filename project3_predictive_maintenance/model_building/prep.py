import os
import pandas as pd
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import StandardScaler

def clean_and_prepare_data():
    try:
        # Define paths to project output directories
        deployment_dir = "project3_predictive_maintenance/deployment"
        data_splits_dir = "project3_predictive_maintenance/data_splits"

        # Ensure pipeline output directories exist robustly
        os.makedirs(deployment_dir, exist_ok=True)
        os.makedirs(data_splits_dir, exist_ok=True)

        raw_data_path = "project3_predictive_maintenance/data/engine_data.csv"

        # Load raw dataset, ignoring malformed rows containing parsing issues
        df = pd.read_csv(raw_data_path, on_bad_lines="skip")

        # Clean duplicate rows if any exist
        df = df.drop_duplicates()

        # Separate predictive features from the target variable
        X = df.drop(columns=["Engine Condition"])
        y = df["Engine Condition"]

        # Partition the dataset into stratified 80% train and 20% test splits
        X_train_raw, X_test_raw, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        # Define numeric continuous features
        numeric_features = X.columns.tolist()

        # Create a Column Transformer to scale continuous physical engine sensors
        preprocessor = make_column_transformer(
            (StandardScaler(), numeric_features),
            remainder="passthrough"
        )

        # Fit preprocessor on training features and apply scaling to both splits
        X_train_transformed = preprocessor.fit_transform(X_train_raw)
        X_test_transformed = preprocessor.transform(X_test_raw)

        # Format scaled features back to clean pandas DataFrames
        feature_names = preprocessor.get_feature_names_out()
        X_train = pd.DataFrame(X_train_transformed, columns=feature_names)
        X_test = pd.DataFrame(X_test_transformed, columns=feature_names)

        # Export the fitted preprocessor for deployment/predictions
        joblib.dump(preprocessor, os.path.join(deployment_dir, "preprocessor.joblib"))

        # Save training and testing CSV data splits locally
        X_train.to_csv(os.path.join(data_splits_dir, "Xtrain.csv"), index=False)
        X_test.to_csv(os.path.join(data_splits_dir, "Xtest.csv"), index=False)
        y_train.to_csv(os.path.join(data_splits_dir, "ytrain.csv"), index=False)
        y_test.to_csv(os.path.join(data_splits_dir, "ytest.csv"), index=False)

        print("\nSuccessfully completed data preparation pipeline:")
        print(f"  - Preprocessor pipeline saved successfully to {deployment_dir}/preprocessor.joblib")
        print(f"  - Processed data splits (Xtrain, ytrain, Xtest, ytest) successfully saved to local workspace repository at: {data_splits_dir}/")
        print(f"  - Train features shape: {X_train.shape} | Test features shape: {X_test.shape}\n")
        
        print("\n[DATA_PREPARATION] ✓ Success : Data splits stratified, scaled, and preprocessor serialized successfully.\n")
    except Exception as e:
        print(f"\n[DATA_PREPARATION] ✗ Failure : Data preparation pipeline failed. Error details: {e}\n")

if __name__ == "__main__":
    clean_and_prepare_data()
