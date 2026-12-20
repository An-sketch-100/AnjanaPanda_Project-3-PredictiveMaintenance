import os
import json
import joblib
import inspect
import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    BaggingClassifier,
    RandomForestClassifier,
    AdaBoostClassifier,
    GradientBoostingClassifier
)
import xgboost as xgb
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import (
    classification_report, f1_score, recall_score, precision_score, accuracy_score, roc_auc_score
)
import mlflow
import urllib.request

# =====================================================================
# STEP 1: MLFLOW TRACKING SERVER REGISTRATION
# =====================================================================
# Define the destination network address for the local MLflow UI running inside our environment.
tracking_url = "http://127.0.0.1:5001"
try:
    # Perform a programmatic network request (ping) to check if the tracking server is listening.
    # Setting a strict timeout ensures the initialization doesn't hang if port 5001 is closed.
    urllib.request.urlopen(tracking_url, timeout=2)
    mlflow.set_tracking_uri(tracking_url)
    print(f"[MLFLOW] Connected to tracking server at {tracking_url}")
except Exception as e:
    # If connection fails, redirect logging to standard local storage within the file system ('./mlruns')
    print(f"[MLFLOW] Tracking server on port 5001 not active ({e}). Defaulting to file system logging.")

# Configure the unified experiment workspace name to organize and isolate all execution runs
mlflow.set_experiment("Engine_Predictive_Maintenance")

# Enable sklearn autologging to capture all GridSearchCV iterations as nested trials
mlflow.sklearn.autolog(max_tuning_runs=None)
print("[MLFLOW] Autologging successfully enabled. All grid search combinations will now be recorded!")

def run_model_building_pipeline():
    # =====================================================================
    # STEP 2: LOAD PREPROCESSED DATA SPLITS
    # =====================================================================
    # Read the standardized dataset splits outputted by the data preparation step (prep.py)
    # These matrices are scaled and pre-encoded to ensure model compatibility
    splits_dir = "project3_predictive_maintenance/data_splits"
    X_train = pd.read_csv(os.path.join(splits_dir, "Xtrain.csv"))
    X_test = pd.read_csv(os.path.join(splits_dir, "Xtest.csv"))
    y_train = pd.read_csv(os.path.join(splits_dir, "ytrain.csv")).values.ravel()
    y_test = pd.read_csv(os.path.join(splits_dir, "ytest.csv")).values.ravel()

    # =====================================================================
    # STEP 3: DYNAMIC CLASS IMBALANCE CALCULATION
    # =====================================================================
    # Calculate the exact ratio of safe/normal classes (0) to failure classes (1).
    # This allows us to pass a dynamic scale factor ('scale_pos_weight') directly to boosting
    # models like XGBoost, forcing the optimization algorithm to penalize minority class errors more.
    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    scale_pos_weight = neg_count / pos_count
    print(f"Dataset Balance Verification -> Normal (0): {neg_count} | Faulty (1): {pos_count}. Factor: {scale_pos_weight:.4f}")

    # =====================================================================
    # STEP 4: DEFINE ALL 6 BASELINE CANDIDATE CLASSIFIERS
    # =====================================================================
    # Initialize 6 diverse machine learning architectures ranging from single decision trees
    # to bootstrap ensemble algorithms and advanced gradient boosting networks.
    # Class balance configurations are mapped wherever native algorithms support them.
    base_models = {
        "DecisionTree": DecisionTreeClassifier(random_state=42, class_weight='balanced'),
        "Bagging": BaggingClassifier(random_state=42),
        "RandomForest": RandomForestClassifier(random_state=42, class_weight='balanced'),
        "AdaBoost": AdaBoostClassifier(random_state=42),
        "GradientBoosting": GradientBoostingClassifier(random_state=42),
        "XGBoost": xgb.XGBClassifier(scale_pos_weight=scale_pos_weight, random_state=42, eval_metric='logloss')
    }

    # =====================================================================
    # STEP 5: EVALUATE BASELINES VIA CV (STRICTLY ON TRAIN DATA)
    # =====================================================================
    # Loop over all 6 base models and perform 3-fold cross-validation on the training set.
    # This ensures we avoid data leakage and measure the true generalizability of raw configs.
    print("\n--- Evaluating Baseline Models (using Cross-Validation on Train Data only) ---")
    baseline_cv_f1s = {}
    for name, model in base_models.items():
        # Track each evaluation as a nested run inside MLflow under the Baseline identifier
        with mlflow.start_run(run_name=f"{name}_Baseline", nested=True):
            # Perform CV using F1-Score as the primary predictive metric
            cv_scores = cross_val_score(model, X_train, y_train, cv=3, scoring='f1', n_jobs=-1)
            mean_cv_f1 = np.mean(cv_scores)

            # Fit the classifier on the training split to expose configuration states
            model.fit(X_train, y_train)

            # Record telemetry parameters and metrics with MLflow
            mlflow.log_param("model_type", name)
            mlflow.log_param("tuned", "False")
            mlflow.log_metric("mean_cv_f1", mean_cv_f1)

            # Store scores in local dictionary for downstream sorting
            baseline_cv_f1s[name] = mean_cv_f1
            print(f"  {name:16} | Mean Train CV-F1: {mean_cv_f1:.4f}")

    # =====================================================================
    # STEP 6: DYNAMICALLY CHOOSE THE TOP 3 BASELINES FOR TUNING
    # =====================================================================
    # Programmatically sort baseline performance rankings and isolate the top 3 best classifiers.
    # Tuning only these models conserves CI/CD execution time and narrows our search on strong candidates.
    sorted_baselines = sorted(baseline_cv_f1s.items(), key=lambda x: x[1], reverse=True)
    top_3_baseline_names = [name for name, _ in sorted_baselines[:3]]
    print(f"\nTop 3 Baseline Models Selected for Tuning: {top_3_baseline_names}")

    # =====================================================================
    # STEP 7: DEFINE HYPERPARAMETER GRID TUNING SPACE
    # =====================================================================
    # Create parameterized tuning spaces corresponding to each classifier type
    # to refine structure limits, control learning pace, and optimize split criteria.
    all_tuning_grids = {
        "DecisionTree": {
            'max_depth': [5, 10, 15, None],
            'min_samples_split': [2, 5, 10]
        },
        "Bagging": {
            'n_estimators': [10, 30, 50]
        },
        "RandomForest": {
            'n_estimators': [50, 100, 150],
            'max_depth': [5, 10, None]
        },
        "AdaBoost": {
            'n_estimators': [50, 100, 150],
            'learning_rate': [0.01, 0.1, 1.0]
        },
        "GradientBoosting": {
            'n_estimators': [50, 100, 150],
            'learning_rate': [0.01, 0.05, 0.1],
            'max_depth': [3, 5, 7]
        },
        "XGBoost": {
            'learning_rate': [0.01, 0.05, 0.1],
            'max_depth': [3, 5, 7],
            'n_estimators': [100, 200]
        }
    }

    # =====================================================================
    # STEP 8: EXECUTE GRID SEARCH OPTIMIZATION
    # =====================================================================
    # Iterate through only the selected top 3 baseline models and perform exhaustive hyperparameter grid searches
    # across the target parameter spaces, isolating the strongest configuration.
    print("\n--- Fine-Tuning Grid Search Space (CV on Train Data only) ---")
    best_cv_f1 = 0.0
    best_model_object = None
    best_model_name = ""
    best_params = {}

    for name in top_3_baseline_names:
        grid = all_tuning_grids.get(name, {})
        if not grid:
            print(f"  Skipping tuning for {name} as no parameter grid is defined.")
            continue

        # Open a nested MLflow run context to track individual model tuning trials
        with mlflow.start_run(run_name=f"{name}_Tuned", nested=True):
            # Perform GridSearch using 3-fold cross validation strictly on Training data
            grid_search = GridSearchCV(
                estimator=base_models[name],
                param_grid=grid,
                scoring='f1',
                cv=3,
                n_jobs=-1
            )
            grid_search.fit(X_train, y_train)
            tuned_cv_f1 = grid_search.best_score_

            # Log parameters and optimized tuning CV-F1 metric
            mlflow.log_params(grid_search.best_params_)
            mlflow.log_param("model_type", name)
            mlflow.log_param("tuned", "True")
            mlflow.log_metric("best_cv_f1", tuned_cv_f1)

            print(f"  Tuned {name:10} | Best Train CV-F1: {tuned_cv_f1:.4f} | Optimal Params: {grid_search.best_params_}")

            # Identify overall champion model based on cross-validation F1-scores
            if tuned_cv_f1 > best_cv_f1:
                best_cv_f1 = tuned_cv_f1
                best_model_object = grid_search.best_estimator_
                best_model_name = name
                best_params = grid_search.best_params_

    # Fallback to check baseline configurations to ensure we don't accidentally
    # discard a superior default parameters configuration if it outperformed tuning grids.
    for name, f1 in baseline_cv_f1s.items():
        if f1 > best_cv_f1:
            best_cv_f1 = f1
            best_model_object = base_models[name]
            best_model_name = name
            best_params = {"baseline": "true"}

    # =====================================================================
    # STEP 9: TEST EVALUATION ON THE CHOSEN CHAMPION ARCHITECTURE
    # =====================================================================
    # Run our final chosen Champion Model on pristine test set data to calculate generalized performance metrics.
    print(f"\n--- Evaluating Champion Model ({best_model_name}) on Pristine Test Set ---")

    # Fit champion model on entire training dataset before testing
    best_model_object.fit(X_train, y_train)

    # Generate predictions and probabilities for evaluation
    y_pred = best_model_object.predict(X_test)
    y_proba = best_model_object.predict_proba(X_test)[:, 1] if hasattr(best_model_object, "predict_proba") else y_pred

    # Calculate key metrics describing overall model accuracy, precision, recall, and F1 boundaries
    test_acc = accuracy_score(y_test, y_pred)
    test_prec = precision_score(y_test, y_pred, zero_division=0)
    test_recall = recall_score(y_test, y_pred, zero_division=0)
    test_f1 = f1_score(y_test, y_pred, zero_division=0)
    test_auc = roc_auc_score(y_test, y_proba)

    # Ensure the destination directory exists and serialize the trained model
    deployment_dir = "project3_predictive_maintenance/deployment"
    os.makedirs(deployment_dir, exist_ok=True)
    model_save_path = os.path.join(deployment_dir, "best_model.joblib")

    joblib.dump(best_model_object, model_save_path)

    print(f"\n=== SELECTED CHAMPION ARCHITECTURE: {best_model_name} ===")
    print(f"  - Test F1-Score:  {test_f1:.4f}")
    print(f"  - Test Recall:    {test_recall:.4f}")
    print(f"  - Test Accuracy:  {test_acc:.4f}")
    print(f"Saved serialized production binary directly to {model_save_path}")

    # =====================================================================
    # STEP 10: PRODUCTION RELEASE LOGGER (MLFLOW ARTIFACT REGISTER)
    # =====================================================================
    # Start a production release tracking run, registering parameters, metrics, and models directly with MLflow.
    # Dynamically append the best model chosen name to the run name.
    with mlflow.start_run(run_name=f"Production_Model_Release_{best_model_name}"):
        mlflow.log_param("selected_algorithm", best_model_name)
        mlflow.log_metric("champion_test_f1", test_f1)
        mlflow.log_metric("champion_test_recall", test_recall)
        mlflow.log_metric("champion_test_accuracy", test_acc)
        mlflow.log_artifact(model_save_path, artifact_path="model")

        # Handle skops validation checks if available to prevent pipeline failures
        sig = inspect.signature(mlflow.sklearn.log_model)
        if 'skops_trusted_types' in sig.parameters:
            mlflow.sklearn.log_model(best_model_object, "model", skops_trusted_types=['xgboost.core.Booster', 'xgboost.sklearn.XGBClassifier'])
        else:
            mlflow.sklearn.log_model(best_model_object, "model")

        # Save the final optimal parameters as a localized workspace JSON artifact
        with open("project3_predictive_maintenance/model_building/best_params.json", "w") as f:
            json.dump({"best_algorithm": best_model_name, "parameters": best_params, "test_f1_score": test_f1}, f)

if __name__ == "__main__":
    run_model_building_pipeline()
