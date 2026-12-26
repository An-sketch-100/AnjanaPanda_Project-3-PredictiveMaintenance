import os
import json
import joblib
import inspect
import warnings
import time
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
# WARNINGS FILTERS CONFIGURATION
# =====================================================================
# Suppress specific sklearn UserWarnings globally to keep console telemetry clean
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

# =====================================================================
# STEP 1: MLFLOW TRACKING SERVER REGISTRATION
# =====================================================================
# Pause for 5 seconds to ensure the local background MLflow UI process has completed initialization
print("[MLFLOW] Pausing 5 seconds to ensure the tracking listener has bound to port 5001...")
time.sleep(5)

tracking_url = "http://127.0.0.1:5001"
try:
    # Attempt a quick HTTP connection test to see if MLflow server is reachable
    urllib.request.urlopen(tracking_url, timeout=2)
    mlflow.set_tracking_uri(tracking_url)
    print(f"\n[MLFLOW] Connected to tracking server at {tracking_url}")
    print("\n[MODEL_BUILDING - STEP 1] ✓ Success : Established tracking server gateway connection.")
except Exception as e:
    print(f"\n[MLFLOW] Tracking server on port 5001 not active ({e}). Defaulting to file system logging.")
    print("\n[MODEL_BUILDING - STEP 1] - Neutral: Defaulted to local filesystem tracking directory.")

try:
    experiment_name = "Engine_Predictive_Maintenance"
    existing_exp = mlflow.get_experiment_by_name(experiment_name)
    if existing_exp is None:
        mlflow.create_experiment(experiment_name)
    mlflow.set_experiment(experiment_name)

    # Enable automatic sklearn tracking (parameters, metrics, and models)
    mlflow.sklearn.autolog(max_tuning_runs=None, silent=True)
    print("\n[MODEL_BUILDING - STEP 1.1] ✓ Success : MLflow autologging configurations registration.")
except Exception as e:
    print(f"\n[MODEL_BUILDING - STEP 1.1] ✗ Failure : Failed to register MLflow autologging configurations: {e}")

def run_model_building_pipeline():
    # =====================================================================
    # STEP 2: LOAD PREPROCESSED DATA SPLITS
    # =====================================================================
    try:
        splits_dir = "project3_predictive_maintenance/data_splits"
        X_train = pd.read_csv(os.path.join(splits_dir, "Xtrain.csv"))
        X_test = pd.read_csv(os.path.join(splits_dir, "Xtest.csv"))
        y_train = pd.read_csv(os.path.join(splits_dir, "ytrain.csv")).values.ravel()
        y_test = pd.read_csv(os.path.join(splits_dir, "ytest.csv")).values.ravel()

        print("\n[MODEL_BUILDING - STEP 2] ✓ Success : Loaded prepared train and test dataset splits from local workspace.")
    except Exception as e:
        print(f"\n[MODEL_BUILDING - STEP 2] ✗ Failure : Could not load data splits from local workspace directory. Error: {e}")
        raise e

    # =====================================================================
    # STEP 3: DYNAMIC CLASS IMBALANCE CALCULATION
    # =====================================================================
    try:
        neg_count = (y_train == 0).sum()
        pos_count = (y_train == 1).sum()
        scale_pos_weight = neg_count / pos_count
        print(f"\nDataset Balance Verification -> Normal (0): {neg_count} | Faulty (1): {pos_count}. Factor: {scale_pos_weight:.4f}")
        print("\n[MODEL_BUILDING - STEP 3] ✓ Success : Dynamically calculated class imbalance factor for minority penalty weights.")
    except Exception as e:
        print(f"\n[MODEL_BUILDING - STEP 3] ✗ Failure : Could not calculate dataset class balance parameters. Error: {e}")
        raise e

    # =====================================================================
    # STEP 4: DEFINE ALL 6 BASELINE CANDIDATE CLASSIFIERS
    # =====================================================================
    try:
        base_models = {
            "DecisionTree": DecisionTreeClassifier(random_state=42, class_weight='balanced'),
            "Bagging": BaggingClassifier(random_state=42),
            "RandomForest": RandomForestClassifier(random_state=42, class_weight='balanced'),
            "AdaBoost": AdaBoostClassifier(random_state=42),
            "GradientBoosting": GradientBoostingClassifier(random_state=42),
            "XGBoost": xgb.XGBClassifier(scale_pos_weight=scale_pos_weight, random_state=42, eval_metric='logloss')
        }
        print("\n[MODEL_BUILDING - STEP 4] ✓ Success : Defined all 6 pipeline baseline candidate classifiers.")
    except Exception as e:
        print(f"\n[MODEL_BUILDING - STEP 4] ✗ Failure : Could not define the baseline classifiers. Error: {e}")
        raise e

    # =====================================================================
    # STEP 5: EVALUATE BASELINES VIA CV (STRICTLY ON TRAIN DATA)
    # =====================================================================
    try:
        print("\n--- Evaluating Baseline Models (using Cross-Validation on Train Data only) ---")
        baseline_cv_f1s = {}
        for name, model in base_models.items():
            with mlflow.start_run(run_name=f"{name}_Baseline", nested=True):
                cv_scores = cross_val_score(model, X_train, y_train, cv=3, scoring='f1', n_jobs=-1)
                mean_cv_f1 = np.mean(cv_scores)
                model.fit(X_train, y_train)
                mlflow.log_param("model_type", name)
                mlflow.log_param("tuned", "False")
                mlflow.log_metric("mean_cv_f1", mean_cv_f1)
                baseline_cv_f1s[name] = mean_cv_f1
                print(f"  {name:16} | Mean Train CV-F1: {mean_cv_f1:.4f}")
        print("\n[MODEL_BUILDING - STEP 5] ✓ Success : Evaluated all baseline classifiers via 3-fold cross-validation with MLflow logs.")
    except Exception as e:
        print(f"\n[MODEL_BUILDING - STEP 5] ✗ Failure : An error occurred during cross-validation analysis. Error: {e}")
        raise e

    # =====================================================================
    # STEP 6: DYNAMICALLY CHOOSE THE TOP 3 BASELINES FOR TUNING
    # =====================================================================
    try:
        sorted_baselines = sorted(baseline_cv_f1s.items(), key=lambda x: x[1], reverse=True)
        top_3_baseline_names = [name for name, _ in sorted_baselines[:3]]
        print(f"\nTop 3 Baseline Models Selected for Tuning: {top_3_baseline_names}")
        print("\n[MODEL_BUILDING - STEP 6] ✓ Success : Programmatically filtered top 3 candidate architectures for optimization.")
    except Exception as e:
        print(f"\n[MODEL_BUILDING - STEP 6] ✗ Failure : Could not rank and extract top models for tuning. Error: {e}")
        raise e

    # =====================================================================
    # STEP 7: DEFINE HYPERPARAMETER GRID TUNING SPACE
    # =====================================================================
    try:
        all_tuning_grids = {
            "DecisionTree": {'max_depth': [5, 10, 15, None], 'min_samples_split': [2, 5, 10]},
            "Bagging": {'n_estimators': [10, 30, 50]},
            "RandomForest": {'n_estimators': [50, 100, 150], 'max_depth': [5, 10, None]},
            "AdaBoost": {'n_estimators': [50, 100, 150], 'learning_rate': [0.01, 0.1, 1.0]},
            "GradientBoosting": {'n_estimators': [50, 100, 150], 'learning_rate': [0.01, 0.05, 0.1], 'max_depth': [3, 5, 7]},
            "XGBoost": {'learning_rate': [0.01, 0.05, 0.1], 'max_depth': [3, 5, 7], 'n_estimators': [100, 200]}
        }
        print("\n[MODEL_BUILDING - STEP 7] ✓ Success : Defined hyperparameter tuning grids matching selected algorithms.")
    except Exception as e:
        print(f"\n[MODEL_BUILDING - STEP 7] ✗ Failure : Could not set up parameter tuning grid space. Error: {e}")
        raise e

    # =====================================================================
    # STEP 8: EXECUTE GRID SEARCH OPTIMIZATION
    # =====================================================================
    try:
        print("\n--- Fine-Tuning Grid Search Space (CV on Train Data only) ---")
        best_cv_f1 = 0.0
        best_model_object = None
        best_model_name = ""
        best_params = {}

        for name in top_3_baseline_names:
            grid = all_tuning_grids.get(name, {})
            if not grid:
                continue

            with mlflow.start_run(run_name=f"{name}_Tuned", nested=True):
                grid_search = GridSearchCV(estimator=base_models[name], param_grid=grid, scoring='f1', cv=3, n_jobs=-1)
                grid_search.fit(X_train, y_train)
                tuned_cv_f1 = grid_search.best_score_
                mlflow.log_params(grid_search.best_params_)
                mlflow.log_param("model_type", name)
                mlflow.log_param("tuned", "True")
                mlflow.log_metric("best_cv_f1", tuned_cv_f1)

                print(f"\n  Tuned {name:10} \n - Best Train CV-F1: {tuned_cv_f1:.4f} \n - Optimal Params: {grid_search.best_params_}\n")

                if tuned_cv_f1 > best_cv_f1:
                    best_cv_f1 = tuned_cv_f1
                    best_model_object = grid_search.best_estimator_
                    best_model_name = name
                    best_params = grid_search.best_params_

        for name, f1 in baseline_cv_f1s.items():
            if f1 > best_cv_f1:
                best_cv_f1 = f1
                best_model_object = base_models[name]
                best_model_name = name
                best_params = {"baseline": "true"}
        print("\n[MODEL_BUILDING - STEP 8] ✓ Success : Completed grid search optimization and isolated the champion model.")
    except Exception as e:
        print(f"\n[MODEL_BUILDING - STEP 8] ✗ Failure : Fine-tuning phase optimization failed. Error: {e}")
        raise e

    # =====================================================================
    # STEP 9: TEST EVALUATION ON THE CHOSEN CHAMPION ARCHITECTURE
    # =====================================================================
    try:
        print(f"\n--- Evaluating Champion Model ({best_model_name}) on Pristine Test Set ---")
        best_model_object.fit(X_train, y_train)
        y_pred = best_model_object.predict(X_test)
        y_proba = best_model_object.predict_proba(X_test)[:, 1] if hasattr(best_model_object, "predict_proba") else y_pred

        test_acc = accuracy_score(y_test, y_pred)
        test_prec = precision_score(y_test, y_pred, zero_division=0)
        test_recall = recall_score(y_test, y_pred, zero_division=0)
        test_f1 = f1_score(y_test, y_pred, zero_division=0)
        test_auc = roc_auc_score(y_test, y_proba)

        deployment_dir = "project3_predictive_maintenance/deployment"
        os.makedirs(deployment_dir, exist_ok=True)
        model_save_path = os.path.join(deployment_dir, "best_model.joblib")
        joblib.dump(best_model_object, model_save_path)

        print(f"\n=== SELECTED CHAMPION ARCHITECTURE: {best_model_name} ===")
        print(f"  - Test F1-Score:  {test_f1:.4f}")
        print(f"  - Test Recall:    {test_recall:.4f}")
        print(f"  - Test Accuracy:  {test_acc:.4f}")
        print("\n[MODEL_BUILDING - STEP 9] ✓ Success : Serialized best_model.joblib binary into the deployment folder.")
    except Exception as e:
        print(f"\n[MODEL_BUILDING - STEP 9] ✗ Failure : Production model serialization failed. Error: {e}")
        raise e

    # =====================================================================
    # STEP 10: PRODUCTION RELEASE LOGGER (MLFLOW ARTIFACT REGISTER)
    # =====================================================================
    try:
        with mlflow.start_run(run_name=f"Production_Model_Release_{best_model_name}"):
            mlflow.log_param("selected_algorithm", best_model_name)
            mlflow.log_metric("champion_test_f1", test_f1)
            mlflow.log_metric("champion_test_recall", test_recall)
            mlflow.log_metric("champion_test_accuracy", test_acc)
            mlflow.log_artifact(model_save_path, artifact_path="model")

            sig = inspect.signature(mlflow.sklearn.log_model)
            if 'skops_trusted_types' in sig.parameters:
                mlflow.sklearn.log_model(
                    best_model_object, 
                    "model", 
                    skops_trusted_types=[
                        'xgboost.core.Booster', 
                        'xgboost.sklearn.XGBClassifier',
                        'sklearn.tree._tree.Tree'
                    ]
                )
            else:
                mlflow.sklearn.log_model(best_model_object, "model")

            with open("project3_predictive_maintenance/model_building/best_params.json", "w") as f:
                json.dump({"best_algorithm": best_model_name, "parameters": best_params, "test_f1_score": test_f1}, f)
        print("\n[MODEL_BUILDING - STEP 10] ✓ Success : Logged performance metrics and registered champion model artifact with MLflow repository.")
    except Exception as e:
        print(f"\n[MODEL_BUILDING - STEP 10] ✗ Failure : Logging of final production releases with MLflow failed. Error: {e}")
        raise e

if __name__ == "__main__":
    run_model_building_pipeline()
