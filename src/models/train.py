import os
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.models.common import (
    CATEGORICAL_FEATURES,
    MODEL_FEATURES,
    NUMERIC_FEATURES,
    calculate_metrics,
    read_target,
    save_json,
)


def load_params() -> dict:
    with open("params.yaml", "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("category", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
        ]
    )


def model_candidates(params: dict) -> dict[str, object]:
    training = params["training"]
    return {
        "logistic_regression": LogisticRegression(
            class_weight=training["class_weight"],
            max_iter=1000,
            random_state=42,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=training["random_forest"]["n_estimators"],
            max_depth=training["random_forest"]["max_depth"],
            min_samples_leaf=training["random_forest"]["min_samples_leaf"],
            class_weight=training["class_weight"],
            random_state=42,
            n_jobs=-1,
        ),
        "xgboost": XGBClassifier(
            n_estimators=training["xgboost"]["n_estimators"],
            max_depth=training["xgboost"]["max_depth"],
            learning_rate=training["xgboost"]["learning_rate"],
            subsample=training["xgboost"]["subsample"],
            colsample_bytree=training["xgboost"]["colsample_bytree"],
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        ),
    }


def main() -> None:
    params = load_params()
    processed_dir = Path(params["data"]["processed_dir"])
    models_dir = Path(params["training"]["models_dir"])
    metrics_dir = Path(params["training"]["metrics_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    X_train = pd.read_csv(processed_dir / "X_train.csv")[MODEL_FEATURES]
    X_test = pd.read_csv(processed_dir / "X_test.csv")[MODEL_FEATURES]
    y_train = read_target(processed_dir / "y_train.csv")
    y_test = read_target(processed_dir / "y_test.csv")

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(params["training"]["experiment_name"])

    results = {}
    best_name = None
    best_pipeline = None
    best_metrics = None
    best_f1 = -1.0

    for name, estimator in model_candidates(params).items():
        pipeline = Pipeline(
            steps=[
                ("preprocess", build_preprocessor()),
                ("model", estimator),
            ]
        )
        with mlflow.start_run(run_name=name):
            pipeline.fit(X_train, y_train)
            y_pred = pipeline.predict(X_test)
            y_proba = pipeline.predict_proba(X_test)[:, 1]
            metrics = calculate_metrics(y_test, y_pred, y_proba)

            mlflow.log_params({"model_name": name})
            mlflow.log_params(estimator.get_params())
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(pipeline, artifact_path="model")

            results[name] = metrics
            if metrics["f1"] > best_f1:
                best_name = name
                best_pipeline = pipeline
                best_metrics = metrics
                best_f1 = metrics["f1"]

    assert best_pipeline is not None
    model_path = models_dir / "best_model.pkl"
    joblib.dump(best_pipeline, model_path)

    metadata = {
        "best_model": best_name,
        "selection_metric": params["training"]["scoring_metric"],
        "model_version": model_path.name,
        "features": MODEL_FEATURES,
        "metrics": best_metrics,
    }
    save_json({"models": results, "best": metadata}, metrics_dir / "training_metrics.json")
    save_json(metadata, models_dir / "model_metadata.json")
    print(f"Selected {best_name} by F1={best_f1:.4f}; saved {model_path}")


if __name__ == "__main__":
    main()
