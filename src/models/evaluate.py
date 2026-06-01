from pathlib import Path

import pandas as pd
import yaml

from src.models.common import MODEL_FEATURES, calculate_metrics, load_model, read_target, save_json


def load_params() -> dict:
    with open("params.yaml", "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def main() -> None:
    params = load_params()
    processed_dir = Path(params["data"]["processed_dir"])
    model_path = Path(params["training"]["models_dir"]) / "best_model.pkl"
    metrics_path = Path(params["training"]["metrics_dir"]) / "evaluation_metrics.json"

    X_test = pd.read_csv(processed_dir / "X_test.csv")[MODEL_FEATURES]
    y_test = read_target(processed_dir / "y_test.csv")
    model = load_model(model_path)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    metrics = calculate_metrics(y_test, y_pred, y_proba)
    save_json(metrics, metrics_path)
    print(f"Evaluation metrics saved to {metrics_path}: {metrics}")


if __name__ == "__main__":
    main()
