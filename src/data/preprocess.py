from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split


TARGET = "Machine failure"
FEATURES = [
    "Type",
    "Air temperature",
    "Process temperature",
    "Rotational speed",
    "Torque",
    "Tool wear",
]


def load_params() -> dict:
    with open("params.yaml", "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def main() -> None:
    params = load_params()
    raw_path = Path(params["data"]["raw_path"])
    processed_dir = Path(params["data"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(raw_path)
    missing_columns = sorted(set(FEATURES + [TARGET]) - set(df.columns))
    if missing_columns:
        raise ValueError(f"Missing expected columns: {missing_columns}")

    X = df[FEATURES].copy()
    y = df[TARGET].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=params["data"]["test_size"],
        random_state=params["data"]["random_state"],
        stratify=y,
    )

    X_train.to_csv(processed_dir / "X_train.csv", index=False)
    X_test.to_csv(processed_dir / "X_test.csv", index=False)
    y_train.to_frame(name=TARGET).to_csv(processed_dir / "y_train.csv", index=False)
    y_test.to_frame(name=TARGET).to_csv(processed_dir / "y_test.csv", index=False)
    print(f"Preprocessed data into {processed_dir}")


if __name__ == "__main__":
    main()
