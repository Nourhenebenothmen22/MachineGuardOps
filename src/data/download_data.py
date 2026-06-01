from pathlib import Path

import pandas as pd
import yaml
from ucimlrepo import fetch_ucirepo


def load_params() -> dict:
    with open("params.yaml", "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def main() -> None:
    params = load_params()
    raw_path = Path(params["data"]["raw_path"])
    raw_path.parent.mkdir(parents=True, exist_ok=True)

    dataset = fetch_ucirepo(id=601)
    features = dataset.data.features.copy()
    targets = dataset.data.targets.copy()
    df = pd.concat([features, targets], axis=1)

    df.to_csv(raw_path, index=False)
    print(f"Downloaded AI4I 2020 dataset to {raw_path} with shape {df.shape}")


if __name__ == "__main__":
    main()
