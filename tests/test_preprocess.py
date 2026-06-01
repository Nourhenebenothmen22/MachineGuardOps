import pandas as pd

from src.data.preprocess import FEATURES, TARGET


def test_expected_feature_contract():
    df = pd.DataFrame(
        [
            {
                "Type": "L",
                "Air temperature": 298.1,
                "Process temperature": 308.6,
                "Rotational speed": 1551,
                "Torque": 42.8,
                "Tool wear": 0,
                "Machine failure": 0,
            }
        ]
    )

    assert list(df[FEATURES].columns) == FEATURES
    assert df[TARGET].iloc[0] == 0
