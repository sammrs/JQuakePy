import pytest
import pandas as pd
import numpy as np

from pandas.api.types import is_float_dtype
from src.pipeline import preprocess_data


def test_pipeline_preprocessing():
    mock_data = pd.DataFrame(
        {
            "time": ["2023-10-01T12:00:00Z", "2023-10-02T15:30:00Z", np.nan],
            "latitude": [35.6, 36.2, 34.0],
            "longitude": [139.6, 140.1, 138.0],
            "depth": [10.0, np.nan, 50.0],
            "mag": [3.5, 6.5, 4.5],
            "place": [
                "10km Tokyo, Japan",
                "off the coast of Fukushima Prefecture",
                "Unknown",
            ],
        }
    )

    processed_df = preprocess_data(mock_data)

    assert len(processed_df) == 2

    assert not processed_df["depth"].isnull().any()

    assert processed_df.loc[processed_df["mag"] == 3.5, "category"].values[0] == "weak"

    assert (
        processed_df.loc[processed_df["mag"] == 6.5, "category"].values[0] == "strong"
    )

    assert "Fukushima" in processed_df["region"].values
    assert "Fukushima Prefecture" not in processed_df["region"].values

    assert "dist_to_tokyo" in processed_df.columns

    assert is_float_dtype(processed_df["dist_to_tokyo"])
