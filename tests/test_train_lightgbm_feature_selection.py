import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.train_lightgbm_feature_selection import generate_feature_report


class FeatureReportTests(unittest.TestCase):
    def test_writes_pipeline_features_with_constant_and_duplicate_status(self):
        timestamps = pd.date_range("2025-01-01", periods=10, freq="min", tz="UTC")
        feature = np.arange(10, dtype=float)
        frame = pd.DataFrame({
            "timestamp": timestamps,
            "feature_a": feature,
            "feature_copy": feature,
            "feature_b": [0.0, 1.0] * 5,
            "constant_feature": np.ones(10),
        })

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "feature_report.csv"
            with (
                patch(
                    "scripts.train_lightgbm_feature_selection.load_tick_bars",
                    return_value="m1",
                ) as load_ticks,
                patch(
                    "scripts.train_lightgbm_feature_selection.resample_bars",
                    side_effect=lambda bars, timeframe: bars,
                ),
                patch(
                    "scripts.train_lightgbm_feature_selection.build_feature_frame",
                    return_value=frame,
                ),
            ):
                report = generate_feature_report(
                    "ticks", output, timestamps[0], timestamps[-1] + pd.Timedelta(minutes=1)
                )

            saved = pd.read_csv(output)

        load_ticks.assert_called_once()
        self.assertIn("horizon_bars", load_ticks.call_args.kwargs)
        self.assertEqual(set(report.columns), {
            "feature", "variance", "max_abs_correlation",
            "most_correlated_feature", "status",
        })
        self.assertEqual(
            report.loc[report["feature"] == "constant_feature", "status"].item(),
            "constant",
        )
        self.assertEqual(
            report.loc[report["feature"] == "feature_copy", "status"].item(),
            "correlated_duplicate",
        )
        self.assertEqual(len(saved), len(report))
        self.assertIn("hour_sin", set(report["feature"]))


if __name__ == "__main__":
    unittest.main()
