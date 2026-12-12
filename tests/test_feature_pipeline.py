from pathlib import Path
import unittest
import warnings

import numpy as np
import pandas as pd

from ..scripts.feature_pipeline import FeaturePipeline, build_market_data, load_selected_features
from ..scripts.p3h2_live_safe_confirmed_structure import (
    ORIGINAL_RESEARCH_COLS,
    add_confirmed_structure,
)
from ..scripts.trading_env import MarketData


class FeaturePipelineIntegrationTests(unittest.TestCase):
    @staticmethod
    def make_bars(start, seconds, count):
        i = np.arange(count, dtype=float)
        close = 2000 + i * 0.03 + 3 * np.sin(i / 7)
        return pd.DataFrame({
            "timestamp": start + pd.to_timedelta(i * seconds, unit="s"),
            "open": close - 0.2 * np.cos(i / 3),
            "high": close + 1.0 + 0.1 * np.sin(i),
            "low": close - 1.0 - 0.1 * np.cos(i),
            "close": close,
            "volume": 100 + i % 17,
        })

    def test_builds_causal_features_and_ppo_market_data(self):
        start = pd.Timestamp("2025-02-01", tz="UTC")
        bars = {
            "M5": self.make_bars(start, 300, 500),
            "M15": self.make_bars(start - pd.Timedelta(days=2), 900, 600),
            "H1": self.make_bars(start - pd.Timedelta(days=7), 3600, 300),
            "H4": self.make_bars(start - pd.Timedelta(days=31), 14400, 200),
        }

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            data, pipeline, frame = build_market_data(
                bars, "M5", ["M15", "H1", "H4"], train_start=300, train_stop=480,
                allowlist=[
                    "ret_1", "macd_line", "confirmed_bos_bull", "M15_rsi_14",
                    "H1_rsi_14", "mtf_structure_signal_score", "pattern_net_score",
                ],
            )

        expected = {
            "ret_1",
            "macd_line",
            "confirmed_bos_bull",
            "M15_rsi_14",
            "H1_rsi_14",
            "H4_rsi_14",
            "mtf_structure_signal_score",
            "pattern_net_score",
        }
        self.assertTrue(expected.issubset(frame.columns))
        for timeframe in ["M15", "H1", "H4"]:
            matched = frame[f"{timeframe}_available_at_timestamp"].notna()
            self.assertTrue(
                (
                    frame.loc[matched, f"{timeframe}_available_at_timestamp"]
                    <= frame.loc[matched, "timestamp"]
                ).all()
            )
        self.assertIsInstance(data, MarketData)
        self.assertEqual(data.feats.dtype, np.float32)
        self.assertEqual(data.feats.shape[0], len(frame))
        self.assertEqual(data.feats.shape[1], len(pipeline.feature_names))
        self.assertGreater(int(data.safe.sum()), 0)
        self.assertNotIn("is_feature_row_safe", pipeline.feature_names)

    def test_feature_selection_transform_imputes_and_tracks_missing_values(self):
        frame = pd.DataFrame({
            "timestamp": pd.date_range("2025-01-01", periods=4, freq="min", tz="UTC"),
            "feature_a": [1.0, np.nan, 3.0, 4.0],
            "feature_b": [5.0, 6.0, np.nan, 8.0],
        })
        pipeline = FeaturePipeline(warmup=0, indicator_min_nan=0.0, corr_thresh=1.0)
        pipeline.fit_for_feature_selection(frame, 0, len(frame))

        transformed = pipeline.transform(frame)

        self.assertEqual(transformed.shape[1], len(pipeline.feature_names))
        self.assertTrue(np.isfinite(transformed).all())
        self.assertEqual(
            transformed[1, pipeline.feature_names.index("feature_a")],
            0.0,
        )
        self.assertEqual(
            transformed[1, pipeline.feature_names.index("feature_a__isna")],
            1.0,
        )
        self.assertEqual(
            transformed[2, pipeline.feature_names.index("feature_b__isna")],
            1.0,
        )

    def test_explicit_allowlist_is_the_only_model_feature_contract(self):
        frame = pd.DataFrame({
            "timestamp": pd.date_range("2025-01-01", periods=5, freq="min", tz="UTC"),
            "feature_a": [1.0, np.nan, 3.0, 4.0, 5.0],
            "feature_b": [5.0, 4.0, 3.0, 2.0, 1.0],
            "not_selected": [2.0, 1.0, 2.0, 1.0, 2.0],
        })
        pipeline = FeaturePipeline(
            allowlist=["feature_a"], warmup=0, indicator_min_nan=0.0
        )
        pipeline.fit_structure(frame, 0, len(frame))

        self.assertEqual(pipeline.feature_names, ["feature_a"])

    def test_selected_features_exclude_reported_duplicates_and_constants(self):
        selected = load_selected_features()
        report = pd.read_csv(
            Path(__file__).resolve().parents[1] / "feature_selection_report.csv"
        )
        excluded = set(
            report.loc[
                report["status"].isin(["correlated_duplicate", "constant"]),
                "feature",
            ]
        )

        self.assertEqual(len(selected), 428)
        self.assertTrue(excluded.isdisjoint(selected))

    def test_confirmed_structure_additions_avoid_fragmenting_input_frame(self):
        row_count = 30
        frame = pd.DataFrame({
            name: np.arange(row_count, dtype=np.float32)
            for name in ORIGINAL_RESEARCH_COLS
        })
        frame["close"] = np.full(row_count, 2000.0, dtype=np.float32)
        frame["atr_14"] = np.ones(row_count, dtype=np.float32)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
            for i in range(110):
                frame[f"extra_{i}"] = np.full(row_count, i, dtype=np.float32)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", pd.errors.PerformanceWarning)
            result, _ = add_confirmed_structure(frame, "M1")

        performance_warnings = [
            warning for warning in caught
            if issubclass(warning.category, pd.errors.PerformanceWarning)
        ]
        self.assertEqual(performance_warnings, [])
        self.assertEqual(result["confirmed_structure_momentum_3"].dtype, np.dtype("float32"))
        self.assertEqual(result.loc[8, "confirmed_structure_momentum_3"], 1.0)
        self.assertEqual(result.loc[10, "confirmed_structure_momentum_5"], 1.0)
        self.assertEqual(result.loc[15, "confirmed_structure_momentum_10"], 1.0)
        self.assertTrue(all(f"extra_{i}" in result.columns for i in range(110)))


if __name__ == "__main__":
    unittest.main()
