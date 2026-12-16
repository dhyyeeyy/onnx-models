import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd

from ..scripts import dataset_builder as dataset_builder_module
from ..scripts.convert_tick_archives_to_parquet import convert_dataset
from ..scripts.dataset_builder import (
    build_supervised_dataset,
    build_task_index,
    load_tick_bars,
    resample_bars,
    ticks_to_m1_fragments,
    triple_barrier_targets,
    write_dataset,
)


class DatasetBuilderTests(unittest.TestCase):
    def test_tick_quotes_become_midpoint_m1_ohlcv(self):
        ticks = pd.DataFrame({
            "timestamp": pd.to_datetime([
                "2025-01-01T00:00:01Z",
                "2025-01-01T00:00:20Z",
                "2025-01-01T00:01:02Z",
            ]),
            "bid_price": [99.0, 101.0, 102.0],
            "ask_price": [101.0, 103.0, 104.0],
        })

        bars = ticks_to_m1_fragments(ticks)

        self.assertEqual(len(bars), 2)
        self.assertEqual(bars.loc[0, ["open", "high", "low", "close"]].tolist(),
                         [100.0, 102.0, 100.0, 102.0])
        self.assertEqual(bars.loc[0, "volume"], 2)
        self.assertEqual(len(resample_bars(bars, "M1")), 2)

    def test_loads_streamed_exness_tick_zip_from_dataset_root(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "train"
            root.mkdir()
            archive_path = root / "Exness_XAUUSD_2025.zip"
            with ZipFile(archive_path, "w") as archive:
                archive.writestr(
                    "Exness_XAUUSD_2025.csv",
                    "Exness,Symbol,Timestamp,Bid,Ask\n"
                    "exness,XAUUSD,2025-01-01 00:00:01.000Z,99,101\n"
                    "exness,XAUUSD,2025-01-01 00:00:20.000Z,101,103\n"
                    "exness,XAUUSD,2025-01-01 00:01:02.000Z,102,104\n",
                )

            bars = load_tick_bars(
                root,
                "2025-01-01T00:00:00Z",
                "2025-01-01T00:03:00Z",
                horizon_bars=1,
                warmup_days=0,
            )

        self.assertEqual(len(bars), 2)
        self.assertEqual(bars.loc[0, ["open", "high", "low", "close"]].tolist(),
                         [100.0, 102.0, 100.0, 102.0])

    def test_converts_train_and_test_archives_without_double_reading_ticks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split, year in (("train", 2024), ("test", 2025)):
                split_root = root / split
                split_root.mkdir()
                with ZipFile(split_root / f"Exness_XAUUSD_{year}.zip", "w") as archive:
                    archive.writestr(
                        f"ticks_{year}.csv",
                        "Exness,Symbol,Timestamp,Bid,Ask\n"
                        f"exness,XAUUSD,{year}-01-01 00:00:01.000Z,99,101\n"
                        f"exness,XAUUSD,{year}-01-01 00:00:20.000Z,101,103\n",
                    )

            convert_dataset(root, chunk_rows=1)
            converted = pd.read_parquet(
                root / "train" / "Exness_XAUUSD_2024.parquet"
            )
            self.assertEqual(
                converted.columns.tolist(),
                ["timestamp", "bid_price", "ask_price", "Exness", "Symbol"],
            )
            bars = load_tick_bars(
                root / "train",
                "2024-01-01T00:00:00Z",
                "2024-01-01T00:02:00Z",
                horizon_bars=1,
                warmup_days=0,
            )

        self.assertEqual(len(bars), 1)
        self.assertEqual(bars.loc[0, "volume"], 2)

    def test_triple_barrier_targets_handle_hits_ambiguity_and_timeout(self):
        n = 8
        bars = pd.DataFrame({
            "timestamp": pd.date_range("2025-01-01", periods=n, freq="min", tz="UTC"),
            "open": np.full(n, 100.0),
            "high": [100.0, 102.1, 100.5, 99.5, 100.5, 102.5, 100.5, 100.0],
            "low": [100.0, 99.5, 99.5, 97.9, 99.5, 97.5, 99.5, 100.0],
            "atr_14": np.ones(n),
        })

        labels = triple_barrier_targets(bars, horizon_bars=2)

        self.assertEqual(int(labels.loc[0, "buy_target_label"]), 1)
        self.assertEqual(int(labels.loc[0, "sell_target_label"]), -1)
        self.assertEqual(int(labels.loc[1, "buy_target_label"]), -1)
        self.assertEqual(int(labels.loc[1, "sell_target_label"]), 1)
        self.assertTrue(pd.isna(labels.loc[4, "buy_target_label"]))
        self.assertTrue(pd.isna(labels.loc[4, "sell_target_label"]))
        self.assertEqual(int(labels.loc[5, "buy_target_label"]), 0)
        self.assertEqual(int(labels.loc[5, "sell_target_label"]), 0)
        self.assertTrue(pd.isna(labels.loc[6, "buy_target_label"]))

    def test_task_ranges_are_chronological_and_purge_label_horizon(self):
        tasks = build_task_index(
            row_count=100,
            initial_train_bars=50,
            test_bars=10,
            horizon_bars=5,
            step_bars=10,
        )

        self.assertEqual(tasks.loc[0, "train_stop_idx"], 45)
        self.assertEqual(tasks.loc[0, "test_start_idx"], 50)
        self.assertEqual(tasks.loc[1, "train_stop_idx"], 55)
        self.assertEqual(tasks.loc[1, "test_start_idx"], 60)

    def test_supervised_dataset_exposes_features_masks_and_task_index(self):
        n = 60
        timestamps = pd.date_range("2025-01-01", periods=n, freq="min", tz="UTC")
        bars = pd.DataFrame({
            "timestamp": timestamps,
            "open": np.full(n, 100.0),
            "high": np.linspace(100.2, 101.2, n),
            "low": np.linspace(99.8, 98.8, n),
            "close": np.linspace(100.0, 100.5, n),
            "volume": np.ones(n),
        })
        engineered = pd.DataFrame({
            "timestamp": timestamps,
            "open": bars["open"],
            "high": bars["high"],
            "low": bars["low"],
            "close": bars["close"],
            "volume": bars["volume"],
            "atr_14": np.ones(n),
            "pattern_row_safe": np.ones(n, dtype="int8"),
            "feature_a": np.sin(np.arange(n)),
            "feature_b": np.cos(np.arange(n) / 3),
        })
        bars_by_tf = {"M1": bars, "M5": bars, "M15": bars, "H1": bars}

        with patch.object(dataset_builder_module, "build_feature_frame", return_value=engineered):
            dataset, tasks, state, manifest = build_supervised_dataset(
                bars_by_tf,
                "M1",
                ["M5", "M15", "H1"],
                initial_train_bars=30,
                test_bars=10,
                horizon_bars=2,
                warmup=0,
                feature_allowlist=["feature_a", "feature_b"],
            )
            replayed, _, replayed_state, replayed_manifest = build_supervised_dataset(
                bars_by_tf,
                "M1",
                ["M5", "M15", "H1"],
                initial_train_bars=30,
                test_bars=10,
                horizon_bars=2,
                warmup=0,
                feature_allowlist=["feature_a", "feature_b"],
                preprocessor_state={
                    **state,
                    "median": state["median"].tolist(),
                    "scale": state["scale"].tolist(),
                },
            )

        self.assertEqual(len(tasks), 3)
        self.assertIn("feature_a", dataset.columns)
        self.assertIn("label_atr_14", dataset.columns)
        np.testing.assert_array_equal(dataset["label_atr_14"], engineered["atr_14"])
        self.assertIn("buy_target_label", dataset.columns)
        self.assertIn("sell_target_label", dataset.columns)
        self.assertTrue(dataset["buy_label_mask"].isin([0, 1]).all())
        self.assertEqual(len(state["columns"]), len(state["median"]))
        self.assertEqual(manifest["task_contract"]["train_purge_bars"], 2)
        self.assertEqual(manifest["feature_selection_audit"]["selected_candidates"], 2)
        self.assertEqual(manifest["feature_selection_audit"]["emitted_model_features"], 2)
        self.assertEqual(manifest["output_contract"]["model_inputs"], "exactly feature_names")
        self.assertEqual(replayed_manifest["preprocessing_fit"], "loaded saved training preprocessor state")
        np.testing.assert_array_equal(replayed[manifest["feature_names"]], dataset[manifest["feature_names"]])
        np.testing.assert_array_equal(replayed_state["median"], state["median"])
        with tempfile.TemporaryDirectory() as output:
            write_dataset(output, dataset, tasks, state, manifest)
            saved = pd.read_parquet(Path(output) / "dataset.parquet")
            with (Path(output) / "manifest.json").open(encoding="utf-8") as file:
                saved_manifest = json.load(file)
            self.assertEqual(len(saved), len(dataset))
            self.assertEqual(saved_manifest["feature_count"], manifest["feature_count"])


if __name__ == "__main__":
    unittest.main()
