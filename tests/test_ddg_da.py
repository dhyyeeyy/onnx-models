import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from ..scripts.train_ddg_da import (
    _make_task_tensors,
    export_final_weights,
    prepare_m1_arrays,
    run_training,
    validate_label_purge,
    validate_m1_tasks,
)
from ..scripts.compare_meta_learning import reptile_adapt, reptile_meta_train


HAS_QLIB_TORCH = (
    importlib.util.find_spec("qlib") is not None
    and importlib.util.find_spec("torch") is not None
)


class DDGDAM1Tests(unittest.TestCase):
    def test_requires_purge_at_least_label_horizon(self):
        manifest = {
            "label_contract": {"horizon_bars": 32},
            "task_contract": {"train_purge_bars": 32},
        }
        self.assertEqual(validate_label_purge(manifest), 32)
        manifest["task_contract"]["train_purge_bars"] = 31
        with self.assertRaisesRegex(ValueError, "at least the triple-barrier horizon"):
            validate_label_purge(manifest)

    def test_prepares_single_instrument_intraday_rows_and_applies_label_mask(self):
        data = pd.DataFrame({
            "timestamp": pd.date_range("2025-01-02", periods=4, freq="min", tz="UTC"),
            "time_idx": np.arange(4),
            "feature_a": np.arange(4, dtype=np.float32),
            "feature_b": np.arange(4, dtype=np.float32) * 2,
            "buy_target_label": [1, 0, -1, np.nan],
            "buy_label_mask": [1, 1, 1, 0],
        })

        timestamps, features, labels, valid, time_idx = prepare_m1_arrays(
            data,
            "buy_target_label",
            ["feature_a", "feature_b"],
        )

        self.assertEqual(len(timestamps), 4)
        self.assertEqual(features.shape, (4, 2))
        self.assertEqual(valid.tolist(), [True, True, True, False])
        self.assertEqual(time_idx.tolist(), [0, 1, 2, 3])
        self.assertTrue(np.isnan(labels[-1]))

    def test_rejects_bad_time_index_and_non_binary_label_mask(self):
        data = pd.DataFrame({
            "timestamp": pd.date_range("2025-01-02", periods=3, freq="min", tz="UTC"),
            "time_idx": [0, 1, 3],
            "feature_a": [1.0, 2.0, 3.0],
            "buy_target_label": [1, 0, -1],
            "buy_label_mask": [1, 1, 1],
        })
        with self.assertRaisesRegex(ValueError, "time_idx must be contiguous"):
            prepare_m1_arrays(data, "buy_target_label", ["feature_a"])

        data["time_idx"] = [0, 1, 2]
        data["buy_label_mask"] = [1, 2, 1]
        with self.assertRaisesRegex(ValueError, "must contain only 0/1"):
            prepare_m1_arrays(data, "buy_target_label", ["feature_a"])

    def test_accepts_purged_chronological_tasks_and_rejects_overlapping_tests(self):
        tasks = pd.DataFrame({
            "task_id": [0, 1, 2, 3],
            "train_start_idx": [0, 0, 0, 0],
            "train_stop_idx": [8, 12, 16, 20],
            "test_start_idx": [10, 14, 18, 22],
            "test_stop_idx": [14, 18, 22, 26],
        })

        windows = validate_m1_tasks(tasks, row_count=26)

        self.assertEqual(len(windows), 4)
        with self.assertRaisesRegex(ValueError, "label-horizon purge"):
            validate_m1_tasks(tasks, row_count=26, purge_bars=3)
        tasks.loc[1, "test_start_idx"] = 12
        with self.assertRaisesRegex(ValueError, "non-overlapping"):
            validate_m1_tasks(tasks, row_count=26)

    @unittest.skipUnless(HAS_QLIB_TORCH, "Qlib and PyTorch are required")
    def test_proxy_task_inputs_include_intercept_without_changing_context(self):
        features = np.arange(64, dtype=np.float32).reshape(32, 2)
        labels = np.tile(np.array([-1, 0, 1, -1], dtype=np.float32), 8)
        task = _make_task_tensors(
            {
                "task_id": 0,
                "train_start_idx": 0,
                "train_stop_idx": 16,
                "test_start_idx": 20,
                "test_stop_idx": 24,
            },
            features,
            labels,
            np.ones(32, dtype=bool),
            context_rows_per_block=1,
            proxy_rows_per_block=1,
            test_sample_rows=4,
        )

        self.assertEqual(task["context"].shape, (16, 6))
        self.assertEqual(task["train_x"].shape[1], 3)
        self.assertEqual(task["test_x"].shape[1], 3)
        self.assertTrue(np.all(task["train_x"][:, -1].numpy() == 1))
        self.assertTrue(np.all(task["test_x"][:, -1].numpy() == 1))

    @unittest.skipUnless(HAS_QLIB_TORCH, "Qlib and PyTorch are required")
    def test_exported_block_weight_ignores_current_and_future_labels(self):
        import torch

        class ContextScoreModel:
            def eval(self):
                return self

            def block_scores(self, context):
                return 1.0 + 0.4 * torch.tanh(context[:, -2])

        count = 48
        timestamps = pd.date_range("2025-01-01", periods=count, freq="min", tz="UTC")
        features = np.arange(count, dtype=np.float32).reshape(-1, 1)
        labels = np.tile(np.array([-1, 1], dtype=np.float32), count // 2)
        valid = np.ones(count, dtype=bool)
        original = export_final_weights(
            ContextScoreModel(),
            timestamps,
            features,
            labels,
            valid,
            "buy_target_label",
            block_count=4,
            purge_bars=2,
        )

        changed_features = features.copy()
        changed_labels = labels.copy()
        changed_features[22:] += 1000
        changed_labels[22:] *= -1
        changed = export_final_weights(
            ContextScoreModel(),
            timestamps,
            changed_features,
            changed_labels,
            valid,
            "buy_target_label",
            block_count=4,
            purge_bars=2,
        )

        original_block = original.loc[original["weight_block"].eq(2), "sample_weight"]
        changed_block = changed.loc[changed["weight_block"].eq(2), "sample_weight"]
        np.testing.assert_array_equal(original_block.to_numpy(), changed_block.to_numpy())

    @unittest.skipUnless(HAS_QLIB_TORCH, "Qlib and PyTorch are required")
    def test_reptile_learns_an_initialization_from_training_tasks(self):
        import torch

        x = torch.tensor([[-1.0, 1.0], [0.0, 1.0], [1.0, 1.0]])
        y = torch.tensor([-1.0, 0.0, 1.0])
        task = {
            "task_id": 0,
            "train_x": x,
            "train_y": y,
            "test_x": x,
            "test_y": y,
        }
        initial = torch.zeros(2)
        adapted = reptile_adapt(initial, task, steps=10, learning_rate=0.1)
        meta = reptile_meta_train(
            [task],
            iterations=10,
            inner_steps=10,
            learning_rate=0.1,
            meta_step=0.5,
            seed=7,
        )

        self.assertLess(float(torch.mean((x @ adapted - y) ** 2)), 1.0)
        self.assertTrue(torch.isfinite(meta).all())
        self.assertGreater(float(torch.linalg.vector_norm(meta)), 0.0)

    @unittest.skipUnless(HAS_QLIB_TORCH, "Qlib and PyTorch are required")
    def test_trains_m1_meta_weights_and_exports_timestamp_aligned_rows(self):
        rng = np.random.default_rng(7)
        count = 160
        timestamps = pd.date_range("2025-01-01", periods=count, freq="min", tz="UTC")
        feature_a = rng.normal(size=count).astype(np.float32)
        feature_b = rng.normal(size=count).astype(np.float32)
        signal = feature_a - 0.4 * feature_b
        labels = np.where(signal > 0.35, 1, np.where(signal < -0.35, -1, 0)).astype(np.int8)
        dataset = pd.DataFrame({
            "timestamp": timestamps,
            "time_idx": np.arange(count),
            "feature_a": feature_a,
            "feature_b": feature_b,
            "feature_noise": rng.normal(size=count).astype(np.float32),
            "buy_target_label": labels,
            "buy_label_mask": np.ones(count, dtype=np.int8),
        })
        tasks = pd.DataFrame({
            "task_id": [0, 1, 2, 3],
            "train_start_idx": [0, 0, 0, 0],
            "train_stop_idx": [80, 96, 112, 128],
            "test_start_idx": [81, 97, 113, 129],
            "test_stop_idx": [89, 105, 121, 137],
        })

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_path = root / "dataset.parquet"
            tasks_path = root / "tasks.parquet"
            output_dir = root / "weights"
            dataset.to_parquet(data_path, index=False)
            tasks.to_parquet(tasks_path, index=False)
            (root / "manifest.json").write_text(json.dumps({
                "base_timeframe": "M1",
                "row_count": count,
                "feature_names": ["feature_a", "feature_b", "feature_noise"],
                "label_contract": {"horizon_bars": 1},
                "task_contract": {"train_purge_bars": 1},
            }), encoding="utf-8")

            result = run_training(
                data_path,
                tasks_path,
                output_dir,
                "buy_target_label",
                epochs=1,
                proxy_feature_count=2,
            )

            weights_path = Path(result["sample_weights_path"])
            weights = pd.read_parquet(weights_path)
            self.assertEqual(result["status"], "PASS")
            self.assertEqual(result["instrument"], "XAUUSD")
            self.assertEqual(result["base_timeframe"], "M1")
            self.assertTrue(result["proxy_intercept"])
            self.assertEqual(len(weights), count)
            self.assertTrue(np.isfinite(weights["sample_weight"]).all())
            self.assertTrue((weights["sample_weight"] > 0).all())
            self.assertTrue((weights["sample_weight"] <= 1.5).all())
            self.assertEqual(weights["timestamp"].iloc[0], timestamps[0])
            self.assertTrue(Path(result["meta_model_path"]).is_file())
            self.assertEqual(len(result["meta_validation"]["tasks"]), 1)
            self.assertEqual(result["meta_train_task_ids"], [0, 1])
            self.assertEqual(result["meta_tune_task_ids"], [2])
            self.assertEqual(result["meta_validation_task_ids"], [3])
            self.assertIn("previous block", result["causal_weight_context"])


if __name__ == "__main__":
    unittest.main()
