import contextlib
import io
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HAS_TFT = importlib.util.find_spec("pytorch_forecasting") is not None


@unittest.skipUnless(HAS_TFT, "pytorch-forecasting is required")
class TFTMetaTrainingTests(unittest.TestCase):
    def test_task_splits_reserve_disjoint_tuning_validation_and_holdout(self):
        from ..scripts.train_tft_meta import make_task_splits

        windows = [{"task_id": task_id} for task_id in range(7)]
        train, ddg_tune, validation, holdout = make_task_splits(windows)
        self.assertEqual([item["task_id"] for item in train], [0, 1, 2, 3])
        self.assertEqual([item["task_id"] for item in ddg_tune], [4])
        self.assertEqual([item["task_id"] for item in validation], [5])
        self.assertEqual([item["task_id"] for item in holdout], [6])
        with self.assertRaisesRegex(ValueError, "at least seven"):
            make_task_splits(windows[:6])

    def test_ddgda_manifest_must_match_exact_task_ids(self):
        from ..scripts.train_tft_meta import _validate_ddgda_artifact

        train = [{"task_id": 0}, {"task_id": 1}]
        tune = [{"task_id": 2}]
        validation = [{"task_id": 3}]
        heldout = [{"task_id": 4}]
        manifest = {
            "target": "buy_target_label",
            "dataset_rows": 100,
            "meta_train_task_count": 2,
            "meta_tune_task_count": 1,
            "meta_validation_task_count": 2,
        }

        with tempfile.TemporaryDirectory() as directory:
            weights_path = Path(directory) / "sample_weights.parquet"
            manifest_path = weights_path.with_name("manifest.json")
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "meta_train_task_ids"):
                _validate_ddgda_artifact(
                    weights_path,
                    "buy_target_label",
                    100,
                    train,
                    tune,
                    validation,
                    heldout,
                )

            manifest.update({
                "meta_train_task_ids": [0, 1],
                "meta_tune_task_ids": [2],
                "meta_validation_task_ids": [3, 5],
            })
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "meta_validation_task_ids"):
                _validate_ddgda_artifact(
                    weights_path,
                    "buy_target_label",
                    100,
                    train,
                    tune,
                    validation,
                    heldout,
                )

    def test_masked_cross_entropy_normalizes_by_valid_weight(self):
        from ..scripts.train_tft_meta import _masked_cross_entropy

        logits = torch.tensor(
            [[[0.2, 0.3, 0.5], [0.1, 0.7, 0.2]]],
            requires_grad=True,
        )
        targets = torch.tensor([[2, 1]])
        weights = torch.tensor([[1.0, 0.0]])
        loss = _masked_cross_entropy(logits, (targets, weights))
        expected = torch.nn.functional.cross_entropy(logits[:, 0, :], targets[:, 0])
        self.assertAlmostEqual(float(loss.item()), float(expected.item()), places=6)
        self.assertIsNone(
            _masked_cross_entropy(logits, (targets, torch.zeros_like(weights)))
        )

    def test_latest_bar_features_are_decoder_known(self):
        from pytorch_forecasting import TimeSeriesDataSet
        from pytorch_forecasting.data.encoders import NaNLabelEncoder

        from ..scripts.train_tft_meta import _dataset_kwargs, _make_tft

        frame = pd.DataFrame({
            "segment_id": ["train"] * 20,
            "time_idx": np.arange(20),
            "target_class": np.tile([0, 1, 2, 1], 5),
            "sample_weight": np.ones(20, dtype=np.float32),
            "feature_a": np.linspace(-1.0, 1.0, 20),
        })
        dataset = TimeSeriesDataSet(
            frame,
            **_dataset_kwargs(
                ["feature_a"],
                encoder_length=4,
                weight_column="sample_weight",
                NaNLabelEncoder=NaNLabelEncoder,
            ),
        )
        model = _make_tft(dataset, hidden_size=4, learning_rate=1e-3)
        self.assertIn("feature_a", dataset.time_varying_known_reals)
        self.assertIn("feature_a", model.decoder_variables)

    def test_scaled_atr_recovery_rejects_clipped_values(self):
        from ..scripts.train_tft_meta import _recover_atr_ratio

        recovered = _recover_atr_ratio(
            np.asarray([0.5, 5.0]),
            np.asarray([True, False]),
            {"median": 0.2, "scale": 0.1, "clip": 5.0},
            task_id=4,
        )
        self.assertAlmostEqual(recovered[0], 0.25)
        with self.assertRaisesRegex(ValueError, "rebuild the dataset"):
            _recover_atr_ratio(
                np.asarray([5.0]),
                np.asarray([True]),
                {"median": 0.2, "scale": 0.1, "clip": 5.0},
                task_id=4,
            )

    def test_validation_pnl_uses_bid_ask_fills_and_skips_overlapping_trades(self):
        from ..scripts.train_tft_meta import (
            _build_validation_trade_outcomes,
            _load_validation_quotes,
            _validation_pnl_metrics,
        )

        timestamps = pd.date_range(
            "2023-01-02", periods=3, freq="min", tz="UTC",
        )

        def quotes(minute, bids, asks):
            tick_times = minute.value + np.arange(len(bids), dtype=np.int64)
            return (
                tick_times,
                np.asarray(bids, dtype=np.float64),
                np.asarray(asks, dtype=np.float64),
            )

        quote_minutes = {
            timestamps[0]: quotes(timestamps[0], [99.99], [100.01]),
            timestamps[1]: quotes(timestamps[1], [100.0], [100.2]),
            timestamps[2]: quotes(timestamps[2], [101.9, 102.2], [102.1, 102.4]),
        }
        frame = pd.DataFrame({
            "time_idx": [1],
            "global_time_idx": [0],
            "sample_weight": [1.0],
            "raw_atr_price": [1.0],
        })
        outcomes = _build_validation_trade_outcomes(
            [frame],
            timestamps,
            quote_minutes,
            target="buy_target_label",
            encoder_length=1,
            horizon_bars=2,
            profit_atr=2.0,
            stop_atr=1.0,
        )
        self.assertAlmostEqual(outcomes[0][2], 2.0)

        result = _validation_pnl_metrics(
            np.asarray([0]),
            np.asarray([[0.1, 0.2, 0.7]]),
            outcomes,
        )
        self.assertEqual(result["trade_count"], 1)
        self.assertAlmostEqual(result["gross_pnl_quote_units_per_oz"], 2.0)

        overlapping = _validation_pnl_metrics(
            np.asarray([0, 1]),
            np.asarray([[0.1, 0.2, 0.7], [0.1, 0.2, 0.7]]),
            {
                0: (timestamps[1].value, timestamps[2].value, 2.0),
                1: (timestamps[1].value + 1, timestamps[2].value + 1, 3.0),
            },
        )
        self.assertEqual(overlapping["trade_count"], 1)
        self.assertEqual(overlapping["overlapping_signals_skipped"], 1)

    def test_quote_loader_finds_yearly_parquet_in_nested_test_folder(self):
        from ..scripts.train_tft_meta import _load_validation_quotes

        timestamps = pd.date_range(
            "2025-01-01", periods=2, freq="min", tz="UTC",
        )
        frame = pd.DataFrame({
            "time_idx": [1],
            "global_time_idx": [0],
            "sample_weight": [1.0],
        })
        with tempfile.TemporaryDirectory() as directory:
            ticks_root = Path(directory)
            nested = ticks_root / "year=2025"
            nested.mkdir()
            pd.DataFrame({
                "timestamp": timestamps,
                "bid_price": [99.99, 100.0],
                "ask_price": [100.01, 100.02],
            }).to_parquet(
                nested / "Exness_XAUUSD_2025.parquet",
                index=False,
            )
            quote_minutes = _load_validation_quotes(
                ticks_root,
                [frame],
                timestamps,
                encoder_length=1,
                horizon_bars=1,
            )
        self.assertEqual(len(quote_minutes), 2)

    def test_trains_ddgda_and_reptile_tfts_on_synthetic_chronological_data(self):
        from ..scripts.train_tft_meta import _progress_log_steps, run_training

        self.assertEqual(len(_progress_log_steps(1000)), 100)
        self.assertEqual(min(_progress_log_steps(1000)), 10)
        self.assertEqual(max(_progress_log_steps(1000)), 1000)
        self.assertEqual(len(_progress_log_steps(37)), 37)
        rng = np.random.default_rng(23)
        row_count = 700
        labels = np.tile(np.array([-1, 0, 1], dtype=np.int8), row_count // 3 + 1)[:row_count]
        label_mask = np.ones(row_count, dtype=np.int8)
        label_mask[-4:] = 0
        timestamps = pd.date_range(
            "2025-01-01", periods=row_count, freq="min", tz="UTC",
        )
        dataset = pd.DataFrame({
            "timestamp": timestamps,
            "time_idx": np.arange(row_count, dtype=np.int64),
            "feature_a": rng.normal(size=row_count).astype(np.float32),
            "feature_b": rng.normal(size=row_count).astype(np.float32),
            "atr_14": np.full(row_count, 0.005, dtype=np.float32),
            "label_atr_14": np.full(row_count, 0.5, dtype=np.float32),
            "buy_target_label": labels,
            "buy_label_mask": label_mask,
            "buy_label_end_timestamp": pd.Series(timestamps).shift(-4),
        })
        tasks = []
        test_start = 300
        for task_id in range(8):
            tasks.append({
                "task_id": task_id,
                "train_start_idx": 0,
                "train_stop_idx": test_start - 4,
                "test_start_idx": test_start,
                "test_stop_idx": test_start + 50,
            })
            test_start += 50

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_path = root / "dataset.parquet"
            tasks_path = root / "tasks.parquet"
            ddg_root = root / "ddg"
            ddg_root.mkdir()
            weights_path = ddg_root / "sample_weights.parquet"
            dataset.to_parquet(data_path, index=False)
            pd.DataFrame(tasks).to_parquet(tasks_path, index=False)
            pd.DataFrame({
                "time_idx": np.arange(row_count),
                "sample_weight": np.linspace(0.9, 1.1, row_count, dtype=np.float32),
            }).to_parquet(weights_path, index=False)
            (root / "manifest.json").write_text(json.dumps({
                "base_timeframe": "M1",
                "row_count": row_count,
                "feature_names": ["feature_a", "feature_b", "atr_14"],
                "label_contract": {
                    "horizon_bars": 4,
                    "profit_atr": 2.0,
                    "stop_atr": 1.0,
                },
                "task_contract": {"train_purge_bars": 4},
            }), encoding="utf-8")
            (ddg_root / "manifest.json").write_text(json.dumps({
                "status": "PASS",
                "target": "buy_target_label",
                "dataset_rows": row_count,
                "meta_train_task_count": 5,
                "meta_tune_task_count": 1,
                "meta_validation_task_count": 2,
                "meta_train_task_ids": [0, 1, 2, 3, 4],
                "meta_tune_task_ids": [5],
                "meta_validation_task_ids": [6, 7],
            }), encoding="utf-8")
            ticks_root = root / "dataset" / "train"
            ticks_root.mkdir(parents=True)
            mid = 100.0 + 2.0 * np.sin(np.arange(row_count) / 8.0)
            pd.DataFrame({
                "timestamp": dataset["timestamp"],
                "bid_price": mid - 0.01,
                "ask_price": mid + 0.01,
            }).to_parquet(
                ticks_root / "Exness_XAUUSD_2025.parquet",
                index=False,
            )

            progress = io.StringIO()
            with contextlib.redirect_stdout(progress):
                result = run_training(
                    data_path,
                    tasks_path,
                    weights_path,
                    root / "runs",
                    "buy_target_label",
                    encoder_length=8,
                    rows_per_task=16,
                    hidden_size=4,
                    batch_size=8,
                    epochs=1,
                    reptile_iterations=1,
                    reptile_inner_steps=1,
                    learning_rate=1e-4,
                    seeds=(7, 8),
                    ticks_root=ticks_root,
                )

            self.assertEqual(result["status"], "PASS")
            self.assertIn("random_ddgda seed 7 epoch 1/1:", progress.getvalue())
            self.assertIn("validation_gross_pnl=", progress.getvalue())
            self.assertIn("Reptile meta-training iteration 1/1", progress.getvalue())
            self.assertIn("reptile_uniform seed 7 epoch 1/1:", progress.getvalue())
            step_logs = [
                line for line in progress.getvalue().splitlines()
                if " epoch 1/1 step " in line
            ]
            expected_steps = min(
                100,
                (result["training_sequence_count"] + 7) // 8,
            )
            self.assertEqual(len(step_logs), 8 * expected_steps)
            self.assertEqual(result["training_seeds"], [7, 8])
            self.assertEqual(result["input_feature_count"], 3)
            self.assertEqual(result["output_classes"]["0"], "stop barrier (-1)")
            self.assertAlmostEqual(
                sum(result["class_frequency_baseline_probabilities"]),
                1.0,
            )
            self.assertEqual(
                result["models"]["7"]["arms"]["random_ddgda"]["best_validation"]["rows"],
                16,
            )
            heldout_metrics = (
                result["models"]["7"]["arms"]["random_ddgda"]["heldout_evaluation"]
            )
            self.assertEqual(heldout_metrics["rows"], 16)
            self.assertIn("gross_pnl_quote_units_per_oz", heldout_metrics["pnl"])
            self.assertIn(
                "frequency_baseline_log_loss",
                result["models"]["7"]["arms"]["random_ddgda"]["best_validation"],
            )
            self.assertIn(
                "gross_pnl_quote_units_per_oz",
                result["models"]["7"]["arms"]["random_ddgda"]
                ["best_validation"]["validation_pnl"],
            )
            self.assertEqual(result["comparison_design"].split(":")[0], "2x2 factorial")
            self.assertEqual(
                result["models"]["7"]["reptile_meta_training"]["task_count"],
                5,
            )
            self.assertEqual(
                set(result["models"]["7"]["arms"]),
                {
                    "random_uniform",
                    "random_ddgda",
                    "reptile_uniform",
                    "reptile_ddgda",
                },
            )
            self.assertEqual(result["ddg_tune_task_ids_excluded"], [5])
            self.assertEqual(result["validation_task_ids"], [6])
            for checkpoint in result["artifacts"].values():
                self.assertTrue(Path(checkpoint).is_file())
            run_manifest = Path(next(iter(result["artifacts"].values()))).parent / "manifest.json"
            self.assertTrue(run_manifest.is_file())
            from ..scripts.evaluate_tft import _evaluate_checkpoint

            test_manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
            test_manifest.update({
                "requested_start": "2025-01-01T00:00:00+00:00",
                "requested_end_exclusive": "2027-01-01T00:00:00+00:00",
            })
            evaluated = _evaluate_checkpoint(
                Path(result["artifacts"]["random_uniform_seed7"]),
                data_path,
                test_manifest,
                {
                    "feature_names": result["input_features"],
                    "class_frequency_baseline_probabilities":
                        result["class_frequency_baseline_probabilities"],
                },
                target="buy_target_label",
                ticks_root=ticks_root,
                batch_rows=128,
                batch_size=8,
            )
            self.assertGreater(evaluated["rows"], 0)
            self.assertIn("cross_entropy", evaluated)
            self.assertIn("gross_pnl_quote_units_per_oz", evaluated["trading_pnl"])


if __name__ == "__main__":
    unittest.main()
