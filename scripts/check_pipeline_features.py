"""Print and audit the model features recorded by dataset_builder."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq

from feature_pipeline import load_selected_features


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", required=True, type=Path)
    args = parser.parse_args()

    manifest_path = args.dataset_dir / "manifest.json"
    dataset_path = args.dataset_dir / "dataset.parquet"
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    feature_names = manifest.get("feature_names")
    if not isinstance(feature_names, list) or not feature_names:
        raise ValueError(f"{manifest_path} has no non-empty feature_names list")
    if len(feature_names) != len(set(feature_names)):
        raise ValueError(f"{manifest_path} contains duplicate feature names")

    selected = set(load_selected_features())
    unexpected = [name for name in feature_names if name not in selected]
    if unexpected:
        raise ValueError(f"Pipeline used features outside the selected list: {unexpected}")

    columns = set(pq.ParquetFile(dataset_path).schema_arrow.names)
    missing = [name for name in feature_names if name not in columns]
    if missing:
        raise ValueError(f"Manifest features missing from {dataset_path}: {missing}")

    print(f"Features used by the pipeline ({len(feature_names)}):")
    for name in feature_names:
        print(name)


if __name__ == "__main__":
    main()
