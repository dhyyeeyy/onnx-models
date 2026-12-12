"""Convert the train/test Exness tick ZIP archives to Parquet in place."""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def convert_archive(archive_path: Path, chunk_rows: int = 500_000) -> tuple[Path, int]:
    output_path = archive_path.with_suffix(".parquet")
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output_path}")
    if chunk_rows < 1:
        raise ValueError("chunk_rows must be positive")

    temporary_path = output_path.with_suffix(".parquet.partial")
    if temporary_path.exists():
        raise FileExistsError(f"Remove incomplete output before retrying: {temporary_path}")

    writer = None
    row_count = 0
    try:
        with ZipFile(archive_path) as archive:
            members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
            if len(members) != 1:
                raise ValueError(f"{archive_path} must contain exactly one CSV file")
            with archive.open(members[0]) as stream:
                chunks = pd.read_csv(
                    stream,
                    usecols=["Exness", "Symbol", "Timestamp", "Bid", "Ask"],
                    dtype={
                        "Exness": "string",
                        "Symbol": "string",
                        "Timestamp": "string",
                        "Bid": "float64",
                        "Ask": "float64",
                    },
                    chunksize=chunk_rows,
                    quoting=csv.QUOTE_MINIMAL,
                )
                for chunk in chunks:
                    frame = chunk.rename(columns={
                        "Timestamp": "timestamp",
                        "Bid": "bid_price",
                        "Ask": "ask_price",
                    })
                    frame["timestamp"] = pd.to_datetime(
                        frame["timestamp"], utc=True, errors="raise"
                    )
                    frame = frame[
                        ["timestamp", "bid_price", "ask_price", "Exness", "Symbol"]
                    ]
                    table = pa.Table.from_pandas(frame, preserve_index=False)
                    if writer is None:
                        writer = pq.ParquetWriter(temporary_path, table.schema, compression="zstd")
                    elif not table.schema.equals(writer.schema, check_metadata=False):
                        raise ValueError(f"Inconsistent CSV chunk schema in {archive_path}")
                    writer.write_table(table)
                    row_count += len(frame)

        if writer is None:
            raise ValueError(f"No CSV rows found in {archive_path}")
        writer.close()
        writer = None
        os.replace(temporary_path, output_path)
        return output_path, row_count
    except Exception:
        if writer is not None:
            writer.close()
        temporary_path.unlink(missing_ok=True)
        raise


def convert_dataset(dataset_root: Path, chunk_rows: int = 500_000) -> None:
    for split in ("train", "test"):
        split_root = dataset_root / split
        if not split_root.is_dir():
            raise FileNotFoundError(f"Dataset split directory not found: {split_root}")
        archives = sorted(split_root.rglob("*.zip"))
        if not archives:
            raise FileNotFoundError(f"No ZIP archives found in {split_root}")
        for archive_path in archives:
            output_path, row_count = convert_archive(archive_path, chunk_rows)
            print(f"{archive_path.name} -> {output_path.name}: {row_count:,} rows")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=PROJECT_ROOT / "dataset",
        help="Folder containing train and test directories",
    )
    parser.add_argument("--chunk-rows", type=int, default=500_000)
    args = parser.parse_args()
    convert_dataset(args.dataset_root, args.chunk_rows)


if __name__ == "__main__":
    main()
