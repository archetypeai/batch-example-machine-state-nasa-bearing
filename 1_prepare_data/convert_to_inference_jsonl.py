#!/usr/bin/env python3
"""
Convert bearing CSV to JSONL format for Nano Inference Pipeline.

Usage:
    python convert_to_inference_jsonl.py data/bearing_inference.csv data/bearing_nano_200.jsonl --max-rows 200

Input format (per line):
    {"system": "...", "instruction": "...", "prompt": "..."}

See: https://github.com/archetypeai/atai_core/tree/main/services/jos_service/nano_inference#input-format
"""

import csv
import json
import os
import sys
import time

SYSTEM = """You are a vibration analysis engineer. You analyze accelerometer data from industrial bearings.

Sensor definitions:
- bearing_1: Accelerometer channel 1 (bearing 1, loaded end)
- bearing_2: Accelerometer channel 2 (bearing 2)
- bearing_3: Accelerometer channel 3 (bearing 3)
- bearing_4: Accelerometer channel 4 (bearing 4)

Data is sampled at 20 kHz with 1-second snapshots taken every 10 minutes. Values are vibration acceleration readings in g (standard gravity units)."""

INSTRUCTION = "Analyze this bearing vibration snapshot. Does this data indicate healthy bearing operation or signs of degradation (e.g., increased vibration amplitude, impulse patterns, spectral changes)? Explain your reasoning based on the acceleration values across all 4 channels."

FEATURE_COLUMNS = ["bearing_1", "bearing_2", "bearing_3", "bearing_4"]


def row_to_record(row: dict) -> dict:
    """Convert a CSV row to a Nano Inference record."""
    features_text = ", ".join(
        f"{col}: {row[col]}" for col in FEATURE_COLUMNS
    )
    return {
        "system": SYSTEM,
        "instruction": INSTRUCTION,
        "prompt": features_text,
    }


def main():
    if len(sys.argv) < 3:
        print(f"Usage: {sys.argv[0]} <input.csv> <output.jsonl> [--max-rows N]")
        sys.exit(1)

    input_path = sys.argv[1]
    output_path = sys.argv[2]

    max_rows = None
    if "--max-rows" in sys.argv:
        max_rows = int(sys.argv[sys.argv.index("--max-rows") + 1])

    print(f"Input:  {input_path}")
    print(f"Output: {output_path}")
    if max_rows:
        print(f"Max rows: {max_rows:,}")
    print()

    t0 = time.time()
    count = 0

    with open(input_path, "r") as fin, open(output_path, "w") as fout:
        reader = csv.DictReader(fin)
        for row in reader:
            record = row_to_record(row)
            fout.write(json.dumps(record) + "\n")
            count += 1
            if count % 100_000 == 0:
                print(f"  Converted {count:,} rows...")
            if max_rows and count >= max_rows:
                break

    elapsed = time.time() - t0
    size = os.path.getsize(output_path)
    size_str = f"{size / 1024:.0f} KB" if size < 1024**2 else f"{size / 1024**2:.0f} MB"

    print(f"\nDone! {count:,} records in {elapsed:.1f}s ({size_str})")


if __name__ == "__main__":
    main()
