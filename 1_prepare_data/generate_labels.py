#!/usr/bin/env python3
"""
Step 2: Generate labels and split into n-shot + inference files.

Usage:
    python 1_prepare_data/generate_labels.py

Reads:  data/bearing_raw_labeled.csv
Output:
    data/bearing_healthy.csv          - 2,000 n-shot healthy examples (no label)
    data/bearing_degraded.csv         - 2,000 n-shot degraded examples (no label)
    data/bearing_inference.csv        - Remaining rows for batch inference (no label)
    data/bearing_quick_test_200.csv   - 200 random rows for quick testing (no label)

Label mapping:
    healthy  -> bearing running normally (files 1-900)
    degraded -> bearing approaching/at failure (files 901-984)
"""

import csv
import os
import random
import time

random.seed(42)

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
LABELED_FILE = os.path.join(DATA_DIR, "bearing_raw_labeled.csv")

FEATURE_COLUMNS = ["bearing_1", "bearing_2", "bearing_3", "bearing_4"]
OUTPUT_COLUMNS = ["timestamp"] + FEATURE_COLUMNS

N_SHOT_PER_CLASS = 2000
QUICK_TEST_SIZE = 200


def fmt_size(nbytes):
    if nbytes >= 1024 ** 3:
        return f"{nbytes / 1024**3:.2f} GB"
    if nbytes >= 1024 ** 2:
        return f"{nbytes / 1024**2:.0f} MB"
    return f"{nbytes / 1024:.0f} KB"


def main():
    print("=" * 60)
    print(" Step 2: Generate Labels and Split Data")
    print("=" * 60)
    print()

    if not os.path.exists(LABELED_FILE):
        print(f"  ERROR: {LABELED_FILE} not found.")
        print(f"  Run 'python 1_prepare_data/convert_bearing_data.py' first.")
        return

    # --- Read labeled CSV ---
    print("[1/2] Reading bearing_raw_labeled.csv...")
    t0 = time.time()

    healthy_rows = []
    degraded_rows = []
    total = 0

    with open(LABELED_FILE) as f:
        reader = csv.DictReader(f)
        for row in reader:
            total += 1
            label = row.get("label", "").strip()
            if label == "healthy":
                healthy_rows.append(row)
            elif label == "degraded":
                degraded_rows.append(row)

            if total % 5_000_000 == 0:
                print(f"    Read {total:,} rows...")

    print(f"  Total rows:    {total:,}")
    print(f"    healthy:     {len(healthy_rows):,}")
    print(f"    degraded:    {len(degraded_rows):,}")
    print(f"  Time: {time.time() - t0:.1f}s")
    print()

    # --- Split into n-shot + inference ---
    print("[2/2] Splitting into n-shot and inference files...")
    t0 = time.time()

    # Sample n-shots
    n_shot_healthy = random.sample(healthy_rows, min(N_SHOT_PER_CLASS, len(healthy_rows)))
    n_shot_degraded = random.sample(degraded_rows, min(N_SHOT_PER_CLASS, len(degraded_rows)))

    nshot_timestamps = set(r["timestamp"] for r in n_shot_healthy + n_shot_degraded)

    # Remaining rows for inference
    all_rows = healthy_rows + degraded_rows
    all_rows.sort(key=lambda r: int(r["timestamp"]))
    inference_rows = [r for r in all_rows if r["timestamp"] not in nshot_timestamps]

    # Quick test sample from inference rows
    quick_test = random.sample(inference_rows, min(QUICK_TEST_SIZE, len(inference_rows)))

    # Write files (feature columns + timestamp only, no label)
    files_to_write = {
        "bearing_healthy.csv": n_shot_healthy,
        "bearing_degraded.csv": n_shot_degraded,
        "bearing_inference.csv": inference_rows,
        "bearing_quick_test_200.csv": quick_test,
    }

    for filename, rows in files_to_write.items():
        path = os.path.join(DATA_DIR, filename)
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
            writer.writeheader()
            for row in rows:
                writer.writerow({col: row.get(col, "") for col in OUTPUT_COLUMNS})
        print(f"  {filename:<35} {len(rows):>12,} rows  {fmt_size(os.path.getsize(path)):>8}")

    print(f"\n  Time: {time.time() - t0:.1f}s")

    # --- Summary ---
    print()
    print("=" * 60)
    print(" Summary")
    print("=" * 60)
    print(f"  bearing_healthy.csv           {len(n_shot_healthy):>12,} rows  (n-shot: healthy)")
    print(f"  bearing_degraded.csv          {len(n_shot_degraded):>12,} rows  (n-shot: degraded)")
    print(f"  bearing_inference.csv         {len(inference_rows):>12,} rows  (batch inference)")
    print(f"  bearing_quick_test_200.csv    {QUICK_TEST_SIZE:>12,} rows  (quick test)")
    print()
    print("  N-shot samples are excluded from inference and quick test files.")
    print()
    print("Done! Next steps:")
    print("  python 1_prepare_data/convert_to_inference_jsonl.py data/bearing_inference.csv data/bearing_nano_200.jsonl --max-rows 200")
    print("  python 2_upload/upload_multipart.py data/bearing_inference.csv")


if __name__ == "__main__":
    main()
