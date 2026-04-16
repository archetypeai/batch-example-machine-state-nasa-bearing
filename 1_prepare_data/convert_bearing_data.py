#!/usr/bin/env python3
"""
Step 1: Convert raw NASA IMS Bearing Dataset (Set 2) into CSV format.

Usage:
    python 1_prepare_data/convert_bearing_data.py

Reads:  data/raw/ims/2nd_test/ (984 files, 4 channels, 20,480 rows each)
Output:
    data/bearing_raw.csv          - All rows with sequential timestamp (no label)
    data/bearing_raw_labeled.csv  - All rows with label column (for evaluation)

Labeling (Set 2 -- bearing 1 outer race failure):
    Files 1-900  (~90%): healthy   -- bearing running normally
    Files 901-984 (~10%): degraded -- bearing approaching/at failure
"""

import csv
import os
import time

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
RAW_DIR = os.path.join(DATA_DIR, "raw", "ims", "2nd_test")

OUTPUT_RAW = os.path.join(DATA_DIR, "bearing_raw.csv")
OUTPUT_LABELED = os.path.join(DATA_DIR, "bearing_raw_labeled.csv")

COLUMN_NAMES = ["timestamp", "bearing_1", "bearing_2", "bearing_3", "bearing_4"]
ROWS_PER_FILE = 20_480
HEALTHY_FILE_CUTOFF = 900


def fmt_size(nbytes):
    if nbytes >= 1024 ** 3:
        return f"{nbytes / 1024**3:.2f} GB"
    if nbytes >= 1024 ** 2:
        return f"{nbytes / 1024**2:.0f} MB"
    return f"{nbytes / 1024:.0f} KB"


def main():
    print("=" * 60)
    print(" Step 1: Convert NASA IMS Bearing Data (Set 2)")
    print("=" * 60)
    print()

    if not os.path.isdir(RAW_DIR):
        print(f"  ERROR: {RAW_DIR} not found.")
        print(f"  Download and extract the NASA IMS Bearing Dataset first.")
        print(f"  See README.md for instructions.")
        return

    # Check if already converted
    if os.path.exists(OUTPUT_RAW) and os.path.exists(OUTPUT_LABELED):
        raw_size = os.path.getsize(OUTPUT_RAW)
        labeled_size = os.path.getsize(OUTPUT_LABELED)
        print(f"  bearing_raw.csv already exists ({fmt_size(raw_size)})")
        print(f"  bearing_raw_labeled.csv already exists ({fmt_size(labeled_size)})")
        print(f"  Delete these files to reconvert.")
        return

    # List and sort data files by timestamp filename
    filenames = sorted(os.listdir(RAW_DIR))
    # Filter out hidden files and directories
    filenames = [f for f in filenames if not f.startswith(".") and os.path.isfile(os.path.join(RAW_DIR, f))]
    total_files = len(filenames)

    print(f"  Raw directory:  {RAW_DIR}")
    print(f"  Total files:    {total_files}")
    print(f"  Rows per file:  {ROWS_PER_FILE:,}")
    print(f"  Expected rows:  {total_files * ROWS_PER_FILE:,}")
    print(f"  Healthy files:  1-{HEALTHY_FILE_CUTOFF} ({HEALTHY_FILE_CUTOFF} files)")
    print(f"  Degraded files: {HEALTHY_FILE_CUTOFF + 1}-{total_files} ({total_files - HEALTHY_FILE_CUTOFF} files)")
    print()

    # --- Convert all files ---
    print("[1/2] Writing bearing_raw.csv...")
    t0 = time.time()
    timestamp = 0
    total_rows = 0

    with open(OUTPUT_RAW, "w", newline="") as f_raw:
        writer_raw = csv.writer(f_raw)
        writer_raw.writerow(COLUMN_NAMES)

        for file_idx, fname in enumerate(filenames, start=1):
            filepath = os.path.join(RAW_DIR, fname)
            with open(filepath, "r") as fin:
                for line in fin:
                    parts = line.strip().split("\t")
                    if len(parts) != 4:
                        continue
                    writer_raw.writerow([timestamp] + parts)
                    timestamp += 1
                    total_rows += 1

            if file_idx % 100 == 0 or file_idx == total_files:
                print(f"    Processed {file_idx}/{total_files} files ({total_rows:,} rows)...")

    elapsed = time.time() - t0
    print(f"  {total_rows:,} rows in {elapsed:.1f}s ({fmt_size(os.path.getsize(OUTPUT_RAW))})")
    print()

    # --- Write labeled version ---
    print("[2/2] Writing bearing_raw_labeled.csv...")
    t0 = time.time()
    timestamp = 0
    labeled_columns = COLUMN_NAMES + ["label"]

    with open(OUTPUT_LABELED, "w", newline="") as f_labeled:
        writer_labeled = csv.writer(f_labeled)
        writer_labeled.writerow(labeled_columns)

        for file_idx, fname in enumerate(filenames, start=1):
            label = "healthy" if file_idx <= HEALTHY_FILE_CUTOFF else "degraded"
            filepath = os.path.join(RAW_DIR, fname)
            with open(filepath, "r") as fin:
                for line in fin:
                    parts = line.strip().split("\t")
                    if len(parts) != 4:
                        continue
                    writer_labeled.writerow([timestamp] + parts + [label])
                    timestamp += 1

            if file_idx % 100 == 0 or file_idx == total_files:
                print(f"    Processed {file_idx}/{total_files} files...")

    elapsed = time.time() - t0
    print(f"  {fmt_size(os.path.getsize(OUTPUT_LABELED))} ({elapsed:.1f}s)")

    # --- Summary ---
    print()
    print("=" * 60)
    print(" Summary")
    print("=" * 60)
    print(f"  bearing_raw.csv          {total_rows:>12,} rows  ({fmt_size(os.path.getsize(OUTPUT_RAW))})")
    print(f"  bearing_raw_labeled.csv  {total_rows:>12,} rows  ({fmt_size(os.path.getsize(OUTPUT_LABELED))})")
    healthy_rows = HEALTHY_FILE_CUTOFF * ROWS_PER_FILE
    degraded_rows = (total_files - HEALTHY_FILE_CUTOFF) * ROWS_PER_FILE
    print(f"    healthy:               {healthy_rows:>12,} rows  ({healthy_rows/total_rows*100:.1f}%)")
    print(f"    degraded:              {degraded_rows:>12,} rows  ({degraded_rows/total_rows*100:.1f}%)")
    print()
    print("Done! Next step: python 1_prepare_data/generate_labels.py")


if __name__ == "__main__":
    main()
