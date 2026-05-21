#!/usr/bin/env python3
"""
Step 2: Generate contiguous n-shot files, inference file, and quick test file.

Usage:
    python 1_prepare_data/generate_labels.py

Reads:
    data/raw/ims/2nd_test/<snapshot_files>   (contiguous shot extraction)
    data/bearing_raw_labeled.csv             (inference stream)

Output:
    data/bearing_healthy.csv          - 2,000-row contiguous shot (one snapshot file)
    data/bearing_degraded.csv         - 2,000-row contiguous shot (one snapshot file)
    data/bearing_inference.csv        - Full labeled CSV minus the two shot snapshot files
    data/bearing_quick_test_200.csv   - 200-row contiguous block (one snapshot file)
    data/bearing_opt_slice.csv        - 40,960-row class-balanced slice (one healthy + one degraded snapshot)

Key changes from earlier random-sample prep:
  * Shots are 2,000 consecutive samples from a single snapshot file (~98 ms of
    20.48 kHz vibration data), preserving the temporal structure the omega
    model relies on. Previously, shots were `random.sample(...)` rows scattered
    across the entire 20.15M-row timeline -- non-contiguous, unordered, and
    invalid as time-series n-shot examples.
  * Inference excludes the two shot snapshot files (file #100 healthy, file
    #950 degraded) cleanly at file boundaries -- no per-row "holes" punched
    inside otherwise contiguous snapshots. The previous prep removed 4,000
    random rows from inference, creating thousands of micro-discontinuities
    that the sliding window would silently glue across.
  * No z-scoring: preflight already reports feature_scale PASS (~0.5-0.8
    decades). All four channels are accelerometer-g and share the same scale.

Snapshot layout reminder (from convert_bearing_data.py):
    984 raw files, each 20,480 rows @ 20.48 kHz (~1 s recording).
    Files 1-900   -> healthy
    Files 901-984 -> degraded (bearing 1 outer race failure)
    Sequential timestamps 0..20,151,679 in bearing_raw_labeled.csv.
"""

import csv
import os
import time

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
RAW_DIR = os.path.join(DATA_DIR, "raw", "ims", "2nd_test")
LABELED_FILE = os.path.join(DATA_DIR, "bearing_raw_labeled.csv")

FEATURE_COLUMNS = ["bearing_1", "bearing_2", "bearing_3", "bearing_4"]
OUTPUT_COLUMNS = ["timestamp"] + FEATURE_COLUMNS

N_SHOT_PER_CLASS = 2000
QUICK_TEST_SIZE = 200
ROWS_PER_SNAPSHOT = 20_480
HEALTHY_FILE_CUTOFF = 900
TOTAL_SNAPSHOTS = 984

# 1-based snapshot indices matching convert_bearing_data.py's file ordering.
# Picked mid-class to avoid edge effects (very first / very last snapshots).
HEALTHY_SHOT_FILE_IDX = 100   # mid-healthy
DEGRADED_SHOT_FILE_IDX = 950  # mid-degraded, fault well-developed
QUICK_TEST_FILE_IDX = 920     # early-degraded, distinct from both shots

# Class-diverse slice for config optimization (bearing_opt_slice.csv).
# 3W repo hit a hard problem with its 200-row pure-class quick test: every KNN
# config that found that class scored ~100% on it, so the grid search had no
# signal. We sidestep that by stitching one full healthy snapshot (#800) with
# one full degraded snapshot (#970) -- 40,960 class-balanced rows, both runs
# physically contiguous within their class block, neither overlapping with
# the shot snapshots (#100, #950) or the quick-test snapshot (#920).
OPT_SLICE_HEALTHY_FILE_IDX = 800
OPT_SLICE_DEGRADED_FILE_IDX = 970


def fmt_size(nbytes):
    if nbytes >= 1024 ** 3:
        return f"{nbytes / 1024**3:.2f} GB"
    if nbytes >= 1024 ** 2:
        return f"{nbytes / 1024**2:.0f} MB"
    return f"{nbytes / 1024:.0f} KB"


def file_label(file_idx):
    return "healthy" if file_idx <= HEALTHY_FILE_CUTOFF else "degraded"


def read_snapshot_rows(filepath, n_rows, start_timestamp):
    """Read the first n_rows from a tab-separated snapshot file.

    Assigns sequential integer timestamps starting at start_timestamp, matching
    the labeled CSV's convention (sequential across all files, with 10-minute
    physical gaps between snapshots hidden in the int sequence).
    """
    rows = []
    with open(filepath) as fin:
        for i, line in enumerate(fin):
            if i >= n_rows:
                break
            parts = line.strip().split("\t")
            if len(parts) != 4:
                continue
            row = {"timestamp": str(start_timestamp + len(rows))}
            for col, val in zip(FEATURE_COLUMNS, parts):
                row[col] = val
            rows.append(row)
    return rows


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def main():
    print("=" * 60)
    print(" Step 2: Generate Contiguous N-Shot, Inference, and Quick Test Files")
    print("=" * 60)
    print()

    if not os.path.isdir(RAW_DIR):
        print(f"  ERROR: {RAW_DIR} not found.")
        print(f"  Download and extract the NASA IMS Bearing Dataset first; "
              "see README.md.")
        return
    if not os.path.exists(LABELED_FILE):
        print(f"  ERROR: {LABELED_FILE} not found.")
        print(f"  Run 'python 1_prepare_data/convert_bearing_data.py' first.")
        return

    filenames = sorted(
        f for f in os.listdir(RAW_DIR)
        if not f.startswith(".") and os.path.isfile(os.path.join(RAW_DIR, f))
    )
    if len(filenames) < TOTAL_SNAPSHOTS:
        print(f"  ERROR: expected {TOTAL_SNAPSHOTS} snapshot files, found "
              f"{len(filenames)} in {RAW_DIR}.")
        return

    # Validate the picked indices are in the expected class regions.
    assert file_label(HEALTHY_SHOT_FILE_IDX) == "healthy", \
        f"HEALTHY_SHOT_FILE_IDX={HEALTHY_SHOT_FILE_IDX} is not in healthy region"
    assert file_label(DEGRADED_SHOT_FILE_IDX) == "degraded", \
        f"DEGRADED_SHOT_FILE_IDX={DEGRADED_SHOT_FILE_IDX} is not in degraded region"

    # --- Stage 1: extract contiguous shots from single snapshot files --------
    print(f"[1/4] Extracting contiguous shots ({N_SHOT_PER_CLASS} rows each)...")
    t0 = time.time()

    shots = [
        ("bearing_healthy.csv",  HEALTHY_SHOT_FILE_IDX,  N_SHOT_PER_CLASS),
        ("bearing_degraded.csv", DEGRADED_SHOT_FILE_IDX, N_SHOT_PER_CLASS),
    ]
    for out_name, file_idx, n_rows in shots:
        src_path = os.path.join(RAW_DIR, filenames[file_idx - 1])
        start_ts = (file_idx - 1) * ROWS_PER_SNAPSHOT
        rows = read_snapshot_rows(src_path, n_rows, start_ts)
        out_path = os.path.join(DATA_DIR, out_name)
        write_csv(out_path, rows)
        print(f"  {out_name:<35} {len(rows):>6} rows  "
              f"src=snapshot #{file_idx} ({filenames[file_idx - 1]}, "
              f"{file_label(file_idx)})")
    print(f"  ({time.time() - t0:.1f}s)")
    print()

    # --- Stage 2: inference = labeled CSV minus the two shot snapshot files --
    print("[2/4] Writing bearing_inference.csv "
          "(full labeled CSV minus shot snapshot files)...")
    t0 = time.time()

    healthy_excl_start = (HEALTHY_SHOT_FILE_IDX - 1) * ROWS_PER_SNAPSHOT
    healthy_excl_end = HEALTHY_SHOT_FILE_IDX * ROWS_PER_SNAPSHOT
    degraded_excl_start = (DEGRADED_SHOT_FILE_IDX - 1) * ROWS_PER_SNAPSHOT
    degraded_excl_end = DEGRADED_SHOT_FILE_IDX * ROWS_PER_SNAPSHOT

    inference_path = os.path.join(DATA_DIR, "bearing_inference.csv")
    rows_written = 0
    rows_excluded = 0
    with open(LABELED_FILE) as fin, open(inference_path, "w", newline="") as fout:
        reader = csv.DictReader(fin)
        writer = csv.DictWriter(fout, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        for row in reader:
            ts = int(row["timestamp"])
            if (healthy_excl_start <= ts < healthy_excl_end
                    or degraded_excl_start <= ts < degraded_excl_end):
                rows_excluded += 1
                continue
            writer.writerow({col: row.get(col, "") for col in OUTPUT_COLUMNS})
            rows_written += 1
            if rows_written % 5_000_000 == 0:
                print(f"    Wrote {rows_written:,} rows...")
    print(f"  bearing_inference.csv  {rows_written:,} rows  "
          f"(excluded {rows_excluded:,} rows from snapshot #{HEALTHY_SHOT_FILE_IDX} + #{DEGRADED_SHOT_FILE_IDX})  "
          f"{fmt_size(os.path.getsize(inference_path))}  ({time.time() - t0:.1f}s)")
    print()

    # --- Stage 3: quick test from a third snapshot file ----------------------
    print(f"[3/4] Picking contiguous {QUICK_TEST_SIZE}-row quick test...")
    t0 = time.time()

    qt_src_path = os.path.join(RAW_DIR, filenames[QUICK_TEST_FILE_IDX - 1])
    qt_start_ts = (QUICK_TEST_FILE_IDX - 1) * ROWS_PER_SNAPSHOT
    qt_rows = read_snapshot_rows(qt_src_path, QUICK_TEST_SIZE, qt_start_ts)
    qt_path = os.path.join(DATA_DIR, "bearing_quick_test_200.csv")
    write_csv(qt_path, qt_rows)
    print(f"  bearing_quick_test_200.csv  {len(qt_rows):>6} rows  "
          f"src=snapshot #{QUICK_TEST_FILE_IDX} ({filenames[QUICK_TEST_FILE_IDX - 1]}, "
          f"{file_label(QUICK_TEST_FILE_IDX)})")
    print(f"  ({time.time() - t0:.1f}s)")
    print()

    # --- Stage 4: class-balanced optimizer slice -----------------------------
    # Mirrors archetypeai-batch-examples-3w's 3w_opt_slice.csv pattern: the
    # 96-combo config optimizer needs a slice that contains *both* classes,
    # or every config either trivially scores 100% (single-class slice) or
    # gives no F1 signal. We stitch one full healthy snapshot (#800) with one
    # full degraded snapshot (#970). Both runs are physically contiguous
    # within their own snapshot block; the one boundary jump between them is
    # structurally identical to the ~983 snapshot-boundary jumps already
    # present in bearing_inference.csv, so the model sees nothing unusual.
    print("[4/4] Building class-balanced optimizer slice "
          "(bearing_opt_slice.csv)...")
    t0 = time.time()

    opt_h_src = os.path.join(RAW_DIR, filenames[OPT_SLICE_HEALTHY_FILE_IDX - 1])
    opt_h_start = (OPT_SLICE_HEALTHY_FILE_IDX - 1) * ROWS_PER_SNAPSHOT
    opt_h_rows = read_snapshot_rows(opt_h_src, ROWS_PER_SNAPSHOT, opt_h_start)

    opt_d_src = os.path.join(RAW_DIR, filenames[OPT_SLICE_DEGRADED_FILE_IDX - 1])
    opt_d_start = (OPT_SLICE_DEGRADED_FILE_IDX - 1) * ROWS_PER_SNAPSHOT
    opt_d_rows = read_snapshot_rows(opt_d_src, ROWS_PER_SNAPSHOT, opt_d_start)

    opt_path = os.path.join(DATA_DIR, "bearing_opt_slice.csv")
    write_csv(opt_path, opt_h_rows + opt_d_rows)
    print(f"  bearing_opt_slice.csv     {len(opt_h_rows) + len(opt_d_rows):>6} rows  "
          f"({len(opt_h_rows)} healthy from #{OPT_SLICE_HEALTHY_FILE_IDX}, "
          f"{len(opt_d_rows)} degraded from #{OPT_SLICE_DEGRADED_FILE_IDX})")
    print(f"  ({time.time() - t0:.1f}s)")
    print()

    # --- Summary -------------------------------------------------------------
    print("=" * 60)
    print(" Summary")
    print("=" * 60)
    print(f"  bearing_healthy.csv           {N_SHOT_PER_CLASS:>12,} rows  "
          f"(contiguous from snapshot #{HEALTHY_SHOT_FILE_IDX})")
    print(f"  bearing_degraded.csv          {N_SHOT_PER_CLASS:>12,} rows  "
          f"(contiguous from snapshot #{DEGRADED_SHOT_FILE_IDX})")
    print(f"  bearing_inference.csv         {rows_written:>12,} rows  "
          f"(982 of 984 snapshots; shot snapshots excluded)")
    print(f"  bearing_quick_test_200.csv    {QUICK_TEST_SIZE:>12,} rows  "
          f"(contiguous from snapshot #{QUICK_TEST_FILE_IDX})")
    print(f"  bearing_opt_slice.csv         {len(opt_h_rows) + len(opt_d_rows):>12,} rows  "
          f"(class-balanced: snapshot #{OPT_SLICE_HEALTHY_FILE_IDX} + #{OPT_SLICE_DEGRADED_FILE_IDX})")
    print()
    print("Done! Next steps:")
    print("  python 1_prepare_data/convert_to_inference_jsonl.py data/bearing_inference.csv data/bearing_nano_200.jsonl --max-rows 200")
    print("  python 2_upload/upload_multipart.py data/bearing_inference.csv")


if __name__ == "__main__":
    main()
