# Archetype AI Batch Processing Examples (NASA IMS Bearing)

End-to-end examples for batch upload, batch inference, and batch fine-tuning (TBD) on the Archetype AI platform using the [NASA IMS Bearing Dataset](https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/) (Set 2: 984 files, 4 accelerometer channels, bearing degradation to failure).

Uses the `omega_1_4_base` model with the `/v0.5/batch/jobs` endpoint.

**What's included:**

| Step | Script | Description |
|------|--------|-------------|
| Prepare data | `1_prepare_data/` | Convert raw bearing files to CSV, generate labels, split into n-shot/inference files |
| Upload | `2_upload/` | Multipart presigned URL upload for large files (Python, shell, curl) |
| Batch jobs | `3_batch_jobs/` | Machine State classification (healthy vs degraded) |
| Download | `4_download_outputs/` | Paginated output download via presigned S3 URLs |
| Evaluate | `5_evaluate/` | Compare predictions against ground truth (accuracy, F1) |
| Optimize | `3_batch_jobs/optimize_config.py` | Grid search over pipeline hyperparameters |

**Pipeline:** Machine State — classifies vibration windows as "healthy" vs "degraded" using n-shot examples + KNN

**Quick start:** Small data files (n-shot, quick test) are pre-built in `data/`. Large files (raw CSV, labeled CSV, full inference CSV) must be regenerated locally — see [step 3 (Prepare Data)](#3-prepare-data).

## Recent prep change: contiguous shots

The previous prep destroyed temporal continuity in both directions: shot files were random rows scattered across the 20.15M-row timeline (invalid as time-series n-shot examples — preflight FAILed `timestamp_monotonic` on both), and the inference file had thousands of single-row "holes" where shot rows had been pulled, which the sliding window silently glues across. See the [`omega-model-performance`](https://github.com/archetypeai/omega-model-performance) cross-repo writeup for the full pattern across the seven sibling repos.

### What changed

| | Before | After |
|---|---|---|
| Shot construction | `random.sample(healthy_rows, 2000)` scattered across 20.15M rows | 2,000 contiguous rows from a single ~1 s snapshot file (#100 healthy, #950 degraded) |
| Inference file | Full labeled CSV minus 4,000 random rows (thousands of micro-holes) | Full labeled CSV minus 2 entire shot snapshots (40,960 rows / 2 clean holes at existing file boundaries) |
| Optimizer eval target | 200 random rows from inference (single-class drift, no F1 signal) | 40,960-row class-balanced slice (`bearing_opt_slice.csv`) — one healthy snapshot + one degraded snapshot, both non-shot, non-quick-test |
| Preflight | 12 PASS / 0 WARN / 2 FAIL (`timestamp_monotonic` on both shot files) | **14 PASS / 0 WARN / 0 FAIL** |
| Z-scoring | n/a | Not added — `feature_scale` already PASSes (~0.5-0.8 decades, all four channels are accelerometer-g) |

### Performance evidence so far

**96-combo optimizer on `bearing_opt_slice.csv`** (40,960 class-balanced rows) — same grid, same model, only prep changed:

| Prep | Top config | Accuracy | F1 | Precision | Recall |
|---|---|---:|---:|---:|---:|
| Before (random shots, eval on 200-row `quick_test_200`) | w=16, k=5, euclidean, uniform | 0.411 | 0.548 | — | — |
| **After (contiguous shots, eval on `opt_slice`)** | **w=128, k=11, euclidean, uniform** | **0.863** | **0.842** | **1.000** | **0.727** |

Caveat: the two rows aren't strictly apples-to-apples — the eval slice changed too (the old `quick_test_200` had no usable F1 signal once we made shots contiguous, since a contiguous 200-row pure-class slice trivially scores 100% for any config that finds the class). What this table *does* show: with the new prep, **default config (w=64, k=5, euclidean, uniform) hits acc 0.842 / F1 0.815 on the same opt_slice** — already comfortably above the old setup's optimized-best of F1 0.548.

**Window size dominates** in the new optimizer leaderboard:

| `window_size` | Mean F1 | Max F1 | Min F1 |
|---:|---:|---:|---:|
| 16 | 0.716 | 0.730 | 0.699 |
| 32 | 0.808 | 0.818 | 0.795 |
| 64 (default) | 0.808 | 0.819 | 0.797 |
| 128 | **0.824** | **0.842** | 0.801 |

All 24 configs at w=128 outscore all 24 configs at w=16 on F1. With the old random-shot prep, the optimizer winner was w=16 — that result reverses cleanly under contiguous shots, and the full-run numbers below confirm the same direction at scale.

### Full-run results (20.1M rows)

Both default and optimized configs were re-run end-to-end on the new contiguous-shot prep. The dev endpoint OOM'd both jobs at ~7-8% after ~15-19 hours (`k8s exit=137`, BackoffLimitExceeded); the jobs were re-submitted on staging where they completed cleanly in ~3.5 hours each.

| Config | Accuracy | F1 (healthy) | Precision | Recall | vs. published random-shot baseline |
|---|---:|---:|---:|---:|---|
| **Default** (w=64, k=5, euclidean, uniform) | **0.8504** | **0.9120** | 0.9889 | 0.8461 | was 67.2% / F1 0.795 → **+17.8pp acc / +0.117 F1** |
| **Optimized** (w=128, k=11, euclidean, uniform) | **0.9195** | **0.9542** | 0.9955 | 0.9162 | was 50.7% / F1 0.651 → **+41.3pp acc / +0.303 F1** |

**Two structural shifts from prep alone** (same model, same configs):

1. **Optimization verdict flipped.** With random-shot prep, default beat optimized by 16.5pp ("use the default for production"). With contiguous-shot prep, optimized beats default by 6.9pp — the grid-search winner now actually generalizes to the full run.
2. **Generic `omega_1_4_base` clears 92%**, comparable to Volve's fine-tuned `omega_1_3_surface` result on drilling data. The fault signal is strong once the n-shot examples represent contiguous time series.

### Why the prediction count is smaller than the label count

The evaluator may report fewer predictions than there are rows in `bearing_raw_labeled.csv`. This is expected; there are two distinct sources of gap:

```
Labeled CSV rows ............................... 20,152,320
  − Shot snapshots excluded from inference (#100 + #950) .... 40,960   (interior gap)
  = Inference file rows .......................... 20,111,360
  − Trailing window (window_size − 1) .................. 63 / 127       (tail gap)
  = Predictions ................................. 20,111,297 (default) / 20,111,233 (optimized)
```

- **Interior gap of 40,960 rows** — the two shot snapshots (#100 healthy, #950 degraded) are deliberately excluded from the inference file so the model isn't tested on the exact data it was trained on. They still appear in `bearing_raw_labeled.csv` (ground truth keeps everything), so a naive `predictions vs labels` row count off by ~41K is *by design*.
- **Trailing gap of `window_size − 1`** — sliding-window inference with `step_size = 1` produces a prediction at the *end* of each window. The last `W − 1` rows of the inference file can't be a window endpoint (there aren't W more rows after them). At `window_size = 64` that's 63 rows, at `window_size = 128` it's 127 rows. So in the optimized job, the highest predicted timestamp is `20,152,319 − 127 = 20,152,192`.

This does **not** bias the accuracy/F1 — the evaluator does an inner join on timestamp (`Matched: 20,111,233` with `Unmatched: 0` for the optimized job). Every prediction it makes is checked against ground truth; the 41K rows with no prediction simply aren't in the denominator.

## 1. Setup

```bash
# Clone
git clone https://github.com/archetypeai/archetype-batch-examples-nasa-bearing.git
cd archetype-batch-examples-nasa-bearing

# Configure credentials
cp .env.example .env
# Edit .env with your ATAI_API_KEY and ATAI_API_ENDPOINT

# Create a virtual environment
python3 -m venv myenv

# Activate it
source myenv/bin/activate

# Install Python dependencies
pip install requests

# Deactivate when done
deactivate
```

## 2. Dataset

These examples use the [NASA IMS Bearing Dataset](https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/) from the NASA Prognostics Center of Excellence -- accelerometer data from a bearing run-to-failure experiment conducted at the University of Cincinnati Center for Intelligent Maintenance Systems (IMS).

> Qiu, H., Lee, J., Lin, J., and Yu, G. (2006). "Wavelet Filter-based Weak Signature Detection Method and its Application on Rolling Element Bearing Prognostics." *Journal of Sound and Vibration* 289, 1066-1090.

The dataset is publicly available from NASA's Prognostics Data Repository for research purposes.

### Why Vibration Data?

In industrial settings, rotating machinery (bearings, motors, pumps, turbines) are monitored with accelerometers to detect early signs of degradation before catastrophic failure. This is the foundation of **predictive maintenance**.

**Healthy** (normal operation):
- Low, stable vibration amplitude across all channels
- No impulse patterns or spectral anomalies
- Consistent baseline behavior over time

**Degraded** (approaching failure):
- Increased vibration amplitude, especially on the failing bearing
- Impulse patterns from defect contact (outer race, inner race, rolling elements)
- Spectral energy shifts to characteristic fault frequencies
- Progressive worsening over the final hours/days before failure

**Why bearing health classification matters:**

1. **Safety** -- preventing catastrophic bearing failure in critical equipment
2. **Cost reduction** -- replacing bearings during planned maintenance vs. emergency shutdowns
3. **Uptime** -- maximizing operational availability of industrial assets
4. **Scalability** -- automated monitoring of thousands of bearings across a facility

### Experiment Setup (Set 2)

Four Rexnord ZA-2115 double-row bearings were installed on a loaded shaft (6,000 lbs radial load) and run continuously at 2,000 RPM. Accelerometers recorded 1-second vibration snapshots at 20 kHz every 10 minutes for 7 days until bearing 1 suffered an outer race failure.

- **Duration:** ~7 days (984 snapshots)
- **Sampling:** 20 kHz, 1-second snapshots every 10 minutes
- **Rows per file:** 20,480 (20,000 Hz x ~1.024 seconds)
- **Failure mode:** Bearing 1 outer race defect

### Sensor Channels

| Column | Description | Type |
|--------|-------------|------|
| `bearing_1` | Accelerometer channel 1 (bearing 1 -- fails with outer race defect) | vibration (g) |
| `bearing_2` | Accelerometer channel 2 (bearing 2) | vibration (g) |
| `bearing_3` | Accelerometer channel 3 (bearing 3) | vibration (g) |
| `bearing_4` | Accelerometer channel 4 (bearing 4) | vibration (g) |

### Download

The NASA IMS Bearing Dataset requires manual download and extraction. The archive is nested: **zip -> 7z -> rar -> data files**.

1. Download `IMS.7z` (or the bearing dataset archive) from the [NASA Prognostics Data Repository](https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/)

2. Extract the nested archives:
   ```bash
   # The archive structure is nested:
   # bearings.zip -> IMS.7z (or similar) -> *.rar files -> data files

   # Step 1: Unzip the outer archive
   cd data/
   unzip bearings.zip        # produces IMS/ or similar

   # Step 2: Extract 7z (requires p7zip or 7z)
   7z x IMS.7z               # produces .rar files
   # or: brew install p7zip && 7z x IMS.7z

   # Step 3: Extract RAR files (requires unrar)
   cd raw/ims/
   unrar x 2nd_test.rar      # produces 2nd_test/ directory
   # or: brew install unrar && unrar x 2nd_test.rar
   ```

3. Verify the extraction:
   ```bash
   ls data/raw/ims/2nd_test/ | wc -l
   # Expected: 984 files
   ls data/raw/ims/2nd_test/ | head -3
   # 2004.02.12.10.32.39
   # 2004.02.12.10.42.39
   # 2004.02.12.10.52.39
   ```

Each file contains 20,480 tab-separated rows with 4 columns (no headers) -- one column per bearing accelerometer.

## 3. Prepare Data

> **Note on file sizes:** Steps 1 and 2 produce large files that are **not committed** to this repo. You must run these steps locally to regenerate them. The small output files (`bearing_healthy.csv`, `bearing_degraded.csv`, `bearing_quick_test_200.csv`) are pre-built and committed in `data/`.

### Step 1: Convert raw bearing files to CSV

```bash
python 1_prepare_data/convert_bearing_data.py
```

Reads all 984 files from `data/raw/ims/2nd_test/`, sorts by timestamp filename, concatenates into a single CSV with sequential timestamp column.

Output files:

| File | Rows | Description | In Repo? |
|------|------|-------------|----------|
| `bearing_raw.csv` | ~20,152,320 | All rows, no label | No |
| `bearing_raw_labeled.csv` | ~20,152,320 | All rows with label column | No |

Labels are assigned by file position:
- Files 1-900 (~90%): `healthy` -- bearing running normally
- Files 901-984 (~10%): `degraded` -- bearing approaching/at failure

### Step 2: Generate labels and split data

```bash
python 1_prepare_data/generate_labels.py
```

Output files:

| File | Rows | Size | In Repo? |
|------|------|------|----------|
| `bearing_healthy.csv` | 2,000 | ~50 KB | Yes |
| `bearing_degraded.csv` | 2,000 | ~50 KB | Yes |
| `bearing_inference.csv` | ~20,111,360 | ~680 MB | No |
| `bearing_quick_test_200.csv` | 200 | ~5 KB | Yes |
| `bearing_opt_slice.csv` | 40,960 | ~1 MB | Yes |

Notes:
- Labels are from file position in the run-to-failure test (not derived from features)
- Dataset breakdown: ~91.7% healthy vs ~8.3% degraded
- Shots are **2,000 consecutive samples from a single snapshot file** (~98 ms of 20.48 kHz vibration data), preserving temporal contiguity for the omega model. Healthy shot source = snapshot #100, degraded shot source = snapshot #950 (mid-class to avoid edge effects). The previous prep used `random.sample(...)` rows scattered across the entire 20.15M-row timeline, which destroyed the temporal structure n-shot examples are supposed to capture.
- Inference is the full labeled CSV minus the two shot snapshot files (40,960 rows excluded at clean snapshot-file boundaries — no per-row "holes" inside otherwise-contiguous snapshots).
- Quick test is 200 contiguous samples from snapshot #920 (different from both shot files).
- Optimizer slice (`bearing_opt_slice.csv`) is a 40,960-row class-balanced stitched slice (one healthy snapshot #800 + one degraded snapshot #970). `3_batch_jobs/optimize_config.py` uses this instead of `quick_test_200` because a pure single-class quick test gives the 96-combo grid search no signal (every config trivially scores 100% if all rows are one class).

### Workflow

```
1. Upload n-shot examples (bearing_healthy.csv, bearing_degraded.csv)
2. Upload inference data (bearing_inference.csv)
3. Run Machine State batch job to classify healthy vs. degraded
4. Download outputs and evaluate predictions
```

## 4. Upload Files

The multipart upload uses a 3-step presigned URL flow:

```
1. POST /v0.5/files/uploads/initiate     -> server returns presigned S3 URLs
2. PUT  each part to presigned URL        -> upload directly to S3, collect ETags
3. POST /v0.5/files/uploads/{id}/complete -> finalize with ETags
```

The server automatically selects `simple` (single PUT) or `multipart` (chunked) strategy based on file size.

Upload all prepared files:

### Python

```bash
# Machine State pipeline files
python 2_upload/upload_multipart.py data/bearing_healthy.csv
python 2_upload/upload_multipart.py data/bearing_degraded.csv
python 2_upload/upload_multipart.py data/bearing_inference.csv

# Quick test for Machine State pipeline (200-row sample)
python 2_upload/upload_multipart.py data/bearing_quick_test_200.csv

```

### Shell Script

```bash
chmod +x 2_upload/upload_multipart.sh

# Machine State pipeline files
./2_upload/upload_multipart.sh data/bearing_healthy.csv
./2_upload/upload_multipart.sh data/bearing_degraded.csv
./2_upload/upload_multipart.sh data/bearing_inference.csv

# Quick test (200-row sample)
./2_upload/upload_multipart.sh data/bearing_quick_test_200.csv
```

### curl Commands

Step-by-step curl commands for manual execution. See [2_upload/upload_multipart_curl.md](2_upload/upload_multipart_curl.md).

```bash
# Initiate upload for each file
for FILE in bearing_healthy.csv bearing_degraded.csv bearing_inference.csv bearing_quick_test_200.csv; do
  FILE_SIZE=$(stat -f%z "data/$FILE")
  curl -s -X POST "$BASE_URL/files/uploads/initiate" \
    -H "Authorization: Bearer $ATAI_API_KEY" \
    -H "Content-Type: application/json" \
    -d "{\"filename\":\"$FILE\",\"file_type\":\"text/csv\",\"num_bytes\":$FILE_SIZE}"
  echo
done

```

## 5. Batch Jobs

Create and monitor batch jobs via `POST /v0.5/batch/jobs`.

### Machine State Job Pipeline

Classifies time-series data using n-shot examples. Uses the Newton foundation model to vectorize data windows, then a KNN classifier to predict class.

**Pipeline key:** `machine-state-classification`

**Model type:** `omega_1_4_base` -- general-purpose model that accepts arbitrary column counts.

**Input ports:**
- `worker.inference` -- files to classify
- `worker.n_shots` -- labeled example files with `metadata.class`

**Config:**
```yaml
worker:
  parallelism: 1
  config:
    model_type: "omega_1_4_base"
    batch_size: 32
    reader_config:
      data_columns:
        - "bearing_1"
        - "bearing_2"
        - "bearing_3"
        - "bearing_4"
      timestamp_column: "timestamp"
      window_size: 64
      step_size: 1
    classifier_config:
      n_neighbors: 5
      metric: "euclidean"
      weights: "uniform"
      normalize_embeddings: false
    flush_every_n_iteration: 150
```

**Prerequisites:** Upload files first (see [step 4](#4-upload-files)). The scripts reference files by name on the platform.

#### Quick test (200-row sample)

Uses `bearing_quick_test_200.csv` with the same n-shot files -- fast way to verify the pipeline works:

```bash
curl -s -X POST "$BASE_URL/batch/jobs" \
  -H "Authorization: Bearer $ATAI_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "bearing-quick-test",
    "pipeline_type": "batch",
    "pipeline_key": "machine-state-classification",
    "inputs": {
      "worker.inference": [{"file_id": "bearing_quick_test_200.csv"}],
      "worker.n_shots": [
        {"file_id": "bearing_healthy.csv", "metadata": {"class": "healthy"}},
        {"file_id": "bearing_degraded.csv", "metadata": {"class": "degraded"}}
      ]
    },
    "parameters": {
      "worker": {
        "parallelism": 1,
        "config": {
          "batch_size": 32,
          "classifier_config": {"metric": "euclidean", "n_neighbors": 5, "normalize_embeddings": false, "weights": "uniform"},
          "flush_every_n_iteration": 150,
          "model_type": "omega_1_4_base",
          "reader_config": {
            "data_columns": ["bearing_1","bearing_2","bearing_3","bearing_4"],
            "step_size": 1,
            "timestamp_column": "timestamp",
            "window_size": 64
          }
        }
      }
    }
  }'
```

#### Full run (~20M rows)

Uses `bearing_inference.csv` -- takes several hours on GPU:

**Python:**
```bash
python 3_batch_jobs/create_machine_state_job.py
```

**Shell:**
```bash
chmod +x 3_batch_jobs/create_machine_state_job.sh
./3_batch_jobs/create_machine_state_job.sh
```

**curl:**
See [3_batch_jobs/create_machine_state_job_curl.md](3_batch_jobs/create_machine_state_job_curl.md) for the full curl walkthrough.

### Monitoring Jobs

```bash
# Check status (PENDING -> RUNNING -> COMPLETED / FAILED / CANCELLED)
curl -s "$BASE_URL/batch/jobs/$JOB_ID" -H "Authorization: Bearer $ATAI_API_KEY"

# View events/logs
curl -s "$BASE_URL/batch/jobs/$JOB_ID/events" -H "Authorization: Bearer $ATAI_API_KEY"

# List all jobs
curl -s "$BASE_URL/batch/jobs" -H "Authorization: Bearer $ATAI_API_KEY"
```

### Downloading Outputs

Job outputs are available via `GET /v0.5/batch/jobs/{job_id}/outputs` which returns paginated output metadata with presigned S3 download URLs (1-hour expiry, no auth needed).

```bash
python 4_download_outputs/download_outputs.py <job_id> outputs/
# or
./4_download_outputs/download_outputs.sh <job_id> outputs/
```

See also: [4_download_outputs/download_outputs_curl.md](4_download_outputs/download_outputs_curl.md)

## 6. Evaluation

### Machine State Pipeline

Compare Machine State predictions against ground truth labels.

**Prerequisite:** Generate labels first (see [step 1 of data prep](#step-1-convert-raw-bearing-files-to-csv)):
```bash
python 1_prepare_data/convert_bearing_data.py
```

#### Quick test evaluation (200 rows)

```bash
python 5_evaluate/evaluate_results.py <quick_test_job_id>
```

Quick test results (`omega_1_4_base`, window=64, k=5, euclidean):

| Metric | Value |
|--------|-------|
| Accuracy | 40.1% |
| Precision (healthy) | **85.7%** |
| Recall (healthy) | 39.3% |
| F1 | 53.9% |

#### Full run evaluation (~20M rows)

```bash
python 5_evaluate/evaluate_results.py <full_run_job_id>
```

Full run results (`omega_1_4_base`, window=64, k=5, euclidean, ~3.2 hours):

```
  Predictions:    20,148,257
  Matched:        20,148,257

  Confusion Matrix
                         Pred Healthy   Pred Degraded
  Actual Healthy           12,830,647       5,599,353
  Actual Degraded           1,003,759         714,498

  Accuracy:           0.6723  (13,545,145 / 20,148,257)
  Precision:          0.9274  (healthy)
  Recall:             0.6962  (healthy)
  F1 Score:           0.7953

  Healthy predictions:   13,834,406  (68.7%)
  Degraded predictions:   6,313,851  (31.3%)
```

**92.7% precision** — when the model predicts "healthy," it's correct 93% of the time. The F1 score (79.5%) improves dramatically from the quick test (53.9%), confirming that the model benefits from more context at scale.

**Cross-dataset comparison:**

| Dataset | Model | Data Type | Full Run F1 |
|---------|-------|-----------|-------------|
| Volve drilling | omega_1_3_surface | Time series (drilling sensors) | **82.4%** |
| NASA bearing | omega_1_4_base | Time series (vibration) | **79.5%** |
| HIGGS physics | omega_1_4_base | Independent events (not time series) | 48.8% |

The omega models excel on real time-series data where sliding windows capture meaningful temporal patterns. They do not work on non-temporal data like HIGGS where consecutive rows are independent observations.

## 7. Config Optimization

You can improve results by optimizing the Machine State pipeline config. The optimizer script runs a grid search over key hyperparameters using the 200-row quick test dataset:

```bash
python 3_batch_jobs/optimize_config.py
```

This searches over:

| Parameter | Values | Description |
|-----------|--------|-------------|
| `window_size` | 16, 32, 64, 128 | Data points per classification window |
| `n_neighbors` | 3, 5, 7, 11 | KNN neighbors for classification |
| `metric` | euclidean, cosine, manhattan | Distance metric |
| `weights` | uniform, distance | KNN weight function |

**96 combinations** — each takes ~1-2 minutes (4 columns is less compute than 28), so the full search completes in ~2-3 hours. Supports resume — re-run after interruption and it skips completed combinations.

### Optimization Results

**Top 5 by F1 Score:**

| window | k | metric | weights | Accuracy | Precision | F1 |
|--------|---|--------|---------|----------|-----------|-----|
| 16 | 5 | euclidean | uniform | 41.1% | 86.8% | **0.548** |
| 32 | 3 | manhattan | uniform | 41.4% | **90.8%** | 0.544 |
| 64 | 3 | euclidean | uniform | 40.1% | 85.7% | 0.539 |
| 64 | 7 | manhattan | uniform | 40.9% | 88.7% | 0.537 |
| 32 | 5 | manhattan | uniform | 40.8% | — | 0.537 |

**Key findings from quick test:**
- All top configs achieve **85-91% precision** — when the model predicts "healthy," it's almost always right
- Small `window_size` (16-32) slightly outperforms large (64-128) on quick test F1
- `manhattan` metric achieves the highest precision (90.8%)
- `weights` (uniform vs distance) has minimal impact

### Full Run Comparison (20M rows)

| Metric | Default (window=64, k=5, euclidean) | Optimized (window=16, k=5, euclidean) |
|--------|-------------------------------------|---------------------------------------|
| **Accuracy** | **67.2%** | 50.7% |
| **Precision** | 92.7% | 92.3% |
| **Recall** | **69.6%** | 50.3% |
| **F1** | **79.5%** | 65.1% |

**The default config (window=64) wins at full scale.** The optimizer's quick-test winner (window=16) underperforms on the full dataset because:
- `window=64` captures more temporal context per window (64 samples = 3.2ms of vibration at 20kHz)
- `window=16` is too narrow to reliably distinguish healthy from degraded vibration patterns at scale
- Quick test results (200 rows) don't always predict full-run performance

**Recommendation:** Use the default config (`window_size=64`) for production. Always validate optimizer results with a full run before deploying.

## Data Attribution

The bearing data used in these examples is from the **NASA IMS Bearing Dataset**, publicly available from NASA's [Prognostics Data Repository](https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/).

> Qiu, H., Lee, J., Lin, J., and Yu, G. (2006). "Wavelet Filter-based Weak Signature Detection Method and its Application on Rolling Element Bearing Prognostics." *Journal of Sound and Vibration* 289, 1066-1090.

The dataset was generated at the University of Cincinnati Center for Intelligent Maintenance Systems (IMS) and made available through the NASA Prognostics Center of Excellence.

## API Reference

### Files API

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/v0.5/files/uploads/initiate` | POST | Initiate upload, get presigned URLs |
| `{presigned_url}` | PUT | Upload part directly to S3 |
| `/v0.5/files/uploads/{upload_id}/complete` | POST | Finalize upload with ETags |
| `/v0.5/files/uploads/{upload_id}/abort` | POST | Cancel in-progress upload |
| `/v0.5/files` | POST | Simple upload (< 255 MB) |
| `/v0.5/files/info` | GET | List file storage summary |
| `/v0.5/files/metadata` | GET | List all file metadata |

### Batch Jobs API

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/v0.5/batch/jobs` | POST | Create a batch job |
| `/v0.5/batch/jobs` | GET | List all jobs |
| `/v0.5/batch/jobs/{job_id}` | GET | Get job status |
| `/v0.5/batch/jobs/{job_id}/events` | GET | Get job events/logs |
| `/v0.5/batch/jobs/{job_id}/outputs` | GET | List output artifacts (paginated, presigned URLs) |

## License

Apache 2.0
