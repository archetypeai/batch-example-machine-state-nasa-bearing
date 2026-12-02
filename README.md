# Machine State with a fine-tuned Omega head: NASA IMS bearings

Detect bearing degradation in vibration data on the Archetype AI platform. A classification head is fine-tuned on Omega embeddings of short slices of a bearing run-to-failure test, then used by a Machine State batch job to classify the whole run as `healthy` or `degraded`: one 900 MB file of 20.2M rows of 20 kHz accelerometer data covering seven days, from the first snapshot to the outer race failure.

```mermaid
flowchart LR
    A["IMS Set 2<br/>984 snapshots, 20.2M rows"] -->|"prepare_bearing.py<br/>blocks of 10 snapshots by role"| R["Head blocks<br/>head files, n-shots, z-score stats"]
    A --> V["Validation blocks<br/>500K rows"]
    A --> T["The whole run<br/>bearing_test.csv, 20.2M rows"]
    R --> F["Fine-tuning job<br/>model omega, method head"]
    F --> K["checkpoint<br/>ckp_…"]
    K --> M["Machine State batch job<br/>worker.fine_tune_checkpoint"]
    V -->|choose the head| M
    T -->|test blocks scored once| M
    M --> E["evaluate_results.py<br/>accuracy, macro-F1, accuracy by stage"]
```

| Step | Script | What it does |
|---|---|---|
| 1. Prepare | `1_prepare_data/prepare_bearing.py` | Label the snapshots, split them into roles, z-score, write the files |
| 2. Upload | `2_upload/upload_files.py` | Multipart upload of the files the jobs read |
| 3. Fine-tune | `3_fine_tune/create_fine_tune_job.py` | Train an Omega head on the head snapshots, save the best checkpoint |
| 4. Classify | `4_batch_job/create_machine_state_job.py` | Machine State job that uses the head |
| 5. Evaluate | `5_evaluate/evaluate_results.py` | Score the predictions against the labels |

**Quick start:** the head files, n-shot files, quick test and validation set are in `data/`. After [Setup](#1-setup) you can go straight to [Step 2: Upload](#step-2-upload). The 900 MB test file is too big for the repo: [Step 1](#step-1-prepare-the-data) builds it from the downloaded data in about 2 minutes.

## 1. Setup

```bash
git clone https://github.com/archetypeai/batch-example-machine-state-nasa-bearing.git
cd batch-example-machine-state-nasa-bearing

cp .env.example .env          # then set ATAI_API_KEY
python3 -m venv myenv
source myenv/bin/activate
pip install requests
```

`.env` holds `ATAI_API_KEY` and `ATAI_API_ENDPOINT` (`.env.example` points at production, `https://platform.u1.archetypeai.app`). A variable already exported in your shell takes precedence over `.env`, and the scripts warn when that happens.

The upload, fine-tune and batch job scripts take `--background [LOG]`: the script keeps running after you close the terminal, keeps a Mac awake, and writes to a log under `outputs/logs/`.

## 2. Dataset

The [IMS bearing dataset](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/) (NASA Prognostics Data Repository, "Bearings") comes from run-to-failure tests at the University of Cincinnati Center for Intelligent Maintenance Systems. Four Rexnord ZA-2115 double-row bearings sat on one shaft turning at 2,000 RPM under a 6,000 lb radial load. This example uses **Set 2**:

| | |
|---|---|
| Duration | 2004-02-12 10:32 to 2004-02-19 06:22, about 7 days |
| Snapshots | 984, one every 10 minutes |
| Samples per snapshot | 20,480 at 20 kHz (about 1 s) |
| Channels | `bearing_1` … `bearing_4`, one accelerometer per bearing |
| End of test | Outer race failure of bearing 1 |

**Labels.** The data comes with no labels, so they are set from bearing 1's vibration. Its RMS stays at 0.077 ± 0.001 g for the first three days. A snapshot is `degraded` from the first one where that RMS stays above the healthy band (mean + 3 standard deviations of snapshots 1–400) for 10 snapshots in a row: **snapshot 533, 2004-02-16 03:12**. Every snapshot before it is `healthy`. That gives 532 healthy and 452 degraded snapshots. The RMS climbs slowly to about 0.11 g by snapshot 700, then jumps and keeps rising until the failure; the results are broken down by those stages.

| Stage | Snapshots | Bearing 1 RMS |
|---|---|---|
| Healthy | 1–532 | 0.077 g |
| Early degradation | 533–700 | 0.082–0.11 g |
| Late degradation | 701–984 | 0.10–0.7 g |

## 3. Steps

### Step 1: Prepare the data

Download "Bearings" (`IMS.7z`) from the [NASA Prognostics Data Repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/) and extract Set 2. The archive is nested: `IMS.7z` holds one `.rar` per test.

```bash
mkdir -p data/raw/ims && cd data/raw/ims
7z x /path/to/IMS.7z          # brew install p7zip
unrar x 2nd_test.rar          # brew install unrar; makes 2nd_test/ with 984 files
cd ../../..

python 1_prepare_data/prepare_bearing.py    # ~2 min; --input DIR if 2nd_test/ is elsewhere
```

Each snapshot is its own 1 s recording, 10 minutes from the next, so a window must never span two snapshots. Set 2 is a single run, so the split is by time: the run is cut into blocks of 10 snapshots (100 minutes), and the blocks take turns at each role. Every role then covers the whole life of the bearing, from healthy to failure.

| Block | Role | What is written | Used for |
|---|---|---|---|
| 1st of every 4 | Head | Snapshots 1–7: head training. 8–9: head validation. 10: n-shot. The first 2,048 rows of each. | Training the head |
| 3rd of every 4 | Validation | The first 2,048 rows of each snapshot | Choosing the head and window |
| 2nd and 4th of every 4 | Test | Whole snapshots, inside the whole-run file | Scored once, at the end |

Every channel is z-scored with the mean and standard deviation of the healthy head-training snapshots (`bearing_zscore_stats.json`). Timestamps are microseconds since the first snapshot: each snapshot's start time from its file name, plus 50 µs per sample.

| File | Rows | Contents |
|---|---:|---|
| `head/bearing_head_train_{healthy,degraded}_s<snapshot>.csv` | 98 + 77 files × 2,048 | Head training data |
| `head/bearing_head_val_*.csv` | 28 + 22 files × 2,048 | The fine-tune's own validation data |
| `bearing_healthy.csv`, `bearing_degraded.csv` | 28,672, 22,528 | N-shot files |
| `bearing_quick_test.csv` | 4,096 | Test snapshots 295 (healthy) and 800 (degraded) |
| `bearing_validation.csv` | 499,712 | The validation snapshots |
| `bearing_test.csv` | 20,152,320 | The whole run, 900 MB (not in the repo) |
| `bearing_<input>_truth.csv` | | One row per snapshot in each of the three files above: first row, row count, first timestamp, label and role |

**The split is somewhat optimistic.** A test block is never more than 100 minutes from a head block, and the bearing changes slowly, so the head has seen vibration much like each test snapshot. Set 2 has only one failing bearing, so a fully independent test would need another test set, with a different failure and bearing position.

### Step 2: Upload

```bash
python 2_upload/upload_files.py           # head files, n-shots, quick test, validation (~45 MB)
python 2_upload/upload_files.py --full    # also bearing_test.csv (900 MB, multipart)
```

A file's name becomes its file id. If a file of that name is already uploaded with the same size, it is skipped. If the size differs, the script stops: rerun with `--replace` to delete the old copy and upload again, otherwise jobs would read the old data.

### Step 3: Fine-tune the head

```bash
python 3_fine_tune/create_fine_tune_job.py --seed 0    # ~5 min
```

```json
POST /api/fine-tuning/jobs
{
  "model": "omega",
  "seed": 0,
  "method": {"type": "head", "head": {
    "hyperparameters": {"batch_size": 32, "n_epochs": 30},
    "reader": {"window_size": 1024, "step_size": 4, "data_columns": ["bearing_1", "bearing_2", "bearing_3", "bearing_4"]}
  }},
  "training_files":   [{"type": "n_shot", "file_id": "bearing_head_train_healthy_s001.csv",  "label": "healthy",  "format": "csv"},
                       {"type": "n_shot", "file_id": "bearing_head_train_degraded_s561.csv", "label": "degraded", "format": "csv"}, "..."],
  "validation_files": [{"type": "n_shot", "file_id": "bearing_head_val_healthy_s008.csv",    "label": "healthy",  "format": "csv"}, "..."]
}
```

The Omega encoder stays frozen; only a small head on top of its embeddings is trained. The job saves a checkpoint each time its validation score improves, so the highest step is the best. Its id goes to `data/checkpoint_id.txt`, which Step 4 uses.

**The window is 1024 samples** (51 ms, about 1.7 shaft revolutions), the longest Omega accepts. Shorter windows see too little of the vibration to tell early degradation from healthy (see [Results](#4-results)); `--window N` trains at another size.

Heads vary by seed, so train a few and keep the one that scores best on the validation snapshots. Checkpoints belong to your organization, so you fine-tune your own.

```bash
python 3_fine_tune/create_fine_tune_job.py --seed 1 --tag s1                    # saves data/checkpoint_id_s1.txt
python 4_batch_job/create_machine_state_job.py --input validation --tag s1
python 5_evaluate/evaluate_results.py --input validation --tag s1
```

### Step 4: Classify with the head

```bash
python 4_batch_job/create_machine_state_job.py                                      # quick test, 4,096 rows (~1 min)
python 4_batch_job/create_machine_state_job.py --input validation                   # 499,712 rows (~5 min)
python 4_batch_job/create_machine_state_job.py --input test --step 4 --background   # 20.2M rows (~50 min)
```

The head is attached on `worker.fine_tune_checkpoint`:

```json
POST /api/batch/jobs
{
  "pipeline_type": "batch",
  "pipeline_key": "machine-state-classification",
  "inputs": {
    "worker.inference": [{"file_id": "bearing_test.csv"}],
    "worker.n_shots": [
      {"file_id": "bearing_healthy.csv",  "metadata": {"class": "healthy"}},
      {"file_id": "bearing_degraded.csv", "metadata": {"class": "degraded"}}
    ],
    "worker.fine_tune_checkpoint": [{"kind": "checkpoint", "checkpoint_id": "ckp_...", "metadata": {}}]
  },
  "parameters": {"worker": {"parallelism": 1, "config": {
    "model_type": "omega_1_5_base",
    "reader_config": {"window_size": 1024, "step_size": 4, "timestamp_column": "timestamp",
                      "data_columns": ["bearing_1", "bearing_2", "bearing_3", "bearing_4"]},
    "classifier_config": {"n_neighbors": 5, "metric": "euclidean", "weights": "uniform"},
    "batch_size": 32,
    "flush_every_n_iteration": 1000
  }}}
}
```

- **The step sets the run time.** Inference costs about 0.58 ms per window with 4 channels, the same at every window size from 64 to 1024. The whole run at step 1 (20.2M windows) would take ~3.2 h. At step 4 a new 1024-row window starts every 4 rows: 5.04M windows in 48 min, and every row of the file is still read and covered.
- `window_size` must match the window the head was trained on; the script reads it from `data/finetune_window.txt`.
- `worker.n_shots` is required even with a checkpoint; the head ignores it.
- A job whose checkpoint isn't loaded can still complete, and its output looks the same. The script checks the job's events for `Loading fine-tuned configuration` and stops if it's missing.
- The output is a CSV of `timestamp,Prediction`, one row per window, where `timestamp` is the window's first row. A long output repeats the header row about every 475K rows ([PLDEV-2973](https://linear.app/archetype-ai/issue/PLDEV-2973)); Step 5 skips those rows.

`--knn` runs the same job without the checkpoint, classifying by a k-nearest-neighbour vote over the n-shot files. Use it for comparison.

### Step 5: Evaluate

```bash
python 5_evaluate/evaluate_results.py --input validation
python 5_evaluate/evaluate_results.py --input test
python 5_evaluate/evaluate_results.py --input validation --compare    # head vs the KNN baseline
```

Window *k* covers input rows *k* × step to *k* × step + 1023, so each prediction is matched to its rows by position (and its timestamp checked) using `bearing_<input>_truth.csv`. A window is scored only if it lies inside one snapshot, and in the whole-run file only if that snapshot is a test snapshot; windows across two snapshots and windows in head and validation snapshots are counted but not scored. The script prints accuracy, the confusion matrix, per-class precision, recall and F1, macro-F1, and accuracy for each stage of the run.

## 4. Results

Production, `omega_1_5_base`.

**Choosing the window (validation snapshots, seed 0, step 1):**

| Window | Duration | Accuracy | Macro-F1 | Healthy | Early degradation | Late degradation |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 3.2 ms | 84.4% | 0.841 | 92.3% | 51.1% | 88.5% |
| 128 | 6.4 ms | 88.2% | 0.880 | 95.1% | 58.4% | 92.0% |
| 256 | 12.8 ms | 90.6% | 0.904 | 96.1% | 68.7% | 92.5% |
| 512 | 25.6 ms | 92.8% | 0.927 | 97.3% | 77.6% | 93.0% |
| **1024** | **51 ms** | **93.7%** | **0.936** | 98.6% | **83.8%** | 90.2% |

The stage columns are accuracy within that stage. Late degradation is easy at every window: the vibration there is well above its healthy level. Early degradation is where the window matters. Bearing 1's RMS is only 10–40% above healthy there, and with a 3.2 ms window the head does no better than a coin toss. Each doubling of the window helps, and 1024 gets 84% right. Seeds at window 64 scored 0.840–0.842, so the gains come from the window, not from seed noise.

**Choosing the head (validation snapshots, window 1024, step 1):**

| Head | Accuracy | Healthy recall | Degraded recall | Macro-F1 |
|---|---:|---:|---:|---:|
| Seed 0 | 93.7% | 98.6% | 88.0% | 0.936 |
| Seed 1 | 94.0% | 98.1% | 89.4% | 0.939 |
| **Seed 2** | **94.0%** | 97.2% | 90.4% | **0.940** |

250,100 scored windows. The three seeds land within 0.004 of each other. Seed 2 is used below.

**The whole run (test snapshots scored once, step 4):**

The whole 900 MB `bearing_test.csv` (all 984 snapshots, seven days of vibration) in one job: 5,037,825 windows in 2,876 s (48 min). Only windows inside the 490 test snapshots are scored.

| Head | Accuracy | Healthy recall | Degraded recall | Macro-F1 |
|---|---:|---:|---:|---:|
| Seed 2 | 96.1% | 96.7% | 95.3% | 0.960 |

| Actual / predicted | healthy | degraded |
|---|---:|---:|
| healthy | 1,232,647 | 41,983 |
| degraded | 51,758 | 1,057,462 |

2,383,850 scored windows (250,665 span two snapshots, 2,403,310 are in head or validation snapshots and not scored). Accuracy by stage:

| Stage | Accuracy | Windows |
|---|---:|---:|
| Healthy (1–532) | 96.7% | 1,274,630 |
| Early degradation (533–700) | 92.1% | 428,120 |
| Late degradation (701–984) | 97.3% | 681,100 |

The whole run scores a little higher than the validation snapshots (macro-F1 0.960 vs 0.940), most in early degradation (92.1% vs 88.7%). One likely reason is coverage: validation uses only the first 2,048 rows (0.1 s) of each snapshot, while the test scores whole 1 s snapshots. About 3% of healthy windows are called `degraded`. About two-thirds of the missed degraded windows (about 34,000 of 51,758) are in early degradation, where the bearing is only starting to change.

## Data attribution

Bearing data from the IMS bearing dataset: J. Lee, H. Qiu, G. Yu, J. Lin, and Rexnord Technical Services (2007), "Bearing Data Set", IMS, University of Cincinnati, NASA Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA.

> Qiu, H., Lee, J., Lin, J., and Yu, G. (2006). "Wavelet Filter-based Weak Signature Detection Method and its Application on Rolling Element Bearing Prognostics." *Journal of Sound and Vibration* 289, 1066–1090.

## License

The code is licensed under [Apache 2.0](LICENSE). The dataset is subject to its own terms; see [Data attribution](#data-attribution).
