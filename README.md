# Archetype AI Batch Processing Examples (NASA IMS Bearing)

End-to-end examples for batch upload, batch inference, and batch fine-tuning (TBD) on the Archetype AI platform using the [NASA IMS Bearing Dataset](https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/) (Set 2: 984 files, 4 accelerometer channels, bearing degradation to failure).

Uses the `omega_1_4_base` model with the `/v0.5/batch/jobs` endpoint.

**What's included:**

| Step | Script | Description |
|------|--------|-------------|
| Prepare data | `1_prepare_data/` | Convert raw bearing files to CSV, generate labels, split into n-shot/inference files |
| Upload | `2_upload/` | Multipart presigned URL upload for large files (Python, shell, curl) |
| Batch jobs | `3_batch_jobs/` | Machine State classification + Nano Inference text generation |
| Download | `4_download_outputs/` | Paginated output download via presigned S3 URLs |
| Evaluate | `5_evaluate/` | Compare predictions against ground truth (accuracy, F1) |
| Optimize | `3_batch_jobs/optimize_config.py` | Grid search over pipeline hyperparameters |
| Fine-tune | `1_prepare_data/convert_to_inference_jsonl.py` | TBD -- fine-tuning endpoint not yet available |

**Two pipelines:**
- **Machine State** -- classifies vibration windows as "healthy" vs "degraded" using n-shot examples + KNN
- **Nano Inference** -- generates natural language descriptions of bearing vibration data from sensor readings

**Quick start:** Small data files (n-shot, quick test, JSONL) are pre-built in `data/`. Large files (raw CSV, labeled CSV, full inference CSV) must be regenerated locally -- see [step 3 (Prepare Data)](#3-prepare-data).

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

> **Note on file sizes:** Steps 1 and 2 produce large files that are **not committed** to this repo. You must run these steps locally to regenerate them. The small output files (`bearing_healthy.csv`, `bearing_degraded.csv`, `bearing_quick_test_200.csv`, `bearing_nano_200.jsonl`) are pre-built and committed in `data/`.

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
| `bearing_inference.csv` | ~20,148,320 | ~500 MB | No |
| `bearing_quick_test_200.csv` | 200 | ~5 KB | Yes |

Notes:
- Labels are from file position in the run-to-failure test (not derived from features)
- Dataset breakdown: ~91.7% healthy vs ~8.3% degraded
- The 4,000 n-shot samples are excluded from inference and quick test files
- Random seed is fixed (42) for reproducibility

### Step 3: Convert CSV to JSONL (for Nano Inference)

The Nano Inference pipeline requires JSONL input. Convert CSV feature data to JSONL with vibration analyst prompts:

```bash
# Convert 200 rows for a quick test (recommended starting point)
python 1_prepare_data/convert_to_inference_jsonl.py data/bearing_inference.csv data/bearing_nano_200.jsonl --max-rows 200

# Convert a larger batch
python 1_prepare_data/convert_to_inference_jsonl.py data/bearing_inference.csv data/bearing_nano_1000.jsonl --max-rows 1000
```

Each output line has `system` (with sensor definitions), `instruction`, and `prompt` fields:
```json
{"system": "You are a vibration analysis engineer...", "instruction": "Analyze this bearing vibration snapshot...", "prompt": "bearing_1: -0.049, bearing_2: -0.071, bearing_3: -0.132, bearing_4: -0.010"}
```

> **Note:** Use `--max-rows` to limit the output size. Nano Inference generates up to 256 tokens per row, so large files (millions of rows) will take a very long time or timeout. Start with 200-1000 rows and scale up as needed.

### Workflow

```
1. Upload n-shot examples (bearing_healthy.csv, bearing_degraded.csv)
2. Upload inference data (bearing_inference.csv)
3. Run batch job:
   a. Machine State -- classify healthy vs. degraded (CSV input)
   b. Nano Inference -- describe bearing condition in natural language (JSONL input)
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

# Quick test for Nano Inference pipeline (200 prompts)
python 2_upload/upload_multipart.py data/bearing_nano_200.jsonl
```

### Shell Script

```bash
chmod +x 2_upload/upload_multipart.sh

# Machine State pipeline files
./2_upload/upload_multipart.sh data/bearing_healthy.csv
./2_upload/upload_multipart.sh data/bearing_degraded.csv
./2_upload/upload_multipart.sh data/bearing_inference.csv

# Quick test for Machine State pipeline (200-row sample)
./2_upload/upload_multipart.sh data/bearing_quick_test_200.csv

# Quick test for Nano Inference pipeline (200 prompts)
./2_upload/upload_multipart.sh data/bearing_nano_200.jsonl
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

# JSONL file for Nano Inference (small enough for simple upload)
curl -s -X POST "$BASE_URL/files" \
  -H "Authorization: Bearer $ATAI_API_KEY" \
  -F "file=@data/bearing_nano_200.jsonl;type=text/plain"
```

## 5. Batch Jobs

Create and monitor batch jobs via `POST /v0.5/batch/jobs`. Two pipeline types are available:

### Pipeline 1: Machine State Job Pipeline

Classifies time-series data using n-shot examples. Uses the Newton foundation model to vectorize data windows, then a KNN classifier to predict class.

**Pipeline key:** `machine-state-job-pipeline`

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
    "pipeline_key": "machine-state-job-pipeline",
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

### Pipeline 2: Nano Inference Pipeline

Text generation inference using Newton's language capabilities on input data files.

**Pipeline key:** `nano-inference-pipeline`

**Input ports:**
- `worker.data` -- JSONL files (not raw CSV)

**Input format:** Each line must be a JSON object with `system`, `instruction`, and/or `prompt` fields:
```json
{"system": "You are a helpful assistant.", "instruction": "Answer concisely.", "prompt": "What is the bearing condition?"}
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `system` | string | No | System prompt |
| `instruction` | string | No | Task instruction |
| `prompt` | string | No | User prompt / input text |
| `inputs` | array | No | Multimodal inputs (images, video) |

At least one text field should be non-empty. To convert CSV data to JSONL, see [step 3](#step-3-convert-csv-to-jsonl-for-nano-inference).

**Prerequisites:** Upload `bearing_nano_200.jsonl` first (see [step 4](#4-upload-files)).

**Config:**
```yaml
worker:
  parallelism: 1
  config:
    generation:
      do_sample: true
      max_new_tokens: 256
      repetition_penalty: 1
      temperature: 0.7
      top_k: 20
      top_p: 0.8
```

#### Quick test (200 prompts)

Uses `bearing_nano_200.jsonl` -- completes in a few minutes:

**Python:**
```bash
python 3_batch_jobs/create_nano_inference_job.py
```

**Shell:**
```bash
chmod +x 3_batch_jobs/create_nano_inference_job.sh
./3_batch_jobs/create_nano_inference_job.sh
```

**curl:**
See [3_batch_jobs/create_nano_inference_job_curl.md](3_batch_jobs/create_nano_inference_job_curl.md) for the full curl walkthrough.

**Important notes:**
- Raw CSV input will result in `"error": "parse error"` for every line -- must use JSONL format
- Include sensor definitions in the `system` prompt for better results
- For classification tasks, use **Machine State Pipeline** instead
- Large files (millions of rows) will timeout -- keep batches to 200-1000 rows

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

### Nano Inference Pipeline

Nano Inference outputs are natural language descriptions, not classification labels, so there's no automated evaluation. Download the outputs and review manually:

```bash
python 4_download_outputs/download_outputs.py <nano_job_id> outputs/
```

Each output line contains:
```json
{"line_index": 0, "prediction": "Based on the vibration readings, this bearing appears to be operating within normal parameters..."}
```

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

**96 combinations** -- each takes ~1-2 minutes (4 columns is less compute than 28), so the full search completes in ~2-3 hours. Supports resume -- re-run after interruption and it skips completed combinations.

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
