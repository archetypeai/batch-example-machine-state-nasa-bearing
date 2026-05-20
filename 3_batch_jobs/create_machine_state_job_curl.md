# Create Machine State Job with curl (step-by-step)

Manual curl commands for creating and monitoring Machine State batch jobs.

## Prerequisites

```bash
export ATAI_API_KEY="your-api-key"
export ATAI_API_ENDPOINT="https://api.dev.u1.archetypeai.app"
export BASE_URL="$ATAI_API_ENDPOINT/v0.5"
```

## Step 1: Create a Batch Job

```bash
curl -s -X POST "$BASE_URL/batch/jobs" \
  -H "Authorization: Bearer $ATAI_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "bearing-health-classification",
    "pipeline_type": "batch",
    "pipeline_key": "machine-state-classification",
    "inputs": {
      "worker.inference": [
        {"file_id": "bearing_inference.csv"}
      ],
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
          "classifier_config": {
            "metric": "euclidean",
            "n_neighbors": 5,
            "normalize_embeddings": false,
            "weights": "uniform"
          },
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
  }' | python3 -m json.tool
```

Response:
```json
{
  "id": "job_...",
  "name": "bearing-health-classification",
  "pipeline_type": "batch",
  "pipeline_key": "machine-state-classification",
  "pipeline_version": "0.1.55",
  "status": "PENDING",
  "created_at": "2026-04-08T21:51:56.283818Z",
  ...
}
```

Save the job ID:
```bash
JOB_ID="job_..."
```

## Step 2: Check Job Status

```bash
curl -s "$BASE_URL/batch/jobs/$JOB_ID" \
  -H "Authorization: Bearer $ATAI_API_KEY" | python3 -m json.tool
```

Status values: `PENDING` -> `RUNNING` -> `COMPLETED` / `FAILED` / `CANCELLED`

## Step 3: View Job Events

```bash
curl -s "$BASE_URL/batch/jobs/$JOB_ID/events" \
  -H "Authorization: Bearer $ATAI_API_KEY" | python3 -m json.tool
```

Response:
```json
{
  "job_id": "job_...",
  "total": 8,
  "events": [
    {"event_type": "info", "level": "INFO", "message": "Using accelerator: cuda"},
    {"event_type": "running_job", "level": "INFO", "message": "Running job"},
    {"event_type": "vectorizing_file", "level": "INFO", "message": "Vectorizing file bearing_healthy.csv"},
    ...
  ]
}
```

## List All Jobs

```bash
curl -s "$BASE_URL/batch/jobs?limit=10&offset=0" \
  -H "Authorization: Bearer $ATAI_API_KEY" | python3 -m json.tool
```

## API Reference

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/v0.5/batch/jobs` | POST | Create a batch job |
| `/v0.5/batch/jobs` | GET | List all jobs |
| `/v0.5/batch/jobs/{job_id}` | GET | Get job status |
| `/v0.5/batch/jobs/{job_id}/events` | GET | Get job events/logs |
