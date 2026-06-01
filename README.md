# MachineGuardOps

End-to-End MLOps MVP for predictive maintenance on the AI4I 2020 Predictive Maintenance Dataset.

The project predicts the binary target `Machine failure` from machine sensor data and demonstrates Docker Compose orchestration, DVC pipelines, MLflow experiment tracking, FastAPI serving, Prometheus monitoring, Grafana dashboards, GitHub Actions CI/CD, and tests.

## Architecture

Developer -> GitHub Actions CI/CD -> Docker Compose stack

Docker Compose services:

- `api`: FastAPI prediction service with `/health`, `/predict`, and `/metrics`
- `trainer`: runs `dvc repro` to download data, preprocess, train, evaluate, and log to MLflow
- `mlflow`: MLflow tracking server
- `postgres`: MLflow backend metadata store
- `minio`: S3-compatible artifact storage for MLflow and optional DVC remote
- `prometheus`: scrapes API metrics
- `grafana`: visualizes Prometheus metrics
- `minio-init`: small setup helper that creates the `mlflow` and `dvc` buckets

## Dataset

This MVP uses the [AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i) from the UCI Machine Learning Repository. The dataset has 10,000 instances, no missing values, and includes the `Machine failure` binary target.

Citation: AI4I 2020 Predictive Maintenance Dataset [Dataset]. (2020). UCI Machine Learning Repository. https://doi.org/10.24432/C5HS5C

## Models

The DVC training stage compares:

- Logistic Regression
- Random Forest
- XGBoost

Selection metric: F1-score.

Logged metrics:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

F1 is the main metric because the target is imbalanced, so accuracy alone can be misleading.

## Quickstart

Prerequisites:

- Docker
- Docker Compose v2
- Optional for local non-Docker development: Python 3.11

Create environment file:

```bash
cp .env.example .env
```

Start the full stack:

```bash
docker compose up --build
```

The first run will:

1. Start Postgres and MinIO.
2. Start MLflow.
3. Run the trainer service with `dvc repro`.
4. Download the AI4I dataset.
5. Preprocess train/test splits.
6. Train and compare the three models.
7. Log runs and artifacts to MLflow.
8. Save the best model to `artifacts/models/best_model.pkl`.
9. Start the FastAPI service.
10. Start Prometheus and Grafana.

Useful URLs:

- FastAPI docs: http://localhost:8000/docs
- API health: http://localhost:8000/health
- API metrics: http://localhost:8000/metrics
- MLflow: http://localhost:5000
- MinIO console: http://localhost:9001
- Prometheus: http://localhost:9090
- Grafana: http://localhost:3000

Grafana login:

- User: `admin`
- Password: `admin`

## Prediction Example

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "type": "L",
    "air_temperature": 298.1,
    "process_temperature": 308.6,
    "rotational_speed": 1551,
    "torque": 42.8,
    "tool_wear": 0
  }'
```

Example response:

```json
{
  "machine_failure": 0,
  "label": "No failure expected",
  "failure_probability": 0.08,
  "model_version": "best_model.pkl"
}
```

## Re-run Training

Run only the training pipeline:

```bash
docker compose up --build trainer
```

Run DVC from inside a one-off container:

```bash
docker compose run --rm trainer dvc repro
```

Inspect DVC metrics:

```bash
docker compose run --rm trainer dvc metrics show
```

## Local Development

Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Run tests:

```bash
pytest -q
```

Run the DVC pipeline locally after MLflow is available:

```bash
dvc repro
```

Run the API locally:

```bash
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
```

## Project Structure

```text
MachineGuardOps/
  .github/workflows/ci.yml
  artifacts/
  data/
  monitoring/
    prometheus/
    grafana/
  src/
    api/
    data/
    models/
  tests/
  docker-compose.yml
  Dockerfile
  dvc.yaml
  params.yaml
  requirements.txt
```

## CI/CD

GitHub Actions runs on pushes to `main` and pull requests:

1. Install Python dependencies.
2. Run unit tests.
3. Validate Docker Compose configuration.
4. Build the API, trainer, and MLflow images.

## DVC and Artifacts

Pipeline stages are declared in `dvc.yaml`:

- `download_data`
- `preprocess`
- `train`
- `evaluate`

The configured DVC remote points at MinIO:

```ini
['remote "minio"']
    url = s3://dvc
    endpointurl = http://minio:9000
```

The pipeline is fully reproducible with:

```bash
docker compose run --rm trainer dvc repro
```

## Monitoring

The API exposes Prometheus metrics at `/metrics`.

Custom metrics:

- `machineguard_predictions_total`
- `machineguard_failure_probability`

Prometheus scrapes `api:8000/metrics`, and Grafana auto-provisions a dashboard named `MachineGuardOps API`.

## Stop and Clean

Stop services:

```bash
docker compose down
```

Remove volumes too:

```bash
docker compose down -v
```
