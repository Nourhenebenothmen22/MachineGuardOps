import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict, Field

from src.models.common import MODEL_FEATURES, load_model


MODEL_PATH = Path(os.getenv("MODEL_PATH", "artifacts/models/best_model.pkl"))
METADATA_PATH = MODEL_PATH.with_name("model_metadata.json")
EVALUATION_METRICS_PATH = Path(
    os.getenv(
        "EVALUATION_METRICS_PATH",
        str(MODEL_PATH.parent.parent / "metrics" / "evaluation_metrics.json"),
    )
)
TRAINING_METRICS_PATH = Path(
    os.getenv(
        "TRAINING_METRICS_PATH",
        str(MODEL_PATH.parent.parent / "metrics" / "training_metrics.json"),
    )
)
PROCESSED_DATA_DIR = Path(os.getenv("PROCESSED_DATA_DIR", "data/processed"))

PREDICTIONS = Counter(
    "machineguard_predictions_total",
    "Total prediction requests by predicted class.",
    ["machine_failure"],
)
HTTP_REQUESTS = Counter(
    "http_requests",
    "Total HTTP requests.",
    ["method", "path", "status_code"],
)
HTTP_LATENCY = Histogram(
    "http_request_duration_seconds",
    "HTTP request latency in seconds.",
    ["method", "path"],
)
FAILURE_PROBABILITY = Histogram(
    "machineguard_failure_probability",
    "Predicted machine failure probability distribution.",
    buckets=(0.0, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0),
)
LATEST_FAILURE_PROBABILITY = Gauge(
    "machineguard_failure_probability_latest",
    "Most recent predicted machine failure probability.",
)
MODEL_METRIC = Gauge(
    "machineguard_model_metric",
    "Static model evaluation metric from the DVC evaluation stage.",
    ["metric"],
)
TRAINING_MODEL_METRIC = Gauge(
    "machineguard_training_model_metric",
    "Model comparison metric from the DVC training stage.",
    ["model", "metric"],
)
BEST_MODEL_INFO = Gauge(
    "machineguard_best_model_info",
    "Best model selected by the DVC training stage.",
    ["best_model", "model_version", "selection_metric"],
)
DATASET_CLASS_COUNT = Gauge(
    "machineguard_dataset_class_count",
    "Real class distribution from processed train/test target files.",
    ["split", "machine_failure"],
)
DATASET_SAMPLE_COUNT = Gauge(
    "machineguard_dataset_sample_count",
    "Real sample count from processed train/test target files.",
    ["split"],
)


def initialize_metric_series() -> None:
    for machine_failure in ("0", "1"):
        PREDICTIONS.labels(machine_failure=machine_failure)
        for split in ("train", "test"):
            DATASET_CLASS_COUNT.labels(split=split, machine_failure=machine_failure).set(0)
    LATEST_FAILURE_PROBABILITY.set(0)
    for metric in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        MODEL_METRIC.labels(metric=metric).set(0)
        for model in ("logistic_regression", "random_forest", "xgboost"):
            TRAINING_MODEL_METRIC.labels(model=model, metric=metric).set(0)
    for split in ("train", "test"):
        DATASET_SAMPLE_COUNT.labels(split=split).set(0)


def publish_model_metrics(metadata: dict) -> None:
    metrics = {}
    if EVALUATION_METRICS_PATH.exists():
        with open(EVALUATION_METRICS_PATH, "r", encoding="utf-8") as file:
            metrics = json.load(file)
    elif metadata.get("metrics"):
        metrics = metadata["metrics"]

    for metric, value in metrics.items():
        if isinstance(value, int | float):
            MODEL_METRIC.labels(metric=metric).set(float(value))

    if TRAINING_METRICS_PATH.exists():
        with open(TRAINING_METRICS_PATH, "r", encoding="utf-8") as file:
            training_metrics = json.load(file)
        for model, model_metrics in training_metrics.get("models", {}).items():
            for metric, value in model_metrics.items():
                if isinstance(value, int | float):
                    TRAINING_MODEL_METRIC.labels(model=model, metric=metric).set(float(value))

    best_model = metadata.get("best_model")
    model_version = metadata.get("model_version")
    selection_metric = metadata.get("selection_metric")
    if best_model and model_version and selection_metric:
        BEST_MODEL_INFO.labels(
            best_model=best_model,
            model_version=model_version,
            selection_metric=selection_metric,
        ).set(1)


def publish_dataset_metrics() -> None:
    target_files = {
        "train": PROCESSED_DATA_DIR / "y_train.csv",
        "test": PROCESSED_DATA_DIR / "y_test.csv",
    }
    for split, target_path in target_files.items():
        if not target_path.exists():
            continue
        y = pd.read_csv(target_path).iloc[:, 0].astype(int)
        DATASET_SAMPLE_COUNT.labels(split=split).set(float(len(y)))
        for machine_failure, count in y.value_counts().sort_index().items():
            DATASET_CLASS_COUNT.labels(
                split=split,
                machine_failure=str(int(machine_failure)),
            ).set(float(count))


class PredictionRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    type: Literal["L", "M", "H"] = Field(alias="type")
    air_temperature: float = Field(alias="air_temperature")
    process_temperature: float = Field(alias="process_temperature")
    rotational_speed: int = Field(alias="rotational_speed")
    torque: float
    tool_wear: int = Field(alias="tool_wear")

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "Type": self.type,
                    "Air temperature": self.air_temperature,
                    "Process temperature": self.process_temperature,
                    "Rotational speed": self.rotational_speed,
                    "Torque": self.torque,
                    "Tool wear": self.tool_wear,
                }
            ],
            columns=MODEL_FEATURES,
        )


class PredictionResponse(BaseModel):
    machine_failure: int
    label: str
    failure_probability: float
    model_version: str


def create_app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        initialize_metric_series()
        if MODEL_PATH.exists():
            app.state.model = load_model(MODEL_PATH)
        if METADATA_PATH.exists():
            with open(METADATA_PATH, "r", encoding="utf-8") as file:
                app.state.metadata = json.load(file)
        publish_model_metrics(app.state.metadata)
        publish_dataset_metrics()
        yield

    app = FastAPI(
        title="MachineGuardOps API",
        description="Predictive maintenance API for AI4I 2020 machine failure classification.",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.model = None
    app.state.metadata = {}

    @app.middleware("http")
    async def prometheus_middleware(request: Request, call_next):
        path = request.url.path
        method = request.method
        with HTTP_LATENCY.labels(method=method, path=path).time():
            response = await call_next(request)
        HTTP_REQUESTS.labels(method=method, path=path, status_code=response.status_code).inc()
        return response

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "model_loaded": app.state.model is not None,
            "model_path": str(MODEL_PATH),
            "model_version": app.state.metadata.get("model_version", MODEL_PATH.name),
        }

    @app.post("/predict", response_model=PredictionResponse)
    def predict(payload: PredictionRequest) -> PredictionResponse:
        if app.state.model is None:
            raise HTTPException(
                status_code=503,
                detail=f"Model artifact is not available at {MODEL_PATH}. Run the trainer first.",
            )

        frame = payload.to_frame()
        prediction = int(app.state.model.predict(frame)[0])
        probability = float(app.state.model.predict_proba(frame)[0][1])
        PREDICTIONS.labels(machine_failure=str(prediction)).inc()
        FAILURE_PROBABILITY.observe(probability)
        LATEST_FAILURE_PROBABILITY.set(probability)

        return PredictionResponse(
            machine_failure=prediction,
            label="Failure likely" if prediction == 1 else "No failure expected",
            failure_probability=round(probability, 4),
            model_version=app.state.metadata.get("model_version", MODEL_PATH.name),
        )

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()
