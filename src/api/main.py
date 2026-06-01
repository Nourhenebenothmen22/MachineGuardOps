import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict, Field

from src.models.common import MODEL_FEATURES, load_model


MODEL_PATH = Path(os.getenv("MODEL_PATH", "artifacts/models/best_model.pkl"))
METADATA_PATH = MODEL_PATH.with_name("model_metadata.json")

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
        if MODEL_PATH.exists():
            app.state.model = load_model(MODEL_PATH)
        if METADATA_PATH.exists():
            with open(METADATA_PATH, "r", encoding="utf-8") as file:
                app.state.metadata = json.load(file)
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
