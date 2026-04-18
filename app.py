from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field, field_validator
from contextlib import asynccontextmanager
import joblib
import numpy as np
import pandas as pd
import time
import uuid
import os
import torch
import torch.nn as nn
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("taxi_tip_api")


# PyTorch model class 
class TipRegressor(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.network(x).squeeze(1)


# Pydantic input schema  (Task 2.1)
class TripInput(BaseModel):
    VendorID: int = Field(..., ge=1, le=2, description="1 = Creative Mobile, 2 = VeriFone")
    RatecodeID: int = Field(..., ge=1, le=6, description="Rate code (1–6)")
    PULocationID: int = Field(..., ge=1, le=265, description="Pickup TLC zone (1–265)")
    DOLocationID: int = Field(..., ge=1, le=265, description="Dropoff TLC zone (1–265)")
    payment_type: int = Field(..., ge=1, le=6, description="1=Credit card, 2=Cash, 3=No charge, 4=Dispute, …")

    # Trip details
    passenger_count: int = Field(..., ge=0, le=9, description="Number of passengers (0–9)")
    trip_distance: float = Field(..., gt=0, description="Trip distance in miles — must be positive")

    # Datetime strings 
    tpep_pickup_datetime: str = Field(..., description="Pickup: 'YYYY-MM-DD HH:MM:SS'")
    tpep_dropoff_datetime: str = Field(..., description="Dropoff: 'YYYY-MM-DD HH:MM:SS'")

    # Fare components
    fare_amount: float = Field(..., ge=0, le=500, description="Base metered fare ($0–$500)")
    extra: float = Field(0.0, ge=0)
    mta_tax: float = Field(0.5, ge=0)
    tolls_amount: float = Field(0.0, ge=0)
    improvement_surcharge: float = Field(0.3)
    congestion_surcharge: float = Field(0.0, ge=0)
    Airport_fee: float = Field(0.0, ge=0)

    store_and_fwd_flag: str = Field("N", pattern="^(Y|N)$")
    total_amount: float = Field(..., ge=0, description="Total charge")

    @field_validator("tpep_dropoff_datetime")
    @classmethod
    def dropoff_after_pickup(cls, dropoff_str: str, info) -> str:
        pickup_str = info.data.get("tpep_pickup_datetime")
        if pickup_str:
            try:
                pickup = pd.to_datetime(pickup_str)
                dropoff = pd.to_datetime(dropoff_str)
            except Exception:
                raise ValueError("Datetime fields must be valid ISO format strings.")
            if dropoff <= pickup:
                raise ValueError(
                    "tpep_dropoff_datetime must be strictly after tpep_pickup_datetime."
                )
        return dropoff_str

    class Config:
        json_schema_extra = {
            "example": {
                "VendorID": 2,
                "tpep_pickup_datetime": "2024-01-15 10:30:00",
                "tpep_dropoff_datetime": "2024-01-15 10:45:00",
                "passenger_count": 1,
                "trip_distance": 3.2,
                "RatecodeID": 1,
                "store_and_fwd_flag": "N",
                "PULocationID": 186,
                "DOLocationID": 43,
                "payment_type": 1,
                "fare_amount": 12.5,
                "extra": 0.0,
                "mta_tax": 0.5,
                "tolls_amount": 0.0,
                "improvement_surcharge": 0.3,
                "total_amount": 15.3,
                "congestion_surcharge": 0.0,
                "Airport_fee": 0.0,
            }
        }


# Response schemas
class PredictionResponse(BaseModel):
    tip_amount: float
    prediction_id: str
    model_version: str = "1.0.0"


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str
    uptime_seconds: float


class TrainingMetrics(BaseModel):
    mae: float | None = None
    rmse: float | None = None
    r2: float | None = None


class ModelInfoResponse(BaseModel):
    model_name: str
    model_type: str
    model_version: str
    feature_names: list[str]
    feature_count: int
    training_dataset: str
    training_metrics: TrainingMetrics


class ErrorResponse(BaseModel):
    error: str
    detail: str | list
    request_id: str


# Application state 
ml_artifacts: dict | None = None
start_time: float | None = None

MODEL_VERSION = "1.0.0"
MODEL_NAME = "taxi-tip-regressor"
TRAINING_DATASET = "yellow_tripdata_2024-01"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model once at startup; fail fast if artefact is missing."""
    global ml_artifacts, start_time

    model_path = "model_artifacts.pkl"
    if not os.path.exists(model_path):
        raise RuntimeError(
            f"'{model_path}' not found. Run the training notebook to generate it."
        )

    import __main__
    __main__.TipRegressor = TipRegressor  

    logger.info("Loading model artifacts from %s …", model_path)
    ml_artifacts = joblib.load(model_path)
    start_time = time.time()
    logger.info(
        "Model loaded. Type: %s | Features: %d",
        type(ml_artifacts["model"]).__name__,
        len(ml_artifacts["feature_columns"]),
    )
    yield
    logger.info("API shutting down.")


# FastAPI app
app = FastAPI(
    title="Taxi Tip Prediction API",
    description="Predicts NYC yellow taxi tip amounts from trip features.",
    version=MODEL_VERSION,
    lifespan=lifespan,
)

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """
    Pydantic validation failures.
    Returns HTTP 422 with per-field error detail — safe to expose to clients.
    Adds a request_id for traceability.

    Note: Pydantic v2 includes raw exception objects inside the 'ctx' key of
    each error dict, which are not JSON-serialisable.  We sanitise them here
    by converting every ctx value to its string representation.
    """
    request_id = str(uuid.uuid4())

    def _sanitise_errors(errors: list) -> list:
        """Convert any non-serialisable values in error dicts to strings."""
        clean = []
        for err in errors:
            sanitised = dict(err)
            if "ctx" in sanitised and isinstance(sanitised["ctx"], dict):
                sanitised["ctx"] = {
                    k: str(v) for k, v in sanitised["ctx"].items()
                }
            # loc is a tuple — convert to list for JSON
            if "loc" in sanitised and isinstance(sanitised["loc"], tuple):
                sanitised["loc"] = list(sanitised["loc"])
            clean.append(sanitised)
        return clean

    safe_errors = _sanitise_errors(exc.errors())
    logger.warning("Validation error [%s] on %s: %s", request_id, request.url.path, safe_errors)
    return JSONResponse(
        status_code=422,
        content=ErrorResponse(
            error="Validation Error",
            detail=safe_errors,
            request_id=request_id,
        ).model_dump(),
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """
    Intentional HTTP errors raised with raise HTTPException(…).
    Wraps them in the standard ErrorResponse envelope.
    """
    request_id = str(uuid.uuid4())
    logger.warning(
        "HTTP %d [%s] on %s: %s", exc.status_code, request_id, request.url.path, exc.detail
    )
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error=f"HTTP {exc.status_code}",
            detail=exc.detail,
            request_id=request_id,
        ).model_dump(),
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    """
    Catch-all for any unexpected runtime exception.

    •  Logs the full traceback server-side (exc_info=True).
    •  Returns HTTP 500 with a generic client message — no stack trace
       or internal system details are ever exposed.
    •  Includes a request_id so ops teams can correlate logs.
    """
    request_id = str(uuid.uuid4())
    logger.exception(
        "Unhandled exception [%s] on %s", request_id, request.url.path, exc_info=exc
    )
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error="Internal Server Error",
            detail=(
                "An unexpected error occurred. "
                f"Please contact support and quote request_id: {request_id}"
            ),
            request_id=request_id,
        ).model_dump(),
    )


# 7. Preprocessing 
def preprocess_input(data: TripInput) -> np.ndarray:
    df = pd.DataFrame([data.model_dump()])

    df["tpep_pickup_datetime"] = pd.to_datetime(df["tpep_pickup_datetime"])
    df["tpep_dropoff_datetime"] = pd.to_datetime(df["tpep_dropoff_datetime"])

    df["trip_duration_minutes"] = (
        (df["tpep_dropoff_datetime"] - df["tpep_pickup_datetime"]).dt.total_seconds() / 60.0
    )
    df["trip_speed_mph"] = df["trip_distance"] / (df["trip_duration_minutes"] / 60.0)
    df["pickup_hour"] = df["tpep_pickup_datetime"].dt.hour
    df["pickup_day_of_week"] = df["tpep_pickup_datetime"].dt.dayofweek
    df["is_weekend"] = (df["pickup_day_of_week"] >= 5).astype(int)
    df["log_trip_distance"] = np.log1p(df["trip_distance"])
    df["fare_per_mile"] = df["fare_amount"] / df["trip_distance"].replace(0, 1)
    df["fare_per_minute"] = df["fare_amount"] / df["trip_duration_minutes"].replace(0, 1)

    zones = pd.read_csv("data/raw/taxi_zone_lookup.csv", usecols=["LocationID", "Borough"])
    df = df.merge(
        zones.rename(columns={"LocationID": "PULocationID", "Borough": "pickup_borough"}),
        on="PULocationID", how="left",
    )
    df = df.merge(
        zones.rename(columns={"LocationID": "DOLocationID", "Borough": "dropoff_borough"}),
        on="DOLocationID", how="left",
    )
    df = pd.get_dummies(df, columns=["pickup_borough", "dropoff_borough"])
    for col in [c for c in df.columns if "borough" in c]:
        df[col] = df[col].astype(int)

    feature_cols: list[str] = ml_artifacts["feature_columns"]
    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0
    df = df[feature_cols]

    X_scaled = ml_artifacts["scaler"].transform(df)
    X_imputed = ml_artifacts["imputer"].transform(X_scaled)
    return X_imputed


def _run_model(features: np.ndarray) -> float:
    model = ml_artifacts["model"]
    if hasattr(model, "predict"):                        # sklearn
        return float(model.predict(features)[0])
    model.eval()                                         # PyTorch
    with torch.no_grad():
        return float(model(torch.tensor(features, dtype=torch.float32)).numpy()[0])


# Endpoints

@app.get("/", tags=["General"])
async def root():
    return {
        "message": "Taxi Tip Prediction API is running.",
        "docs": "/docs",
        "health": "/health",
        "model_info": "/model/info",
    }


@app.get("/health", response_model=HealthResponse, tags=["General"])
async def health():
    """
    Liveness probe — returns API status, whether the model is loaded,
    the active model version, and seconds since startup.
    """
    return HealthResponse(
        status="healthy",
        model_loaded=ml_artifacts is not None,
        model_version=MODEL_VERSION,
        uptime_seconds=round(time.time() - start_time, 2) if start_time else 0.0,
    )


@app.get("/model/info", response_model=ModelInfoResponse, tags=["Model"])
async def model_info():
    """
    Returns metadata about the loaded model:
    name, type, version, all feature names, and training metrics.

    Training metrics are sourced from the `training_metrics` key in
    model_artifacts.pkl (see the notebook snippet at end of file).
    Fields are null if metrics were not stored.
    """
    if ml_artifacts is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    model = ml_artifacts["model"]
    if isinstance(model, TipRegressor):
        model_type = "PyTorchNNRegressor"
    else:
        model_type = type(model).__name__

    raw_metrics: dict = ml_artifacts.get("training_metrics", {})
    metrics = TrainingMetrics(
        mae=raw_metrics.get("mae"),
        rmse=raw_metrics.get("rmse"),
        r2=raw_metrics.get("r2"),
    )

    feature_cols: list[str] = ml_artifacts["feature_columns"]
    return ModelInfoResponse(
        model_name=MODEL_NAME,
        model_type=model_type,
        model_version=MODEL_VERSION,
        feature_names=feature_cols,
        feature_count=len(feature_cols),
        training_dataset=TRAINING_DATASET,
        training_metrics=metrics,
    )


# Single prediction
@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(input_data: TripInput):
    """
    Predict the tip amount for a single taxi trip.

    | Condition               | Status |
    |-------------------------|--------|
    | Invalid field values    | 422    |
    | Model not loaded        | 503    |
    | Preprocessing failure   | 400    |
    | Unexpected server error | 500    |
    """
    if ml_artifacts is None:
        raise HTTPException(status_code=503, detail="Model not loaded — service unavailable.")

    try:
        features = preprocess_input(input_data)
    except FileNotFoundError:
        raise HTTPException(
            status_code=500,
            detail="Required server-side data file is missing. Contact the API administrator.",
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Preprocessing error: {exc}")

    predicted_tip = _run_model(features)
    return PredictionResponse(
        tip_amount=round(predicted_tip, 2),
        prediction_id=str(uuid.uuid4()),
        model_version=MODEL_VERSION,
    )


# Batch prediction 
class BatchInput(BaseModel):
    records: list[TripInput] = Field(
        ..., min_length=1, max_length=100,
        description="1 to 100 trip records to score in one request."
    )


class BatchPredictionResult(BaseModel):
    index: int
    tip_amount: float | None = None
    prediction_id: str | None = None
    model_version: str = MODEL_VERSION
    error: str | None = None          


class BatchResponse(BaseModel):
    predictions: list[BatchPredictionResult]
    count: int
    success_count: int
    error_count: int


@app.post("/predict/batch", response_model=BatchResponse, tags=["Prediction"])
async def predict_batch(batch: BatchInput):
    """
    Score up to 100 trips in a single request.

    Processing is record-isolated: one invalid or failing record does not
    abort the remaining records.  Check the per-result `error` field.
    """
    if ml_artifacts is None:
        raise HTTPException(status_code=503, detail="Model not loaded — service unavailable.")

    results: list[BatchPredictionResult] = []
    for idx, record in enumerate(batch.records):
        try:
            features = preprocess_input(record)
            tip = _run_model(features)
            results.append(BatchPredictionResult(
                index=idx,
                tip_amount=round(tip, 2),
                prediction_id=str(uuid.uuid4()),
            ))
        except Exception as exc:
            logger.warning("Batch record %d failed: %s", idx, exc)
            results.append(BatchPredictionResult(index=idx, error=str(exc)))

    success = sum(1 for r in results if r.error is None)
    return BatchResponse(
        predictions=results,
        count=len(results),
        success_count=success,
        error_count=len(results) - success,
    )

