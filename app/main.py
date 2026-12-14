
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from time import perf_counter

from mlops.monitoring import monitor

import json
import logging
import math

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException, Request

from app.schemas import (
    OrderRequest,
    ETAResponse,
    CancelRiskResponse,
    SupportRequest,
    SupportResponse
)

from src.features import (
    RAW_FEATURES,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    build_features
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "models"

ETA_MODEL_PATH = (
    MODEL_DIR / "eta_pipeline.joblib"
)

CANCEL_MODEL_PATH = (
    MODEL_DIR / "cancel_pipeline.joblib"
)

CANCEL_THRESHOLD_PATH = (
    MODEL_DIR / "cancel_threshold.json"
)

APP_VERSION = "1.0.0"

ETA_MODEL_VERSION = "1.0.0"

CANCEL_MODEL_VERSION = "1.0.0"

REFUSAL_MESSAGE = (
    "I don't have information about that. "
    "Please contact support."
)

logger = logging.getLogger(__name__)

SUPPORT_LOCK = Lock()


# ============================================================
# MODEL VALIDATION
# ============================================================

def validate_pipeline(pipeline, name):

    if not hasattr(pipeline, "steps"):
        raise RuntimeError(
            f"{name}: Invalid pipeline"
        )

    feature_step = pipeline.steps[0][1]

    if feature_step.func is not build_features:
        raise RuntimeError(
            f"{name}: Incorrect feature function"
        )

    if "freq_counts" not in feature_step.kw_args:
        raise RuntimeError(
            f"{name}: Missing training frequency counts"
        )

    print(
        f"{name} feature pipeline: PASSED"
    )

    print(
        "Estimator:",
        type(pipeline.steps[-1][1]).__name__
    )

    print(
        "Restaurant frequency entries:",
        len(feature_step.kw_args["freq_counts"])
    )


# ============================================================
# APPLICATION LIFESPAN
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    print("\nSTARTING ZOMATO ORDER INTELLIGENCE")
    print("=" * 60)

    required_files = [
        ETA_MODEL_PATH,
        CANCEL_MODEL_PATH,
        CANCEL_THRESHOLD_PATH
    ]

    for path in required_files:

        if not path.exists():

            raise FileNotFoundError(
                f"Required artifact missing: {path.name}"
            )

    # Load saved pipelines once at startup.

    app.state.eta_model = joblib.load(
        ETA_MODEL_PATH
    )

    app.state.cancel_model = joblib.load(
        CANCEL_MODEL_PATH
    )

    validate_pipeline(
        app.state.eta_model,
        "ETA"
    )

    validate_pipeline(
        app.state.cancel_model,
        "Cancellation"
    )

    # Load the threshold selected during training.

    threshold_data = json.loads(
        CANCEL_THRESHOLD_PATH.read_text(
            encoding="utf-8"
        )
    )

    threshold = float(
        threshold_data["threshold"]
    )

    if not 0 <= threshold <= 1:

        raise RuntimeError(
            "Invalid cancellation threshold"
        )

    app.state.cancel_threshold = threshold

    if list(app.state.cancel_model.classes_) != [0, 1]:

        raise RuntimeError(
            "Unexpected cancellation class ordering"
        )

    print(
        "Cancellation threshold:",
        app.state.cancel_threshold
    )

    print("ETA model loaded: PASSED")
    print("Cancellation model loaded: PASSED")

    print("\nAPPLICATION STARTUP COMPLETE")

    yield

    print("\nAPPLICATION SHUTDOWN COMPLETE")


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="Zomato Order Intelligence Platform",
    description=(
        "Machine learning API for delivery ETA prediction, "
        "cancellation risk prediction and guarded AI support. "
        "Educational capstone using synthetic data."
    ),
    version=APP_VERSION,
    lifespan=lifespan
)


# ============================================================
# REQUEST TO DATAFRAME
# ============================================================

def request_to_dataframe(
    payload: OrderRequest
) -> pd.DataFrame:

    data = payload.model_dump(
        mode="json"
    )

    frame = pd.DataFrame(
        [data],
        columns=list(RAW_FEATURES)
    )

    return frame


# ============================================================
# ENDPOINT 1: WELCOME
# ============================================================

@app.get(
    "/",
    tags=["Application"]
)
def welcome():

    return {
        "message": (
            "Welcome to Zomato Order Intelligence Platform"
        ),
        "version": APP_VERSION,
        "documentation": "/docs",
        "health": "/health"
    }


# ============================================================
# ENDPOINT 2: HEALTH
# ============================================================

@app.get(
    "/health",
    tags=["Application"]
)
def health():

    return {
        "status": "ok"
    }


# ============================================================
# ENDPOINT 3: MODEL INFORMATION
# ============================================================

@app.get(
    "/info",
    tags=["Application"]
)
def model_info(request: Request):

    return {
        "application": (
            "Zomato Order Intelligence Platform"
        ),
        "application_version": APP_VERSION,

        "models": {
            "eta": {
                "name": type(
                    request.app.state.eta_model
                    .steps[-1][1]
                ).__name__,

                "version": ETA_MODEL_VERSION,

                "artifact": (
                    ETA_MODEL_PATH.name
                )
            },

            "cancel_risk": {
                "name": type(
                    request.app.state.cancel_model
                    .steps[-1][1]
                ).__name__,

                "version": CANCEL_MODEL_VERSION,

                "artifact": (
                    CANCEL_MODEL_PATH.name
                ),

                "threshold": (
                    request.app.state.cancel_threshold
                )
            },

            "support": {
                "name": "Qwen/Qwen2.5-0.5B-Instruct",
                "version": "1.0.0",
                "architecture": (
                    "Guarded retrieval augmented generation"
                )
            }
        },

        "features": {
            "raw": list(RAW_FEATURES),

            "numeric": list(
                NUMERIC_FEATURES
            ),

            "categorical": list(
                CATEGORICAL_FEATURES
            )
        },

        "feature_engineering": (
            "src.features.build_features"
        ),

        "data_type": "synthetic"
    }


# ============================================================
# ENDPOINT 4: ETA PREDICTION
# ============================================================

@app.post(
    "/predict/eta",
    response_model=ETAResponse,
    tags=["Predictions"]
)
def predict_eta(
    payload: OrderRequest,
    request: Request
):

    try:

        frame = request_to_dataframe(
            payload
        )

        prediction = float(
            request.app.state.eta_model
            .predict(frame)[0]
        )

        if not math.isfinite(prediction) or prediction <= 0:

            raise ValueError(
                "Non-finite ETA prediction"
            )

        result = ETAResponse(
            eta_minutes=prediction,
            model_version=ETA_MODEL_VERSION
        )

        request.state.monitor_prediction = {
            "eta_minutes": prediction
        }

        return result

    except Exception as exc:

        logger.error(
            "ETA prediction failed: %s",
            type(exc).__name__
        )

        raise HTTPException(
            status_code=500,
            detail="ETA prediction failed"
        ) from None


# ============================================================
# ENDPOINT 5: CANCELLATION RISK
# ============================================================

@app.post(
    "/predict/cancel-risk",
    response_model=CancelRiskResponse,
    tags=["Predictions"]
)
def predict_cancel_risk(
    payload: OrderRequest,
    request: Request
):

    try:

        frame = request_to_dataframe(
            payload
        )

        probability = float(
            request.app.state.cancel_model
            .predict_proba(frame)[0, 1]
        )

        threshold = (
            request.app.state.cancel_threshold
        )

        if not math.isfinite(probability):

            raise ValueError(
                "Non-finite cancellation probability"
            )

        if not 0 <= probability <= 1:

            raise ValueError(
                "Invalid cancellation probability"
            )

        flag = bool(
            probability >= threshold
        )

        result = CancelRiskResponse(
            cancel_probability=probability,
            flag=flag,
            threshold=threshold,
            model_version=CANCEL_MODEL_VERSION
        )

        request.state.monitor_prediction = {
            "cancel_probability": probability,
            "flag": flag
        }

        return result

    except Exception as exc:

        logger.error(
            "Cancellation prediction failed: %s",
            type(exc).__name__
        )

        raise HTTPException(
            status_code=500,
            detail="Cancellation prediction failed"
        ) from None


# ============================================================
# ENDPOINT 6: GUARDED SUPPORT ASSISTANT
# ============================================================

@app.post(
    "/support/ask",
    response_model=SupportResponse,
    tags=["AI Support"]
)
def support_ask(payload: SupportRequest):

    try:

        # Lazy import keeps the prediction service
        # independent of optional RAG resources.

        from app.safe_support import safe_answer

        # Serialize local LLM inference.

        with SUPPORT_LOCK:

            result = safe_answer(
                payload.question
            )

        return SupportResponse.model_validate(
            result
        )

    except Exception as exc:

        # Never log raw questions or model outputs.

        logger.error(
            "Support service failed: %s",
            type(exc).__name__
        )

        # Fail closed when model downloads,
        # vector storage or inference are unavailable.

        return SupportResponse(
            answer=REFUSAL_MESSAGE,
            refused=True,
            sources=[],
            action="refuse",
            generated=False,

            guardrails={
                "input": None,
                "similarity": None,
                "output": None,
                "service_error": True,
                "reason": "support_unavailable"
            }
        )



# ============================================================
# PREDICTION MONITORING MIDDLEWARE
# ============================================================

@app.middleware("http")
async def prediction_monitoring_middleware(
    request: Request,
    call_next
):

    endpoint = request.url.path

    versions = {
        "/predict/eta": ETA_MODEL_VERSION,
        "/predict/cancel-risk": CANCEL_MODEL_VERSION
    }

    if request.method != "POST" or endpoint not in versions:
        return await call_next(request)

    started = perf_counter()

    status_code = 500

    try:

        response = await call_next(request)

        status_code = response.status_code

        return response

    finally:

        latency_ms = (
            perf_counter() - started
        ) * 1000

        prediction = getattr(
            request.state,
            "monitor_prediction",
            None
        )

        try:

            monitor.record(
                endpoint=endpoint,
                model_version=versions[endpoint],
                latency_ms=latency_ms,
                prediction=prediction,
                status_code=status_code
            )

        except Exception as exc:

            # Monitoring failures must not expose
            # request data or interrupt API responses.

            logger.error(
                "Prediction monitoring failed: %s",
                type(exc).__name__
            )


# ============================================================
# ENDPOINT 7: MONITORING METRICS
# ============================================================

@app.get(
    "/metrics",
    tags=["Monitoring"]
)
def monitoring_metrics():

    return monitor.snapshot()
