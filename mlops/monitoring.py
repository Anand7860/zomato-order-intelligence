import json
import math

from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

import numpy as np


ROOT = Path(__file__).resolve().parents[1]

LOG_PATH = ROOT / "logs" / "predictions.jsonl"

ROLLING_WINDOW = 100
LATENCY_WINDOW = 10000

ALLOWED_ENDPOINTS = {
    "/predict/eta",
    "/predict/cancel-risk"
}


class PredictionMonitor:

    def __init__(self, log_path=LOG_PATH):

        self.log_path = Path(log_path)
        self.lock = Lock()

        self.total_requests = 0
        self.total_predictions = 0
        self.total_errors = 0

        self.endpoint_counts = {
            "/predict/eta": 0,
            "/predict/cancel-risk": 0
        }

        self.cancel_flags = deque(maxlen=ROLLING_WINDOW)
        self.latencies = deque(maxlen=LATENCY_WINDOW)

    def record(
        self,
        endpoint,
        model_version,
        latency_ms,
        prediction=None,
        status_code=200
    ):

        if endpoint not in ALLOWED_ENDPOINTS:
            raise ValueError("Unsupported monitoring endpoint")

        latency_ms = float(latency_ms)

        if not math.isfinite(latency_ms) or latency_ms < 0:
            raise ValueError("Invalid request latency")

        success = (
            200 <= status_code < 300
            and prediction is not None
        )

        safe_prediction = None
        confidence = None
        flag = None

        if success:

            if endpoint == "/predict/eta":

                eta = float(prediction["eta_minutes"])

                if not math.isfinite(eta) or eta <= 0:
                    raise ValueError("Invalid ETA prediction")

                safe_prediction = {
                    "eta_minutes": eta
                }

                confidence = None

            elif endpoint == "/predict/cancel-risk":

                probability = float(
                    prediction["cancel_probability"]
                )

                if not 0 <= probability <= 1:
                    raise ValueError("Invalid probability")

                flag = bool(prediction["flag"])

                safe_prediction = {
                    "cancel_probability": probability,
                    "flag": flag
                }

                confidence = (
                    probability if flag
                    else 1 - probability
                )

        record = {
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),
            "model_version": model_version,
            "endpoint": endpoint,
            "prediction": safe_prediction,
            "confidence": confidence,
            "latency_ms": round(latency_ms, 6),
            "status": "success" if success else "error",
            "status_code": int(status_code)
        }

        with self.lock:

            self.log_path.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            with self.log_path.open(
                "a",
                encoding="utf-8"
            ) as file:

                file.write(
                    json.dumps(
                        record,
                        allow_nan=False
                    ) + "\n"
                )

            self.total_requests += 1
            self.endpoint_counts[endpoint] += 1
            self.latencies.append(latency_ms)

            if success:

                self.total_predictions += 1

                if flag is not None:
                    self.cancel_flags.append(int(flag))

            else:

                self.total_errors += 1

        return record

    def snapshot(self):

        with self.lock:

            latencies = np.asarray(
                self.latencies,
                dtype=float
            )

            flags = list(self.cancel_flags)

            if latencies.size:

                p50, p95, p99 = np.percentile(
                    latencies,
                    [50, 95, 99]
                )

                latency_metrics = {
                    "count": int(latencies.size),
                    "mean": float(latencies.mean()),
                    "min": float(latencies.min()),
                    "max": float(latencies.max()),
                    "p50": float(p50),
                    "p95": float(p95),
                    "p99": float(p99)
                }

            else:

                latency_metrics = {
                    "count": 0,
                    "mean": None,
                    "min": None,
                    "max": None,
                    "p50": None,
                    "p95": None,
                    "p99": None
                }

            flag_rate = (
                sum(flags) / len(flags)
                if flags else None
            )

            error_rate = (
                self.total_errors / self.total_requests
                if self.total_requests else 0.0
            )

            return {
                "total_requests": self.total_requests,
                "total_predictions": self.total_predictions,
                "total_errors": self.total_errors,
                "error_rate": error_rate,
                "endpoint_counts": dict(
                    self.endpoint_counts
                ),
                "cancellation_gauge": {
                    "window_size": ROLLING_WINDOW,
                    "observations": len(flags),
                    "flagged_orders": sum(flags),
                    "flag_rate": flag_rate
                },
                "latency_ms": latency_metrics
            }

    def reset(self):

        with self.lock:

            self.total_requests = 0
            self.total_predictions = 0
            self.total_errors = 0

            for endpoint in self.endpoint_counts:
                self.endpoint_counts[endpoint] = 0

            self.cancel_flags.clear()
            self.latencies.clear()


monitor = PredictionMonitor()
