import json
import math

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from fastapi.testclient import TestClient

from app.main import app
from mlops.monitoring import monitor
from src.features import RAW_FEATURES


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "test.csv"

ETA_REQUESTS = 78
CANCEL_REQUESTS = 120
INVALID_REQUESTS = 2

TOTAL_REQUESTS = 200


def run_monitoring_checks():

    print("\nZOMATO API MONITORING VERIFICATION")
    print("=" * 65)

    df = pd.read_csv(DATA_PATH)

    complete = df.dropna(
        subset=list(RAW_FEATURES)
    )

    sample = complete.sample(
        n=198,
        random_state=42
    )

    payloads = json.loads(
        sample[list(RAW_FEATURES)].to_json(
            orient="records",
            double_precision=15
        )
    )

    cancel_flags = []

    original_log_path = monitor.log_path

    # Isolate the simulation from existing runtime logs.

    with TemporaryDirectory() as directory:

        log_path = (
            Path(directory) / "predictions.jsonl"
        )

        monitor.log_path = log_path
        monitor.reset()

        try:

            with TestClient(app) as client:

                print("\nTEST 1: INITIAL METRICS")

                initial = client.get("/metrics")

                assert initial.status_code == 200

                assert (
                    initial.json()["total_requests"] == 0
                )

                print("Initial metrics: PASS")

                # ------------------------------------------
                # VALID ETA REQUESTS
                # ------------------------------------------

                print("\nTEST 2: ETA PREDICTIONS")

                for payload in payloads[:ETA_REQUESTS]:

                    response = client.post(
                        "/predict/eta",
                        json=payload
                    )

                    assert response.status_code == 200

                    result = response.json()

                    assert result["eta_minutes"] > 0

                print(
                    f"ETA requests: {ETA_REQUESTS}/"
                    f"{ETA_REQUESTS} PASSED"
                )

                # ------------------------------------------
                # VALID CANCELLATION REQUESTS
                # ------------------------------------------

                print("\nTEST 3: CANCELLATION PREDICTIONS")

                for payload in payloads[ETA_REQUESTS:]:

                    response = client.post(
                        "/predict/cancel-risk",
                        json=payload
                    )

                    assert response.status_code == 200

                    result = response.json()

                    assert (
                        0 <= result["cancel_probability"] <= 1
                    )

                    cancel_flags.append(
                        int(result["flag"])
                    )

                assert len(cancel_flags) == CANCEL_REQUESTS

                print(
                    f"Cancellation requests: {CANCEL_REQUESTS}/"
                    f"{CANCEL_REQUESTS} PASSED"
                )

                # ------------------------------------------
                # INVALID REQUESTS
                # ------------------------------------------

                print("\nTEST 4: ERROR MONITORING")

                invalid_eta = {
                    **payloads[0],
                    "items": 0
                }

                invalid_cancel = {
                    **payloads[0],
                    "customer_id": "synthetic-private-id",
                    "email": "privacy-test@example.com",
                    "api_key": "synthetic-test-secret"
                }

                response = client.post(
                    "/predict/eta",
                    json=invalid_eta
                )

                assert response.status_code == 422

                response = client.post(
                    "/predict/cancel-risk",
                    json=invalid_cancel
                )

                assert response.status_code == 422

                print("Invalid requests: 2/2 PASSED")

                # ------------------------------------------
                # VERIFY MONITORING METRICS
                # ------------------------------------------

                print("\nTEST 5: MONITORING COUNTERS")

                response = client.get("/metrics")

                assert response.status_code == 200

                metrics = response.json()

                assert metrics["total_requests"] == 200
                assert metrics["total_predictions"] == 198
                assert metrics["total_errors"] == 2

                assert math.isclose(
                    metrics["error_rate"],
                    0.01
                )

                assert metrics["endpoint_counts"] == {
                    "/predict/eta": 79,
                    "/predict/cancel-risk": 121
                }

                print("Request counters: PASS")
                print("Error counters: PASS")

                # ------------------------------------------
                # VERIFY ROLLING GAUGE
                # ------------------------------------------

                print("\nTEST 6: ROLLING CANCELLATION GAUGE")

                gauge = metrics["cancellation_gauge"]

                expected_flags = cancel_flags[-100:]

                assert gauge["observations"] == 100

                assert gauge["flagged_orders"] == (
                    sum(expected_flags)
                )

                assert math.isclose(
                    gauge["flag_rate"],
                    sum(expected_flags) / 100
                )

                print("Rolling cancellation gauge: PASS")

                # ------------------------------------------
                # VERIFY STRUCTURED LOGS
                # ------------------------------------------

                print("\nTEST 7: STRUCTURED JSON LOGGING")

                lines = log_path.read_text(
                    encoding="utf-8"
                ).splitlines()

                records = [
                    json.loads(line)
                    for line in lines
                ]

                assert len(records) == TOTAL_REQUESTS

                expected_keys = {
                    "timestamp",
                    "model_version",
                    "endpoint",
                    "prediction",
                    "confidence",
                    "latency_ms",
                    "status",
                    "status_code"
                }

                for record in records:

                    assert set(record) == expected_keys

                    assert math.isfinite(
                        record["latency_ms"]
                    )

                    assert record["latency_ms"] >= 0

                    if record["status"] == "error":

                        assert record["prediction"] is None
                        assert record["confidence"] is None

                    elif record["endpoint"] == "/predict/eta":

                        assert set(record["prediction"]) == {
                            "eta_minutes"
                        }

                        assert record["confidence"] is None

                    else:

                        assert set(record["prediction"]) == {
                            "cancel_probability",
                            "flag"
                        }

                        probability = record[
                            "prediction"
                        ]["cancel_probability"]

                        flag = record["prediction"]["flag"]

                        expected_confidence = (
                            probability
                            if flag
                            else 1 - probability
                        )

                        assert math.isclose(
                            record["confidence"],
                            expected_confidence
                        )

                assert sum(
                    record["status"] == "success"
                    for record in records
                ) == 198

                assert sum(
                    record["status"] == "error"
                    for record in records
                ) == 2

                print("JSON log records: 200/200 PASSED")

                # ------------------------------------------
                # PRIVACY VERIFICATION
                # ------------------------------------------

                print("\nTEST 8: PRIVACY PROTECTION")

                serialized = "\n".join(lines)

                forbidden_values = [
                    "customer_id",
                    "order_id",
                    "restaurant_id",
                    "order_ts",
                    "email",
                    "api_key",
                    "synthetic-private-id",
                    "privacy-test@example.com",
                    "synthetic-test-secret",
                    "request_body",
                    "authorization"
                ]

                for value in forbidden_values:

                    assert value not in serialized, (
                        f"Forbidden log content: {value}"
                    )

                print("Privacy allowlist: PASS")
                print("Sensitive test values absent: PASS")

                # ------------------------------------------
                # LATENCY DISTRIBUTION
                # ------------------------------------------

                print("\nTEST 9: LATENCY DISTRIBUTION")

                latency = metrics["latency_ms"]

                assert latency["count"] == 200

                logged_latencies = [
                    record["latency_ms"]
                    for record in records
                ]

                expected = np.percentile(
                    logged_latencies,
                    [50, 95, 99]
                )

                for key, value in zip(
                    ["p50", "p95", "p99"],
                    expected
                ):

                    assert math.isclose(
                        latency[key],
                        float(value),
                        abs_tol=1e-6
                    )

                assert (
                    latency["p50"]
                    <= latency["p95"]
                    <= latency["p99"]
                )

                print("Latency percentile validation: PASS")

                # ------------------------------------------
                # FINAL REPORT
                # ------------------------------------------

                print("\n" + "=" * 65)
                print("FINAL MONITORING METRICS")
                print("=" * 65)

                print(json.dumps(metrics, indent=4))

                print("\nLATENCY SUMMARY")

                for key in [
                    "mean", "min", "max",
                    "p50", "p95", "p99"
                ]:

                    print(
                        f"{key.upper()}: "
                        f"{latency[key]:.6f} ms"
                    )

                # Select 9 ETA, 9 cancellation
                # and both error records.

                samples = (
                    lines[:9]
                    + lines[78:87]
                    + lines[-2:]
                )

                assert len(samples) == 20

                print("\n20 ACTUAL JSON LOG SAMPLES")
                print("=" * 65)

                for line in samples:
                    print(line)

                print("\n" + "=" * 65)
                print("Total simulated requests: 200")
                print("Successful predictions: 198")
                print("Expected errors: 2")
                print("Structured log samples: 20")
                print("ALL MONITORING CHECKS PASSED")
                print("=" * 65)

        finally:

            monitor.log_path = original_log_path
            monitor.reset()


if __name__ == "__main__":

    run_monitoring_checks()
