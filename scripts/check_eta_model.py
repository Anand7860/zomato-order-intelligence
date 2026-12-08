
from pathlib import Path
import hashlib
import json

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

model_path = ROOT / "models/eta_pipeline.joblib"
log_path = ROOT / "experiments/experiment_log.csv"
report_path = ROOT / "reports/partB_eta_model.md"
evaluation_path = ROOT / "reports/eta_evaluation.json"

# Check required files
for path in [
    model_path,
    log_path,
    report_path,
    evaluation_path
]:
    assert path.exists(), f"Missing file: {path.name}"

print("Required files: PASSED")

# Load evaluation results
evaluation = json.loads(
    evaluation_path.read_text()
)

# Verify model size
size = model_path.stat().st_size

assert size < 25_000_000

print("Model size:", size, "bytes")

# Verify model hash
model_hash = hashlib.sha256(
    model_path.read_bytes()
).hexdigest()

assert model_hash == evaluation["model_sha256"]

print("Model SHA-256: PASSED")

# Verify training data version
train_hash = hashlib.sha256(
    (ROOT / "data/train.csv").read_bytes()
).hexdigest()

assert train_hash == evaluation["data_version"]

print("Training data version: PASSED")

# Verify experiment log
log = pd.read_csv(log_path)

assert len(log) == 80

final = log[log["run_id"] == "FINAL"]

assert len(final) == 1

metrics = ["test_rmse", "test_mae", "test_r2"]

assert final[metrics].notna().all().all()

assert log.loc[
    log["run_id"] != "FINAL", metrics
].isna().all().all()

assert log["data_version"].eq(train_hash).all()

print("Experiment log: PASSED")

# Verify success criterion
assert evaluation["improvement_percent"] >= 30

print("RMSE improvement: PASSED")

# Load trusted model
model = joblib.load(model_path)

# Verify stored restaurant frequencies
first_step = model.steps[0][1]

assert "freq_counts" in first_step.kw_args

print("Stored restaurant frequencies: PASSED")

# Verify predictions
test = pd.read_csv(ROOT / "data/test.csv").head(5)

predictions = model.predict(test)

assert len(predictions) == 5

assert np.isfinite(predictions).all()

test["predicted_eta"] = predictions

print("\nMODEL PREDICTIONS")

print(
    test[
        [
            "order_id",
            "delivery_time_min",
            "predicted_eta"
        ]
    ].to_string(index=False)
)

print("\nFINAL MODEL SUMMARY")

print("Selected model:", evaluation["selected_model"])

print("Test RMSE:", evaluation["test_rmse"])

print("Test MAE:", evaluation["test_mae"])

print("Test R2:", evaluation["test_r2"])

print(
    "RMSE improvement:",
    evaluation["improvement_percent"]
)

print("\nALL ETA MODEL VERIFICATION CHECKS PASSED!")
