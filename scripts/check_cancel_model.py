
from pathlib import Path
import hashlib
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.preprocessing import FunctionTransformer
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    confusion_matrix
)

from src.features import build_features


ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "cancel_pipeline.joblib"
THRESHOLD_PATH = ROOT / "models" / "cancel_threshold.json"
TRAIN_PATH = ROOT / "data" / "train.csv"
TEST_PATH = ROOT / "data" / "test.csv"


def main():

    print("=" * 60)
    print("INDEPENDENT CANCELLATION MODEL VERIFICATION")
    print("=" * 60)

    # 1. Verify required files

    for path in [
        MODEL_PATH,
        THRESHOLD_PATH,
        TRAIN_PATH,
        TEST_PATH
    ]:
        assert path.is_file(), f"Missing file: {path}"

    print("Required files: PASSED")

    # 2. Verify model size

    size = MODEL_PATH.stat().st_size

    assert 0 < size < 25_000_000

    print("Model size:", size, "bytes")

    # 3. Load saved model and threshold

    pipeline = joblib.load(MODEL_PATH)

    config = json.loads(
        THRESHOLD_PATH.read_text(encoding="utf-8")
    )

    threshold = float(config["threshold"])

    assert 0.05 <= threshold <= 0.95

    print("Selected model:", config["model"])
    print("Saved threshold:", threshold)

    # 4. Load datasets

    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)

    assert len(train) == 9568
    assert len(test) == 2392

    assert set(train["order_id"]).isdisjoint(
        set(test["order_id"])
    )

    # 5. Verify feature transformer

    first = pipeline.steps[0][1]

    assert isinstance(first, FunctionTransformer)

    params = first.get_params(deep=False)

    assert params["func"] is build_features

    kw_args = params["kw_args"]

    assert isinstance(kw_args, dict)

    expected_counts = (
        train["restaurant_id"]
        .value_counts()
        .to_dict()
    )

    assert kw_args["freq_counts"] == expected_counts

    print("Feature transformer: PASSED")
    print("Training frequency counts: PASSED")

    # 6. Generate independent predictions

    probabilities = np.asarray(
        pipeline.predict_proba(test)
    )[:, 1]

    assert probabilities.shape == (len(test),)
    assert np.isfinite(probabilities).all()

    assert (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all()

    flags = (probabilities >= threshold).astype(int)

    # 7. Verify evaluation metrics

    y_test = test["cancelled"]

    pr_auc = average_precision_score(
        y_test, probabilities
    )

    roc_auc = roc_auc_score(
        y_test, probabilities
    )

    matrix = confusion_matrix(
        y_test, flags, labels=[0, 1]
    )

    tn, fp, fn, tp = map(int, matrix.ravel())

    cost = (120 * fn + 15 * fp) / len(test) * 1000

    np.testing.assert_allclose(
        pr_auc, 0.339363,
        atol=1e-6, rtol=0
    )

    np.testing.assert_allclose(
        roc_auc, 0.811023,
        atol=1e-6, rtol=0
    )

    np.testing.assert_array_equal(
        matrix,
        np.array([[1936, 299], [69, 88]])
    )

    print("\nTEST METRICS")

    print(f"PR-AUC: {pr_auc:.6f}")
    print(f"ROC-AUC: {roc_auc:.6f}")
    print(f"Cost per 1000: INR {cost:.2f}")

    print("\nCONFUSION MATRIX")
    print(matrix)

    # 8. Verify first five predictions

    expected = np.array([
        0.016312,
        0.243113,
        0.010852,
        0.007792,
        0.525559
    ])

    np.testing.assert_allclose(
        probabilities[:5],
        expected,
        atol=1e-6,
        rtol=0
    )

    sample = pd.DataFrame({
        "order_id": test["order_id"].head(5).to_numpy(),
        "probability": probabilities[:5],
        "risk_flag": flags[:5]
    })

    print("\nFIRST FIVE PREDICTIONS")
    print(sample.to_string(index=False))

    # 9. Model fingerprint

    fingerprint = hashlib.sha256(
        MODEL_PATH.read_bytes()
    ).hexdigest()

    print("\nSHA256:", fingerprint)

    print("\nALL MODEL VERIFICATION CHECKS PASSED")


if __name__ == "__main__":
    main()
