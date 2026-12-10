
from pathlib import Path
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score
)

from scripts.partB_neural_challenger import CancelMLP


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models/cancel_mlp.pt"
PIPELINE_PATH = ROOT / "models/cancel_pipeline.joblib"
THRESHOLD_PATH = ROOT / "models/cancel_mlp_threshold.json"
TEST_PATH = ROOT / "data/test.csv"

HISTORY_PATH = ROOT / "reports/neural_training_history.csv"
COMPARISON_PATH = ROOT / "reports/neural_model_comparison.csv"
SWEEP_PATH = ROOT / "reports/neural_threshold_sweep.csv"
REPORT_PATH = ROOT / "reports/partB_neural_challenger.md"

SEED = 42
BATCH_SIZE = 256

EXPECTED_INPUT_DIM = 25
EXPECTED_PARAMETERS = 3969
EXPECTED_THRESHOLD = 0.71

FALSE_NEGATIVE_COST = 120
FALSE_POSITIVE_COST = 15


# ============================================================
# INDEPENDENT MODEL VERIFICATION
# ============================================================

def main():

    torch.manual_seed(SEED)
    torch.set_num_threads(2)

    print("=" * 60)
    print("INDEPENDENT NEURAL NETWORK VERIFICATION")
    print("=" * 60)

    # --------------------------------------------------------
    # 1. Verify required files
    # --------------------------------------------------------

    required_files = [
        MODEL_PATH,
        PIPELINE_PATH,
        THRESHOLD_PATH,
        TEST_PATH,
        HISTORY_PATH,
        COMPARISON_PATH,
        SWEEP_PATH,
        REPORT_PATH
    ]

    for path in required_files:

        assert path.is_file(), f"Missing file: {path}"

    print("Required files: PASSED")

    # --------------------------------------------------------
    # 2. Verify model size
    # --------------------------------------------------------

    size = MODEL_PATH.stat().st_size

    assert 0 < size < 25_000_000

    print("Model size:", size, "bytes")

    # --------------------------------------------------------
    # 3. Verify threshold configuration
    # --------------------------------------------------------

    config = json.loads(
        THRESHOLD_PATH.read_text()
    )

    threshold = float(config["threshold"])
    input_dim = int(config["input_dim"])

    assert input_dim == EXPECTED_INPUT_DIM

    assert abs(
        threshold - EXPECTED_THRESHOLD
    ) < 1e-9

    assert config["false_negative_cost"] == FALSE_NEGATIVE_COST
    assert config["false_positive_cost"] == FALSE_POSITIVE_COST

    print("Input features:", input_dim)
    print("Saved threshold:", threshold)
    print("Threshold configuration: PASSED")

    # --------------------------------------------------------
    # 4. Verify preprocessing fingerprint
    # --------------------------------------------------------

    pipeline_hash = hashlib.sha256(
        PIPELINE_PATH.read_bytes()
    ).hexdigest()

    assert (
        pipeline_hash == config["preprocessing_sha256"]
    ), "Preprocessing fingerprint mismatch"

    print("Preprocessing fingerprint: PASSED")

    # --------------------------------------------------------
    # 5. Load fitted preprocessing
    # --------------------------------------------------------

    pipeline = joblib.load(PIPELINE_PATH)

    preprocessing = pipeline[:-1]

    test = pd.read_csv(TEST_PATH)

    assert len(test) == 2392

    X = np.asarray(
        preprocessing.transform(test),
        dtype=np.float32
    )

    y = test["cancelled"].to_numpy(
        dtype=np.int64
    )

    assert X.shape == (2392, EXPECTED_INPUT_DIM)
    assert np.isfinite(X).all()
    assert set(np.unique(y)) == {0, 1}

    print("Test preprocessing: PASSED")
    print("Test feature shape:", X.shape)

    # --------------------------------------------------------
    # 6. Load saved neural network
    # --------------------------------------------------------

    model = CancelMLP(input_dim)

    state_dict = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state_dict)

    model.eval()

    print("Neural checkpoint loading: PASSED")

    # --------------------------------------------------------
    # 7. Verify parameter count
    # --------------------------------------------------------

    parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    assert parameters == EXPECTED_PARAMETERS

    manual_parameters = (
        64 * input_dim + 2369
    )

    assert parameters == manual_parameters

    print("Parameter count:", parameters)
    print("Parameter count assertion: PASSED")

    # --------------------------------------------------------
    # 8. Generate independent predictions
    # --------------------------------------------------------

    X_tensor = torch.from_numpy(X)

    probability_batches = []

    with torch.no_grad():

        for start in range(0, len(X_tensor), BATCH_SIZE):

            batch = X_tensor[
                start:start + BATCH_SIZE
            ]

            logits = model(batch)

            batch_probabilities = (
                torch.sigmoid(logits)
                .cpu()
                .numpy()
                .ravel()
            )

            probability_batches.append(
                batch_probabilities
            )

    probabilities = np.concatenate(
        probability_batches
    )

    assert len(probabilities) == len(y)
    assert np.isfinite(probabilities).all()

    assert (
        (probabilities >= 0) &
        (probabilities <= 1)
    ).all()

    predictions = (
        probabilities >= threshold
    ).astype(int)

    print("Independent predictions: PASSED")

    # --------------------------------------------------------
    # 9. Calculate test metrics
    # --------------------------------------------------------

    pr_auc = float(
        average_precision_score(
            y,
            probabilities
        )
    )

    precision = float(
        precision_score(
            y,
            predictions,
            zero_division=0
        )
    )

    recall = float(
        recall_score(
            y,
            predictions,
            zero_division=0
        )
    )

    matrix = confusion_matrix(
        y,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = map(
        int,
        matrix.ravel()
    )

    cost = (
        (
            FALSE_NEGATIVE_COST * fn +
            FALSE_POSITIVE_COST * fp
        ) / len(y)
    ) * 1000

    # --------------------------------------------------------
    # 10. Verify original test results
    # --------------------------------------------------------

    assert abs(pr_auc - 0.304347) < 1e-5

    assert abs(precision - 0.253521) < 1e-6

    assert abs(recall - 0.458599) < 1e-6

    expected_matrix = np.array([
        [2023, 212],
        [85, 72]
    ])

    np.testing.assert_array_equal(
        matrix,
        expected_matrix
    )

    assert abs(
        cost - 5593.645485
    ) < 1e-5

    print("\nTEST METRICS")

    print(f"PR-AUC: {pr_auc:.6f}")
    print(f"Precision: {precision:.6f}")
    print(f"Recall: {recall:.6f}")
    print(f"Cost per 1000: INR {cost:.2f}")

    print("\nCONFUSION MATRIX")
    print(matrix)

    print("\nTest metric verification: PASSED")

    # --------------------------------------------------------
    # 11. Verify training history
    # --------------------------------------------------------

    history = pd.read_csv(HISTORY_PATH)

    assert len(history) == 19

    # Convert to NumPy to avoid Pylance Hashable errors

    validation_scores = history[
        "val_pr_auc"
    ].to_numpy(dtype=np.float64)

    assert np.isfinite(validation_scores).all()

    best_index = int(
        np.argmax(validation_scores)
    )

    best_row = history.iloc[best_index]

    best_epoch = int(best_row["epoch"])

    best_pr_auc = float(
        best_row["val_pr_auc"]
    )

    assert best_epoch == 11

    assert abs(
        best_pr_auc - 0.301346
    ) < 1e-6

    # Verify early stopping patience

    last_epoch = int(
        history["epoch"].iloc[-1]
    )

    assert last_epoch == 19

    assert last_epoch - best_epoch == 8

    print("\nTRAINING HISTORY")

    print("Total epochs:", len(history))
    print("Best epoch:", best_epoch)
    print(f"Best validation PR-AUC: {best_pr_auc:.6f}")
    print("Early stopping epoch:", last_epoch)

    print("Training history: PASSED")
    print("Early stopping verification: PASSED")

    # --------------------------------------------------------
    # 12. Verify learning rate scheduler
    # --------------------------------------------------------

    learning_rates = history[
        "learning_rate"
    ].to_numpy(dtype=np.float64)

    next_learning_rates = history[
        "next_learning_rate"
    ].to_numpy(dtype=np.float64)

    assert np.isfinite(learning_rates).all()
    assert np.isfinite(next_learning_rates).all()

    assert np.isclose(
        learning_rates[0],
        0.001
    )

    assert np.isclose(
        next_learning_rates[14],
        0.0005
    )

    assert np.isclose(
        learning_rates[15],
        0.0005
    )

    assert np.isclose(
        next_learning_rates[-1],
        0.00025
    )

    print("\nLEARNING RATE SCHEDULER")

    print(f"Initial LR: {learning_rates[0]:.8f}")

    print(
        f"LR after epoch 15: "
        f"{next_learning_rates[14]:.8f}"
    )

    print(
        f"LR after epoch 19: "
        f"{next_learning_rates[-1]:.8f}"
    )

    print("Scheduler verification: PASSED")

    # --------------------------------------------------------
    # 13. Verify threshold optimisation
    # --------------------------------------------------------

    sweep = pd.read_csv(SWEEP_PATH)

    assert len(sweep) == 91

    actual_thresholds = np.sort(
        sweep["threshold"].to_numpy(
            dtype=np.float64
        )
    )

    expected_thresholds = np.arange(
        5, 96
    ) / 100.0

    np.testing.assert_allclose(
        actual_thresholds,
        expected_thresholds,
        atol=1e-9,
        rtol=0
    )

    ranked = sweep.sort_values(
        ["cost_per_1000", "threshold"],
        ascending=[True, True]
    )

    selected_row = ranked.iloc[0]

    selected_threshold = float(
        selected_row["threshold"]
    )

    validation_cost = float(
        selected_row["cost_per_1000"]
    )

    assert abs(
        selected_threshold - threshold
    ) < 1e-9

    assert abs(
        validation_cost - 5188.087774
    ) < 1e-5

    print("\nTHRESHOLD OPTIMISATION")

    print("Thresholds evaluated:", len(sweep))

    print(
        f"Selected threshold: "
        f"{selected_threshold:.2f}"
    )

    print(
        f"Validation cost per 1000: "
        f"INR {validation_cost:.2f}"
    )

    print("Threshold optimisation: PASSED")

    # --------------------------------------------------------
    # 14. Verify model comparison
    # --------------------------------------------------------

    comparison = pd.read_csv(
        COMPARISON_PATH
    )

    assert len(comparison) == 2

    neural_rows = comparison.loc[
        comparison["model"] == "Neural MLP"
    ]

    logistic_rows = comparison.loc[
        comparison["model"] == "Logistic Regression"
    ]

    assert len(neural_rows) == 1
    assert len(logistic_rows) == 1

    neural = neural_rows.iloc[0]
    logistic = logistic_rows.iloc[0]

    assert abs(
        float(neural["PR_AUC"]) - pr_auc
    ) < 1e-5

    assert abs(
        float(neural["precision"]) - precision
    ) < 1e-6

    assert abs(
        float(neural["recall"]) - recall
    ) < 1e-6

    assert abs(
        float(neural["cost_per_1000"]) - cost
    ) < 1e-5

    logistic_pr_auc = float(
        logistic["PR_AUC"]
    )

    logistic_cost = float(
        logistic["cost_per_1000"]
    )

    assert abs(
        logistic_pr_auc - 0.339363
    ) < 1e-5

    assert abs(
        logistic_cost - 5336.538462
    ) < 1e-5

    print("\nFINAL MODEL COMPARISON")

    print(
        comparison.to_string(index=False)
    )

    print("\nModel comparison: PASSED")

    # --------------------------------------------------------
    # 15. Verify Markdown report
    # --------------------------------------------------------

    report = REPORT_PATH.read_text(
        encoding="utf-8"
    )

    assert "## Task 21" in report

    assert "Task 21 pending." not in report

    assert "Logistic Regression" in report

    print("Markdown report: PASSED")

    # --------------------------------------------------------
    # 16. Display sample predictions
    # --------------------------------------------------------

    sample = pd.DataFrame({
        "order_id": test["order_id"].head(5).to_numpy(),
        "probability": probabilities[:5],
        "risk_flag": predictions[:5]
    })

    print("\nFIRST FIVE PREDICTIONS")

    print(
        sample.to_string(index=False)
    )

    # --------------------------------------------------------
    # 17. Calculate model fingerprint
    # --------------------------------------------------------

    model_hash = hashlib.sha256(
        MODEL_PATH.read_bytes()
    ).hexdigest()

    print("\nMODEL FINGERPRINT")

    print("SHA256:", model_hash)

    # --------------------------------------------------------
    # 18. Final recommendation
    # --------------------------------------------------------

    cost_savings = cost - logistic_cost

    print("\nPRODUCTION RECOMMENDATION")

    print("Selected serving model: Logistic Regression")

    print(
        f"Cost savings per 1000 orders: "
        f"INR {cost_savings:.2f}"
    )

    print("Neural MLP retained as challenger.")

    print("\n" + "=" * 60)

    print("ALL NEURAL MODEL VERIFICATION CHECKS PASSED")

    print("=" * 60)


if __name__ == "__main__":

    main()
