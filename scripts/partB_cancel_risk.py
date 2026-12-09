from pathlib import Path

import numpy as np

import pandas as pd

from sklearn.dummy import DummyClassifier

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    roc_auc_score
)

from src.features import (
    build_features,
    make_preprocessor,
    make_pipeline
)

from sklearn.linear_model import LogisticRegression

from sklearn.compose import ColumnTransformer

from sklearn.impute import SimpleImputer

from sklearn.pipeline import Pipeline

from sklearn.preprocessing import (
    StandardScaler,
    FunctionTransformer
)

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score
)

from sklearn.utils.class_weight import compute_class_weight

from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbalancedPipeline
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = ROOT / "data" / "train.csv"

TEST_PATH = ROOT / "data" / "test.csv"

SEED = 42

TARGET = "cancelled"

FALSE_NEGATIVE_COST = 120

FALSE_POSITIVE_COST = 15

def load_datasets():

    train = pd.read_csv(TRAIN_PATH)

    test = pd.read_csv(TEST_PATH)

    assert len(train) == 9568

    assert len(test) == 2392

    assert TARGET in train.columns

    assert TARGET in test.columns

    assert train[TARGET].notna().all()

    assert test[TARGET].notna().all()

    assert set(train[TARGET].unique()) == {0, 1}

    assert set(test[TARGET].unique()) == {0, 1}

    assert set(train["order_id"]).isdisjoint(
        set(test["order_id"])
    )

    print("\nDATASET VERIFICATION")

    print("Training shape:", train.shape)

    print("Testing shape:", test.shape)

    print("Train-test overlap: None")

    print("Target validation: PASSED")

    return train, test

def class_imbalance_analysis(train, test):

    print("\n" + "=" * 60)

    print("CLASS IMBALANCE ANALYSIS")

    print("=" * 60)

    rows = []

    for name, dataset in [
        ("Training", train),
        ("Testing", test)
    ]:

        completed = int(
            (dataset[TARGET] == 0).sum()
        )

        cancelled = int(
            (dataset[TARGET] == 1).sum()
        )

        total = len(dataset)

        rows.append({
            "Dataset": name,
            "Total": total,
            "Completed": completed,
            "Cancelled": cancelled,
            "Cancellation_Rate": (
                cancelled / total
            ),
            "Imbalance_Ratio": (
                completed / cancelled
            )
        })

    table = pd.DataFrame(rows)

    print(table.to_string(index=False))

    y_train = train[TARGET]

    y_test = test[TARGET]

    negative_count = int(
        (y_train == 0).sum()
    )

    positive_count = int(
        (y_train == 1).sum()
    )

    scale_pos_weight = (
        negative_count / positive_count
    )

    print("\nTRAINING CLASS DISTRIBUTION")

    print("Negative class:", negative_count)

    print("Positive class:", positive_count)

    print(
        f"Scale positive weight: "
        f"{scale_pos_weight:.6f}"
    )

    return scale_pos_weight

def baseline_classification(train, test):

    print("\n" + "=" * 60)

    print("DUMMY CLASSIFICATION BASELINE")

    print("=" * 60)

    y_train = train[TARGET]

    y_test = test[TARGET]

    X_train = np.zeros((len(train), 1))

    X_test = np.zeros((len(test), 1))

    dummy = DummyClassifier(
        strategy="constant",
        constant=0,
        random_state=SEED
    )

    dummy.fit(X_train, y_train)

    predictions = dummy.predict(X_test)

    probabilities = np.asarray(
        dummy.predict_proba(X_test)
    )[:, 1]

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    pr_auc = average_precision_score(
        y_test,
        probabilities
    )

    roc_auc = roc_auc_score(
        y_test,
        probabilities
    )

    positive_rate = float(y_test.mean())

    np.testing.assert_allclose(
        pr_auc,
        positive_rate,
        atol=1e-10,
        rtol=0
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = matrix.ravel()

    cost_per_1000 = (
        FALSE_NEGATIVE_COST * fn
        + FALSE_POSITIVE_COST * fp
    ) / len(test) * 1000

    print(f"Dummy accuracy: {accuracy:.6f}")

    print(f"No-skill PR-AUC: {pr_auc:.6f}")

    print(f"Dummy ROC-AUC: {roc_auc:.6f}")

    print(f"Positive rate: {positive_rate:.6f}")

    print("\nCONFUSION MATRIX")

    print(matrix)

    print("True negatives:", tn)

    print("False positives:", fp)

    print("False negatives:", fn)

    print("True positives:", tp)

    print(
        f"Baseline cost per 1000 orders: "
        f"INR {cost_per_1000:.2f}"
    )

    print("\nNo-skill PR-AUC assertion: PASSED")

    print(
        "\nAccuracy is misleading because "
        "the completed class dominates."
    )

    print(
        "ROC-AUC can obscure poor performance "
        "on rare positive predictions, while "
        "PR-AUC focuses on precision and recall."
    )

def leakage_demonstration(train, test):

    print("\n" + "=" * 60)
    print("DATA LEAKAGE DEMONSTRATION")
    print("=" * 60)

    y_train = train[TARGET]
    y_test = test[TARGET]

    freq_counts = (
        train["restaurant_id"]
        .value_counts()
        .to_dict()
    )

    # Build features and deliberately include
    # two post-order outcome variables

    def build_leaky_features(df):

        features = build_features(
            df,
            freq_counts
        ).copy()

        features["refund_issued"] = (
            df["refund_issued"].to_numpy()
        )

        features["delivery_time_min"] = (
            df["delivery_time_min"].to_numpy()
        )

        return features

    X_train_leaky = build_leaky_features(train)

    X_test_leaky = build_leaky_features(test)

    # Reuse Stage 1 preprocessing

    base_preprocessor = make_preprocessor(
        linear_family=True
    )

    # Additional preprocessing for leaked features

    leakage_preprocessor = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ])

    leaky_preprocessor = ColumnTransformer(
        transformers=[
            *base_preprocessor.get_params(deep=False)["transformers"],
            (
                "leaked_features",
                leakage_preprocessor,
                [
                    "refund_issued",
                    "delivery_time_min"
                ]
            )
        ]
    )

    leaky_pipeline = Pipeline([
        (
            "preprocessor",
            leaky_preprocessor
        ),
        (
            "model",
            LogisticRegression()
        )
    ])

    # Fit using training data only

    leaky_pipeline.fit(
        X_train_leaky,
        y_train
    )

    leaky_probabilities = np.asarray(
        leaky_pipeline.predict_proba(
            X_test_leaky
        )
    )[:, 1]

    leaky_auc = roc_auc_score(
        y_test,
        leaky_probabilities
    )

    print("\nMODEL WITH DATA LEAKAGE")

    print("Leaked feature: refund_issued")

    print("Leaked feature: delivery_time_min")

    print(f"Test ROC-AUC: {leaky_auc:.6f}")

    # Train a leak-free comparison model

    clean_pipeline = make_pipeline(
        LogisticRegression(),
        freq_counts,
        linear_family=True
    )

    clean_pipeline.fit(
        train,
        y_train
    )

    clean_probabilities = np.asarray(
        clean_pipeline.predict_proba(test)
    )[:, 1]

    clean_auc = roc_auc_score(
        y_test,
        clean_probabilities
    )

    print("\nMODEL WITHOUT DATA LEAKAGE")

    print(f"Test ROC-AUC: {clean_auc:.6f}")

    # Compare both models

    comparison = pd.DataFrame([
        {
            "Model": "Logistic Regression with leakage",
            "Test_ROC_AUC": leaky_auc
        },
        {
            "Model": "Logistic Regression without leakage",
            "Test_ROC_AUC": clean_auc
        }
    ])

    print("\nLEAKAGE COMPARISON")

    print(comparison.to_string(index=False))

    print(
        f"\nROC-AUC difference: "
        f"{leaky_auc - clean_auc:.6f}"
    )

    # Verify that clean features exclude leakage

    clean_features = build_features(
        train,
        freq_counts
    )

    excluded_columns = [
        "refund_issued",
        "delivery_time_min",
        "cancelled",
        "order_id",
        "customer_id"
    ]

    for column in excluded_columns:

        assert column not in clean_features.columns, (
            f"Unexpected feature: {column}"
        )

    print("\nLEAKAGE REGISTER")

    leakage_register = pd.DataFrame([
        {
            "Feature": "refund_issued",
            "Decision": "Excluded",
            "Reason": "Post-order refund outcome"
        },
        {
            "Feature": "delivery_time_min",
            "Decision": "Excluded",
            "Reason": "Actual future delivery duration"
        },
        {
            "Feature": "cancelled",
            "Decision": "Excluded",
            "Reason": "Prediction target"
        },
        {
            "Feature": "order_id",
            "Decision": "Excluded",
            "Reason": "Raw identifier"
        },
        {
            "Feature": "customer_id",
            "Decision": "Excluded",
            "Reason": "Raw customer identifier"
        },
        {
            "Feature": "prep_time_min",
            "Decision": "Conditional inclusion",
            "Reason": "Must be an order-time estimate"
        },
        {
            "Feature": "rider_load",
            "Decision": "Conditional inclusion",
            "Reason": "Must be known at order time"
        }
    ])

    print(leakage_register.to_string(index=False))

    print("\nLeak-free feature assertion: PASSED")

    print(
        "Test ROC-AUC values are reporting "
        "figures only, not model selection criteria."
    )

    print("\nTASK 10 COMPLETED SUCCESSFULLY")

    return {
        "leaky_roc_auc": float(leaky_auc),
        "clean_roc_auc": float(clean_auc)
    }

def logistic_regression_analysis(train, test):

    print("\n" + "=" * 60)
    print("LOGISTIC REGRESSION ANALYSIS")
    print("=" * 60)

    y_train = train[TARGET]
    y_test = test[TARGET]

    freq_counts = (
        train["restaurant_id"]
        .value_counts()
        .to_dict()
    )

    # Calculate balanced class weights

    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.array([0, 1]),
        y=y_train.to_numpy()
    )

    print("\nBALANCED CLASS WEIGHTS")

    print(f"Completed class: {weights[0]:.6f}")

    print(f"Cancelled class: {weights[1]:.6f}")

    # Define both models

    models = {
        "Default Logistic Regression":
            LogisticRegression(),

        "Balanced Logistic Regression":
            LogisticRegression(
                class_weight="balanced"
            )
    }

    results = []

    fitted_models = {}

    for name, estimator in models.items():

        print("\n" + "-" * 60)

        print(name.upper())

        print("-" * 60)

        # Reuse the leak-free feature pipeline

        pipeline = make_pipeline(
            estimator,
            freq_counts,
            linear_family=True
        )

        pipeline.fit(train, y_train)

        # Predict classes and probabilities

        predictions = np.asarray(
            pipeline.predict(test)
        )

        probabilities = np.asarray(
            pipeline.predict_proba(test)
        )[:, 1]

        # Library evaluation metrics

        precision = float(
            precision_score(
                y_test,
                predictions,
                zero_division=0
            )
        )

        recall = float(
            recall_score(
                y_test,
                predictions,
                zero_division=0
            )
        )

        f1 = float(
            f1_score(
                y_test,
                predictions,
                zero_division=0
            )
        )

        accuracy = float(
            accuracy_score(
                y_test,
                predictions
            )
        )

        pr_auc = float(
            average_precision_score(
                y_test,
                probabilities
            )
        )

        roc_auc = float(
            roc_auc_score(
                y_test,
                probabilities
            )
        )

        # Confusion matrix

        matrix = confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1]
        )

        tn, fp, fn, tp = matrix.ravel()

        print("\nCONFUSION MATRIX")

        print(matrix)

        print("True negatives:", tn)

        print("False positives:", fp)

        print("False negatives:", fn)

        print("True positives:", tp)

        # Manual metric calculations

        manual_precision = (
            tp / (tp + fp)
            if tp + fp > 0
            else 0.0
        )

        manual_recall = (
            tp / (tp + fn)
            if tp + fn > 0
            else 0.0
        )

        manual_f1 = (
            2 * manual_precision * manual_recall
            / (manual_precision + manual_recall)
            if manual_precision + manual_recall > 0
            else 0.0
        )

        # Verify manual calculations

        np.testing.assert_allclose(
            manual_precision,
            precision,
            atol=1e-9,
            rtol=0
        )

        np.testing.assert_allclose(
            manual_recall,
            recall,
            atol=1e-9,
            rtol=0
        )

        np.testing.assert_allclose(
            manual_f1,
            f1,
            atol=1e-9,
            rtol=0
        )

        print("\nMETRIC VERIFICATION")

        print(
            f"Library precision: {precision:.6f}"
        )

        print(
            f"Manual precision: {manual_precision:.6f}"
        )

        print(
            f"Library recall: {recall:.6f}"
        )

        print(
            f"Manual recall: {manual_recall:.6f}"
        )

        print(
            f"Library F1: {f1:.6f}"
        )

        print(
            f"Manual F1: {manual_f1:.6f}"
        )

        print("\nManual metric assertions: PASSED")

        # Additional performance metrics

        print("\nADDITIONAL METRICS")

        print(f"Accuracy: {accuracy:.6f}")

        print(f"PR-AUC: {pr_auc:.6f}")

        print(f"ROC-AUC: {roc_auc:.6f}")

        # Business cost at default threshold

        cost_per_1000 = (
            FALSE_NEGATIVE_COST * fn
            + FALSE_POSITIVE_COST * fp
        ) / len(test) * 1000

        print(
            f"Cost per 1000 orders: "
            f"INR {cost_per_1000:.2f}"
        )

        # Five test order predictions

        sample = pd.DataFrame({
            "order_id":
                test["order_id"].head(5).to_numpy(),

            "actual_class":
                y_test.head(5).to_numpy(),

            "predicted_class":
                predictions[:5],

            "cancel_probability":
                probabilities[:5]
        })

        print("\nFIRST FIVE TEST PREDICTIONS")

        print(sample.to_string(index=False))

        # Store results

        results.append({
            "Model": name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
            "PR_AUC": pr_auc,
            "ROC_AUC": roc_auc,
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp),
            "Cost_per_1000": cost_per_1000
        })

        fitted_models[name] = pipeline

    # Compare both approaches

    comparison = pd.DataFrame(results)

    print("\n" + "=" * 60)

    print("LOGISTIC REGRESSION COMPARISON")

    print("=" * 60)

    print(comparison.to_string(index=False))

    print("\nTASK 11 COMPLETED SUCCESSFULLY")

    return comparison, fitted_models

# Assignment Task 12: training-only cross-validation

def make_cancel_candidate(name, fold_train):
    freq_counts = fold_train["restaurant_id"].value_counts().to_dict()
    y = fold_train[TARGET]
    if name == "Default Logistic":
        return make_pipeline(LogisticRegression(), freq_counts, linear_family=True)
    if name == "Balanced Logistic":
        return make_pipeline(LogisticRegression(class_weight="balanced"), freq_counts, linear_family=True)
    if name == "SMOTE Logistic":
        return ImbalancedPipeline([
            ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts}, validate=False)),
            ("preprocessor", make_preprocessor(linear_family=True)),
            ("sampler", SMOTE(random_state=SEED)),
            ("model", LogisticRegression())
        ])
    if name == "Balanced Random Forest":
        return make_pipeline(RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=2), freq_counts)
    if name == "XGBoost":
        ratio = float((y == 0).sum() / (y == 1).sum())
        return make_pipeline(XGBClassifier(scale_pos_weight=ratio, random_state=SEED, n_jobs=2, eval_metric="logloss"), freq_counts)
    raise ValueError(f"Unknown candidate: {name}")


def cross_validate_cancel_models(train):
    print("\n" + "=" * 60)
    print("FIVE-MODEL STRATIFIED CROSS-VALIDATION")
    print("=" * 60)
    y = train[TARGET]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(cv.split(train, y))
    names = ["Default Logistic", "Balanced Logistic", "SMOTE Logistic", "Balanced Random Forest", "XGBoost"]
    rows = []
    oof_predictions = {}
    for name in names:
        oof = np.full(len(train), np.nan)
        for fold, (fit_idx, val_idx) in enumerate(folds, start=1):
            fit = train.iloc[fit_idx]
            val = train.iloc[val_idx]
            pipeline = make_cancel_candidate(name, fit)
            pipeline.fit(fit, fit[TARGET])
            pred = np.asarray(pipeline.predict(val))
            prob = np.asarray(pipeline.predict_proba(val))[:, 1]
            assert len(prob) == len(val_idx)
            oof[val_idx] = prob
            row = {
                "Model": name, "Fold": fold,
                "Precision": precision_score(val[TARGET], pred, zero_division=0),
                "Recall": recall_score(val[TARGET], pred, zero_division=0),
                "F1": f1_score(val[TARGET], pred, zero_division=0),
                "PR_AUC": average_precision_score(val[TARGET], prob),
                "ROC_AUC": roc_auc_score(val[TARGET], prob)
            }
            rows.append(row)
            print(f"{name} | Fold {fold}/5 | PR-AUC: {row['PR_AUC']:.6f}", flush=True)
        assert np.isfinite(oof).all()
        oof_predictions[name] = oof
    details = pd.DataFrame(rows)
    summary = details.groupby("Model", sort=False).agg(
        Precision=("Precision", "mean"), Recall=("Recall", "mean"),
        F1=("F1", "mean"), PR_AUC=("PR_AUC", "mean"),
        ROC_AUC=("ROC_AUC", "mean"), PR_AUC_STD=("PR_AUC", lambda x: np.std(x, ddof=0))
    ).reset_index().sort_values("PR_AUC", ascending=False, kind="stable").reset_index(drop=True)
    print("\nCROSS-VALIDATION LEADERBOARD")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    best = str(summary.loc[0, "Model"])
    gap = float(summary.loc[0, "PR_AUC"] - summary.loc[1, "PR_AUC"])
    std = float(summary.loc[0, "PR_AUC_STD"])
    print(f"\nSelected model: {best}")
    print(f"Top-two mean PR-AUC gap: {gap:.6f}")
    print(f"Winner fold standard deviation: {std:.6f}")
    print(f"Near tie (gap below winner fold SD): {gap < std}")
    print("PR-AUC convention: sklearn average precision; fold SD uses ddof=0.")
    print("Restaurant frequencies and preprocessing fitted separately in each training fold.")
    print("SMOTE applied only during training; validation and test never resampled.")
    print("Test set not used for model selection.")
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    details.to_csv(reports / "cancel_cv_folds.csv", index=False)
    summary.to_csv(reports / "cancel_cv_summary.csv", index=False)
    print("\nTASK 12 COMPLETED SUCCESSFULLY")
    return summary, best, oof_predictions[best]


def main():

    print("=" * 60)

    print("ZOMATO CANCELLATION RISK CLASSIFICATION")

    print("=" * 60)

    train, test = load_datasets()

    scale_pos_weight = class_imbalance_analysis(
        train,
        test
    )

    # Task 9

    baseline_classification(train, test)

    print("\nTASK 9 COMPLETED SUCCESSFULLY")

    # Task 10

    leakage_results = leakage_demonstration(
        train,
        test
    )

    # Task 11

    logistic_results, logistic_models = (
        logistic_regression_analysis(
            train,
            test
        )
    )

    print("\n" + "=" * 60)

    print("TASKS 9, 10 AND 11 COMPLETED SUCCESSFULLY")

    print("=" * 60)

    cv_results, best_model_name, best_oof = cross_validate_cancel_models(train)

    print("\nTASKS 9 THROUGH 12 COMPLETED SUCCESSFULLY")

if __name__ == "__main__":
    main()
