import joblib

from sklearn.metrics import mean_absolute_error

from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score
from sklearn.utils import Bunch


from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.dummy import DummyRegressor

from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso,
    ElasticNet
)

from sklearn.neighbors import KNeighborsRegressor

from sklearn.model_selection import (
    KFold,
    GridSearchCV,
    cross_val_score,
    train_test_split
)

from sklearn.metrics import mean_squared_error

from src.features import make_pipeline

from xgboost import XGBRegressor
from sklearn.model_selection import RandomizedSearchCV


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = ROOT / "data" / "train.csv"

LOG_PATH = ROOT / "experiments" / "experiment_log.csv"

SEED = 42

TARGET = "delivery_time_min"

CV = KFold(
    n_splits=5,
    shuffle=True,
    random_state=SEED
)

SCORING = "neg_root_mean_squared_error"

N_JOBS = 2


# ==========================================
# 2. HELPER FUNCTIONS
# ==========================================

def rmse(actual, predicted):

    return float(
        np.sqrt(
            mean_squared_error(actual, predicted)
        )
    )


def get_data_version():

    return hashlib.sha256(
        TRAIN_PATH.read_bytes()
    ).hexdigest()


# ==========================================
# 3. EXPERIMENT TRACKER
# ==========================================

class ExperimentTracker:

    def __init__(self):

        self.rows = []
        self.data_version = get_data_version()

    def add(
        self,
        model,
        params,
        cv_mean,
        cv_std,
        val_rmse,
        notes=""
    ):

        self.rows.append({

            "run_id": f"ETA_{len(self.rows) + 1:03d}",

            "model": model,

            "data_version": self.data_version,

            "params_json": json.dumps(
                params,
                default=str
            ),

            "cv_rmse_mean": float(cv_mean),

            "cv_rmse_std": float(cv_std),

            "val_rmse": float(val_rmse),

            "test_rmse": None,

            "test_mae": None,

            "test_r2": None,

            "notes": notes

        })

    def save(self):

        LOG_PATH.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        pd.DataFrame(self.rows).to_csv(
            LOG_PATH,
            index=False
        )

        print(
            f"\nSaved {len(self.rows)} experiments"
        )

        print(f"Location: {LOG_PATH}")


# ==========================================
# 4. EVALUATE SINGLE MODEL
# ==========================================

def evaluate_model(
    name,
    pipeline,
    train,
    fit_data,
    val_data,
    tracker
):

    scores = -cross_val_score(

        pipeline,

        train,

        train[TARGET],

        cv=CV,

        scoring=SCORING,

        n_jobs=N_JOBS,

        error_score="raise"

    )

    fitted = clone(pipeline)

    fitted.fit(
        fit_data,
        fit_data[TARGET]
    )

    predictions = fitted.predict(val_data)

    val_score = rmse(
        val_data[TARGET],
        predictions
    )

    tracker.add(

        model=name,

        params=pipeline.named_steps[
            "model"
        ].get_params(),

        cv_mean=scores.mean(),

        cv_std=scores.std(),

        val_rmse=val_score

    )

    print(f"\n{name}")

    print(f"CV RMSE: {scores.mean():.4f}")

    print(f"CV Std: {scores.std():.4f}")

    print(f"Validation RMSE: {val_score:.4f}")

    return {
        "model": name,
        "pipeline": pipeline,
        "cv_rmse": float(scores.mean()),
        "val_rmse": val_score
    }


# ==========================================
# 5. GRID SEARCH FUNCTION
# ==========================================

def tune_model(
    name,
    pipeline,
    param_grid,
    train,
    fit_data,
    val_data,
    tracker
):

    print(f"\nTuning {name}...")

    search = GridSearchCV(

        estimator=pipeline,

        param_grid=param_grid,

        cv=CV,

        scoring=SCORING,

        n_jobs=N_JOBS,

        refit=False,

        error_score="raise"

    )

    search.fit(
        train,
        train[TARGET]
    )

    results = pd.DataFrame(
        search.cv_results_
    )

    # Record every hyperparameter configuration
    for _, row in results.iterrows():

        params = row["params"]

        candidate = clone(
            pipeline
        ).set_params(**params)

        candidate.fit(
            fit_data,
            fit_data[TARGET]
        )

        predictions = candidate.predict(
            val_data
        )

        val_score = rmse(
            val_data[TARGET],
            predictions
        )

        tracker.add(

            model=name,

            params=params,

            cv_mean=-row["mean_test_score"],

            cv_std=row["std_test_score"],

            val_rmse=val_score,

            notes="Grid search"

        )

    best_pipeline = clone(
        pipeline
    ).set_params(
        **search.best_params_
    )

    best_pipeline.fit(
        fit_data,
        fit_data[TARGET]
    )

    best_val_rmse = rmse(
        val_data[TARGET],
        best_pipeline.predict(val_data)
    )

    print("Best parameters:")

    print(search.best_params_)

    print(
        f"Best CV RMSE: {-search.best_score_:.4f}"
    )

    print(
        f"Validation RMSE: {best_val_rmse:.4f}"
    )

    if name == "KNN":

        knn_table = pd.DataFrame({

            "K": results[
                "param_model__n_neighbors"
            ],

            "CV_RMSE": -results[
                "mean_test_score"
            ],

            "CV_STD": results[
                "std_test_score"
            ]

        })

        print("\nKNN CROSS-VALIDATION TABLE")

        print(
            knn_table.to_string(index=False)
        )

    return {

        "model": name,

        "pipeline": best_pipeline,

        "cv_rmse": float(
            -search.best_score_
        ),

        "val_rmse": best_val_rmse

    }


# ==========================================
# 6. LINEAR MODEL COEFFICIENTS
# ==========================================

def linear_diagnostics(pipeline, train):

    fitted = clone(pipeline)

    fitted.fit(
        train,
        train[TARGET]
    )

    preprocessor = fitted.named_steps[
        "preprocessor"
    ]

    model = fitted.named_steps["model"]

    feature_names = (
        preprocessor.get_feature_names_out()
    )

    coefficients = pd.DataFrame({

        "feature": feature_names,

        "coefficient": model.coef_

    })

    coefficients["absolute_value"] = (
        coefficients["coefficient"].abs()
    )

    top_three = coefficients.sort_values(
        "absolute_value",
        ascending=False
    ).head(3)

    print("\nTOP 3 LINEAR COEFFICIENTS")

    print(top_three.to_string(index=False))

    # Display one-hot reference categories
    categorical_pipeline = (
        preprocessor.named_transformers_["cat"]
    )

    encoder = (
        categorical_pipeline.named_steps[
            "encoder"
        ]
    )

    print("\nREFERENCE CATEGORIES")

    categorical_names = [
        "city",
        "weather",
        "payment_mode",
        "distance_band"
    ]

    for name, categories in zip(
        categorical_names,
        encoder.categories_
    ):

        print(f"{name}: {categories[0]}")

    # Verify matrix rank
    X = np.asarray(
        fitted[:-1].transform(train)
    )

    design = np.column_stack([
        np.ones(len(X)),
        X
    ])

    rank = np.linalg.matrix_rank(design)

    print("\nMatrix rank:", rank)

    print("Expected rank:", design.shape[1])

    assert rank == design.shape[1]


# ==========================================
# 7. LASSO FEATURE SELECTION
# ==========================================

def lasso_diagnostics(pipeline, train):

    fitted = clone(pipeline)

    fitted.fit(
        train,
        train[TARGET]
    )

    names = fitted.named_steps[
        "preprocessor"
    ].get_feature_names_out()

    coefficients = fitted.named_steps[
        "model"
    ].coef_

    zero_features = names[
        coefficients == 0
    ]

    print("\nLASSO FEATURE SELECTION")

    print(
        "Total coefficients:",
        len(coefficients)
    )

    print(
        "Zero coefficients:",
        len(zero_features)
    )

    print(
        "Zeroed features:",
        zero_features.tolist()
    )


# ==========================================
# 8. MAIN FUNCTION
# ==========================================

def xgboost_model(
    train,
    fit_data,
    val_data,
    freq_counts,
    tracker
):
    print("\n" + "=" * 60)
    print("XGBOOST REGRESSION")
    print("=" * 60)

    xgb = make_pipeline(
        XGBRegressor(
            objective="reg:squarederror",
            tree_method="hist",
            random_state=SEED,
            n_jobs=1,
            verbosity=0
        ),
        freq_counts
    )

    param_grid = {
        "model__n_estimators": [100, 200, 300],
        "model__max_depth": [2, 3, 4, 5],
        "model__learning_rate": [
            0.01, 0.03, 0.05, 0.1
        ],
        "model__subsample": [0.8, 1.0],
        "model__colsample_bytree": [0.8, 1.0],
        "model__reg_lambda": [1, 5, 10]
    }

    search = RandomizedSearchCV(
        estimator=xgb,
        param_distributions=param_grid,
        n_iter=20,
        cv=CV,
        scoring=SCORING,
        random_state=SEED,
        n_jobs=N_JOBS,
        refit=False,
        error_score="raise"
    )

    print("\nStarting XGBoost randomised search...")

    search.fit(train, train[TARGET])

    search_results = pd.DataFrame(
        search.cv_results_
    )

    # Log all configurations
    for _, row in search_results.iterrows():

        params = row["params"]

        candidate = clone(xgb).set_params(
            **params
        )

        candidate.fit(
            fit_data,
            fit_data[TARGET]
        )

        val_score = rmse(
            val_data[TARGET],
            candidate.predict(val_data)
        )

        tracker.add(
            model="XGBoost",
            params=params,
            cv_mean=-row["mean_test_score"],
            cv_std=row["std_test_score"],
            val_rmse=val_score,
            notes="Randomised search"
        )

    print("\nBEST XGBOOST PARAMETERS")
    print(search.best_params_)

    print(
        f"Best CV RMSE: {-search.best_score_:.6f}"
    )

    best_pipeline = clone(xgb).set_params(
        **search.best_params_
    )

    best_pipeline.fit(
        fit_data,
        fit_data[TARGET]
    )

    best_val_rmse = rmse(
        val_data[TARGET],
        best_pipeline.predict(val_data)
    )

    print(
        f"Validation RMSE: {best_val_rmse:.6f}"
    )

    # Separate early stopping experiment
    print("\nSTARTING EARLY STOPPING")

    preprocessing = clone(
        best_pipeline[:-1]
    )

    X_fit = preprocessing.fit_transform(
        fit_data,
        fit_data[TARGET]
    )

    X_val = preprocessing.transform(val_data)

    early_model = clone(
        best_pipeline.named_steps["model"]
    )

    early_model.set_params(
        n_estimators=1000,
        early_stopping_rounds=30,
        eval_metric="rmse"
    )

    early_model.fit(
        X_fit,
        fit_data[TARGET],
        eval_set=[
            (X_val, val_data[TARGET])
        ],
        verbose=False
    )

    best_iteration = int(
        early_model.best_iteration
    )

    early_rmse = rmse(
        val_data[TARGET],
        early_model.predict(X_val)
    )

    print("Best iteration:", best_iteration)

    print(
        "Best number of trees:",
        best_iteration + 1
    )

    print(
        f"Early stopping RMSE: {early_rmse:.6f}"
    )

    tracker.add(
        model="XGBoost Early Stopping",
        params={
            **search.best_params_,
            "model__n_estimators": 1000,
            "model__early_stopping_rounds": 30,
            "best_iteration": best_iteration
        },
        cv_mean=np.nan,
        cv_std=np.nan,
        val_rmse=early_rmse,
        notes="Validation-only early stopping diagnostic"
    )

    return {
        "model": "XGBoost",
        "pipeline": best_pipeline,
        "cv_rmse": float(-search.best_score_),
        "val_rmse": best_val_rmse,
        "best_params": search.best_params_,
        "best_iteration": best_iteration,
        "early_stopping_rmse": early_rmse
    }



def random_forest_model(
    train,
    fit_data,
    val_data,
    freq_counts,
    tracker
):

    print("\n" + "=" * 60)
    print("RANDOM FOREST REGRESSION")
    print("=" * 60)

    forest = make_pipeline(

        RandomForestRegressor(
            n_estimators=150,
            max_depth=12,
            min_samples_leaf=10,
            bootstrap=True,
            oob_score=True,
            random_state=SEED,
            n_jobs=1
        ),

        freq_counts

    )

    # Cross-validation and experiment tracking
    result = evaluate_model(
        "Random Forest",
        forest,
        train,
        fit_data,
        val_data,
        tracker
    )

    # Fit using the fixed ETA validation split
    fitted = clone(forest)

    fitted.fit(
        fit_data,
        fit_data[TARGET]
    )

    model = fitted.named_steps["model"]

    predictions = fitted.predict(val_data)

    oob_r2 = float(model.oob_score_)

    validation_r2 = r2_score(
        val_data[TARGET],
        predictions
    )

    print("\nOUT-OF-BAG EVALUATION")

    print(f"OOB R-squared: {oob_r2:.6f}")

    print(
        f"Validation R-squared: {validation_r2:.6f}"
    )

    # Get transformed feature names
    feature_names = fitted.named_steps[
        "preprocessor"
    ].get_feature_names_out()

    # Impurity-based feature importance
    impurity_table = pd.DataFrame({

        "feature": feature_names,

        "importance": model.feature_importances_

    }).sort_values(
        "importance",
        ascending=False
    )

    print("\nTOP 5 IMPURITY IMPORTANCE")

    print(
        impurity_table.head(5).to_string(
            index=False
        )
    )

    # Transform validation data
    X_val = np.asarray(
        fitted[:-1].transform(val_data)
    )

    # Permutation importance
    permutation = permutation_importance(

        model,

        X_val,

        val_data[TARGET],

        scoring=SCORING,

        n_repeats=5,

        random_state=SEED,

        n_jobs=2

    )

    assert isinstance(permutation, Bunch)

    permutation_table = pd.DataFrame({
        "feature": feature_names,
        "importance": permutation.importances_mean,
        "std": permutation.importances_std
    }).sort_values(
        "importance",
        ascending=False
    )
    print("\nTOP 5 PERMUTATION IMPORTANCE")

    print(
        permutation_table.head(5).to_string(
            index=False
        )
    )

    result["oob_r2"] = oob_r2

    result["validation_r2"] = validation_r2

    result["impurity_importance"] = (
        impurity_table.head(5)
    )

    result["permutation_importance"] = (
        permutation_table.head(5)
    )

    return result



def final_model_evaluation(
    results,
    train,
    fit_data,
    val_data,
    tracker
):
    print("\n" + "=" * 60)
    print("FINAL MODEL EVALUATION")
    print("=" * 60)

    # Select the best model using CV RMSE
    candidates = [
        result for result in results
        if result["model"] != "Mean Baseline"
    ]

    best = min(
        candidates,
        key=lambda result: result["cv_rmse"]
    )

    print("Selected model:", best["model"])

    # Refit the selected model on all training data
    final_pipeline = clone(best["pipeline"])

    final_pipeline.fit(
        train,
        train[TARGET]
    )

    # Load untouched test dataset
    test = pd.read_csv(ROOT / "data" / "test.csv")

    assert set(train["order_id"]).isdisjoint(
        set(test["order_id"])
    )

    actual = test[TARGET].to_numpy()

    predicted = final_pipeline.predict(test)

    # Final test metrics
    test_rmse = rmse(actual, predicted)

    test_mae = float(
        mean_absolute_error(actual, predicted)
    )

    test_r2 = float(
        r2_score(actual, predicted)
    )

    # Training-mean baseline
    baseline_predictions = np.full(
        len(test),
        train[TARGET].mean()
    )

    baseline_rmse = rmse(
        actual,
        baseline_predictions
    )

    improvement = (
        1 - test_rmse / baseline_rmse
    ) * 100

    print("\nFINAL TEST METRICS")

    print("Test records:", len(test))

    print(f"Baseline RMSE: {baseline_rmse:.6f}")

    print(f"Final RMSE: {test_rmse:.6f}")

    print(f"Final MAE: {test_mae:.6f}")

    print(f"Final R-squared: {test_r2:.6f}")

    print(f"RMSE improvement: {improvement:.2f}%")

    print(
        "30% improvement target:",
        "PASSED" if improvement >= 30 else "FAILED"
    )

    # Residual analysis
    residuals = actual - predicted

    analysis = test[
        ["order_id", "city", "distance_km"]
    ].copy()

    analysis["actual"] = actual
    analysis["predicted"] = predicted
    analysis["residual"] = residuals

    analysis["absolute_error"] = np.abs(residuals)

    analysis["squared_error"] = residuals ** 2

    analysis["distance_band"] = pd.cut(
        analysis["distance_km"],
        bins=[-np.inf, 3, 7, np.inf],
        labels=["short", "medium", "long"]
    ).astype(object)

    analysis["distance_band"] = (
        analysis["distance_band"].fillna("missing")
    )

    print("\nRESIDUAL ANALYSIS")

    print(
        f"Residual mean: {residuals.mean():.6f}"
    )

    print(
        f"Residual std: {residuals.std(ddof=1):.6f}"
    )

    def segment_metrics(column):

        table = analysis.groupby(column).agg(
            count=("residual", "size"),
            mse=("squared_error", "mean"),
            mae=("absolute_error", "mean"),
            residual_std=("residual", "std")
        )

        table["rmse"] = np.sqrt(table["mse"])

        return table[
            ["count", "rmse", "mae", "residual_std"]
        ]

    city_table = segment_metrics("city")

    distance_table = segment_metrics(
        "distance_band"
    )

    print("\nPERFORMANCE BY CITY")
    print(city_table.to_string())

    print("\nPERFORMANCE BY DISTANCE BAND")
    print(distance_table.to_string())

    # Check whether residual spread increases
    distance_std = distance_table.reindex(
        ["short", "medium", "long"]
    )["residual_std"]

    widening = bool(
        distance_std.notna().all()
        and np.all(np.diff(distance_std) > 0)
    )

    print(
        "\nResidual spread increases with distance:",
        widening
    )

    # Record final experiment
    best_cv_row = min(
        [
            row for row in tracker.rows
            if row["model"] == best["model"]
        ],
        key=lambda row: row["cv_rmse_mean"]
    )

    tracker.add(
        model=best["model"],
        params=final_pipeline.named_steps[
            "model"
        ].get_params(),
        cv_mean=best["cv_rmse"],
        cv_std=best_cv_row["cv_rmse_std"],
        val_rmse=best["val_rmse"],
        notes="Final selected model"
    )

    tracker.rows[-1].update({
        "run_id": "FINAL",
        "test_rmse": test_rmse,
        "test_mae": test_mae,
        "test_r2": test_r2
    })

    # Save complete pipeline
    model_path = (
        ROOT / "models" / "eta_pipeline.joblib"
    )

    model_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        final_pipeline,
        model_path,
        compress=3
    )

    size_mb = model_path.stat().st_size / 1_000_000

    assert size_mb < 25, "Model exceeds size limit"

    model_hash = hashlib.sha256(
        model_path.read_bytes()
    ).hexdigest()

    print("\nMODEL ARTIFACT")

    print("Saved model:", model_path)

    print(f"Model size: {size_mb:.6f} MB")

    print("SHA-256:", model_hash)

    # Reload and verify saved model
    loaded_pipeline = joblib.load(model_path)

    sample = test.head(5)

    original_predictions = final_pipeline.predict(
        sample
    )

    loaded_predictions = loaded_pipeline.predict(
        sample
    )

    np.testing.assert_allclose(
        original_predictions,
        loaded_predictions,
        rtol=0,
        atol=1e-9
    )

    print("\nMODEL RELOAD VERIFICATION")

    verification = pd.DataFrame({
        "order_id": sample["order_id"].to_numpy(),
        "actual": sample[TARGET].to_numpy(),
        "predicted": loaded_predictions
    })

    print(verification.to_string(index=False))

    print("\nModel reload verification PASSED")

    # Save evaluation results for report generation
    evaluation = {
        "selected_model": best["model"],
        "params": final_pipeline.named_steps[
            "model"
        ].get_params(),
        "cv_rmse": best["cv_rmse"],
        "validation_rmse": best["val_rmse"],
        "baseline_test_rmse": baseline_rmse,
        "test_rmse": test_rmse,
        "test_mae": test_mae,
        "test_r2": test_r2,
        "improvement_percent": improvement,
        "residual_mean": float(residuals.mean()),
        "residual_std": float(residuals.std(ddof=1)),
        "residual_widening": widening,
        "model_size_mb": size_mb,
        "model_sha256": model_hash,
        "data_version": get_data_version()
    }

    report_dir = ROOT / "reports"

    report_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    (report_dir / "eta_evaluation.json").write_text(
        json.dumps(
            evaluation,
            indent=4,
            default=str
        ),
        encoding="utf-8"
    )

    city_table.to_csv(
        report_dir / "eta_city_metrics.csv"
    )

    distance_table.to_csv(
        report_dir / "eta_distance_metrics.csv"
    )

    print("\nFINAL MODEL EVALUATION COMPLETED")

def main():

    print("=" * 60)

    print("ZOMATO ETA REGRESSION")

    print("=" * 60)

    train = pd.read_csv(TRAIN_PATH)

    freq_counts = (
        train["restaurant_id"]
        .value_counts()
        .to_dict()
    )

    # Fixed ETA validation split
    fit_data, val_data = train_test_split(

        train,

        test_size=0.2,

        random_state=SEED

    )

    print("Training records:", len(train))

    print("Fitting records:", len(fit_data))

    print("Validation records:", len(val_data))

    tracker = ExperimentTracker()

    results = []

    # Eight logarithmic penalty values
    alpha_grid = np.logspace(
        -4,
        2,
        8
    ).tolist()

    print("\nAlpha grid:", alpha_grid)

    # Mean baseline
    baseline = make_pipeline(

        DummyRegressor(strategy="mean"),

        freq_counts

    )

    results.append(
        evaluate_model(
            "Mean Baseline",
            baseline,
            train,
            fit_data,
            val_data,
            tracker
        )
    )

    # Linear Regression
    linear = make_pipeline(

        LinearRegression(),

        freq_counts,

        linear_family=True

    )

    results.append(
        evaluate_model(
            "Linear Regression",
            linear,
            train,
            fit_data,
            val_data,
            tracker
        )
    )

    linear_diagnostics(linear, train)

    # KNN
    knn = make_pipeline(

        KNeighborsRegressor(),

        freq_counts

    )

    results.append(
        tune_model(
            "KNN",
            knn,
            {
                "model__n_neighbors":
                    list(range(3, 32, 2))
            },
            train,
            fit_data,
            val_data,
            tracker
        )
    )

    # Ridge
    ridge = make_pipeline(

        Ridge(),

        freq_counts,

        linear_family=True

    )

    results.append(
        tune_model(
            "Ridge",
            ridge,
            {"model__alpha": alpha_grid},
            train,
            fit_data,
            val_data,
            tracker
        )
    )

    # Lasso
    lasso = make_pipeline(

        Lasso(max_iter=20000),

        freq_counts,

        linear_family=True

    )

    lasso_result = tune_model(
        "Lasso",
        lasso,
        {"model__alpha": alpha_grid},
        train,
        fit_data,
        val_data,
        tracker
    )

    results.append(lasso_result)

    lasso_diagnostics(
        lasso_result["pipeline"],
        train
    )

    # ElasticNet
    elasticnet = make_pipeline(

        ElasticNet(max_iter=20000),

        freq_counts,

        linear_family=True

    )

    results.append(
        tune_model(
            "ElasticNet",
            elasticnet,
            {
                "model__alpha": alpha_grid,
                "model__l1_ratio": [
                    0.2,
                    0.5,
                    0.8
                ]
            },
            train,
            fit_data,
            val_data,
            tracker
        )
    )

    # Random Forest
    forest_result = random_forest_model(
        train,
        fit_data,
        val_data,
        freq_counts,
        tracker
    )

    results.append(forest_result)

    # XGBoost
    xgb_result = xgboost_model(
        train,
        fit_data,
        val_data,
        freq_counts,
        tracker
    )

    results.append(xgb_result)
    comparison = pd.DataFrame([

        {
            "Model": result["model"],
            "CV_RMSE": result["cv_rmse"],
            "Validation_RMSE": result["val_rmse"]
        }

        for result in results

    ]).sort_values("CV_RMSE")

    print("\nFINAL MODEL COMPARISON")

    print(
        comparison.to_string(index=False)
    )
    final_model_evaluation(
        results,
        train,
        fit_data,
        val_data,
        tracker
    )
    tracker.save()

    print("\nALL ETA REGRESSION MODELS COMPLETED")


if __name__ == "__main__":

    main()
