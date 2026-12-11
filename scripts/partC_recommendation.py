
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data/interactions.csv"

REPORT_DIR = ROOT / "reports"

REPORT_PATH = (
    REPORT_DIR / "partC_customer_intelligence.md"
)

METRICS_PATH = (
    REPORT_DIR / "recommendation_metrics.csv"
)

RECOMMENDATIONS_PATH = (
    REPORT_DIR / "restaurant_recommendations.csv"
)

PREDICTIONS_PATH = (
    REPORT_DIR / "recommendation_test_predictions.csv"
)

SEED = 42
TEST_SIZE = 0.20
MAX_NEIGHBOURS = 10
TOP_N = 5

TARGET_USERS = [1, 2, 3]


# ============================================================
# STEP 1: LOAD AND VALIDATE RATINGS
# ============================================================

def load_interactions():

    assert DATA_PATH.is_file()

    ratings = pd.read_csv(DATA_PATH)

    required_columns = [
        "user_id",
        "restaurant_id",
        "rating"
    ]

    for column in required_columns:
        assert column in ratings.columns

    ratings = ratings[required_columns].copy()

    assert not ratings.isna().any().any()

    assert not ratings.duplicated(
        subset=["user_id", "restaurant_id"]
    ).any()

    assert ratings["rating"].between(1, 5).all()

    ratings = ratings.astype({
        "user_id": "int64",
        "restaurant_id": "int64",
        "rating": "float64"
    })

    print("\nINTERACTION DATA VALIDATION")

    print("Total ratings:", len(ratings))

    print(
        "Unique users:",
        ratings["user_id"].nunique()
    )

    print(
        "Unique restaurants:",
        ratings["restaurant_id"].nunique()
    )

    print("\nFirst five ratings:")

    print(ratings.head().to_string(index=False))

    print("\nRating distribution:")

    print(
        ratings["rating"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print("\nInteraction validation: PASSED")

    return ratings


# ============================================================
# STEP 2: MATRIX SPARSITY
# ============================================================

def calculate_sparsity(ratings):

    n_users = int(
        ratings["user_id"].nunique()
    )

    n_restaurants = int(
        ratings["restaurant_id"].nunique()
    )

    observed = len(ratings)

    total_cells = n_users * n_restaurants

    missing_cells = total_cells - observed

    density = observed / total_cells

    sparsity = 1.0 - density

    assert 0 <= sparsity <= 1

    print("\nRATING MATRIX SPARSITY")

    print("Users:", n_users)

    print("Restaurants:", n_restaurants)

    print("Possible ratings:", total_cells)

    print("Observed ratings:", observed)

    print("Missing ratings:", missing_cells)

    print(f"Matrix density: {density:.6%}")

    print(f"Matrix sparsity: {sparsity:.6%}")

    return {
        "users": n_users,
        "restaurants": n_restaurants,
        "observed": observed,
        "total_cells": total_cells,
        "missing_cells": missing_cells,
        "density": density,
        "sparsity": sparsity
    }


# ============================================================
# STEP 3: TRAIN-TEST SPLIT
# ============================================================

def split_ratings(ratings):

    train, test = train_test_split(
        ratings,
        test_size=TEST_SIZE,
        random_state=SEED,
        shuffle=True
    )

    train = train.reset_index(drop=True)

    test = test.reset_index(drop=True)

    train_pairs = set(
        zip(
            train["user_id"],
            train["restaurant_id"]
        )
    )

    test_pairs = set(
        zip(
            test["user_id"],
            test["restaurant_id"]
        )
    )

    assert train_pairs.isdisjoint(test_pairs)

    assert len(train) + len(test) == len(ratings)

    print("\nTRAIN-TEST SPLIT")

    print("Training ratings:", len(train))

    print("Testing ratings:", len(test))

    print(
        f"Training share: "
        f"{len(train) / len(ratings):.4%}"
    )

    print(
        f"Testing share: "
        f"{len(test) / len(ratings):.4%}"
    )

    print("Train-test overlap: 0")

    print("Split assertions: PASSED")

    return train, test


# ============================================================
# STEP 4: ITEM-BASED COLLABORATIVE FILTERING
# ============================================================

class ItemBasedRecommender:

    def __init__(self, max_neighbours=10):

        self.max_neighbours = max_neighbours

        self.global_mean = 0.0

        self.user_means = {}

        self.user_ratings = {}

        self.restaurant_ids = np.array(
            [], dtype=np.int64
        )

        self.restaurant_index = {}

        self.similarity_matrix = np.empty(
            (0, 0), dtype=np.float64
        )

        self.fitted = False

    def fit(self, ratings):

        # All statistics are calculated only from
        # the ratings supplied to this fit.

        rating_values = ratings[
            "rating"
        ].to_numpy(dtype=np.float64)

        self.global_mean = float(
            np.mean(rating_values)
        )

        matrix = ratings.pivot(
            index="user_id",
            columns="restaurant_id",
            values="rating"
        ).sort_index().sort_index(axis=1)

        self.restaurant_ids = matrix.columns.to_numpy(
            dtype=np.int64
        )

        self.restaurant_index = {
            int(restaurant_id): index
            for index, restaurant_id
            in enumerate(self.restaurant_ids)
        }

        user_ids = matrix.index.to_numpy(
            dtype=np.int64
        )

        raw_matrix = matrix.to_numpy(
            dtype=np.float64
        )

        observed_mask = ~np.isnan(raw_matrix)

        user_means = np.nanmean(
            raw_matrix,
            axis=1
        )

        self.user_means = {
            int(user_id): float(mean)
            for user_id, mean
            in zip(user_ids, user_means)
        }

        # Mean-centre observed ratings.

        centred = (
            raw_matrix - user_means[:, None]
        )

        # Unrated entries become zero only after
        # mean centring.

        centred = np.where(
            observed_mask,
            centred,
            0.0
        )

        assert np.isfinite(centred).all()

        assert (
            centred[~observed_mask] == 0
        ).all()

        np.testing.assert_allclose(
            centred.sum(axis=1),
            0.0,
            atol=1e-10,
            rtol=0
        )

        # Restaurants are columns.
        # Transpose to calculate item-item similarity.

        self.similarity_matrix = cosine_similarity(
            centred.T
        )

        n_items = len(self.restaurant_ids)

        assert self.similarity_matrix.shape == (
            n_items,
            n_items
        )

        assert np.isfinite(
            self.similarity_matrix
        ).all()

        np.testing.assert_allclose(
            self.similarity_matrix,
            self.similarity_matrix.T,
            atol=1e-10,
            rtol=0
        )

        assert (
            np.abs(self.similarity_matrix)
            <= 1.0 + 1e-10
        ).all()

        # Store each user's observed ratings.
        # This mask distinguishes unrated entries
        # from genuinely zero-centred ratings.

        self.user_ratings = {}

        for user_id, restaurant_id, rating in (
            ratings.itertuples(
                index=False,
                name=None
            )
        ):

            user_id = int(user_id)

            restaurant_id = int(restaurant_id)

            rating = float(rating)

            if user_id not in self.user_ratings:

                self.user_ratings[user_id] = {}

            self.user_ratings[user_id][
                restaurant_id
            ] = rating

        stored_ratings = sum(
            len(items)
            for items in self.user_ratings.values()
        )

        assert stored_ratings == len(ratings)

        self.fitted = True

        print("\nRECOMMENDER FIT")

        print("Ratings used:", len(ratings))

        print(
            "User-restaurant matrix:",
            raw_matrix.shape
        )

        print(
            "Similarity matrix:",
            self.similarity_matrix.shape
        )

        print(
            f"Global mean rating: "
            f"{self.global_mean:.6f}"
        )

        print("Mean-centring assertion: PASSED")

        print("Similarity symmetry: PASSED")

        print("Stored rating count: PASSED")

        return self

    # ========================================================
    # STEP 5: PREDICT A SINGLE RATING
    # ========================================================

    def predict(self, user_id, restaurant_id):

        assert self.fitted

        user_id = int(user_id)

        restaurant_id = int(restaurant_id)

        # Cold-start user fallback.

        if user_id not in self.user_means:

            return self.global_mean

        user_mean = self.user_means[user_id]

        # Unknown restaurant fallback.

        if restaurant_id not in self.restaurant_index:

            return user_mean

        target_index = self.restaurant_index[
            restaurant_id
        ]

        rated_items = self.user_ratings[user_id]

        neighbours = []

        for rated_id, rating in rated_items.items():

            # Do not use the target item itself.

            if rated_id == restaurant_id:

                continue

            rated_index = self.restaurant_index[
                rated_id
            ]

            similarity = float(
                self.similarity_matrix[
                    target_index,
                    rated_index
                ]
            )

            # Keep positive similarities only.

            if similarity > 0:

                centred_rating = rating - user_mean

                neighbours.append((
                    rated_id,
                    similarity,
                    centred_rating
                ))

        # No positive neighbour fallback.

        if not neighbours:

            return user_mean

        # Highest similarity first.
        # Smaller restaurant ID breaks ties.

        neighbours.sort(
            key=lambda row: (-row[1], row[0])
        )

        neighbours = neighbours[
            :self.max_neighbours
        ]

        assert len(neighbours) <= self.max_neighbours

        numerator = sum(
            similarity * centred_rating
            for _, similarity, centred_rating
            in neighbours
        )

        denominator = sum(
            abs(similarity)
            for _, similarity, _
            in neighbours
        )

        assert denominator > 0

        prediction = (
            user_mean + numerator / denominator
        )

        assert np.isfinite(prediction)

        return float(prediction)

    # ========================================================
    # STEP 6: TOP-N RECOMMENDATIONS
    # ========================================================

    def recommend(self, user_id, top_n=5):

        assert self.fitted

        user_id = int(user_id)

        already_rated = set(
            self.user_ratings.get(
                user_id, {}
            ).keys()
        )

        candidates = []

        for restaurant_id in self.restaurant_ids:

            restaurant_id = int(restaurant_id)

            if restaurant_id in already_rated:

                continue

            predicted_rating = self.predict(
                user_id,
                restaurant_id
            )

            candidates.append((
                restaurant_id,
                round(predicted_rating, 6)
            ))

        # Rank by six-decimal predicted rating.
        # Smaller restaurant ID breaks ties.

        candidates.sort(
            key=lambda row: (-row[1], row[0])
        )

        recommendations = candidates[:top_n]

        assert all(
            restaurant_id not in already_rated
            for restaurant_id, _
            in recommendations
        )

        return recommendations


# ============================================================
# STEP 7: VERIFY PREDICTION FORMULA
# ============================================================

def verify_prediction_formula():

    model = ItemBasedRecommender(
        max_neighbours=2
    )

    # Controlled test fixture.
    # These are not actual project ratings.

    model.global_mean = 3.5

    model.user_means = {
        1: 4.0
    }

    model.user_ratings = {
        1: {
            10: 5.0,
            20: 3.0,
            30: 4.0
        }
    }

    model.restaurant_ids = np.array(
        [10, 20, 30, 40, 50],
        dtype=np.int64
    )

    model.restaurant_index = {
        10: 0,
        20: 1,
        30: 2,
        40: 3,
        50: 4
    }

    model.similarity_matrix = np.eye(5)

    model.similarity_matrix[3, 0] = 0.8

    model.similarity_matrix[3, 1] = 0.4

    model.similarity_matrix[3, 2] = -0.9

    model.fitted = True

    expected = (
        4.0 + (0.8 * 1.0 + 0.4 * -1.0)
        / (0.8 + 0.4)
    )

    calculated = model.predict(1, 40)

    assert np.isclose(
        calculated,
        expected,
        atol=1e-10
    )

    # Unknown user must receive global mean.

    assert np.isclose(
        model.predict(999, 40),
        3.5
    )

    # No positive neighbour: user mean.

    assert np.isclose(
        model.predict(1, 50),
        4.0
    )

    # Unknown restaurant: user mean.

    assert np.isclose(
        model.predict(1, 999),
        4.0
    )

    # Verify neighbour limit and ID tie-break.

    model.max_neighbours = 1

    model.similarity_matrix[3, 0] = 0.8

    model.similarity_matrix[3, 1] = 0.8

    # Restaurant 10 wins the tie over 20.

    assert np.isclose(
        model.predict(1, 40),
        5.0
    )

    print("\nPREDICTION FORMULA VERIFICATION")

    print(
        f"Expected prediction: {expected:.6f}"
    )

    print(
        f"Calculated prediction: {calculated:.6f}"
    )

    print("Weighted formula: PASSED")

    print("Positive-neighbour rule: PASSED")

    print("Cold-start user fallback: PASSED")

    print("No-neighbour fallback: PASSED")

    print("Unknown restaurant fallback: PASSED")

    print("Neighbour limit and tie-break: PASSED")


# ============================================================
# STEP 8: RMSE EVALUATION
# ============================================================

def evaluate_recommender(model, test):

    actual = test["rating"].to_numpy(
        dtype=np.float64
    )

    baseline_predictions = np.full(
        len(test),
        model.global_mean,
        dtype=np.float64
    )

    item_predictions = np.array(
        [
            model.predict(user_id, restaurant_id)
            for user_id, restaurant_id in zip(
                test["user_id"],
                test["restaurant_id"]
            )
        ],
        dtype=np.float64
    )

    assert actual.shape == item_predictions.shape

    assert np.isfinite(item_predictions).all()

    baseline_rmse = float(
        np.sqrt(
            np.mean(
                (actual - baseline_predictions) ** 2
            )
        )
    )

    item_rmse = float(
        np.sqrt(
            np.mean(
                (actual - item_predictions) ** 2
            )
        )
    )

    improvement_pct = (
        (baseline_rmse - item_rmse)
        / baseline_rmse
    ) * 100

    metrics = pd.DataFrame([
        {
            "model": "Global Mean Baseline",
            "test_RMSE": baseline_rmse
        },
        {
            "model": "Item-Based Collaborative Filtering",
            "test_RMSE": item_rmse
        }
    ])

    predictions = test.copy()

    predictions["baseline_prediction"] = (
        baseline_predictions
    )

    predictions["item_prediction"] = (
        item_predictions
    )

    predictions["item_squared_error"] = (
        actual - item_predictions
    ) ** 2

    manual_rmse = float(
        np.sqrt(
            predictions[
                "item_squared_error"
            ].to_numpy(dtype=float).mean()
        )
    )

    assert np.isclose(
        manual_rmse,
        item_rmse
    )

    print("\nTEST RMSE COMPARISON")

    print(
        metrics.round(6).to_string(index=False)
    )

    print(
        f"\nRMSE improvement: "
        f"{improvement_pct:.2f}%"
    )

    print("RMSE calculation assertion: PASSED")

    print(
        "Item-based RMSE below baseline:",
        item_rmse < baseline_rmse
    )

    print(
        "Item-based RMSE in reference range:",
        0.85 <= item_rmse <= 1.05
    )

    return (
        metrics,
        predictions,
        baseline_rmse,
        item_rmse,
        improvement_pct
    )


# ============================================================
# STEP 9: REFIT USING ALL RATINGS
# ============================================================

def generate_final_recommendations(ratings):

    print("\nREFITTING ON ALL RATINGS")

    final_model = ItemBasedRecommender(
        max_neighbours=MAX_NEIGHBOURS
    )

    final_model.fit(ratings)

    results = []

    print("\nTOP-5 RESTAURANT RECOMMENDATIONS")

    for user_id in TARGET_USERS:

        assert user_id in final_model.user_means

        known_items = set(
            ratings.loc[
                ratings["user_id"] == user_id,
                "restaurant_id"
            ].tolist()
        )

        recommendations = final_model.recommend(
            user_id,
            top_n=TOP_N
        )

        assert len(recommendations) == TOP_N

        recommended_ids = {
            restaurant_id
            for restaurant_id, _
            in recommendations
        }

        assert len(recommended_ids) == TOP_N

        assert recommended_ids.isdisjoint(
            known_items
        )

        print(f"\nUSER {user_id}")

        print(
            "Previously rated restaurants:",
            len(known_items)
        )

        print(
            f"User mean rating: "
            f"{final_model.user_means[user_id]:.6f}"
        )

        for rank, (
            restaurant_id,
            predicted_rating
        ) in enumerate(recommendations, start=1):

            results.append({
                "user_id": user_id,
                "rank": rank,
                "restaurant_id": restaurant_id,
                "predicted_rating": predicted_rating
            })

            print(
                f"Rank {rank}: "
                f"Restaurant {restaurant_id} | "
                f"Predicted rating "
                f"{predicted_rating:.6f}"
            )

    recommendation_table = pd.DataFrame(
        results
    )

    assert len(recommendation_table) == 15

    print("\nPreviously rated item exclusion: PASSED")

    print("Recommendation count: PASSED")

    return recommendation_table


# ============================================================
# STEP 10: COMPARE WITH ASSIGNMENT REFERENCE
# ============================================================

def check_reference_results(recommendations):

    # Reference lists are used only for checking.
    # They never enter model fitting or prediction.

    expected = {
        1: [71, 58, 56, 46, 6],
        2: [42, 68, 10, 8, 59],
        3: [1, 11, 12, 13, 14]
    }

    all_match = True

    print("\nASSIGNMENT REFERENCE CHECK")

    for user_id, expected_ids in expected.items():

        actual_ids = recommendations.loc[
            recommendations["user_id"] == user_id,
            "restaurant_id"
        ].tolist()

        match = actual_ids == expected_ids

        all_match = all_match and match

        print(f"\nUser {user_id}")

        print("Reference:", expected_ids)

        print("Calculated:", actual_ids)

        print(
            "Result:",
            "MATCH" if match else "REVIEW REQUIRED"
        )

    user3_scores = recommendations.loc[
        recommendations["user_id"] == 3,
        "predicted_rating"
    ].to_numpy(dtype=float)

    user3_match = bool(
        np.allclose(
            user3_scores,
            4.0,
            atol=1e-6,
            rtol=0
        )
    )

    print(
        "\nUser 3 ratings equal 4.0:",
        user3_match
    )

    return all_match and user3_match


# ============================================================
# STEP 11: MARKDOWN TABLE HELPER
# ============================================================

def markdown_table(df):

    columns = [str(c) for c in df.columns]

    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(
            ["---"] * len(columns)
        ) + " |"
    ]

    for row in df.itertuples(
        index=False,
        name=None
    ):

        formatted = []

        for value in row:

            if isinstance(
                value,
                (float, np.floating)
            ):

                formatted.append(
                    f"{float(value):.6f}"
                )

            else:

                formatted.append(str(value))

        lines.append(
            "| " + " | ".join(formatted) + " |"
        )

    return "\n".join(lines)


# ============================================================
# STEP 12: SAVE REPORTS
# ============================================================

def save_results(
    sparsity,
    train,
    test,
    metrics,
    predictions,
    recommendations,
    baseline_rmse,
    item_rmse,
    improvement_pct,
    reference_match
):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    metrics.to_csv(
        METRICS_PATH,
        index=False
    )

    predictions.to_csv(
        PREDICTIONS_PATH,
        index=False
    )

    recommendations.to_csv(
        RECOMMENDATIONS_PATH,
        index=False
    )

    assert REPORT_PATH.is_file(), (
        "Complete Part C Tasks 1 to 4 first."
    )

    if item_rmse < baseline_rmse:

        interpretation = (
            f"The item-based predictor has lower RMSE "
            f"than the global-mean baseline, with a "
            f"{improvement_pct:.2f}% reduction. "
            f"Despite matrix sparsity of "
            f"{sparsity['sparsity']:.2%}, observed "
            f"rating overlaps provide useful "
            f"restaurant similarity information. "
            f"Mean centring also accounts for "
            f"differences in individual rating habits."
        )

    else:

        interpretation = (
            "The item-based predictor did not improve "
            "upon the global-mean baseline. High "
            "sparsity can produce insufficient "
            "rating overlap and unreliable "
            "restaurant similarities."
        )

    reference_status = (
        "MATCH" if reference_match
        else "REVIEW REQUIRED"
    )

    section = f"""## Task 5 — Item-Based Collaborative Filtering

### Rating dataset and matrix sparsity

- Users: {sparsity['users']}
- Restaurants: {sparsity['restaurants']}
- Observed ratings: {sparsity['observed']}
- Possible ratings: {sparsity['total_cells']}
- Missing ratings: {sparsity['missing_cells']}
- Matrix density: {sparsity['density']:.6%}
- Matrix sparsity: {sparsity['sparsity']:.6%}

The rating-panel user IDs are independent of
the customer IDs used for segmentation.

### Evaluation protocol

- Random 80/20 rating split, seed 42.
- Training ratings: {len(train)}
- Test ratings: {len(test)}
- Training-test rating overlap: zero.

The global mean, user means and item similarities
were fitted using training ratings only.

### Recommendation algorithm

Each user's observed ratings were mean-centred
using that user's training mean. Unrated entries
were then replaced by zero for item-item cosine
similarity.

For each target restaurant, only previously rated
restaurants with positive similarity were eligible.
The highest ten similarities were retained, with
ties broken by smaller restaurant ID.

Predictions equal the user's mean plus the
similarity-weighted centred ratings divided by
the sum of absolute neighbour similarities.

If no positive neighbour exists, the user's mean
is returned. An unseen user receives the global
training mean. An unseen restaurant receives the
known user's mean.

Predictions are not clipped to the rating scale.

### Test RMSE comparison

{markdown_table(metrics)}

- Global-mean RMSE: {baseline_rmse:.6f}
- Item-based RMSE: {item_rmse:.6f}
- Relative RMSE improvement: {improvement_pct:.2f}%

{interpretation}

### Final top-five restaurant recommendations

After test evaluation, a separate recommender was
fitted on all available ratings. Restaurants
already rated anywhere in interactions.csv were
excluded from each user's recommendation list.

Recommendations were ordered by predicted rating
rounded to six decimals, with ties broken by
smaller restaurant ID.

{markdown_table(recommendations)}

### Verification

- Weighted prediction formula: PASSED
- Mean-centring assertion: PASSED
- Similarity symmetry: PASSED
- Training-test separation: PASSED
- Positive-neighbour rule: PASSED
- Cold-start and no-neighbour fallbacks: PASSED
- Neighbour limit and tie-break: PASSED
- RMSE calculation: PASSED
- Previously rated item exclusion: PASSED
- Fifteen final recommendations: PASSED
- Assignment reference comparison: {reference_status}

### Limitations

The data are synthetic, and a random rating split
does not measure future recommendation performance
under changing customer preferences.

Sparse rating histories can produce unreliable
similarities or identical predictions. In
particular, cold-start users receive non-personalised
predictions based on the global mean.
"""

    report = REPORT_PATH.read_text(
        encoding="utf-8"
    )

    # Replace only Task 5 on reruns.

    base = report.split(
        "\n## Task 5",
        1
    )[0].rstrip()

    REPORT_PATH.write_text(
        base + "\n\n" + section.rstrip() + "\n",
        encoding="utf-8"
    )

    print("\nOUTPUT FILES")

    for path in [
        METRICS_PATH,
        PREDICTIONS_PATH,
        RECOMMENDATIONS_PATH,
        REPORT_PATH
    ]:

        print(path)

    print("\nReport generation: PASSED")


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    np.random.seed(SEED)

    print("=" * 65)

    print("ZOMATO CUSTOMER INTELLIGENCE")

    print("PART C — RESTAURANT RECOMMENDATION")

    print("=" * 65)

    ratings = load_interactions()

    sparsity = calculate_sparsity(ratings)

    verify_prediction_formula()

    train, test = split_ratings(ratings)

    model = ItemBasedRecommender(
        max_neighbours=MAX_NEIGHBOURS
    )

    model.fit(train)

    # Confirm that no test rating was stored.

    for user_id, restaurant_id in zip(
        test["user_id"],
        test["restaurant_id"]
    ):

        assert int(restaurant_id) not in (
            model.user_ratings.get(
                int(user_id), {}
            )
        )

    print("Training-only fit assertion: PASSED")

    (
        metrics,
        predictions,
        baseline_rmse,
        item_rmse,
        improvement_pct
    ) = evaluate_recommender(
        model,
        test
    )

    recommendations = (
        generate_final_recommendations(ratings)
    )

    reference_match = check_reference_results(
        recommendations
    )

    save_results(
        sparsity,
        train,
        test,
        metrics,
        predictions,
        recommendations,
        baseline_rmse,
        item_rmse,
        improvement_pct,
        reference_match
    )

    print("\n" + "=" * 65)

    print("FINAL RECOMMENDATION SUMMARY")

    print(
        f"Matrix sparsity: "
        f"{sparsity['sparsity']:.6%}"
    )

    print(
        f"Baseline RMSE: {baseline_rmse:.6f}"
    )

    print(
        f"Item-based RMSE: {item_rmse:.6f}"
    )

    print(
        f"RMSE improvement: "
        f"{improvement_pct:.2f}%"
    )

    print(
        "Recommendations generated:",
        len(recommendations)
    )

    if (
        item_rmse < baseline_rmse
        and 0.85 <= item_rmse <= 1.05
        and reference_match
    ):

        print("TASK 5 COMPLETED SUCCESSFULLY")

    else:

        print(
            "TASK 5 EXECUTED — "
            "REFERENCE REVIEW REQUIRED"
        )

    print("=" * 65)


if __name__ == "__main__":

    main()
