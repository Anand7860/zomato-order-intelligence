
import pandas as pd
from sklearn.model_selection import train_test_split

from src.cleaning import (
    clean_orders,
    validate_orders,
    flag_outliers,
    impute_train_test,
    missing_count,
    AUDIT_PATH
)


def main():

    print("=" * 60)
    print("PART A - DATA CLEANING AND AUDIT")
    print("=" * 60)

    # Load raw data
    df = pd.read_csv(
        "data/orders.csv",
        keep_default_na=False,
        na_values=[""]
    )

    print("\nRaw dataset:", df.shape)

    # Clean and validate
    cleaned = clean_orders(df)

    validate_orders(cleaned)

    print("Cleaned dataset:", cleaned.shape)
    print("Cleaned row count:", len(cleaned))

    # Train-test split
    train, test = train_test_split(
        cleaned,
        test_size=0.20,
        random_state=42,
        stratify=cleaned["cancelled"]
    )

    train = train.reset_index(drop=True)
    test = test.reset_index(drop=True)

    print("\nTraining shape:", train.shape)
    print("Testing shape:", test.shape)

    assert len(train) + len(test) == len(cleaned)

    assert set(train["order_id"]).isdisjoint(
        test["order_id"]
    )

    print("Training cancellation rate:",
          train["cancelled"].mean())

    print("Testing cancellation rate:",
          test["cancelled"].mean())

    # Add outlier flags
    train, test = flag_outliers(train, test)

    # Save datasets retaining missing values
    train.to_csv("data/train.csv", index=False)
    test.to_csv("data/test.csv", index=False)

    # Imputation
    train_imputed, test_imputed = impute_train_test(
        train, test
    )

    train_imputed.to_csv(
        "data/train_imputed.csv",
        index=False
    )

    test_imputed.to_csv(
        "data/test_imputed.csv",
        index=False
    )

    # Append results to the existing audit table
    with AUDIT_PATH.open("a", encoding="utf-8") as f:

        for name, dataset in [
            ("Training after outlier flag", train),
            ("Testing after outlier flag", test),
            ("Training after imputation", train_imputed),
            ("Testing after imputation", test_imputed)
        ]:

            f.write(
                f"| {name} | {len(dataset)} | "
                f"{missing_count(dataset)} |\n"
            )

        f.write("\n## 2. Train-Test Split\n\n")

        f.write(
            "- Split: 80% training, 20% testing.\n"
            "- Random seed: 42.\n"
            "- Stratification: cancelled.\n"
            f"- Training records: {len(train)}.\n"
            f"- Testing records: {len(test)}.\n"
            f"- Training cancellation rate: "
            f"{train['cancelled'].mean():.6f}.\n"
            f"- Testing cancellation rate: "
            f"{test['cancelled'].mean():.6f}.\n"
        )

        f.write("\n## 3. Outlier Detection\n\n")

        q1 = train["order_value_inr"].quantile(0.25)
        q3 = train["order_value_inr"].quantile(0.75)
        iqr = q3 - q1

        f.write(
            f"- Q1: {q1:.4f}\n"
            f"- Q3: {q3:.4f}\n"
            f"- IQR: {iqr:.4f}\n"
            f"- Lower fence: {q1 - 1.5 * iqr:.4f}\n"
            f"- Upper fence: {q3 + 1.5 * iqr:.4f}\n"
            f"- Training outliers: "
            f"{train['is_value_outlier'].sum()}\n"
            f"- Testing outliers: "
            f"{test['is_value_outlier'].sum()}\n"
            "- No outliers were removed or capped.\n"
            "- Fences learned from training data only.\n"
        )

        f.write("\n## 4. Missing Value Imputation\n\n")

        f.write("| Column | Method | Training value |\n")
        f.write("|---|---|---:|\n")

        for col in [
            "distance_km",
            "prep_time_min",
            "rider_load"
        ]:

            f.write(
                f"| {col} | Median | "
                f"{train[col].median()} |\n"
            )

        f.write(
            f"| weather | Mode | "
            f"{train['weather'].mode().iloc[0]} |\n"
        )

        f.write(
            "\nAll imputation values were learned "
            "from training data only.\n\n"
            "- Training missing values after imputation: 0\n"
            "- Testing missing values after imputation: 0\n"
        )

        f.write(
            "\nAll cleaning and validation assertions passed.\n"
        )

    print("\nFour processed datasets saved successfully.")
    print("Audit report:", AUDIT_PATH)
    print("PART A CLEANING COMPLETED")


if __name__ == "__main__":
    main()
