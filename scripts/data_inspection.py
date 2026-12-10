
import pandas as pd
import json
from pathlib import Path

DATA_DIR = Path("data")


def inspect_csv(file_path):

    df = pd.read_csv(
        file_path,
        keep_default_na=False,
        na_values=[""]
    )

    print("\n" + "=" * 60)
    print("Dataset:", file_path.name)
    print("=" * 60)

    print("\nDataset Shape:")
    print(df.shape)

    print("\nColumn Names:")
    print(df.columns.tolist())

    print("\nFirst 5 Records:")
    print(df.head())

    print("\nData Types:")
    print(df.dtypes)

    print("\nMissing Values:")
    print(df.isna().sum())

    print("\nDuplicate Records:")
    print(df.duplicated().sum())


def inspect_json(file_path):

    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    print("\n" + "=" * 60)
    print("Dataset:", file_path.name)
    print("=" * 60)

    print("Total Records:", len(data))

    print("\nFirst Record:")
    print(data[0])


def main():

    for file_path in sorted(DATA_DIR.glob("*.csv")):
        inspect_csv(file_path)

    for file_path in sorted(DATA_DIR.glob("*.json")):
        inspect_json(file_path)

    print("\nData inspection completed successfully!")


if __name__ == "__main__":
    main()
