
import pandas as pd

df = pd.read_csv(
    "data/orders.csv",
    keep_default_na=False,
    na_values=[""]
)

print("Dataset shape:")
print(df.shape)

print("\nDataset information:")
df.info()

print("\nStatistical summary:")
print(df.describe())

print("\nMissing values:")
print(df.isna().sum())

print("\nDuplicate records:")
print(df.duplicated().sum())

print("\nUnique order IDs:")
print(df["order_id"].nunique())

print("\nUnique cities:")
print(df["city"].unique())

print("\nWeather distribution:")
print(df["weather"].value_counts(dropna=False))

print("\nCancellation distribution:")
print(df["cancelled"].value_counts())

print("\nCancellation percentage:")
print(df["cancelled"].value_counts(normalize=True) * 100)

print("\nOrders with zero items:")
print((df["items"] == 0).sum())

print("\nOrders with negative distance:")
print((df["distance_km"] < 0).sum())
