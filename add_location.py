import pandas as pd
import numpy as np

INPUT_FILE = "data/iris.csv"
OUTPUT_FILE = "data/iris_location.csv"

RANDOM_STATE = 42

np.random.seed(RANDOM_STATE)

# Load clean IRIS dataset
df = pd.read_csv(INPUT_FILE)

print("=" * 60)
print("ADDING SENSITIVE LOCATION ATTRIBUTE")
print("=" * 60)

print("\nOriginal dataset shape:")
print(df.shape)

print("\nOriginal columns:")
print(df.columns.tolist())

# Randomly assign location 0 or 1
df["location"] = np.random.randint(
    0,
    2,
    size=len(df)
)

# Save new dataset
df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nLocation attribute added successfully.")

print("\nLocation distribution:")
print(
    df["location"]
    .value_counts()
    .sort_index()
)

print("\nFinal columns:")
print(df.columns.tolist())

print("\nFirst five rows:")
print(df.head())

print("\nSaved to:")
print(OUTPUT_FILE)