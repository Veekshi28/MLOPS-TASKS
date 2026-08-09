import os
import random
import numpy as np
import pandas as pd

random.seed(42)
np.random.seed(42)

INPUT_FILE = "data/iris.csv"

OUTPUTS = {
    5: "data/iris_5.csv",
    10: "data/iris_10.csv",
    50: "data/iris_50.csv"
}

df = pd.read_csv(INPUT_FILE)

labels = df["species"].unique()

feature_ranges = {
    col: (df[col].min(), df[col].max())
    for col in df.columns[:-1]
}

for poison in OUTPUTS:

    poisoned = df.copy()

    n = int(len(df) * poison / 100)

    idx = np.random.choice(df.index, n, replace=False)

    for i in idx:

        for col in df.columns[:-1]:

            low, high = feature_ranges[col]

            poisoned.loc[i, col] = np.random.uniform(low, high)

        poisoned.loc[i, "species"] = np.random.choice(labels)

    poisoned.to_csv(OUTPUTS[poison], index=False)

    print(f"{poison}% poisoned dataset saved -> {OUTPUTS[poison]}")

print("Done.")