import pandas as pd

DATA_PATH = "data/iris.csv"

df = pd.read_csv(DATA_PATH)

print(f"Original rows: {len(df)}")

# Simulate new incoming data by duplicating 10 random samples
new_rows = df.sample(n=10, random_state=100)

df = pd.concat([df, new_rows], ignore_index=True)

df.to_csv(DATA_PATH, index=False)

print(f"Updated rows: {len(df)}")
