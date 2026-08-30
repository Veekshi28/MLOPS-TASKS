import json
import os
import pandas as pd
from sklearn.model_selection import train_test_split

INPUT_FILE = "data/iris.csv"

TRAIN_V1 = "data/week10_train_v1.jsonl"
TRAIN_V2 = "data/week10_train_v2.jsonl"

TEST_V1 = "data/week10_test_v1.jsonl"
TEST_V2 = "data/week10_test_v2.jsonl"


def raw_input(row):
    return (
        f"sepal_length: {row['sepal_length']}, "
        f"sepal_width: {row['sepal_width']}, "
        f"petal_length: {row['petal_length']}, "
        f"petal_width: {row['petal_width']}"
    )


def natural_input(row):
    return (
        f"A flower specimen has a sepal length of {row['sepal_length']} cm, "
        f"sepal width of {row['sepal_width']} cm, "
        f"petal length of {row['petal_length']} cm, "
        f"and petal width of {row['petal_width']} cm. "
        f"Identify the iris species."
    )


def v1_record(row):
    return {
        "input_text": raw_input(row),
        "output_text": row["species"]
    }


def v2_record(row):
    return {
        "input_text": natural_input(row),
        "output_text": f"This is Iris {row['species']}."
    }


def write_jsonl(records, path):
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")


def main():

    print("=" * 70)
    print("WEEK 10 - LLMOPS DATA PREPARATION")
    print("=" * 70)

    df = pd.read_csv(INPUT_FILE)

    print("\nDataset shape:")
    print(df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nClass distribution:")
    print(df["species"].value_counts())

    train_df, test_df = train_test_split(
        df,
        test_size=0.20,
        random_state=42,
        stratify=df["species"]
    )

    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    print("\nTraining samples:", len(train_df))
    print("Test samples:", len(test_df))

    train_v1 = [v1_record(row) for _, row in train_df.iterrows()]
    train_v2 = [v2_record(row) for _, row in train_df.iterrows()]

    test_v1 = [v1_record(row) for _, row in test_df.iterrows()]
    test_v2 = [v2_record(row) for _, row in test_df.iterrows()]

    write_jsonl(train_v1, TRAIN_V1)
    write_jsonl(train_v2, TRAIN_V2)

    write_jsonl(test_v1, TEST_V1)
    write_jsonl(test_v2, TEST_V2)

    print("\nGenerated files:")

    for path in [
        TRAIN_V1,
        TRAIN_V2,
        TEST_V1,
        TEST_V2
    ]:
        print(f" - {path}")

    print("\nFirst v1 example:")
    print(json.dumps(train_v1[0], indent=2))

    print("\nFirst v2 example:")
    print(json.dumps(train_v2[0], indent=2))

    print("\nData preparation completed.")


if __name__ == "__main__":
    main()
