import pandas as pd

DATA_PATH = "data/iris.csv"

EXPECTED_COLUMNS = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
    "species",
]


def test_schema():
    df = pd.read_csv(DATA_PATH)
    assert list(df.columns) == EXPECTED_COLUMNS


def test_missing_values():
    df = pd.read_csv(DATA_PATH)
    assert df.isnull().sum().sum() == 0


def test_feature_types():
    df = pd.read_csv(DATA_PATH)

    numeric_columns = EXPECTED_COLUMNS[:-1]

    for col in numeric_columns:
        assert pd.api.types.is_numeric_dtype(df[col])


def test_value_ranges():
    df = pd.read_csv(DATA_PATH)

    assert df["sepal_length"].between(4.0, 8.5).all()
    assert df["sepal_width"].between(2.0, 5.0).all()
    assert df["petal_length"].between(1.0, 7.5).all()
    assert df["petal_width"].between(0.0, 3.0).all()