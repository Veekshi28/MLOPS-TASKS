from datetime import timedelta

from feast import Entity, FeatureView, Field, FileSource
from feast.types import Float32

# ENTITY
# Every row in the dataset belongs to one iris sample.
# iris_id uniquely identifies that sample.

iris = Entity(
    name="iris",
    join_keys=["iris_id"],
)

# DATA SOURCE
# Feast will read features from this CSV file.

iris_source = FileSource(
    name="iris_source",
    path="data/iris_data_adapted_for_feast.parquet",
    timestamp_field="event_timestamp",
    created_timestamp_column="created_timestamp",
)

# FEATURE VIEW
# These are the features used by the ML model.

iris_features = FeatureView(
    name="iris_features",
    entities=[iris],
    ttl=timedelta(days=365),

    schema=[
        Field(name="sepal_length", dtype=Float32),
        Field(name="sepal_width", dtype=Float32),
        Field(name="petal_length", dtype=Float32),
        Field(name="petal_width", dtype=Float32),
    ],

    online=True,
    source=iris_source,

    tags={
        "project": "iris",
        "team": "mlops"
    },
)