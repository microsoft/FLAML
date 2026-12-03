from test.automl.test_generic_task import _make_automl, _make_state
from test.spark.test_dtype_contracts import dtype_spark as dtype_spark
from unittest.mock import patch

import pandas as pd
import pytest

from flaml.automl.task.generic_task import GenericTask

pytestmark = pytest.mark.spark


@pytest.fixture
def spark_targets(dtype_spark):
    original = dtype_spark.conf.get("spark.sql.ansi.enabled")
    dtype_spark.conf.set("spark.sql.ansi.enabled", "false")
    try:
        frame = dtype_spark.sql("SELECT id AS feature, id AS target FROM range(2)").pandas_api()
        yield frame[["feature"]], frame["target"]
    finally:
        dtype_spark.conf.set("spark.sql.ansi.enabled", original)


@pytest.mark.parametrize("target_arg", ["y_train", "y_val"])
@pytest.mark.parametrize("target_format", ["numpy", "series", "dataframe"])
def test_spark_features_reject_local_targets_before_caching(spark_targets, target_arg, target_format):
    X, spark_y = spark_targets
    y = pd.Series([0, 1], name="target")
    local_y = y.to_numpy() if target_format == "numpy" else y.to_frame() if target_format == "dataframe" else y
    y_train = local_y if target_arg == "y_train" else spark_y
    y_val = local_y if target_arg == "y_val" else spark_y

    with patch.object(type(X.spark), "cache") as cache:
        with pytest.raises(ValueError, match=rf"{target_arg} must be a pyspark.pandas Series"):
            GenericTask("regression").validate_data(
                _make_automl(), _make_state(), X, y_train, None, None, X_val=X, y_val=y_val
            )
        cache.assert_not_called()


def test_matching_spark_features_and_targets_remain_supported(spark_targets):
    X, y = spark_targets
    automl = _make_automl()
    state = _make_state()
    try:
        GenericTask("regression").validate_data(automl, state, X, y, None, None, X_val=X, y_val=y)
        assert automl._X_train_all.to_pandas()["feature"].tolist() == [0, 1]
        assert automl._y_train_all.to_pandas().tolist() == [0, 1]
        assert state.y_val.to_pandas().tolist() == [0, 1]
    finally:
        if automl._X_train_all is not None:
            automl._X_train_all.spark.unpersist()
        if automl._y_train_all is not None:
            automl._y_train_all.to_frame().spark.frame().unpersist()
