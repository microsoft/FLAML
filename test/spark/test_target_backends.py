from contextlib import ExitStack
from importlib import import_module
from unittest.mock import patch

import pandas as pd
import pytest

try:
    ps = import_module("pyspark.pandas")
except ImportError:
    pytest.skip("pyspark.pandas is not available", allow_module_level=True)

from test.automl.test_generic_task import _make_automl, _make_state  # noqa: E402
from test.spark.test_dtype_contracts import dtype_spark as dtype_spark  # noqa: E402

from flaml.automl.spark.utils import to_pandas_on_spark  # noqa: E402
from flaml.automl.task.generic_task import GenericTask  # noqa: E402

pytestmark = pytest.mark.spark


@pytest.fixture
def spark_targets(dtype_spark):
    original = dtype_spark.conf.get("spark.sql.ansi.enabled")
    dtype_spark.conf.set("spark.sql.ansi.enabled", "false")
    try:
        with ps.option_context("compute.default_index_type", "distributed-sequence"):
            frame = to_pandas_on_spark(dtype_spark.sql("SELECT id AS feature, id AS target FROM range(2)"))
            yield frame[["feature"]], frame["target"]
    finally:
        dtype_spark.conf.set("spark.sql.ansi.enabled", original)


@pytest.fixture
def cached_spark_frames(spark_targets):
    X, _ = spark_targets
    frames = []
    original_cache = type(X.spark).cache
    with ExitStack() as cleanup:

        def cache_and_track(accessor):
            frame = original_cache(accessor)
            frames.append(frame)
            cleanup.callback(frame.spark.unpersist)
            return frame

        with patch.object(type(X.spark), "cache", cache_and_track):
            yield frames

    for frame in frames:
        level = frame.spark.storage_level
        assert not (level.useMemory or level.useDisk or level.useOffHeap)


@pytest.mark.parametrize("target_arg", ["y_train", "y_val"])
@pytest.mark.parametrize("target_format", ["numpy", "series", "dataframe", "spark_dataframe"])
def test_spark_features_reject_non_series_targets_before_caching(spark_targets, target_arg, target_format):
    X, spark_y = spark_targets
    y = pd.Series([0, 1], name="target")
    local_y = y.to_numpy() if target_format == "numpy" else y.to_frame() if target_format == "dataframe" else y
    if target_format == "spark_dataframe":
        local_y = spark_y.to_frame()
    y_train = local_y if target_arg == "y_train" else spark_y
    y_val = local_y if target_arg == "y_val" else spark_y

    with patch.object(type(X.spark), "cache") as cache:
        with pytest.raises(ValueError, match=rf"{target_arg} must be a pyspark.pandas Series"):
            GenericTask("regression").validate_data(
                _make_automl(), _make_state(), X, y_train, None, None, X_val=X, y_val=y_val
            )
        cache.assert_not_called()


def test_matching_spark_features_and_targets_remain_supported(spark_targets, cached_spark_frames):
    X, y = spark_targets
    automl = _make_automl()
    state = _make_state()
    GenericTask("regression").validate_data(automl, state, X, y, None, None, X_val=X, y_val=y)
    assert automl._X_train_all.to_pandas()["feature"].tolist() == [0, 1]
    assert automl._y_train_all.to_pandas().tolist() == [0, 1]
    assert state.y_val.to_pandas().tolist() == [0, 1]
    assert len(cached_spark_frames) == 2


def test_cache_handles_are_released_after_validation_error(spark_targets, cached_spark_frames):
    X, y = spark_targets
    with patch.object(y, "to_frame", side_effect=RuntimeError("target conversion failed")):
        with pytest.raises(RuntimeError, match="target conversion failed"):
            GenericTask("regression").validate_data(_make_automl(), _make_state(), X, y, None, None)
    assert len(cached_spark_frames) == 1
