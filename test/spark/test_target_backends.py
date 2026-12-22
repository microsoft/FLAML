from contextlib import ExitStack
from importlib import import_module
from unittest.mock import patch
from uuid import uuid4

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
    keys = ("spark.sql.ansi.enabled", "pandas_on_Spark.compute.default_index_type")
    original = {key: dtype_spark.conf.get(key, None) for key in keys}
    dtype_spark.conf.set("spark.sql.ansi.enabled", "false")
    try:
        with ps.option_context("compute.default_index_type", "distributed-sequence"):
            start = uuid4().int % (2**40)
            frame = to_pandas_on_spark(
                dtype_spark.sql(
                    f"SELECT id - {start} AS feature, id - {start} AS target FROM range({start}, {start + 2})"
                )
            )
            yield frame[["feature"]], frame["target"]
    finally:
        for key, value in original.items():
            if value is None:
                dtype_spark.conf.unset(key)
            else:
                dtype_spark.conf.set(key, value)


@pytest.fixture
def cached_spark_frames(spark_targets):
    X, _ = spark_targets
    frames = []
    owned_frames = []
    original_cache = type(X.spark).cache
    with ExitStack() as cleanup:

        def cache_and_track(accessor):
            level = accessor._psdf._internal.resolved_copy.spark_frame.storageLevel
            already_cached = level.useMemory or level.useDisk or level.useOffHeap
            frame = original_cache(accessor)
            frames.append(frame)
            if not already_cached:
                owned_frames.append(frame)
                cleanup.callback(frame.spark.unpersist)
            return frame

        with patch.object(type(X.spark), "cache", cache_and_track):
            yield frames

    for frame in owned_frames:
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
    level = cached_spark_frames[0].spark.storage_level
    assert not (level.useMemory or level.useDisk or level.useOffHeap)


def test_both_cache_handles_are_released_after_holdout_error(spark_targets, cached_spark_frames):
    X, y = spark_targets
    with pytest.raises(AssertionError, match="# rows in X_val"):
        GenericTask("regression").validate_data(
            _make_automl(),
            _make_state(),
            X,
            y,
            None,
            None,
            X_val=pd.DataFrame({"feature": [1]}),
            y_val=pd.Series([0, 1]),
        )
    assert len(cached_spark_frames) == 2
    for frame in cached_spark_frames:
        level = frame.spark.storage_level
        assert not (level.useMemory or level.useDisk or level.useOffHeap)


def test_dataframe_cache_is_released_after_invalid_binary_target(spark_targets, cached_spark_frames):
    X, y = spark_targets
    frame = X.assign(target=1)
    with pytest.raises(ValueError, match="exactly 2"):
        GenericTask("binary").validate_data(_make_automl(), _make_state(), None, None, frame, "target")
    assert len(cached_spark_frames) == 1
    level = cached_spark_frames[0].spark.storage_level
    assert not (level.useMemory or level.useDisk or level.useOffHeap)


def test_validation_failure_preserves_caller_cache(spark_targets, cached_spark_frames):
    X, y = spark_targets
    borrowed = X.spark.cache()
    with patch.object(y, "to_frame", side_effect=RuntimeError("target conversion failed")):
        with pytest.raises(RuntimeError, match="target conversion failed"):
            GenericTask("regression").validate_data(_make_automl(), _make_state(), borrowed, y, None, None)
    level = borrowed.spark.storage_level
    assert level.useMemory or level.useDisk or level.useOffHeap


@pytest.mark.parametrize("borrowed_kind", ["feature_alias", "target_alias", "parent"])
def test_failure_preserves_equivalent_caller_plans(spark_targets, cached_spark_frames, borrowed_kind):
    X, y = spark_targets
    frame = X.assign(target=y)
    if borrowed_kind == "parent":
        caller = frame.spark.cache()
        features, target = caller[["feature"]], caller["target"]
    elif borrowed_kind == "target_alias":
        caller = frame["target"].to_frame().spark.cache()
        features, target = frame[["feature"]], frame["target"]
    else:
        caller = frame[["feature"]].spark.cache()
        features, target = frame[["feature"]], frame["target"]
    with pytest.raises(AssertionError, match="# rows in X_val"):
        GenericTask("regression").validate_data(
            _make_automl(),
            _make_state(),
            features,
            target,
            None,
            None,
            X_val=pd.DataFrame({"feature": [1]}),
            y_val=pd.Series([0, 1]),
        )
    level = caller.spark.storage_level
    assert level.useMemory or level.useDisk or level.useOffHeap
    for owned in cached_spark_frames[1:]:
        if not owned._cached.sameSemantics(caller._cached):
            level = owned.spark.storage_level
            assert not (level.useMemory or level.useDisk or level.useOffHeap)


def test_fit_retries_release_validation_caches(spark_targets, cached_spark_frames):
    from flaml import AutoML

    X, y = spark_targets
    model = AutoML()
    for _ in range(2):
        with pytest.raises(AssertionError, match="eval_method"):
            model.fit(
                X,
                y,
                X_val=X,
                y_val=y,
                task="regression",
                eval_method="invalid",
                estimator_list=["rf_spark"],
                max_iter=1,
                mlflow_logging=False,
                verbose=0,
            )
        for frame in cached_spark_frames:
            level = frame.spark.storage_level
            assert not (level.useMemory or level.useDisk or level.useOffHeap)
    assert len(cached_spark_frames) == 4


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("fail_setup", [False, True])
def test_fixture_restores_setting_presence(dtype_spark, explicit, fail_setup):
    import sys

    keys = ("spark.sql.ansi.enabled", "pandas_on_Spark.compute.default_index_type")
    original = {key: dtype_spark.conf.get(key, None) for key in keys}
    try:
        for key in keys:
            dtype_spark.conf.unset(key)
        if explicit:
            dtype_spark.conf.set(keys[0], "true")
            ps.set_option("compute.default_index_type", "sequence")
        expected = {key: dtype_spark.conf.get(key, None) for key in keys}
        fixture = getattr(spark_targets, "_fixture_function", None) or spark_targets.__wrapped__
        generator = fixture(dtype_spark)
        try:
            if fail_setup:
                with patch.object(
                    sys.modules[__name__], "to_pandas_on_spark", side_effect=RuntimeError("fixture conversion failed")
                ):
                    with pytest.raises(RuntimeError, match="fixture conversion failed"):
                        next(generator)
            else:
                next(generator)
        finally:
            generator.close()
        assert {key: dtype_spark.conf.get(key, None) for key in keys} == expected
    finally:
        for key, value in original.items():
            if value is None:
                dtype_spark.conf.unset(key)
            else:
                dtype_spark.conf.set(key, value)


def test_successful_fit_releases_its_caches(dtype_spark, cached_spark_frames):
    from pyspark.ml.feature import VectorAssembler

    from flaml import AutoML

    rows = dtype_spark.sql("SELECT id AS feature, CAST(id * 2 AS DOUBLE) AS target FROM range(40)")
    rows = VectorAssembler(inputCols=["feature"], outputCol="features").transform(rows)
    frame = to_pandas_on_spark(rows.select("features", "target"))
    model = AutoML()
    model.fit(
        frame[["features"]],
        frame["target"],
        task="regression",
        estimator_list=["rf_spark"],
        max_iter=1,
        n_jobs=1,
        mlflow_logging=False,
        verbose=0,
        starting_points={"rf_spark": {"numTrees": 2, "maxDepth": 2, "seed": 42}},
    )
    assert model.model is not None
    assert len(cached_spark_frames) == 2
    for cached in cached_spark_frames:
        level = cached.spark.storage_level
        assert not (level.useMemory or level.useDisk or level.useOffHeap)


def test_cleanup_failure_preserves_validation_error(spark_targets, cached_spark_frames):
    X, y = spark_targets
    sql_type = type(X._internal.spark_frame)
    original = sql_type.unpersist
    calls = []

    def fail_once(frame, *args, **kwargs):
        calls.append(frame)
        if len(calls) == 1:
            raise RuntimeError("injected unpersist failure")
        return original(frame, *args, **kwargs)

    with patch.object(sql_type, "unpersist", fail_once):
        with pytest.raises(AssertionError, match="# rows in X_val"):
            GenericTask("regression").validate_data(
                _make_automl(),
                _make_state(),
                X,
                y,
                None,
                None,
                X_val=pd.DataFrame({"feature": [1]}),
                y_val=pd.Series([0, 1]),
            )
    assert len(calls) == 2
    level = cached_spark_frames[0].spark.storage_level
    assert not (level.useMemory or level.useDisk or level.useOffHeap)


def test_log_retraining_releases_its_caches(dtype_spark, cached_spark_frames, tmp_path):
    from pyspark.ml.feature import VectorAssembler

    from flaml import AutoML
    from flaml.automl.training_log import training_log_writer

    rows = dtype_spark.sql("SELECT id AS feature, CAST(id * 2 AS DOUBLE) AS target FROM range(40)")
    rows = VectorAssembler(inputCols=["feature"], outputCol="features").transform(rows)
    frame = to_pandas_on_spark(rows.select("features", "target"))
    log = str(tmp_path / "spark-training.log")
    with training_log_writer(log) as writer:
        writer.append(
            0,
            0.1,
            0.1,
            0.1,
            0.1,
            {"numTrees": 2, "maxDepth": 2, "seed": 42, "featureSubsetStrategy": "all"},
            "rf_spark",
            40,
        )
    model = AutoML(n_jobs=1, mlflow_logging=False, verbose=0)
    model.retrain_from_log(
        log, X_train=frame[["features"]], y_train=frame["target"], task="regression", train_full=True, record_id=0
    )
    assert model.model is not None
    assert len(cached_spark_frames) == 2
    for cached in cached_spark_frames:
        level = cached.spark.storage_level
        assert not (level.useMemory or level.useDisk or level.useOffHeap)
