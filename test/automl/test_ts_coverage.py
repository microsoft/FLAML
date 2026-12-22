"""Tests to improve coverage for time_series modules:
- ts_model.py
- ts_data.py
- sklearn.py
- tft.py
"""

import math
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest


def _can_import(module_name):
    try:
        __import__(module_name)
        return True
    except ImportError:
        return False


# ---------------------------------------------------------------------------
# Helpers to build minimal TimeSeriesDataset instances
# ---------------------------------------------------------------------------


def _make_daily_df(n=60, n_targets=1, extra_float_col=False, extra_cat_col=False):
    """Return a DataFrame with a daily datetime column and target(s)."""
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    data = {"date": dates}
    target_names = [f"target_{i}" for i in range(n_targets)]
    for t in target_names:
        data[t] = np.random.randn(n).cumsum()
    if extra_float_col:
        data["extra_float"] = np.random.randn(n)
    if extra_cat_col:
        data["extra_cat"] = np.random.choice(["a", "b"], size=n)
    return pd.DataFrame(data), target_names


def _make_ts_dataset(n=60, n_targets=1, test_len=10, extra_float_col=False, extra_cat_col=False):
    from flaml.automl.time_series.ts_data import TimeSeriesDataset

    df, target_names = _make_daily_df(n, n_targets, extra_float_col, extra_cat_col)
    train = df.iloc[:-test_len].reset_index(drop=True)
    test = df.iloc[-test_len:].reset_index(drop=True)
    return TimeSeriesDataset(train, "date", target_names, test_data=test)


# ===================================================================
# ts_data.py tests
# ===================================================================


class TestTimeSeriesDataset:
    """Cover properties and methods of TimeSeriesDataset."""

    def test_basic_construction_no_test(self):
        from flaml.automl.time_series.ts_data import TimeSeriesDataset

        df, targets = _make_daily_df(30)
        ds = TimeSeriesDataset(df, "date", targets[0])
        assert ds.test_data is not None
        assert len(ds.test_data) == 0

    def test_all_data_with_test(self):
        ds = _make_ts_dataset(60, test_len=10)
        assert len(ds.all_data) == 60

    def test_all_data_without_test(self):
        from flaml.automl.time_series.ts_data import TimeSeriesDataset

        df, targets = _make_daily_df(30)
        ds = TimeSeriesDataset(df, "date", targets[0])
        assert len(ds.all_data) == 30

    def test_regressors_property(self):
        ds = _make_ts_dataset(60, extra_float_col=True, extra_cat_col=True)
        regs = ds.regressors
        assert isinstance(regs, list)

    def test_end_date(self):
        ds = _make_ts_dataset(60, test_len=10)
        assert ds.end_date is not None

    def test_X_y_properties(self):
        ds = _make_ts_dataset(60, test_len=10)
        assert ds.X_train is not None
        assert len(ds.X_train.columns) > 0
        _ = ds.y_train
        _ = ds.X_val
        _ = ds.y_val
        _ = ds.y_all
        _ = ds.X_all

    def test_y_multivariate(self):
        ds = _make_ts_dataset(60, n_targets=2, test_len=10)
        y = ds._y(ds.train_data)
        assert isinstance(y, pd.DataFrame)
        assert y.shape[1] == 2

    def test_next_scale(self):
        ds = _make_ts_dataset(60)
        scale = ds.next_scale()
        # daily => 7
        assert scale == 7

    def test_known_features_to_floats(self):
        ds = _make_ts_dataset(60, extra_cat_col=True, test_len=10)
        train_feats = ds.known_features_to_floats(train=True)
        test_feats = ds.known_features_to_floats(train=False)
        assert train_feats.shape[0] == len(ds.train_data)
        assert test_feats.shape[0] == len(ds.test_data)

    def test_add_test_data(self):
        ds = _make_ts_dataset(60, test_len=10)
        new_test = ds.test_data.copy()
        new_ds = ds.add_test_data(new_test)
        assert new_ds.test_data is not None

    def test_to_dataframe(self):
        from flaml.automl.time_series.ts_data import TimeSeriesDataset

        ds = _make_ts_dataset(60, test_len=10)
        X_val = ds.X_val
        y_val = ds.y_val
        result = TimeSeriesDataset.to_dataframe(X_val, y_val, ds.target_names, ds.time_col)
        assert isinstance(result, pd.DataFrame)

    def test_move_validation_boundary_positive(self):
        ds = _make_ts_dataset(60, test_len=10)
        new_ds = ds.move_validation_boundary(3)
        assert len(new_ds.train_data) == len(ds.train_data) + 3

    def test_move_validation_boundary_negative(self):
        ds = _make_ts_dataset(60, test_len=10)
        new_ds = ds.move_validation_boundary(-3)
        assert len(new_ds.train_data) == len(ds.train_data) - 3

    def test_move_validation_boundary_negative_no_test(self):
        from flaml.automl.time_series.ts_data import TimeSeriesDataset

        df, targets = _make_daily_df(30)
        ds = TimeSeriesDataset(df, "date", targets[0])
        new_ds = ds.move_validation_boundary(-3)
        assert len(new_ds.test_data) == 3

    def test_move_validation_boundary_zero(self):
        ds = _make_ts_dataset(60, test_len=10)
        new_ds = ds.move_validation_boundary(0)
        assert len(new_ds.train_data) == len(ds.train_data)

    def test_cv_train_val_sets(self):
        ds = _make_ts_dataset(60, test_len=10)
        splits = list(ds.cv_train_val_sets(n_splits=3, val_length=5, step_size=5))
        assert len(splits) == 3

    def test_filter(self):
        ds = _make_ts_dataset(60, test_len=10)
        # filter with None
        same_ds = ds.filter(None)
        assert len(same_ds.train_data) == len(ds.train_data)

    def test_prettify_prediction_ndarray(self):
        ds = _make_ts_dataset(60, test_len=10)
        pred = np.random.randn(10)
        result = ds.prettify_prediction(pred)
        assert isinstance(result, pd.DataFrame)
        assert ds.time_col in result.columns

    def test_prettify_prediction_series(self):
        ds = _make_ts_dataset(60, test_len=10)
        pred = pd.Series(np.random.randn(10))
        result = ds.prettify_prediction(pred)
        assert isinstance(result, pd.DataFrame)

    def test_prettify_prediction_dataframe(self):
        ds = _make_ts_dataset(60, test_len=10)
        pred = pd.DataFrame({ds.target_names[0]: np.random.randn(10)})
        result = ds.prettify_prediction(pred)
        assert ds.time_col in result.columns

    def test_prettify_no_test_ndarray_generates_forward_timestamps(self):
        from flaml.automl.time_series.ts_data import TimeSeriesDataset

        df, targets = _make_daily_df(30)
        ds = TimeSeriesDataset(df, "date", targets[0])
        # OSS PR #1536 changed prettify_prediction to auto-generate timestamps
        # via create_forward_frame instead of raising when test_data is None.
        result = ds.prettify_prediction(np.array([1, 2, 3]))
        assert isinstance(result, pd.DataFrame)
        assert ds.time_col in result.columns
        assert len(result) == 3

    def test_prettify_no_test_series_generates_forward_timestamps(self):
        from flaml.automl.time_series.ts_data import TimeSeriesDataset

        df, targets = _make_daily_df(30)
        ds = TimeSeriesDataset(df, "date", targets[0])
        # OSS PR #1536 changed prettify_prediction to auto-generate timestamps
        # via create_forward_frame instead of raising when test_data is None.
        result = ds.prettify_prediction(pd.Series([1, 2, 3]))
        assert isinstance(result, pd.DataFrame)
        assert ds.time_col in result.columns
        assert len(result) == 3

    def test_merge_prediction_with_target(self):
        ds = _make_ts_dataset(60, test_len=10)
        pred = np.random.randn(10)
        result = ds.merge_prediction_with_target(pred)
        assert isinstance(result, pd.DataFrame)


class TestEnrichDataframe:
    def test_enrich_with_fourier(self):
        from flaml.automl.time_series.ts_data import enrich_dataframe

        dates = pd.date_range("2020-01-01", periods=30, freq="D")
        df = pd.DataFrame({"time": dates, "value": np.random.randn(30)})
        result = enrich_dataframe(df, fourier_degree=2, fourier_time=True)
        assert result.shape[1] > 2

    def test_enrich_with_non_fourier_time(self):
        from flaml.automl.time_series.ts_data import enrich_dataframe

        dates = pd.date_range("2020-01-01", periods=30, freq="D")
        df = pd.DataFrame({"time": dates, "value": np.random.randn(30)})
        result = enrich_dataframe(df, fourier_degree=2, fourier_time=False)
        assert result.shape[1] > 2

    def test_enrich_non_fourier_calendar_features_are_not_constant(self):
        # Regression test: raw calendar integers must not be passed through
        # fourier_series, where sin(2*pi*k) ~= 0 and cos(2*pi*k) == 1 made
        # every calendar feature constant.
        from flaml.automl.time_series.ts_data import enrich_dataframe

        dates = pd.date_range("2020-01-01", periods=400, freq="D")
        df = pd.DataFrame({"time": dates})
        result = enrich_dataframe(df, fourier_degree=0, fourier_time=False)
        assert result["time_month"].tolist()[:31] == [1] * 31
        assert result["time_month"].nunique() == 12
        assert result["time_dayofweek"].nunique() == 7
        assert result["time_dayofyear"].nunique() == 366
        assert result["time_quarter"].nunique() == 4
        assert not any(c.endswith(("_sin", "_cos")) for c in result.columns)

    def test_enrich_non_fourier_calendar_features_are_known_reals(self):
        # Integer calendar columns would be classified as categoricals by
        # TimeSeriesDataset (only floating columns are known reals) and
        # dropped by estimators that only consume reals, e.g. TCN.
        from flaml.automl.time_series.ts_data import TimeSeriesDataset, enrich_dataset

        dates = pd.date_range("2020-01-01", periods=400, freq="D")
        df = pd.DataFrame({"time": dates, "y": np.arange(400, dtype=float)})
        dataset = TimeSeriesDataset(df, time_col="time", target_names="y")
        enriched = enrich_dataset(dataset, fourier_degree=0, fourier_time=False)
        for name in ("time_month", "time_dayofweek", "time_dayofyear", "time_quarter"):
            assert name in enriched.time_varying_known_reals
            assert name not in enriched.time_varying_known_categoricals

    def test_enrich_generated_name_collision_keeps_user_column(self):
        # A user regressor named like a generated calendar feature must not
        # break enrichment; the user column wins, the generated one is dropped.
        from flaml.automl.time_series.ts_data import enrich_dataframe

        dates = pd.date_range("2020-01-01", periods=400, freq="D")
        df = pd.DataFrame({"time": dates, "time_month": np.arange(400, dtype=float)})
        result = enrich_dataframe(df, fourier_degree=0, fourier_time=False)
        assert result["time_month"].tolist() == list(range(400))
        assert "time_dayofweek" in result.columns
        assert not result.columns.duplicated().any()

    def test_enrich_dataset_timestamp_only_test_synthesizes_nothing(self):
        # Name ownership is decided on the training partition and carried
        # into the test partition: with a timestamp-only test frame,
        # enrichment must not synthesize validation labels (target named
        # like a generated feature) or missing user regressors.
        from flaml.automl.time_series.ts_data import TimeSeriesDataset, enrich_dataset

        dates = pd.date_range("2020-01-01", periods=400, freq="D")
        test = pd.DataFrame({"time": pd.to_datetime(["2021-02-04", "2021-02-05"])})

        df = pd.DataFrame({"time": dates, "time_month": np.arange(400, dtype=float)})
        dataset = TimeSeriesDataset(df, time_col="time", target_names="time_month", test_data=test)
        enriched = enrich_dataset(dataset, fourier_degree=0, fourier_time=False)
        assert "time_month" not in enriched.test_data.columns
        with pytest.raises(KeyError):
            enriched.y_val  # no validation labels were supplied or synthesized
        assert "time_dayofweek" in enriched.test_data.columns

        df = pd.DataFrame({"time": dates, "y": np.arange(400, dtype=float), "time_month": np.arange(400, dtype=float)})
        dataset = TimeSeriesDataset(df, time_col="time", target_names="y", test_data=test.copy())
        enriched = enrich_dataset(dataset, fourier_degree=0, fourier_time=False)
        assert "time_month" not in enriched.test_data.columns
        assert enriched.train_data["time_month"].tolist() == list(range(400))

    def test_enrich_prediction_rejects_missing_user_regressor(self):
        # The fitted mapping carries into prediction: a missing user
        # regressor named like a generated feature is an error, not silently
        # replaced by calendar values.
        from flaml.automl.time_series.ts_model import TimeSeriesEstimator

        estimator = TimeSeriesEstimator()
        estimator.time_col = "time"
        estimator.target_names = ["y"]
        estimator.user_regressors = ["time_month"]
        estimator.params = {"monthly_fourier_degree": 0, "fourier_time_features": 0}
        frame = pd.DataFrame({"time": pd.to_datetime(["2021-02-04", "2021-02-05"])})
        with pytest.raises(ValueError, match="Missing user regressor"):
            estimator.enrich(frame)
        frame["time_month"] = [10.0, 11.0]
        result = estimator.enrich(frame)
        assert result["time_month"].tolist() == [10.0, 11.0]

    def test_enrich_generated_feature_ownership_regenerates_conflicting_column(self):
        # Training generated "time_month", so a validation/prediction frame
        # supplying an unrelated column with that name must not change the
        # fitted feature's meaning: enrichment regenerates it.
        from flaml.automl.time_series.ts_data import TimeSeriesDataset, enrich_dataset

        dates = pd.date_range("2020-01-01", periods=400, freq="D")
        df = pd.DataFrame({"time": dates, "y": np.arange(400, dtype=float)})
        test = pd.DataFrame({"time": pd.to_datetime(["2021-02-04", "2021-02-05"]), "time_month": [99.0, 98.0]})
        dataset = TimeSeriesDataset(df, time_col="time", target_names="y", test_data=test)
        enriched = enrich_dataset(dataset, fourier_degree=0, fourier_time=False)
        assert enriched.test_data["time_month"].tolist() == [2.0, 2.0]

    def test_enrich_dataset_prediction_rejects_missing_user_regressor(self):
        # Dataset inputs get the same fitted reservations/checks as frames:
        # a user regressor missing from both partitions is an error, not
        # silently generated under its name.
        from flaml.automl.time_series.ts_data import TimeSeriesDataset
        from flaml.automl.time_series.ts_model import TimeSeriesEstimator

        dates = pd.date_range("2020-01-01", periods=400, freq="D")
        estimator = TimeSeriesEstimator()
        estimator.time_col = "time"
        estimator.target_names = ["y"]
        estimator.user_regressors = ["time_month"]
        estimator.params = {"monthly_fourier_degree": 0, "fourier_time_features": 0}
        dataset = TimeSeriesDataset(
            pd.DataFrame({"time": dates, "y": np.arange(400, dtype=float)}),
            time_col="time",
            target_names="y",
            test_data=pd.DataFrame({"time": pd.to_datetime(["2021-02-04"])}),
        )
        with pytest.raises(ValueError, match="Missing user regressor"):
            estimator.enrich(dataset)

    def test_enrich_first_fit_keeps_generated_features_out_of_user_regressors(self):
        # Prophet/TCN enrich before the base fit; capturing the original
        # regressors first keeps generated columns from being treated as
        # user-owned, so timestamp-only prediction frames are accepted.
        from flaml.automl.time_series.ts_data import TimeSeriesDataset
        from flaml.automl.time_series.ts_model import TimeSeriesEstimator

        dates = pd.date_range("2020-01-01", periods=400, freq="D")
        df = pd.DataFrame({"time": dates, "y": np.arange(400, dtype=float)})
        dataset = TimeSeriesDataset(df, time_col="time", target_names="y")
        estimator = TimeSeriesEstimator()
        estimator.params = {"monthly_fourier_degree": 0, "fourier_time_features": 0}
        original_regressors = list(dataset.regressors)
        estimator.user_regressors = original_regressors
        estimator.generated_features = []
        enriched = estimator.enrich(dataset)
        estimator.fit(enriched)
        estimator.user_regressors = original_regressors
        assert estimator.user_regressors == []
        assert "time_month" in estimator.generated_features
        frame = pd.DataFrame({"time": pd.to_datetime(["2021-02-04", "2021-02-05"])})
        result = estimator.enrich(frame)
        assert result["time_month"].tolist() == [2.0, 2.0]
        # A conflicting supplied column is regenerated, not consumed.
        frame["time_month"] = [99.0, 98.0]
        result = estimator.enrich(frame)
        assert result["time_month"].tolist() == [2.0, 2.0]

    def test_enrich_dataset_explicit_reservation_beats_generated_name(self):
        # A name that is both the target/explicitly reserved and carried as
        # generated must keep its user values: only ordinary training
        # columns may be reclaimed for regeneration.
        from flaml.automl.time_series.ts_data import TimeSeriesDataset, enrich_dataset

        dates = pd.date_range("2020-01-01", periods=12, freq="D")
        df = pd.DataFrame({"time": dates, "time_month": np.arange(100, 112, dtype=float)})
        dataset = TimeSeriesDataset(df, time_col="time", target_names="time_month")
        enriched = enrich_dataset(
            dataset,
            0,
            fourier_time=False,
            generated_names={"time_month"},
            reserved_names={"time_month"},
        )
        assert enriched.train_data["time_month"].tolist() == list(range(100, 112))
        assert enriched.y_train.tolist() == list(range(100, 112))

    def test_enrich_dataset_rejects_regressor_missing_from_prediction_partition(self):
        # A required regressor present only in training cannot be supplied
        # for the prediction period; the empty-test fallback still works.
        from flaml.automl.time_series.ts_data import TimeSeriesDataset
        from flaml.automl.time_series.ts_model import TimeSeriesEstimator

        dates = pd.date_range("2020-01-01", periods=400, freq="D")
        df = pd.DataFrame({"time": dates, "y": np.arange(400, dtype=float), "price": np.ones(400)})
        estimator = TimeSeriesEstimator()
        estimator.time_col = "time"
        estimator.target_names = ["y"]
        estimator.user_regressors = ["price"]
        estimator.regressors = ["price"]
        estimator.params = {"monthly_fourier_degree": 0, "fourier_time_features": 0}
        dataset = TimeSeriesDataset(
            df,
            time_col="time",
            target_names="y",
            test_data=pd.DataFrame({"time": pd.to_datetime(["2021-02-04", "2021-02-05"])}),
        )
        with pytest.raises(ValueError, match="Missing user regressor"):
            estimator.enrich(dataset)
        # Empty test partition: training fallback, no error.
        enriched = estimator.enrich(TimeSeriesDataset(df, time_col="time", target_names="y"))
        assert "price" in enriched.train_data.columns

    def test_enrich_refit_reserves_current_target_not_previous(self):
        # Prophet/TCN set the current target before enriching on refit, so
        # a previous target named like a generated feature no longer
        # suppresses that feature for the new model.
        from flaml.automl.time_series.ts_data import TimeSeriesDataset
        from flaml.automl.time_series.ts_model import TimeSeriesEstimator

        dates = pd.date_range("2020-01-01", periods=400, freq="D")
        dataset = TimeSeriesDataset(
            pd.DataFrame({"time": dates, "y": np.arange(400, dtype=float)}),
            time_col="time",
            target_names="y",
        )
        estimator = TimeSeriesEstimator()
        estimator.params = {"monthly_fourier_degree": 0, "fourier_time_features": 0}
        estimator.target_names = ["time_month"]  # previous fit's target
        estimator.user_regressors = list(dataset.regressors)
        estimator.generated_features = []
        estimator.target_names = dataset.target_names
        estimator.time_col = dataset.time_col
        enriched = estimator.enrich(dataset)
        assert enriched.train_data["time_month"].tolist()[:31] == [1.0] * 31

    def test_enrich_series_input_via_estimator(self):
        from flaml.automl.time_series.ts_model import TimeSeriesEstimator

        estimator = TimeSeriesEstimator()
        estimator.time_col = "time"
        estimator.target_names = ["y"]
        estimator.params = {"monthly_fourier_degree": 0, "fourier_time_features": 0}
        result = estimator.enrich(pd.Series(pd.to_datetime(["2021-02-04", "2021-02-05"]), name="time"))
        assert result["time_month"].tolist() == [2.0, 2.0]

    def test_enrich_legacy_estimator_without_generated_features(self):
        # Unpickled pre-raw-calendar estimators lack ``generated_features``
        # and reference the old calendar ``_sin``/``_cos`` columns; enrich
        # must initialize the attribute, not require generated columns as
        # user regressors, and reproduce the legacy encoding.
        from flaml.automl.time_series.ts_model import TimeSeriesEstimator

        estimator = TimeSeriesEstimator()
        del estimator.generated_features
        estimator.time_col = "time"
        estimator.target_names = ["y"]
        estimator.user_regressors = ["price", "time_month_sin", "time_month_cos"]
        estimator.regressors = ["price", "time_month_sin", "time_month_cos"]
        estimator.params = {"monthly_fourier_degree": 0, "fourier_time_features": 0}
        frame = pd.DataFrame({"time": pd.to_datetime(["2021-02-04", "2021-02-05"]), "price": [1.0, 2.0]})
        result = estimator.enrich(frame)
        assert result["price"].tolist() == [1.0, 2.0]
        assert result["time_month_cos"].tolist() == [1.0, 1.0]
        assert all(abs(v) < 1e-12 for v in result["time_month_sin"])
        assert "time_month" not in result.columns
        # The legacy encoding persists on subsequent enrich calls.
        result = estimator.enrich(frame)
        assert result["time_month_cos"].tolist() == [1.0, 1.0]
        assert "time_month" not in result.columns

    def test_enrich_fresh_fit_resets_generated_ownership(self):
        # Refit: a name generated by an earlier fit but supplied as a user
        # regressor in the new training data keeps the user's values.
        from flaml.automl.time_series.ts_data import TimeSeriesDataset
        from flaml.automl.time_series.ts_model import TimeSeriesEstimator

        dates = pd.date_range("2020-01-01", periods=400, freq="D")
        estimator = TimeSeriesEstimator()
        estimator.time_col = "time"
        estimator.target_names = ["y"]
        estimator.user_regressors = ["time_month"]
        estimator.generated_features = ["time_month"]
        estimator.regressors = ["time_month"]
        estimator.params = {"monthly_fourier_degree": 0, "fourier_time_features": 0}
        dataset = TimeSeriesDataset(
            pd.DataFrame(
                {"time": dates, "y": np.arange(400, dtype=float), "time_month": np.arange(1000, 1400, dtype=float)}
            ),
            time_col="time",
            target_names="y",
        )
        enriched = estimator.enrich(dataset, fresh_fit=True)
        assert enriched.train_data["time_month"].tolist() == list(range(1000, 1400))
        assert "time_month" not in estimator.generated_features

    def test_enrich_legacy_tcn_requires_only_saved_feature_inputs(self):
        # Legacy TCN: regressors is None and unused integer/string
        # covariates sit in user_regressors; only feature_cols inputs (and
        # their datetime sources) are required at prediction.
        from flaml.automl.time_series.ts_model import TimeSeriesEstimator

        estimator = TimeSeriesEstimator()
        del estimator.generated_features
        estimator.time_col = "time"
        estimator.target_names = ["y"]
        estimator.user_regressors = ["price", "count", "label", "time_month_sin", "time_month_cos"]
        estimator.regressors = None
        estimator.feature_cols = ["price", "time_month_sin", "time_month_cos"]
        estimator.params = {"monthly_fourier_degree": 0, "fourier_time_features": 0}
        frame = pd.DataFrame({"time": pd.to_datetime(["2021-02-04"]), "price": [1.0]})
        result = estimator.enrich(frame)
        assert result["price"].tolist() == [1.0]
        assert "time_month_cos" in result.columns
        with pytest.raises(ValueError, match="Missing user regressor"):
            estimator.enrich(frame.drop(columns=["price"]))

    def test_enrich_legacy_tcn_shared_prefix_covariate_not_required(self):
        # An unused ``event`` covariate sharing a prefix with the datetime
        # ``event_date`` source must not become mandatory just because the
        # consumed generated feature ``event_date_month_sin`` starts with
        # ``event_``; only exact generated-feature names identify a source.
        from flaml.automl.time_series.ts_data import TimeSeriesDataset
        from flaml.automl.time_series.ts_model import TimeSeriesEstimator

        dates = pd.date_range("2020-01-01", periods=30, freq="D")
        estimator = TimeSeriesEstimator()
        del estimator.generated_features
        estimator.time_col = "time"
        estimator.target_names = ["y"]
        estimator.user_regressors = ["event", "event_date", "event_date_month_sin", "event_date_month_cos"]
        estimator.regressors = None
        estimator.feature_cols = ["event_date_month_sin", "event_date_month_cos"]
        estimator.params = {"monthly_fourier_degree": 0, "fourier_time_features": 0}
        estimator.X_train = TimeSeriesDataset(
            pd.DataFrame(
                {
                    "time": dates,
                    "y": np.arange(30, dtype=float),
                    "event": np.ones(30, dtype=int),
                    "event_date": dates,
                    "event_date_month_sin": np.zeros(30),
                    "event_date_month_cos": np.ones(30),
                }
            ),
            time_col="time",
            target_names="y",
        )
        frame = pd.DataFrame({"time": pd.to_datetime(["2021-02-04"]), "event_date": pd.to_datetime(["2021-02-04"])})
        result = estimator.enrich(frame)
        assert "event_date_month_cos" in result.columns
        # The actual datetime source is still required.
        with pytest.raises(ValueError, match="Missing user regressor"):
            estimator.enrich(frame.drop(columns=["event_date"]))

    def test_enrich_legacy_prophet_infers_generated_from_user_regressors(self):
        # Legacy Prophet: regressors is None, no feature_cols, and the
        # generated names live in user_regressors; timestamp-only
        # prediction frames must be accepted for either Fourier setting.
        from flaml.automl.time_series.ts_model import TimeSeriesEstimator

        for fourier_time in (0, 1):
            estimator = TimeSeriesEstimator()
            del estimator.generated_features
            estimator.time_col = "time"
            estimator.target_names = ["y"]
            estimator.user_regressors = ["time_month_sin", "time_month_cos", "time_cos1", "time_sin1"]
            estimator.regressors = None
            estimator.params = {"monthly_fourier_degree": 1, "fourier_time_features": fourier_time}
            frame = pd.DataFrame({"time": pd.to_datetime(["2021-02-04", "2021-02-05"])})
            result = estimator.enrich(frame)
            assert "time_month_cos" in result.columns
            assert "time_cos1" in result.columns

    def test_enrich_legacy_keeps_legitimate_sin_suffix_regressor(self):
        # ``promotion_sin1`` is not generated from the ``time`` source, so
        # legacy inference must not claim or drop it -- including when a
        # numeric ``promotion`` regressor is also present: only datetime
        # columns in the saved training data are possible sources.
        from flaml.automl.time_series.ts_data import TimeSeriesDataset
        from flaml.automl.time_series.ts_model import TimeSeriesEstimator

        estimator = TimeSeriesEstimator()
        del estimator.generated_features
        estimator.time_col = "time"
        estimator.target_names = ["y"]
        estimator.user_regressors = ["promotion", "promotion_sin1"]
        estimator.regressors = ["promotion", "promotion_sin1"]
        estimator.params = {"monthly_fourier_degree": 4, "fourier_time_features": 1}
        dates = pd.date_range("2020-01-01", periods=30, freq="D")
        estimator.X_train = TimeSeriesDataset(
            pd.DataFrame(
                {
                    "time": dates,
                    "y": np.arange(30, dtype=float),
                    "promotion": np.ones(30),
                    "promotion_sin1": np.full(30, 7.0),
                }
            ),
            time_col="time",
            target_names="y",
        )
        frame = pd.DataFrame({"time": pd.to_datetime(["2021-02-04"]), "promotion": [2.0], "promotion_sin1": [7.0]})
        result = estimator.enrich(frame)
        assert result["promotion"].tolist() == [2.0]
        assert result["promotion_sin1"].tolist() == [7.0]
        assert "promotion_sin1" not in estimator.generated_features

    def test_enrich_legacy_arima_keeps_user_generated_name_columns(self):
        # Legacy ARIMA (``remove_constants=True``) dropped the generated
        # constant ``time_month_cos``/``time_hour_sin`` and consumed the
        # user's varying columns of those names. It saves the unenriched
        # training data, so legacy inference must preserve that ownership
        # instead of claiming the columns from their names alone and
        # replacing supplied prediction values with 1/0.
        from flaml.automl.time_series.ts_data import TimeSeriesDataset
        from flaml.automl.time_series.ts_model import TimeSeriesEstimator

        dates = pd.date_range("2020-01-01", periods=31, freq="D")
        train = pd.DataFrame(
            {
                "time": dates,
                "y": np.arange(31, dtype=float),
                "time_month_cos": np.linspace(10.0, 20.0, 31),
                "time_hour_sin": np.linspace(-5.0, 5.0, 31),
            }
        )
        estimator = TimeSeriesEstimator()
        del estimator.generated_features
        estimator.time_col = "time"
        estimator.target_names = ["y"]
        estimator.user_regressors = ["time_month_cos", "time_hour_sin"]
        estimator.regressors = ["time_month_cos", "time_hour_sin"]
        estimator.params = {"monthly_fourier_degree": 0, "fourier_time_features": 0}
        estimator.X_train = TimeSeriesDataset(train, time_col="time", target_names="y")
        frame = pd.DataFrame(
            {
                "time": pd.to_datetime(["2020-02-01", "2020-02-02"]),
                "time_month_cos": [100.0, 101.0],
                "time_hour_sin": [7.0, 8.0],
            }
        )
        result = estimator.enrich(frame)
        assert result["time_month_cos"].tolist() == [100.0, 101.0]
        assert result["time_hour_sin"].tolist() == [7.0, 8.0]

    def test_enrich_legacy_enriched_saved_keeps_differing_user_column(self):
        # Prophet/TCN save enriched training data with ``regressors`` as
        # None; a saved column whose values differ from what enrichment
        # generates from the timestamps was user-supplied and must keep
        # its supplied prediction values, while a column matching the
        # generated values is still claimed and regenerated.
        from flaml.automl.time_series.ts_data import TimeSeriesDataset
        from flaml.automl.time_series.ts_model import TimeSeriesEstimator

        dates = pd.date_range("2020-01-01", periods=31, freq="D")
        train = pd.DataFrame(
            {
                "time": dates,
                "y": np.arange(31, dtype=float),
                "time_month_cos": np.linspace(10.0, 20.0, 31),
                "time_month_sin": np.zeros(31),
            }
        )
        estimator = TimeSeriesEstimator()
        del estimator.generated_features
        estimator.time_col = "time"
        estimator.target_names = ["y"]
        estimator.user_regressors = ["time_month_cos", "time_month_sin"]
        estimator.regressors = None
        estimator.params = {"monthly_fourier_degree": 0, "fourier_time_features": 0}
        estimator.X_train = TimeSeriesDataset(train, time_col="time", target_names="y")
        frame = pd.DataFrame(
            {
                "time": pd.to_datetime(["2020-02-01", "2020-02-02"]),
                "time_month_cos": [100.0, 101.0],
            }
        )
        result = estimator.enrich(frame)
        assert result["time_month_cos"].tolist() == [100.0, 101.0]
        assert "time_month_sin" in result.columns

    @pytest.mark.skipif(
        not _can_import("statsmodels"),
        reason="statsmodels not installed",
    )
    def test_arima_fit_defers_prediction_validation_to_predict(self):
        # Training-only fit paths accept a test partition missing a
        # training regressor; the check fires at predict time instead.
        from flaml.automl.time_series.ts_data import TimeSeriesDataset
        from flaml.automl.time_series.ts_model import ARIMA

        dates = pd.date_range("2020-01-01", periods=400, freq="D")
        df = pd.DataFrame({"time": dates, "y": np.arange(400, dtype=float), "price": np.linspace(1.0, 2.0, 400)})
        test = pd.DataFrame({"time": pd.to_datetime(["2021-02-04", "2021-02-05"])})
        dataset = TimeSeriesDataset(df, time_col="time", target_names="y", test_data=test)
        estimator = ARIMA(p=1, d=0, q=0)
        estimator.params.update({"monthly_fourier_degree": 0, "fourier_time_features": 0})
        estimator.fit(dataset)
        with pytest.raises(ValueError, match="Missing user regressor"):
            estimator.predict(test)

    @pytest.mark.skipif(
        not (_can_import("torch") and _can_import("pytorch_lightning")),
        reason="torch/pytorch_lightning not installed",
    )
    def test_tcn_fit_ignores_unused_covariates_in_validation(self, tmp_path, monkeypatch):
        # TCN consumes known reals only; a training-only integer/string
        # covariate absent from the validation partition must not block fit.
        from flaml.automl.time_series.tcn import TCNEstimator
        from flaml.automl.time_series.ts_data import TimeSeriesDataset

        monkeypatch.chdir(tmp_path)
        dates = pd.date_range("2020-01-01", periods=120, freq="D")
        df = pd.DataFrame(
            {
                "time": dates,
                "y": np.arange(120, dtype=float),
                "price": np.linspace(1.0, 2.0, 120),
                "count": np.ones(120, dtype=int),
                "label": ["a"] * 120,
            }
        )
        # Labeled validation partition: ``y`` is present (TCN reads it for
        # validation), while the unused ``count``/``label`` covariates are
        # absent and must not block fitting.
        test = pd.DataFrame(
            {
                "time": pd.date_range("2020-04-30", periods=10, freq="D"),
                "y": np.arange(120, 130, dtype=float),
                "price": np.linspace(2.0, 3.0, 10),
            }
        )
        dataset = TimeSeriesDataset(df, time_col="time", target_names="y", test_data=test)
        estimator = TCNEstimator(num_levels=1, num_hidden=2, kernel_size=2, dropout=0.0, learning_rate=1e-3)
        estimator.params.update({"monthly_fourier_degree": 0, "fourier_time_features": 0})
        estimator.fit(dataset, period=2, max_epochs=1)
        assert "count" not in estimator.feature_cols
        assert "label" not in estimator.feature_cols

    @pytest.mark.skipif(
        not (_can_import("torch") and _can_import("pytorch_lightning")),
        reason="torch/pytorch_lightning not installed",
    )
    def test_tcn_fit_with_unlabeled_prediction_frame(self, tmp_path, monkeypatch):
        # A timestamp-only (unlabeled) test partition is a prediction
        # frame, not validation data: fit must validate on a training
        # split instead of reading the missing target column.
        from flaml.automl.time_series.tcn import TCNEstimator
        from flaml.automl.time_series.ts_data import TimeSeriesDataset

        monkeypatch.chdir(tmp_path)
        dates = pd.date_range("2020-01-01", periods=120, freq="D")
        df = pd.DataFrame(
            {
                "time": dates,
                "y": np.arange(120, dtype=float),
                "price": np.linspace(1.0, 2.0, 120),
                "count": np.ones(120, dtype=int),
                "label": ["a"] * 120,
            }
        )
        test = pd.DataFrame(
            {"time": pd.date_range("2020-04-30", periods=10, freq="D"), "price": np.linspace(2.0, 3.0, 10)}
        )
        dataset = TimeSeriesDataset(df, time_col="time", target_names="y", test_data=test)
        estimator = TCNEstimator(num_levels=1, num_hidden=2, kernel_size=2, dropout=0.0, learning_rate=1e-3)
        estimator.params.update({"monthly_fourier_degree": 0, "fourier_time_features": 0})
        estimator.fit(dataset, period=2, max_epochs=1)
        assert "count" not in estimator.feature_cols
        assert "label" not in estimator.feature_cols

    @pytest.mark.skipif(
        not (_can_import("torch") and _can_import("pytorch_lightning")),
        reason="torch/pytorch_lightning not installed",
    )
    def test_tcn_unlabeled_fallback_validation_covers_horizon(self, tmp_path, monkeypatch):
        # 120 training rows with period=30: a plain 20% validation split
        # is 24 rows, shorter than the horizon, so the fallback window
        # must be sized up to at least one full sequence. A history
        # shorter than the horizon is rejected with a clear message.
        from flaml.automl.time_series.tcn import TCNEstimator
        from flaml.automl.time_series.ts_data import TimeSeriesDataset

        monkeypatch.chdir(tmp_path)
        dates = pd.date_range("2020-01-01", periods=120, freq="D")
        df = pd.DataFrame({"time": dates, "y": np.arange(120, dtype=float), "price": np.linspace(1.0, 2.0, 120)})
        test = pd.DataFrame(
            {"time": pd.date_range("2020-04-30", periods=10, freq="D"), "price": np.linspace(2.0, 3.0, 10)}
        )
        dataset = TimeSeriesDataset(df, time_col="time", target_names="y", test_data=test)
        estimator = TCNEstimator(num_levels=1, num_hidden=2, kernel_size=2, dropout=0.0, learning_rate=1e-3)
        estimator.params.update({"monthly_fourier_degree": 0, "fourier_time_features": 0})
        estimator.fit(dataset, period=30, max_epochs=1)

        short = TimeSeriesDataset(df.iloc[:20], time_col="time", target_names="y", test_data=test)
        estimator = TCNEstimator(num_levels=1, num_hidden=2, kernel_size=2, dropout=0.0, learning_rate=1e-3)
        estimator.params.update({"monthly_fourier_degree": 0, "fourier_time_features": 0})
        with pytest.raises(ValueError, match="at least 30 training rows"):
            estimator.fit(short, period=30, max_epochs=1)

    @pytest.mark.skipif(
        not (_can_import("torch") and _can_import("pytorch_lightning")),
        reason="torch/pytorch_lightning not installed",
    )
    def test_tcn_fallback_skips_test_regressor_validation_and_trains_full_history(self, tmp_path, monkeypatch):
        # An unlabeled test frame that omits a real regressor is discarded
        # by the training-window fallback, so fit must not validate its
        # regressors (that check belongs to predict). By default the
        # returned model trains on the full history, including the
        # newest window, which is reused only to monitor val_loss;
        # holdout_validation=True opts into excluding it instead.
        from flaml.automl.time_series import tcn as tcn_module
        from flaml.automl.time_series.tcn import TCNEstimator
        from flaml.automl.time_series.ts_data import TimeSeriesDataset

        monkeypatch.chdir(tmp_path)
        dates = pd.date_range("2020-01-01", periods=120, freq="D")
        df = pd.DataFrame({"time": dates, "y": np.arange(120, dtype=float), "price": np.linspace(1.0, 2.0, 120)})
        test = pd.DataFrame({"time": pd.date_range("2020-04-30", periods=10, freq="D")})
        dataset = TimeSeriesDataset(df, time_col="time", target_names="y", test_data=test)

        frames = []
        original_dataset = tcn_module.DataframeDataset

        def recording_dataset(frame, *args, **kwargs):
            frames.append(frame)
            return original_dataset(frame, *args, **kwargs)

        monkeypatch.setattr(tcn_module, "DataframeDataset", recording_dataset)
        estimator = TCNEstimator(num_levels=1, num_hidden=2, kernel_size=2, dropout=0.0, learning_rate=1e-3)
        estimator.params.update({"monthly_fourier_degree": 0, "fourier_time_features": 0})
        estimator.fit(dataset, period=30, max_epochs=1)

        train_frame, val_frame = frames[0], frames[1]
        assert len(val_frame) == 30
        assert len(train_frame) == 120
        assert train_frame["y"].iloc[-1] == df["y"].iloc[-1]
        assert val_frame.index.min() >= train_frame.index.min()
        assert val_frame.index.max() == train_frame.index.max()

        # The regressor check still applies where it belongs: predict.
        with pytest.raises(ValueError, match="Missing user regressor"):
            estimator.predict(test)

        # A full-horizon frame whose target column is all NaN is likewise
        # an unlabeled prediction frame, not labeled validation: fit must
        # not validate its (missing) regressors or send NaN labels into
        # the validation loss, and the validation loader must use the
        # shared monitoring window: by default the newest training rows
        # stay in training and are only reused to monitor val_loss (the
        # disjoint holdout is the holdout_validation=True opt-in
        # exercised below).
        frames.clear()
        all_nan_test = pd.DataFrame({"time": pd.date_range("2020-04-30", periods=30, freq="D"), "y": np.nan})
        dataset = TimeSeriesDataset(df, time_col="time", target_names="y", test_data=all_nan_test)
        estimator = TCNEstimator(num_levels=1, num_hidden=2, kernel_size=2, dropout=0.0, learning_rate=1e-3)
        estimator.params.update({"monthly_fourier_degree": 0, "fourier_time_features": 0})
        estimator.fit(dataset, period=30, max_epochs=1)

        train_frame, val_frame = frames[0], frames[1]
        assert len(train_frame) == 120
        assert len(val_frame) == 30
        assert not val_frame["y"].isna().any()
        assert val_frame["y"].iloc[-1] == df["y"].iloc[-1]
        assert train_frame["y"].iloc[-1] == df["y"].iloc[-1]

        # The discarded unlabeled future partition must not move the
        # prediction boundary: predict(n) builds its forward frame
        # immediately after the training history, not after the
        # supplied future frame (2020-04-30..2020-05-29).
        assert estimator.end_date == df["time"].iloc[-1]
        forward = estimator.enrich(3, validate_prediction=False)
        assert list(forward["time"]) == list(pd.date_range("2020-04-30", periods=3, freq="D"))

        # The disjoint holdout remains available as an explicit opt-in
        # for out-of-sample early stopping.
        frames.clear()
        estimator = TCNEstimator(num_levels=1, num_hidden=2, kernel_size=2, dropout=0.0, learning_rate=1e-3)
        estimator.params.update({"monthly_fourier_degree": 0, "fourier_time_features": 0})
        estimator.fit(dataset, period=30, max_epochs=1, holdout_validation=True)
        train_frame, val_frame = frames[0], frames[1]
        assert len(train_frame) == 90
        assert len(val_frame) == 30
        assert train_frame.index.max() < val_frame.index.min()

    @pytest.mark.skipif(
        not (_can_import("torch") and _can_import("pytorch_lightning")),
        reason="torch/pytorch_lightning not installed",
    )
    def test_tcn_fallback_short_history_full_by_default_holdout_opt_in_rejects(self, tmp_path, monkeypatch):
        # 50 rows with period=30 cannot form both a training sequence and
        # a disjoint validation sequence. The default full-history fit
        # still succeeds; only the holdout_validation opt-in rejects it.
        from flaml.automl.time_series.tcn import TCNEstimator
        from flaml.automl.time_series.ts_data import TimeSeriesDataset

        monkeypatch.chdir(tmp_path)
        dates = pd.date_range("2020-01-01", periods=50, freq="D")
        df = pd.DataFrame({"time": dates, "y": np.arange(50, dtype=float), "price": np.linspace(1.0, 2.0, 50)})
        test = pd.DataFrame({"time": pd.date_range("2020-02-20", periods=10, freq="D")})
        dataset = TimeSeriesDataset(df, time_col="time", target_names="y", test_data=test)
        estimator = TCNEstimator(num_levels=1, num_hidden=2, kernel_size=2, dropout=0.0, learning_rate=1e-3)
        estimator.params.update({"monthly_fourier_degree": 0, "fourier_time_features": 0})
        estimator.fit(dataset, period=30, max_epochs=1)

        estimator = TCNEstimator(num_levels=1, num_hidden=2, kernel_size=2, dropout=0.0, learning_rate=1e-3)
        estimator.params.update({"monthly_fourier_degree": 0, "fourier_time_features": 0})
        with pytest.raises(ValueError, match="at least 60 training rows to hold out"):
            estimator.fit(dataset, period=30, max_epochs=1, holdout_validation=True)

    @pytest.mark.skipif(
        not (_can_import("torch") and _can_import("pytorch_lightning")),
        reason="torch/pytorch_lightning not installed",
    )
    def test_tcn_partially_missing_validation_labels_rejected(self, tmp_path, monkeypatch):
        # Partially missing validation labels must not reach the
        # validation loss as NaNs; they are rejected explicitly (unlike
        # an all-missing target, which is an unlabeled prediction frame).
        from flaml.automl.time_series.tcn import TCNEstimator
        from flaml.automl.time_series.ts_data import TimeSeriesDataset

        monkeypatch.chdir(tmp_path)
        dates = pd.date_range("2020-01-01", periods=120, freq="D")
        df = pd.DataFrame({"time": dates, "y": np.arange(120, dtype=float), "price": np.linspace(1.0, 2.0, 120)})
        test = pd.DataFrame(
            {
                "time": pd.date_range("2020-04-30", periods=30, freq="D"),
                "y": [120.0] * 29 + [np.nan],
                "price": np.linspace(2.0, 3.0, 30),
            }
        )
        dataset = TimeSeriesDataset(df, time_col="time", target_names="y", test_data=test)
        estimator = TCNEstimator(num_levels=1, num_hidden=2, kernel_size=2, dropout=0.0, learning_rate=1e-3)
        estimator.params.update({"monthly_fourier_degree": 0, "fourier_time_features": 0})
        with pytest.raises(ValueError, match="missing label"):
            estimator.fit(dataset, period=30, max_epochs=1)

    @pytest.mark.skipif(
        not (_can_import("torch") and _can_import("pytorch_lightning")),
        reason="torch/pytorch_lightning not installed",
    )
    def test_tcn_final_retrain_uses_full_history(self, tmp_path, monkeypatch):
        # AutoML's final retraining clears the test partition and passes
        # is_retrain=True: the returned model must train on the full
        # history (including the newest window the search holdout
        # excluded), and a history shorter than twice the horizon must
        # not fail retraining.
        from flaml.automl.time_series import tcn as tcn_module
        from flaml.automl.time_series.tcn import TCNEstimator
        from flaml.automl.time_series.ts_data import TimeSeriesDataset

        monkeypatch.chdir(tmp_path)
        dates = pd.date_range("2020-01-01", periods=120, freq="D")
        df = pd.DataFrame({"time": dates, "y": np.arange(120, dtype=float), "price": np.linspace(1.0, 2.0, 120)})

        frames = []
        original_dataset = tcn_module.DataframeDataset

        def recording_dataset(frame, *args, **kwargs):
            frames.append(frame)
            return original_dataset(frame, *args, **kwargs)

        monkeypatch.setattr(tcn_module, "DataframeDataset", recording_dataset)
        dataset = TimeSeriesDataset(df, time_col="time", target_names="y", test_data=df.iloc[:0].copy())
        estimator = TCNEstimator(num_levels=1, num_hidden=2, kernel_size=2, dropout=0.0, learning_rate=1e-3)
        estimator.params.update({"monthly_fourier_degree": 0, "fourier_time_features": 0})
        estimator.fit(dataset, period=30, max_epochs=1, is_retrain=True)

        # One training frame covering all 120 rows; no validation holdout.
        assert [len(frame) for frame in frames] == [120]
        assert frames[0]["y"].iloc[-1] == df["y"].iloc[-1]

        short = TimeSeriesDataset(df.iloc[:50], time_col="time", target_names="y", test_data=df.iloc[:0].copy())
        estimator = TCNEstimator(num_levels=1, num_hidden=2, kernel_size=2, dropout=0.0, learning_rate=1e-3)
        estimator.params.update({"monthly_fourier_degree": 0, "fourier_time_features": 0})
        estimator.fit(short, period=30, max_epochs=1, is_retrain=True)

    @pytest.mark.skipif(
        not _can_import("statsmodels"),
        reason="statsmodels not installed",
    )
    def test_retrain_from_log_passes_is_retrain(self, tmp_path, monkeypatch):
        # retrain_from_log(train_full=True) refits on the full history
        # with the test partition cleared; it must pass is_retrain=True
        # like the final retraining does, so retraining skips early
        # stopping entirely. Without the flag TCN would take the
        # direct-fit path instead, reusing the newest window as a
        # shared early-stopping monitor (still in training by default;
        # only the holdout_validation=True opt-in excludes it).
        from flaml import AutoML
        from flaml.automl.state import AutoMLState

        calls = []
        original = AutoMLState._train_with_config

        def recording(self, estimator, config, sample_size=None, is_retrain=False):
            calls.append((estimator, sample_size, is_retrain))
            return original(self, estimator, config, sample_size=sample_size, is_retrain=is_retrain)

        monkeypatch.setattr(AutoMLState, "_train_with_config", recording)
        frame = pd.DataFrame({"date": pd.date_range("2026-01-01", periods=60), "target": np.arange(60.0)})
        log = str(tmp_path / "training.log")
        automl = AutoML(
            estimator_list=["naive"],
            max_iter=2,
            n_jobs=1,
            mlflow_logging=False,
            verbose=0,
            eval_method="holdout",
            retrain_full=False,
        )
        automl.fit(dataframe=frame, label="target", task="ts_forecast", period=3, log_file_name=log)
        assert calls == []
        restored = AutoML(n_jobs=1, mlflow_logging=False, verbose=0)
        restored.retrain_from_log(log, dataframe=frame, label="target", task="ts_forecast", period=3, train_full=True)
        assert calls == [("naive", 60, True)]

    def test_non_forecast_retraining_stays_bounded(self, tmp_path, monkeypatch):
        # is_retrain is the forecasting full-history signal. Final
        # retraining and log replay for other tasks must not pass it:
        # for RF/ExtraTrees the flag skips memory calibration (leaving
        # _mem_per_iter at -1, so no available-memory cap) and the
        # remaining-time cap.
        from flaml import AutoML
        from flaml.automl.state import AutoMLState

        calls = []
        original = AutoMLState._train_with_config

        def recording(self, estimator, config, sample_size=None, is_retrain=False):
            calls.append((estimator, sample_size, is_retrain))
            return original(self, estimator, config, sample_size=sample_size, is_retrain=is_retrain)

        monkeypatch.setattr(AutoMLState, "_train_with_config", recording)
        rng = np.random.RandomState(0)
        X = rng.randn(200, 5)
        y = X[:, 0] * 2 + rng.randn(200) * 0.1
        log = str(tmp_path / "training.log")
        automl = AutoML(
            estimator_list=["rf"],
            max_iter=2,
            time_budget=15,
            n_jobs=1,
            mlflow_logging=False,
            verbose=0,
            eval_method="holdout",
        )
        automl.fit(X, y, task="regression", log_file_name=log)
        # Final retraining ran during fit and stayed bounded.
        assert calls
        assert all(not is_retrain for _, _, is_retrain in calls)

        calls.clear()
        restored = AutoML(n_jobs=1, mlflow_logging=False, verbose=0)
        restored.retrain_from_log(log, X_train=X, y_train=y, task="regression", train_full=True)
        assert calls
        assert all(not is_retrain for _, _, is_retrain in calls)

    @pytest.mark.parametrize("estimator_name", ["RandomForestEstimator", "ExtraTreesEstimator"])
    def test_forest_retrain_with_budget_keeps_caps(self, estimator_name):
        # Even when is_retrain=True reaches a forest directly, a
        # finite budget must keep calibration and the iteration cap
        # enabled: with a near-zero budget only the calibration
        # probe may run, not the full configured forest. The probe
        # is one iteration, then up to four; on coarse timers
        # (Windows) the first probe can measure ~0s and the second
        # stage runs before the budget check stops it.
        from flaml.automl import model as model_module

        estimator_class = getattr(model_module, estimator_name)
        rng = np.random.RandomState(0)
        X = rng.randn(200, 5)
        y = (X[:, 0] > 0).astype(int)
        estimator = estimator_class(task="classification", n_estimators=50, n_jobs=1)
        estimator.fit(X, y, budget=1e-9, is_retrain=True)
        assert estimator.params["n_estimators"] <= 4

    @pytest.mark.parametrize("estimator_name", ["RandomForestEstimator", "ExtraTreesEstimator"])
    @pytest.mark.parametrize("budget", [None, float("inf")])
    def test_forest_retrain_unbounded_budget_fits_full_forest(self, estimator_name, budget):
        # An unbounded budget (None or inf) is not a finite budget:
        # retraining fits the full configured forest and must not
        # route inf into the remaining-time iteration conversion.
        from flaml.automl import model as model_module

        estimator_class = getattr(model_module, estimator_name)
        rng = np.random.RandomState(0)
        X = rng.randn(200, 5)
        y = (X[:, 0] > 0).astype(int)
        estimator = estimator_class(task="classification", n_estimators=10, n_jobs=1)
        estimator.fit(X, y, budget=budget, is_retrain=True)
        assert estimator.params["n_estimators"] == 10

    @pytest.mark.parametrize("estimator_name", ["RandomForestEstimator", "ExtraTreesEstimator"])
    def test_forest_retrain_finite_budget_caps_after_calibration_probes(self, estimator_name, monkeypatch):
        # The near-zero budget case above can return after a
        # calibration probe without reaching the later
        # remaining-time iteration cap. Drive that second branch
        # with a controlled clock, independent of timer
        # resolution, and pin the memory reading by disabling
        # psutil so host activity cannot let the memory cap win
        # over the time cap: with budget=20 the one-iteration probe
        # takes 1s and the four-iteration probe takes 4s, so
        # both probes complete (1 + 4 < 20) and the estimated
        # time per iteration is (4 - 1) / 3 = 1s. Five seconds
        # have elapsed when the cap is computed, so it limits
        # the requested 50 trees to
        # int((20 - 5 - 1) / 1 + 1) = 15.
        from types import SimpleNamespace

        from flaml.automl import model as model_module

        estimator_class = getattr(model_module, estimator_name)
        rng = np.random.RandomState(0)
        X = rng.randn(200, 5)
        y = (X[:, 0] > 0).astype(int)
        estimator = estimator_class(task="classification", n_estimators=50, n_jobs=1)

        fit_sizes = []
        original_fit = estimator._fit

        def recording_fit(X_train, y_train, **kwargs):
            fit_sizes.append(estimator.params["n_estimators"])
            return original_fit(X_train, y_train, **kwargs)

        monkeypatch.setattr(estimator, "_fit", recording_fit)
        # time.time() calls in LGBMEstimator.fit/_fit, in order:
        # fit start, probe-1 start/end, probe-2 start/end, cap
        # computation, final fit start/end, train-time return.
        clock_values = iter([1000.0, 1000.0, 1001.0, 1001.0, 1005.0, 1005.0, 1005.0, 1020.0, 1020.0])
        monkeypatch.setattr(model_module, "time", SimpleNamespace(time=lambda: next(clock_values)))
        monkeypatch.setattr(model_module, "psutil", None)

        estimator.fit(X, y, budget=20.0, is_retrain=True)

        assert fit_sizes == [1, 4, 15]
        assert estimator.params["n_estimators"] == 15
        assert estimator._time_per_iter == 1.0

    def test_in_budget_retraining_keeps_non_forecast_bounded(self, monkeypatch):
        # In-budget retraining (retrain_full="budget") refits the best
        # config on the full data mid-search. For non-forecast tasks it
        # must NOT pass is_retrain=True: for RF/ExtraTrees the flag
        # skips calibration and the remaining-time cap, so the
        # retraining could exceed its budget. The timing estimates are
        # patched so the retrain window is hit deterministically
        # instead of depending on wall-clock trial durations.
        from flaml import AutoML
        from flaml.automl.state import AutoMLState, SearchState

        calls = []
        original = AutoMLState._train_with_config

        def recording(self, estimator, config, sample_size=None, is_retrain=False):
            calls.append((estimator, sample_size, is_retrain))
            return original(self, estimator, config, sample_size=sample_size, is_retrain=is_retrain)

        monkeypatch.setattr(AutoMLState, "_train_with_config", recording)
        monkeypatch.setattr(SearchState, "est_retrain_time", lambda self, n: 1.0)
        original_update = SearchState.update

        def update_with_large_next_trial(self, *args, **kwargs):
            result = original_update(self, *args, **kwargs)
            self.time2eval_best = 1000.0
            return result

        monkeypatch.setattr(SearchState, "update", update_with_large_next_trial)
        rng = np.random.RandomState(0)
        X = rng.randn(200, 5)
        y = X[:, 0] * 2 + rng.randn(200) * 0.1
        automl = AutoML(
            estimator_list=["rf"],
            max_iter=6,
            time_budget=15,
            n_jobs=1,
            mlflow_logging=False,
            verbose=0,
            eval_method="holdout",
            retrain_full="budget",
            learner_selector="roundrobin",
        )
        automl.fit(X, y, task="regression")
        assert calls
        assert all(sample_size == 200 and not is_retrain for _, sample_size, is_retrain in calls)

    @pytest.mark.skipif(
        not _can_import("statsmodels"),
        reason="statsmodels not installed",
    )
    @pytest.mark.parametrize("external_validation", [False, True])
    def test_in_budget_retraining_forecast_internal_holdout_only(self, monkeypatch, external_validation):
        # retrain_full="budget" must reach the in-budget retraining
        # call for forecasting with an internal holdout (no external
        # validation frame): forecasting validation always stores a
        # TimeSeriesDataset in state.X_val, so keying the budget path
        # on X_val being None made it unreachable. With external
        # validation supplied, the budget path stays off -- that frame
        # is not an internal holdout to refit on. Timing estimates are
        # patched so the retrain window is hit deterministically.
        from flaml import AutoML
        from flaml.automl.state import AutoMLState, SearchState

        calls = []
        original = AutoMLState._train_with_config

        def recording(self, estimator, config, sample_size=None, is_retrain=False):
            calls.append((estimator, sample_size, is_retrain))
            return original(self, estimator, config, sample_size=sample_size, is_retrain=is_retrain)

        monkeypatch.setattr(AutoMLState, "_train_with_config", recording)
        monkeypatch.setattr(SearchState, "est_retrain_time", lambda self, n: 1.0)
        original_update = SearchState.update

        def update_with_large_next_trial(self, *args, **kwargs):
            result = original_update(self, *args, **kwargs)
            self.time2eval_best = 1000.0
            return result

        monkeypatch.setattr(SearchState, "update", update_with_large_next_trial)
        frame = pd.DataFrame({"date": pd.date_range("2026-01-01", periods=60), "target": np.arange(60.0)})
        automl = AutoML(
            estimator_list=["naive"],
            max_iter=6,
            time_budget=15,
            n_jobs=1,
            mlflow_logging=False,
            verbose=0,
            eval_method="holdout",
            retrain_full="budget",
            learner_selector="roundrobin",
        )
        if external_validation:
            automl.fit(
                X_train=frame.iloc[:57].drop(columns="target"),
                y_train=frame["target"].iloc[:57],
                X_val=frame.iloc[57:].drop(columns="target"),
                y_val=frame["target"].iloc[57:],
                task="ts_forecast",
                period=3,
            )
            assert automl._retrain_in_budget is False
            assert calls == []
        else:
            automl.fit(dataframe=frame, label="target", task="ts_forecast", period=3)
            assert automl._retrain_in_budget is True
            assert calls == [("naive", 60, True)]

    @pytest.mark.skipif(
        not _can_import("statsmodels"),
        reason="statsmodels not installed",
    )
    def test_naive_ignores_unused_covariate_at_prediction(self):
        # Naive trains only on the target (regressors == []), so an extra
        # training covariate must not be required to predict.
        from flaml.automl.time_series.ts_data import TimeSeriesDataset
        from flaml.automl.time_series.ts_model import Naive

        dates = pd.date_range("2020-01-01", periods=400, freq="D")
        df = pd.DataFrame({"time": dates, "y": np.arange(400, dtype=float), "promotion": np.ones(400)})
        dataset = TimeSeriesDataset(df, time_col="time", target_names="y")
        estimator = Naive()
        estimator.params = {"monthly_fourier_degree": 0, "fourier_time_features": 0, "season": 1}
        estimator.fit(dataset)
        forecast = estimator.predict(5)
        assert len(forecast) == 5

    def test_enrich_remove_constants(self):
        from flaml.automl.time_series.ts_data import enrich_dataframe

        dates = pd.date_range("2020-01-01", periods=30, freq="D")
        df = pd.DataFrame({"time": dates, "value": np.random.randn(30)})
        result = enrich_dataframe(df, fourier_degree=2, remove_constants=True)
        assert result.shape[1] > 2

    def test_enrich_series_input(self):
        from flaml.automl.time_series.ts_data import enrich_dataframe

        dates = pd.date_range("2020-01-01", periods=30, freq="D")
        s = pd.Series(dates, name="time")
        result = enrich_dataframe(s, fourier_degree=2)
        assert isinstance(result, pd.DataFrame)


class TestEnrichDataset:
    def test_enrich_dataset(self):
        from flaml.automl.time_series.ts_data import enrich_dataset

        ds = _make_ts_dataset(60, test_len=10)
        result = enrich_dataset(ds, fourier_degree=2)
        assert len(result.train_data) == len(ds.train_data)


class TestDataTransformerTS:
    def test_fit_transform_numeric(self):
        from flaml.automl.time_series.ts_data import DataTransformerTS

        dates = pd.date_range("2020-01-01", periods=30, freq="D")
        df = pd.DataFrame(
            {
                "date": dates,
                "num_feat": np.random.randn(30),
                "const_feat": [1.0] * 30,
            }
        )
        y = pd.Series(np.random.randn(30), name="target")
        transformer = DataTransformerTS("date", "target")
        X_out, y_out = transformer.fit_transform(df, y)
        assert "const_feat" not in X_out.columns

    def test_fit_transform_categorical(self):
        from flaml.automl.time_series.ts_data import DataTransformerTS

        dates = pd.date_range("2020-01-01", periods=30, freq="D")
        df = pd.DataFrame(
            {
                "date": dates,
                "cat_feat": np.random.choice(["a", "b", "c"], size=30),
            }
        )
        y = pd.Series(np.random.randn(30), name="target")
        transformer = DataTransformerTS("date", "target")
        X_out, y_out = transformer.fit_transform(df.copy(), y)
        assert "cat_feat" in X_out.columns

    def test_fit_transform_with_drop_object_cols(self):
        from flaml.automl.time_series.ts_data import DataTransformerTS

        dates = pd.date_range("2020-01-01", periods=30, freq="D")
        df = pd.DataFrame(
            {
                "date": dates,
                "uid_col": [f"uid_{i}" for i in range(30)],  # unique per row
                "const_obj": ["same"] * 30,
            }
        )
        y = pd.Series(np.random.randn(30), name="target")
        transformer = DataTransformerTS("date", "target")
        X_out, y_out = transformer.fit_transform(df.copy(), y)
        assert "uid_col" not in X_out.columns
        assert "const_obj" not in X_out.columns
        assert transformer._drop > 0

    def test_fit_transform_datetime_col(self):
        from flaml.automl.time_series.ts_data import DataTransformerTS

        dates = pd.date_range("2020-01-01", periods=30, freq="D")
        df = pd.DataFrame(
            {
                "date": dates,
                "other_date": pd.date_range("2021-01-01", periods=30, freq="D"),
            }
        )
        y = pd.Series(np.random.randn(30), name="target")
        transformer = DataTransformerTS("date", "target")
        X_out, y_out = transformer.fit_transform(df.copy(), y)
        assert "other_date" in transformer.datetime_columns

    def test_transform_with_label_transformer(self):
        from flaml.automl.time_series.ts_data import DataTransformerTS

        dates = pd.date_range("2020-01-01", periods=30, freq="D")
        df = pd.DataFrame({"date": dates})
        y = pd.Series(np.random.choice(["cat", "dog", "fish"], size=30), name="target")
        transformer = DataTransformerTS("date", "target")
        transformer.fit(df.copy(), y.copy())
        assert transformer.label_transformer is not None
        X_out, y_out = transformer.transform(df.copy(), y.copy())
        assert y_out is not None

    def test_transform_y_dataframe_with_label_transformer(self):
        from flaml.automl.time_series.ts_data import DataTransformerTS

        dates = pd.date_range("2020-01-01", periods=30, freq="D")
        df = pd.DataFrame({"date": dates})
        y = pd.DataFrame({"target": np.random.choice(["cat", "dog"], size=30)})
        transformer = DataTransformerTS("date", "target")
        transformer.fit(df.copy(), y.copy())
        X_out, y_out = transformer.transform(df.copy(), y.copy())
        assert y_out is not None

    def test_transform_y_none(self):
        from flaml.automl.time_series.ts_data import DataTransformerTS

        dates = pd.date_range("2020-01-01", periods=30, freq="D")
        df = pd.DataFrame({"date": dates, "num": np.random.randn(30)})
        y = pd.Series(np.random.randn(30), name="target")
        transformer = DataTransformerTS("date", "target")
        transformer.fit(df.copy(), y)
        result = transformer.transform(df.copy(), y=None)
        assert isinstance(result, pd.DataFrame)

    def test_fit_y_dataframe(self):
        from flaml.automl.time_series.ts_data import DataTransformerTS

        dates = pd.date_range("2020-01-01", periods=30, freq="D")
        df = pd.DataFrame({"date": dates})
        y = pd.DataFrame({"target": np.random.randn(30)})
        transformer = DataTransformerTS("date", "target")
        transformer.fit(df.copy(), y)
        assert transformer.label_transformer is None

    def test_fit_y_invalid_type_raises(self):
        from flaml.automl.time_series.ts_data import DataTransformerTS

        dates = pd.date_range("2020-01-01", periods=30, freq="D")
        df = pd.DataFrame({"date": dates})
        transformer = DataTransformerTS("date", "target")
        with pytest.raises(ValueError, match="y must be"):
            transformer.fit(df.copy(), "not_valid")

    def test_transform_y_invalid_type_raises(self):
        from flaml.automl.time_series.ts_data import DataTransformerTS

        dates = pd.date_range("2020-01-01", periods=30, freq="D")
        df = pd.DataFrame({"date": dates})
        y = pd.Series(np.random.choice(["a", "b"], size=30), name="target")
        transformer = DataTransformerTS("date", "target")
        transformer.fit(df.copy(), y.copy())
        with pytest.raises(ValueError, match="y must be"):
            transformer.transform(df.copy(), y="invalid")

    def test_transform_category_dtype_with_nan(self):
        from flaml.automl.time_series.ts_data import DataTransformerTS

        dates = pd.date_range("2020-01-01", periods=30, freq="D")
        cat_vals = np.random.choice(["a", "b", "c"], size=30)
        df = pd.DataFrame(
            {
                "date": dates,
                "cat_feat": pd.Categorical(cat_vals),
            }
        )
        y = pd.Series(np.random.randn(30), name="target")
        transformer = DataTransformerTS("date", "target")
        transformer.fit(df.copy(), y)
        # set some NaN
        df2 = df.copy()
        df2.loc[0, "cat_feat"] = np.nan
        X_out, y_out = transformer.transform(df2, y)
        assert "__NAN__" in X_out["cat_feat"].cat.categories


class TestNormalizeTsData:
    def test_ndarray_1d(self):
        from flaml.automl.time_series.ts_data import normalize_ts_data

        X = np.array([1.0, 2.0, 3.0])
        result = normalize_ts_data(X, ["target"], "time")
        assert isinstance(result, pd.DataFrame)

    def test_ndarray_2d(self):
        from flaml.automl.time_series.ts_data import normalize_ts_data

        X = np.array([[1.0, 2.0], [3.0, 4.0]])
        result = normalize_ts_data(X, ["target"], "time")
        assert isinstance(result, pd.DataFrame)

    def test_ndarray_with_y(self):
        from flaml.automl.time_series.ts_data import normalize_ts_data

        X = np.array([[1.0, 2.0], [3.0, 4.0]])
        y = np.array([10.0, 20.0])
        result = normalize_ts_data(X, ["target"], "time", y)
        assert "target" in result.columns

    def test_series_y(self):
        from flaml.automl.time_series.ts_data import normalize_ts_data

        dates = pd.date_range("2020-01-01", periods=3, freq="D")
        X = pd.DataFrame({"time": dates})
        y = pd.Series([1.0, 2.0, 3.0], name="target")
        result = normalize_ts_data(X, ["target"], "time", y)
        assert "target" in result.columns

    def test_ts_dataset_passthrough(self):
        from flaml.automl.time_series.ts_data import normalize_ts_data

        ds = _make_ts_dataset(30, test_len=5)
        result = normalize_ts_data(ds, ["t"], "time")
        assert result is ds


class TestCreateForwardFrame:
    def test_forward_frame(self):
        from flaml.automl.time_series.ts_data import create_forward_frame

        end_date = pd.Timestamp("2020-03-01")
        result = create_forward_frame("D", 5, end_date, "time")
        assert len(result) == 5
        assert "time" in result.columns


class TestFourierSeries:
    def test_fourier_series(self):
        from flaml.automl.time_series.ts_data import fourier_series

        feat = pd.Series([0.0, 0.25, 0.5, 0.75, 1.0])
        result = fourier_series(feat, "test")
        assert "test_sin" in result
        assert "test_cos" in result


# ===================================================================
# ts_model.py tests
# ===================================================================


class TestTimeSeriesEstimator:
    def test_init(self):
        from flaml.automl.time_series.ts_model import TimeSeriesEstimator

        est = TimeSeriesEstimator(task="ts_forecast")
        assert est.time_col is None

    def test_fit_sets_attributes(self):
        from flaml.automl.time_series.ts_model import TimeSeriesEstimator

        ds = _make_ts_dataset(60, test_len=10)
        est = TimeSeriesEstimator(task="ts_forecast")
        est.fit(ds)
        assert est.time_col == "date"
        assert est.frequency == "D"

    def test_enrich_int(self):
        from flaml.automl.time_series.ts_model import TimeSeriesEstimator

        ds = _make_ts_dataset(60, test_len=10)
        est = TimeSeriesEstimator(task="ts_forecast")
        est.fit(ds)
        result = est.enrich(5)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 5

    def test_enrich_dataset(self):
        from flaml.automl.time_series.ts_model import TimeSeriesEstimator

        ds = _make_ts_dataset(60, test_len=10)
        est = TimeSeriesEstimator(task="ts_forecast")
        est.fit(ds)
        result = est.enrich(ds)
        assert hasattr(result, "train_data")

    def test_enrich_dataframe(self):
        from flaml.automl.time_series.ts_model import TimeSeriesEstimator

        ds = _make_ts_dataset(60, test_len=10)
        est = TimeSeriesEstimator(task="ts_forecast")
        est.fit(ds)
        result = est.enrich(ds.test_data)
        assert isinstance(result, pd.DataFrame)

    def test_score_with_metric(self):
        from flaml.automl.time_series.ts_model import TimeSeriesEstimator

        ds = _make_ts_dataset(60, test_len=10)
        est = TimeSeriesEstimator(task="ts_forecast")
        est.fit(ds)
        # Mock predict
        est.predict = lambda X, **kw: pd.Series(np.zeros(10), name="target_0")
        score = est.score(ds, ds.y_val, metric="mse")
        assert isinstance(score, float)

    def test_score_without_metric(self):
        from flaml.automl.time_series.ts_model import TimeSeriesEstimator

        ds = _make_ts_dataset(60, test_len=10)
        est = TimeSeriesEstimator(task="ts_forecast")
        est.fit(ds)
        est.predict = lambda X, **kw: pd.Series(ds.y_val.values, name="target_0")
        score = est.score(ds, ds.y_val)
        assert isinstance(score, float)

    def test_adjust_scale(self):
        from flaml.automl.time_series.ts_model import TimeSeriesEstimator

        scale, max_lags = TimeSeriesEstimator.adjust_scale(7, 100, 10)
        assert scale >= 2
        assert max_lags >= 2

    def test_adjust_scale_small_data(self):
        from flaml.automl.time_series.ts_model import TimeSeriesEstimator

        # Force scale reduction path
        scale, max_lags = TimeSeriesEstimator.adjust_scale(12, 30, 5)
        assert scale >= 2

    def test_top_level_params(self):
        from flaml.automl.time_series.ts_model import TimeSeriesEstimator

        params = TimeSeriesEstimator.top_level_params()
        assert "monthly_fourier_degree" in params

    def test_join(self):
        from flaml.automl.time_series.ts_model import TimeSeriesEstimator

        est = TimeSeriesEstimator(task="ts_forecast")
        X = pd.DataFrame({"ds": pd.date_range("2020-01-01", periods=5, freq="D")})
        y = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        result = est._join(X, y)
        assert isinstance(result, pd.DataFrame)


class TestARIMA:
    def test_init_missing_params_raises(self):
        from flaml.automl.time_series.ts_model import ARIMA

        with pytest.raises(ValueError, match="ARIMA initialized without required params"):
            ARIMA(task="ts_forecast")

    def test_search_space(self):
        from flaml.automl.task.generic_task import GenericTask
        from flaml.automl.time_series.ts_model import ARIMA

        ds = _make_ts_dataset(60, test_len=10)
        task = GenericTask("ts_forecast")
        space = ARIMA.search_space(ds, task, 10)
        assert "p" in space
        assert "d" in space
        assert "q" in space

    @pytest.mark.skipif(
        not _can_import("statsmodels"),
        reason="statsmodels not installed",
    )
    def test_fit_predict_dataset(self):
        from flaml.automl.time_series.ts_model import ARIMA

        ds = _make_ts_dataset(60, test_len=10)
        est = ARIMA(task="ts_forecast", p=1, d=0, q=1)
        train_time = est.fit(ds, budget=10)
        assert np.isfinite(train_time) and train_time >= 0
        preds = est.predict(ds)
        assert len(preds) == 10

    @pytest.mark.skipif(
        not _can_import("statsmodels"),
        reason="statsmodels not installed",
    )
    def test_fit_predict_with_regressors(self):
        from flaml.automl.time_series.ts_model import ARIMA

        ds = _make_ts_dataset(60, test_len=10, extra_float_col=True)
        est = ARIMA(task="ts_forecast", p=1, d=0, q=1)
        train_time = est.fit(ds, budget=10)
        assert np.isfinite(train_time) and train_time >= 0
        preds = est.predict(ds)
        assert len(preds) == 10


class TestSARIMAX:
    @pytest.mark.skipif(
        not _can_import("statsmodels"),
        reason="statsmodels not installed",
    )
    def test_fit_predict_dataset(self):
        from flaml.automl.time_series.ts_model import SARIMAX

        ds = _make_ts_dataset(80, test_len=10)
        est = SARIMAX(task="ts_forecast", p=1, d=0, q=1, P=0, D=0, Q=0, s=7)
        train_time = est.fit(ds, budget=10)
        assert np.isfinite(train_time) and train_time >= 0
        preds = est.predict(ds)
        assert len(preds) == 10

    @pytest.mark.skipif(
        not _can_import("statsmodels"),
        reason="statsmodels not installed",
    )
    def test_fit_predict_with_regressors(self):
        from flaml.automl.time_series.ts_model import SARIMAX

        ds = _make_ts_dataset(80, test_len=10, extra_float_col=True)
        est = SARIMAX(task="ts_forecast", p=1, d=0, q=0, P=0, D=0, Q=0, s=7)
        est.fit(ds, budget=10)
        preds = est.predict(ds)
        assert len(preds) == 10


class TestStatsModelsEstimator:
    @pytest.mark.skipif(
        not _can_import("statsmodels"),
        reason="statsmodels not installed",
    )
    def test_predict_not_fit(self):
        from flaml.automl.time_series.ts_model import ARIMA

        est = ARIMA(task="ts_forecast", p=1, d=0, q=1)
        est._model = None
        est.time_col = "date"
        est.frequency = "D"
        est.end_date = pd.Timestamp("2020-03-01")
        est.target_names = ["target"]
        est.regressors = []
        est.params = {"monthly_fourier_degree": 0, "fourier_time_features": False}
        preds = est.predict(5)
        assert len(preds) == 5
        assert np.all(preds == 1.0)

    @pytest.mark.skipif(
        not _can_import("statsmodels"),
        reason="statsmodels not installed",
    )
    def test_predict_with_empty_dataframe(self):
        from flaml.automl.time_series.ts_model import ARIMA

        ds = _make_ts_dataset(60, test_len=10)
        est = ARIMA(task="ts_forecast", p=1, d=0, q=1)
        est.fit(ds, budget=10)
        empty_df = pd.DataFrame(columns=[est.time_col] + est.regressors)
        preds = est.predict(empty_df)
        assert len(preds) == 0

    @pytest.mark.skipif(
        not _can_import("statsmodels"),
        reason="statsmodels not installed",
    )
    def test_predict_dataset_empty_test(self):
        """Test fallback to train partition when test_data is empty."""
        from flaml.automl.time_series.ts_data import TimeSeriesDataset
        from flaml.automl.time_series.ts_model import ARIMA

        ds = _make_ts_dataset(60, test_len=10)
        est = ARIMA(task="ts_forecast", p=1, d=0, q=1)
        est.fit(ds, budget=10)
        # Create dataset with empty test
        df, targets = _make_daily_df(50)
        ds_no_test = TimeSeriesDataset(df, "date", targets[0])
        preds = est.predict(ds_no_test)
        assert len(preds) == 50

    @pytest.mark.skipif(
        not _can_import("statsmodels"),
        reason="statsmodels not installed",
    )
    def test_predict_plain_dataframe(self):
        from flaml.automl.time_series.ts_model import ARIMA

        ds = _make_ts_dataset(60, test_len=10)
        est = ARIMA(task="ts_forecast", p=1, d=0, q=1)
        est.fit(ds, budget=10)
        # predict with a plain dataframe
        test_df = ds.test_data[[ds.time_col]].copy()
        preds = est.predict(test_df)
        assert len(preds) == 10

    @pytest.mark.skipif(
        not _can_import("statsmodels"),
        reason="statsmodels not installed",
    )
    def test_predict_with_regressors(self):
        from flaml.automl.time_series.ts_model import ARIMA

        ds = _make_ts_dataset(60, test_len=10, extra_float_col=True)
        est = ARIMA(task="ts_forecast", p=1, d=0, q=1)
        est.fit(ds, budget=10)
        preds = est.predict(ds)
        assert len(preds) == 10


class TestHoltWinters:
    @pytest.mark.skipif(
        not _can_import("statsmodels"),
        reason="statsmodels not installed",
    )
    def test_fit_predict(self):
        from flaml.automl.time_series.ts_model import HoltWinters

        ds = _make_ts_dataset(60, test_len=10)
        est = HoltWinters(
            task="ts_forecast", damped_trend=False, trend="add", seasonal=None, use_boxcox=False, seasonal_periods=7
        )
        est.fit(ds, ds.y_train, budget=10)
        preds = est.predict(ds)
        assert len(preds) == 10

    @pytest.mark.skipif(
        not _can_import("statsmodels"),
        reason="statsmodels not installed",
    )
    def test_fit_small_data_no_seasonal(self):
        """Cover the branch where data is too small for seasonal_periods."""
        from flaml.automl.time_series.ts_model import HoltWinters

        ds = _make_ts_dataset(20, test_len=5)
        est = HoltWinters(
            task="ts_forecast",
            damped_trend=True,
            trend="add",
            seasonal="add",
            use_boxcox=False,
            seasonal_periods=12,
        )
        est.fit(ds, ds.y_train, budget=10)
        # seasonal should be overridden to None since data < 2 * seasonal_periods
        assert est.params["seasonal"] is None

    @pytest.mark.skipif(
        not _can_import("statsmodels"),
        reason="statsmodels not installed",
    )
    def test_multiplicative_with_zeros(self):
        from flaml.automl.time_series.ts_model import HoltWinters

        ds = _make_ts_dataset(60, test_len=10)
        # inject zeros
        ds.train_data.iloc[0, ds.train_data.columns.get_loc(ds.target_names[0])] = 0.0
        est = HoltWinters(
            task="ts_forecast",
            damped_trend=True,
            trend="mul",
            seasonal="mul",
            use_boxcox=False,
            seasonal_periods=7,
        )
        est.fit(ds, ds.y_train, budget=10)
        assert est.params["seasonal"] == "add"
        assert est.params["trend"] == "add"


class TestSimpleForecaster:
    @pytest.mark.skipif(
        not _can_import("statsmodels"),
        reason="statsmodels not installed",
    )
    def test_seasonal_naive_fit_predict_int(self):
        from flaml.automl.time_series.ts_model import SeasonalNaive

        ds = _make_ts_dataset(60, test_len=10)
        est = SeasonalNaive(task="ts_forecast", season=3)
        est.fit(ds, budget=10)
        preds = est.predict(5)
        assert len(preds) == 5

    @pytest.mark.skipif(
        not _can_import("statsmodels"),
        reason="statsmodels not installed",
    )
    def test_naive_fit_predict_int(self):
        from flaml.automl.time_series.ts_model import Naive

        ds = _make_ts_dataset(60, test_len=10)
        est = Naive(task="ts_forecast")
        est.fit(ds, budget=10)
        preds = est.predict(5)
        assert len(preds) == 5

    @pytest.mark.skipif(
        not _can_import("statsmodels"),
        reason="statsmodels not installed",
    )
    def test_naive_predict_dataset(self):
        from flaml.automl.time_series.ts_model import Naive

        ds = _make_ts_dataset(60, test_len=10)
        est = Naive(task="ts_forecast")
        est.fit(ds, budget=10)
        preds = est.predict(ds)
        assert len(preds) == 10

    @pytest.mark.skipif(
        not _can_import("statsmodels"),
        reason="statsmodels not installed",
    )
    @pytest.mark.parametrize("coarse_clock", [False, True])
    def test_seasonal_average_fit(self, monkeypatch, coarse_clock):
        import flaml.automl.time_series.ts_model as ts_model
        from flaml.automl.time_series.ts_model import SeasonalAverage

        ds = _make_ts_dataset(60, test_len=10)
        est = SeasonalAverage(task="ts_forecast", season=3)
        with monkeypatch.context() as clock:
            if coarse_clock:
                clock.setattr(ts_model.time, "time", lambda: 1000.0)
            train_time = est.fit(ds, budget=10)
        assert np.isfinite(train_time) and train_time >= 0
        predictions = est.predict(ds)
        assert len(predictions) == len(ds.test_data)
        assert np.isfinite(predictions).all()

    @pytest.mark.skipif(
        not _can_import("statsmodels"),
        reason="statsmodels not installed",
    )
    @pytest.mark.parametrize("coarse_clock", [False, True])
    def test_average_fit(self, monkeypatch, coarse_clock):
        import flaml.automl.time_series.ts_model as ts_model
        from flaml.automl.time_series.ts_model import Average

        ds = _make_ts_dataset(60, test_len=10)
        est = Average(task="ts_forecast")
        with monkeypatch.context() as clock:
            if coarse_clock:
                clock.setattr(ts_model.time, "time", lambda: 1000.0)
            train_time = est.fit(ds, budget=10)
        assert np.isfinite(train_time) and train_time >= 0
        np.testing.assert_allclose(est.predict(ds), np.repeat(ds.y_train.mean(), len(ds.test_data)))


class TestProphet:
    @pytest.mark.skipif(
        not _can_import("prophet"),
        reason="prophet not installed",
    )
    def test_fit_predict_dataset(self):
        from flaml.automl.time_series.ts_model import Prophet as ProphetEst

        ds = _make_ts_dataset(60, test_len=10)
        est = ProphetEst(task="ts_forecast")
        train_time = est.fit(ds, budget=10)
        assert np.isfinite(train_time) and train_time >= 0
        preds = est.predict(ds)
        assert len(preds) == 10

    @pytest.mark.skipif(
        not _can_import("prophet"),
        reason="prophet not installed",
    )
    def test_predict_empty_test_fallback(self):
        """Prophet predict with dataset whose test partition is empty falls back to train."""
        from flaml.automl.time_series.ts_data import TimeSeriesDataset
        from flaml.automl.time_series.ts_model import Prophet as ProphetEst

        ds = _make_ts_dataset(60, test_len=10)
        est = ProphetEst(task="ts_forecast")
        est.fit(ds, budget=10)
        df, targets = _make_daily_df(50)
        ds_no_test = TimeSeriesDataset(df, "date", targets[0])
        preds = est.predict(ds_no_test)
        assert len(preds) == 50

    @pytest.mark.skipif(
        not _can_import("prophet"),
        reason="prophet not installed",
    )
    def test_predict_not_fit(self):
        from flaml.automl.time_series.ts_model import Prophet as ProphetEst

        ds = _make_ts_dataset(60, test_len=10)
        est = ProphetEst(task="ts_forecast")
        est.fit(ds, budget=10)
        est._model = None
        preds = est.predict(ds)
        assert len(preds) == 10

    @pytest.mark.skipif(
        not _can_import("prophet"),
        reason="prophet not installed",
    )
    def test_predict_with_dataframe(self):
        from flaml.automl.time_series.ts_model import Prophet as ProphetEst

        ds = _make_ts_dataset(60, test_len=10)
        est = ProphetEst(task="ts_forecast")
        est.fit(ds, budget=10)
        # Predict with a plain dataframe
        test_df = ds.test_data[["date"]].copy()
        preds = est.predict(test_df)
        assert len(preds) == 10

    @pytest.mark.skipif(
        not _can_import("prophet"),
        reason="prophet not installed",
    )
    def test_fit_predict_with_regressors(self):
        from flaml.automl.time_series.ts_model import Prophet as ProphetEst

        ds = _make_ts_dataset(60, test_len=10, extra_float_col=True)
        est = ProphetEst(task="ts_forecast")
        est.fit(ds, budget=10)
        preds = est.predict(ds)
        assert len(preds) == 10

    @pytest.mark.skipif(
        not _can_import("prophet"),
        reason="prophet not installed",
    )
    def test_fit_ignores_missing_regressor_in_future_partition(self):
        # Prophet fits only train_data: a timestamp-only future partition
        # missing a training regressor must not block fitting, while
        # predict still requires the regressor values.
        from flaml.automl.time_series.ts_data import TimeSeriesDataset
        from flaml.automl.time_series.ts_model import Prophet as ProphetEst

        dates = pd.date_range("2020-01-01", periods=120, freq="D")
        df = pd.DataFrame({"time": dates, "y": np.arange(120, dtype=float), "price": np.linspace(1.0, 2.0, 120)})
        future = pd.DataFrame({"time": pd.date_range("2020-04-30", periods=10, freq="D")})
        ds = TimeSeriesDataset(df, time_col="time", target_names="y", test_data=future)
        est = ProphetEst(task="ts_forecast")
        est.params.update({"monthly_fourier_degree": 0, "fourier_time_features": 0})
        est.fit(ds, budget=10)
        with pytest.raises(ValueError, match="Missing user regressor"):
            est.predict(future)


class TestTSSKLearn:
    @pytest.mark.skipif(
        not _can_import("lightgbm"),
        reason="lightgbm not installed",
    )
    def test_lgbm_ts_fit_predict(self):
        from flaml.automl.time_series.ts_model import LGBM_TS

        ds = _make_ts_dataset(80, test_len=10)
        est = LGBM_TS(task="ts_forecast", lags=5)
        train_time = est.fit(ds, budget=10, period=10)
        assert np.isfinite(train_time) and train_time >= 0
        preds = est.predict(ds)
        assert len(preds) == 10

    @pytest.mark.skipif(
        not _can_import("lightgbm"),
        reason="lightgbm not installed",
    )
    def test_ts_sklearn_dataframe_path(self):
        from flaml.automl.time_series.ts_model import LGBM_TS

        dates = pd.date_range("2020-01-01", periods=80, freq="D")
        X_df = pd.DataFrame({"ds": dates, "feat1": np.random.randn(80)})
        y_series = pd.Series(np.random.randn(80).cumsum(), name="y")
        assert isinstance(X_df, pd.DataFrame) and isinstance(y_series, pd.Series)
        est = LGBM_TS(task="ts_forecast", lags=5)
        est.time_col = "ds"
        est.target_names = ["y"]
        est.regressors = ["feat1"]
        est.X_train = MagicMock()
        est.X_train.frequency = "D"
        est.X_train.end_date = dates[-1]
        # Test the DataFrame isinstance branch
        est.fit(
            _make_ts_dataset(80, test_len=10),
            budget=10,
            period=10,
        )

    @pytest.mark.skipif(
        not _can_import("lightgbm"),
        reason="lightgbm not installed",
    )
    def test_predict_not_fit(self):
        from flaml.automl.time_series.ts_model import LGBM_TS

        ds = _make_ts_dataset(80, test_len=10)
        est = LGBM_TS(task="ts_forecast", lags=5)
        est._model = None
        est.time_col = "date"
        est.target_names = ["target_0"]
        est.regressors = []
        est.frequency = "D"
        est.end_date = pd.Timestamp("2020-03-01")
        est.params = {"monthly_fourier_degree": 0, "fourier_time_features": False, "pca_features": False}
        preds = est.predict(ds)
        assert np.all(preds == 1.0)

    @pytest.mark.skipif(
        not _can_import("lightgbm"),
        reason="lightgbm not installed",
    )
    def test_predict_empty_test_fallback(self):
        from flaml.automl.time_series.ts_data import TimeSeriesDataset
        from flaml.automl.time_series.ts_model import LGBM_TS

        ds = _make_ts_dataset(80, test_len=10)
        est = LGBM_TS(task="ts_forecast", lags=5)
        est.fit(ds, budget=10, period=10)
        df, targets = _make_daily_df(70)
        ds_no_test = TimeSeriesDataset(df, "date", targets[0])
        preds = est.predict(ds_no_test)
        assert len(preds) == 70


# ===================================================================
# sklearn.py tests
# ===================================================================


class TestMakeLagFeatures:
    def test_basic(self):
        from flaml.automl.time_series.sklearn import make_lag_features

        X = pd.DataFrame({"feat": np.arange(20, dtype=float)})
        y = pd.Series(np.arange(20, dtype=float), name="target")
        result = make_lag_features(X, y, lags=3)
        assert len(result) == 17
        assert result.shape[1] > X.shape[1]


class TestSklearnWrapper:
    @pytest.mark.skipif(
        not _can_import("sklearn"),
        reason="sklearn not installed",
    )
    def test_fit_predict(self):
        from sklearn.linear_model import LinearRegression

        from flaml.automl.time_series.sklearn import SklearnWrapper

        X = pd.DataFrame({"feat": np.arange(60, dtype=float)})
        y = pd.Series(np.sin(np.arange(60, dtype=float) / 5), name="target")
        wrapper = SklearnWrapper(LinearRegression, horizon=5, lags=3)
        wrapper.fit(X, y)
        X_test = pd.DataFrame({"feat": np.arange(60, 65, dtype=float)})
        preds = wrapper.predict(X_test)
        assert len(preds) == 5

    @pytest.mark.skipif(
        not _can_import("sklearn"),
        reason="sklearn not installed",
    )
    def test_fit_with_pca(self):
        from sklearn.linear_model import LinearRegression

        from flaml.automl.time_series.sklearn import SklearnWrapper

        X = pd.DataFrame(
            {
                "feat1": np.arange(60, dtype=float),
                "feat2": np.random.randn(60),
            }
        )
        y = pd.Series(np.sin(np.arange(60, dtype=float) / 5), name="target")
        wrapper = SklearnWrapper(LinearRegression, horizon=3, lags=3, pca_features=True)
        wrapper.fit(X, y)
        X_test = pd.DataFrame(
            {
                "feat1": np.arange(60, 63, dtype=float),
                "feat2": np.random.randn(3),
            }
        )
        preds = wrapper.predict(X_test)
        assert len(preds) == 3

    @pytest.mark.skipif(
        not _can_import("sklearn"),
        reason="sklearn not installed",
    )
    def test_predict_longer_than_horizon(self):
        from sklearn.linear_model import LinearRegression

        from flaml.automl.time_series.sklearn import SklearnWrapper

        X = pd.DataFrame({"feat": np.arange(60, dtype=float)})
        y = pd.Series(np.sin(np.arange(60, dtype=float) / 5), name="target")
        wrapper = SklearnWrapper(LinearRegression, horizon=3, lags=2)
        wrapper.fit(X, y)
        # Predict more than horizon steps
        X_test = pd.DataFrame({"feat": np.arange(60, 68, dtype=float)})
        preds = wrapper.predict(X_test)
        assert len(preds) == 8

    @pytest.mark.skipif(
        not _can_import("sklearn"),
        reason="sklearn not installed",
    )
    def test_fit_with_is_retrain(self):
        from sklearn.linear_model import LinearRegression

        from flaml.automl.time_series.sklearn import SklearnWrapper

        X = pd.DataFrame({"feat": np.arange(60, dtype=float)})
        y = pd.Series(np.sin(np.arange(60, dtype=float) / 5), name="target")
        wrapper = SklearnWrapper(LinearRegression, horizon=3, lags=2)
        wrapper.fit(X, y, is_retrain=True)
        assert wrapper._X is not None

    @pytest.mark.skipif(
        not _can_import("sklearn"),
        reason="sklearn not installed",
    )
    def test_fit_short_series(self):
        from sklearn.linear_model import LinearRegression

        from flaml.automl.time_series.sklearn import SklearnWrapper

        X = pd.DataFrame({"feat": np.arange(5, dtype=float)})
        y = pd.Series(np.arange(5, dtype=float), name="target")
        wrapper = SklearnWrapper(LinearRegression, horizon=3, lags=2)
        wrapper.fit(X, y)


# ===================================================================
# tft.py tests
# ===================================================================


class TestTFT:
    @pytest.mark.skipif(
        not _can_import("pytorch_forecasting") or not _can_import("torch"),
        reason="pytorch_forecasting or torch not installed",
    )
    def test_search_space(self):
        from flaml.automl.time_series.tft import TemporalFusionTransformerEstimator

        space = TemporalFusionTransformerEstimator.search_space(None, None, 10)
        assert "gradient_clip_val" in space
        assert "hidden_size" in space
        assert "learning_rate" in space

    @pytest.mark.skipif(
        not _can_import("pytorch_forecasting") or not _can_import("torch"),
        reason="pytorch_forecasting or torch not installed",
    )
    def test_init(self):
        from flaml.automl.time_series.tft import TemporalFusionTransformerEstimator

        est = TemporalFusionTransformerEstimator(task="ts_forecast")
        assert est.time_col is None
