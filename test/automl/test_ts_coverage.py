"""Tests to improve coverage for time_series modules:
- ts_model.py
- ts_data.py
- sklearn.py
- tft.py
"""

import math
import threading
import warnings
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


EXPECTED_STATSMODELS_WARNINGS = [
    "No frequency information was provided, so inferred frequency D will be used.",
    "Maximum Likelihood optimization failed to converge. Check mle_retvals",
    "Optimization failed to converge. Check mle_retvals.",
    "Too few observations to estimate starting parameters for ARMA.",
]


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


def _use_earlier_calendar_features(monkeypatch):
    """Generate the non-Fourier calendar features as earlier versions did: the sin and cos of the raw values."""
    from flaml.automl.time_series import ts_data

    raw_features = ts_data.date_feature_dict

    def date_feature_dict(timestamps):
        features = {}
        for name, values in raw_features(timestamps).items():
            features.update(ts_data.fourier_series(values, name))
        return features

    monkeypatch.setattr(ts_data, "date_feature_dict", date_feature_dict)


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
        from flaml.automl.time_series.ts_data import TimeSeriesDataset

        df, targets = _make_daily_df(6)
        df["extra_cat"] = ["a", "b", "b", "a", "c", "b"]
        ds = TimeSeriesDataset(df.iloc[:4], "date", targets, test_data=df.iloc[4:])

        # With "a" dropped, both splits must use columns "b" and "c", even though "c" only occurs in test.
        np.testing.assert_array_equal(ds.known_features_to_floats(train=True), [[0, 0], [1, 0], [1, 0], [0, 0]])
        np.testing.assert_array_equal(ds.known_features_to_floats(train=False), [[0, 1], [1, 0]])

    def test_known_features_to_floats_numeric_only(self):
        ds = _make_ts_dataset(60, extra_float_col=True, test_len=10)
        for train, frame in [(True, ds.train_data), (False, ds.test_data)]:
            features = ds.known_features_to_floats(train=train)
            np.testing.assert_array_equal(features, frame[["extra_float"]].to_numpy())

    def test_known_features_to_floats_without_regressors(self):
        ds = _make_ts_dataset(60, test_len=10)
        assert ds.known_features_to_floats(train=True).shape == (50, 0)
        assert ds.known_features_to_floats(train=False).shape == (10, 0)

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

    def test_prettify_preserves_series_name(self):
        ds = _make_ts_dataset(test_len=3)
        pred = pd.Series([1, 2, 3], name="forecast")
        result = ds.prettify_prediction(pred)
        assert pred.name == "forecast"
        assert ds.target_names[0] in result.columns

    def test_prettify_reuses_predictions_across_test_windows(self):
        first = _make_ts_dataset(n=30, test_len=3)
        second = _make_ts_dataset(n=40, test_len=3)
        pred = pd.DataFrame({"target_0": [1, 2, 3]}, index=[10, 11, 12])
        original = pred.copy()

        first_result = first.prettify_prediction(pred)
        second_result = second.prettify_prediction(pred)

        pd.testing.assert_series_equal(first_result["date"], first.test_data["date"])
        pd.testing.assert_series_equal(second_result["date"], second.test_data["date"])
        pd.testing.assert_frame_equal(pred, original)

    def test_prettify_no_test_dataframe_preserves_input(self):
        from flaml.automl.time_series.ts_data import TimeSeriesDataset

        df, targets = _make_daily_df(30)
        ds = TimeSeriesDataset(df, "date", targets[0])
        pred = pd.DataFrame({"target_0": [1, 2, 3]})
        original = pred.copy()
        result = ds.prettify_prediction(pred)
        assert ds.time_col in result.columns
        pd.testing.assert_frame_equal(pred, original)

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

    def test_enrich_non_fourier_time_keeps_calendar_values(self):
        # without the Fourier encoding, the calendar features are the raw values, as floats; going
        # through fourier_series turned each integer into sin 0 and cos 1, i.e. constants
        from flaml.automl.time_series.ts_data import enrich_dataframe

        dates = pd.date_range("2020-01-01", periods=400, freq="D")
        result = enrich_dataframe(pd.DataFrame({"time": dates}), 0, remove_constants=True, fourier_time=False)
        features = result.drop(columns="time")
        assert sorted(features.columns) == ["time_dayofweek", "time_dayofyear", "time_month", "time_quarter"]
        assert (features.dtypes == float).all()
        assert features["time_month"].tolist() == dates.month.astype(float).tolist()
        assert features["time_dayofweek"].tolist() == dates.dayofweek.astype(float).tolist()
        assert features.nunique().to_dict() == {
            "time_month": 12,
            "time_dayofweek": 7,
            "time_dayofyear": 366,
            "time_quarter": 4,
        }

    def test_enrich_keeps_user_columns_named_like_calendar_features(self):
        # a regressor that happens to have a generated feature's name is kept, not duplicated
        from flaml.automl.time_series.ts_data import enrich_dataframe

        dates = pd.date_range("2020-01-01", periods=400, freq="D")
        user = np.arange(400.0) + 100
        df = pd.DataFrame({"time": dates, "time_month": user, "time_sin1": user})
        result = enrich_dataframe(df, 2, remove_constants=True, fourier_time=False)
        assert result.columns.is_unique
        assert result["time_month"].tolist() == user.tolist()
        assert result["time_sin1"].tolist() == user.tolist()
        assert {"time_dayofweek", "time_dayofyear", "time_quarter", "time_cos1"} <= set(result.columns)

    def test_enrich_distinguishes_input_columns_from_others(self):
        # a training column missing at prediction time isn't replaced by calendar values, and a column the
        # model wasn't trained on doesn't stand in for the calendar feature of its name
        from flaml.automl.time_series.ts_data import enrich_dataframe

        dates = pd.date_range("2020-01-01", periods=40, freq="D")
        df = pd.DataFrame({"time": dates, "time_quarter": 1000.0, "time_dayofweek": 1000.0, "other": 1000.0})
        result = enrich_dataframe(df, 0, fourier_time=False, input_columns=["time", "time_month", "time_quarter"])
        assert "time_month" not in result.columns
        assert (result[["time_quarter", "other"]] == 1000.0).all(axis=None)
        assert result["time_dayofweek"].tolist() == dates.dayofweek.tolist()

    def test_enrich_adds_legacy_features_a_model_requires(self):
        # models saved when date_feature_dict returned Fourier pairs of the integers ask for them by name
        from flaml.automl.time_series.ts_data import enrich_dataframe

        dates = pd.date_range("2020-01-01", periods=40, freq="D")
        df = pd.DataFrame({"time": dates})
        result = enrich_dataframe(df, 0, fourier_time=False, required_columns=["time_month_sin", "time_hour_cos"])
        assert np.allclose(result["time_month_sin"], np.sin(2 * math.pi * dates.month))
        assert result["time_hour_cos"].tolist() == [1.0] * 40
        assert "time_month" in result.columns
        assert not {"time_month_cos", "time_hour_sin"} & set(result.columns)
        assert "time_month_sin" not in enrich_dataframe(df, 0, fourier_time=False).columns

    def test_enrich_computes_only_the_legacy_features_a_model_requires(self, monkeypatch):
        from flaml.automl.time_series import ts_data

        computed = []
        fourier_series = ts_data.fourier_series

        def counted(feature, name):
            computed.append(name)
            return fourier_series(feature, name)

        monkeypatch.setattr(ts_data, "fourier_series", counted)
        df = pd.DataFrame({"time": pd.date_range("2020-01-01", periods=40, freq="D"), "time_hour_sin": 1.0})
        # a new model requires raw values, and time_hour_sin is a regressor
        ts_data.enrich_dataframe(df, 0, fourier_time=False, required_columns=["time_month", "time_hour_sin"])
        assert computed == []
        ts_data.enrich_dataframe(df, 0, fourier_time=False, required_columns=["time_month_cos", "time_hour_sin"])
        assert computed == ["time_month"]

    @pytest.mark.parametrize("user_regressors_saved", [False, True])
    @pytest.mark.parametrize("regressor", ["date_month", "date_hour_cos"])
    def test_model_saved_before_input_columns_keeps_its_user_regressors(self, regressor, user_regressors_saved):
        # ARIMA recorded its user regressors before enrichment, so they are all inputs, also one whose name
        # enrichment generates (it dropped the constant date_hour_cos of daily data). A model saved before
        # it recorded them still has its training data
        from flaml.automl.time_series.ts_data import TimeSeriesDataset
        from flaml.automl.time_series.ts_model import ARIMA

        est = ARIMA(task="ts_forecast", p=1, d=0, q=0, fourier_time_features=False, monthly_fourier_degree=0)
        est.time_col, est.target_names, est.regressors = "date", ["y"], [regressor, "date_quarter_sin"]
        dates = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=5, freq="D")})
        est.X_train = TimeSeriesDataset(dates.assign(y=1.0, **{regressor: 1000.0}), "date", "y")
        if user_regressors_saved:
            est.user_regressors = [regressor]
        else:
            # the constructor sets it, but unpickling a saved model doesn't call the constructor
            del est.user_regressors
        result = est.enrich(dates)
        assert regressor not in result.columns and {"date_quarter", "date_quarter_sin"} <= set(result.columns)
        # given for prediction, it keeps its values, but the calendar feature doesn't come from the user
        result = est.enrich(dates.assign(date_quarter_sin=1000.0, **{regressor: 1000.0}))
        assert (result[regressor] == 1000.0).all() and result["date_quarter_sin"].abs().max() < 1

    # calendar features an earlier version generated, which a model saved by it requires by name
    LEGACY_GENERATED = ["date_month_sin", "date_month_cos", "date_dayofweek_sin", "date_cos1", "date_sin1"]

    def _assert_rebuilds_legacy_generated_features(self, est):
        dates = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=5, freq="D")})
        result = est.enrich(dates)
        assert set(self.LEGACY_GENERATED) <= set(result.columns)
        # date_month was never a generated name before, so it was an input
        assert "date_month" not in result.columns
        # given for prediction, the input keeps its values, and the others are still generated
        given = est.enrich(dates.assign(**dict.fromkeys([*self.LEGACY_GENERATED, "date_month"], 1000.0)))
        assert (given["date_month"] == 1000.0).all()
        pd.testing.assert_frame_equal(given[self.LEGACY_GENERATED], result[self.LEGACY_GENERATED])

    @pytest.mark.parametrize("fourier_time_features", [False, True])
    def test_model_saved_before_input_columns_rebuilds_tcn_generated_features(self, fourier_time_features):
        # an earlier TCN enriched before the base fit, so its user regressors include the calendar features of
        # that time, and it keeps their names in feature_cols. They are generated again for a timestamp-only
        # frame, and only the genuine input stays reserved
        pytest.importorskip("torch")
        pytest.importorskip("pytorch_lightning")
        from flaml.automl.time_series.tcn import TCNEstimator

        est = TCNEstimator(task="ts_forecast", fourier_time_features=fourier_time_features, monthly_fourier_degree=1)
        est.time_col, est.target_names = "date", ["y"]
        est.user_regressors = [*self.LEGACY_GENERATED, "date_month"]
        est.feature_cols = self.LEGACY_GENERATED
        self._assert_rebuilds_legacy_generated_features(est)

    @pytest.mark.parametrize("fourier_time_features", [False, True])
    @pytest.mark.parametrize("user_regressors_saved", [False, True])
    def test_model_saved_before_input_columns_rebuilds_prophet_generated_features(
        self, fourier_time_features, user_regressors_saved
    ):
        # an earlier Prophet also enriched before the base fit, but it has no feature_cols: the fitted model
        # keeps the regressor names in extra_regressors. A stand-in for the fitted model is enough, so this
        # runs without the prophet package. Without user_regressors, extra_regressors is the only source
        from types import SimpleNamespace

        from flaml.automl.time_series.ts_model import Prophet as ProphetEst

        est = ProphetEst(task="ts_forecast", fourier_time_features=fourier_time_features, monthly_fourier_degree=1)
        est.time_col, est.target_names = "date", ["y"]
        regressors = [*self.LEGACY_GENERATED, "date_month"]
        est._model = SimpleNamespace(extra_regressors={name: {} for name in regressors})
        if user_regressors_saved:
            est.user_regressors = regressors
        else:
            # the constructor sets it, but unpickling a saved model doesn't call the constructor
            del est.user_regressors
            assert not hasattr(est, "user_regressors")
        assert getattr(est, "feature_cols", None) is None
        self._assert_rebuilds_legacy_generated_features(est)

    def test_prophet_fit_again_drops_the_regressors_of_the_saved_model(self, monkeypatch):
        # a stand-in for the prophet package that records the regressors, so this runs without it
        import sys
        from types import SimpleNamespace

        from flaml.automl.time_series.ts_data import TimeSeriesDataset
        from flaml.automl.time_series.ts_model import Prophet as ProphetEst

        class FakeProphet:
            def __init__(self, **params):
                self.extra_regressors = {}

            def add_regressor(self, name):
                self.extra_regressors[name] = {}

            def fit(self, df):
                assert set(self.extra_regressors) <= set(df.columns)

        monkeypatch.setitem(sys.modules, "prophet", SimpleNamespace(Prophet=FakeProphet))
        params = {"fourier_time_features": False, "monthly_fourier_degree": 0}
        dates = pd.date_range("2020-01-01", periods=60, freq="D")
        data = TimeSeriesDataset(pd.DataFrame({"date": dates, "x": range(60), "y": 1.0}), "date", "y")
        new = ProphetEst(task="ts_forecast", **params)
        new.fit(data)

        saved = ProphetEst(task="ts_forecast", **params)
        saved.time_col, saved.target_names = "date", ["y"]
        saved.user_regressors = ["x", "date_month_sin", "date_month_cos", "date_hour_cos"]
        saved._model = SimpleNamespace(extra_regressors=dict.fromkeys(saved.user_regressors, {}))
        saved.fit(data)
        assert set(saved._model.extra_regressors) == set(new._model.extra_regressors)

    @pytest.mark.parametrize("fourier_time_features", [False, True])
    def test_model_saved_before_input_columns_rebuilds_features_of_every_date(self, fourier_time_features):
        # an earlier Prophet also generated features for the other date columns of the training data
        from types import SimpleNamespace

        from flaml.automl.time_series.ts_model import Prophet as ProphetEst

        est = ProphetEst(task="ts_forecast", fourier_time_features=fourier_time_features, monthly_fourier_degree=0)
        est.time_col, est.user_regressors = "date", ["date_month_sin", "start", "start_month_sin"]
        est._model = SimpleNamespace(extra_regressors=dict.fromkeys(est.user_regressors, {}))
        dates = pd.date_range("2020-01-01", periods=5, freq="D")
        result = est.enrich(pd.DataFrame({"date": dates, "start": dates}))
        assert {"date_month_sin", "start_month_sin"} <= set(result.columns)
        # the timestamps can also be a Series
        assert "date_month_sin" in est.enrich(pd.Series(dates, name="date")).columns

    @pytest.mark.parametrize("saved", ["user_regressors", "X_train", "extra_regressors"])
    def test_model_saved_before_input_columns_ignores_new_date_columns(self, saved):
        # the training data had no date column named start, so start_month_sin was an input
        from types import SimpleNamespace

        from flaml.automl.time_series.ts_data import TimeSeriesDataset
        from flaml.automl.time_series.ts_model import Prophet as ProphetEst

        est = ProphetEst(task="ts_forecast", fourier_time_features=True, monthly_fourier_degree=0)
        est.time_col, est.target_names = "date", ["y"]
        regressors = ["date_month_sin", "start_month_sin"]
        dates = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=5, freq="D")})
        est._model = SimpleNamespace(extra_regressors=dict.fromkeys(regressors, {}))
        if saved == "user_regressors":
            est.user_regressors = regressors
        else:
            del est.user_regressors
        if saved == "X_train":
            est.X_train = TimeSeriesDataset(dates.assign(y=1.0, **dict.fromkeys(regressors, 0.5)), "date", "y")
        future = dates.assign(start=dates["date"])
        result = est.enrich(future.assign(**dict.fromkeys(regressors, 1000.0)))
        assert (result["start_month_sin"] == 1000.0).all()
        assert result["date_month_sin"].abs().max() <= 1
        # if it is missing, it isn't made up from the new dates
        assert "start_month_sin" not in est.enrich(future).columns

    @pytest.mark.parametrize("target_names", [["date_month"], "date_month"])
    def test_model_saved_before_input_columns_keeps_its_target(self, target_names):
        # the target of a saved model (ARIMA has its name as a string) is not synthesized as a calendar
        # feature for a timestamp-only test partition, also when its name is one (date_month)
        from flaml.automl.time_series.ts_data import TimeSeriesDataset
        from flaml.automl.time_series.ts_model import ARIMA

        est = ARIMA(task="ts_forecast", p=1, d=0, q=0, fourier_time_features=False, monthly_fourier_degree=0)
        est.time_col, est.target_names = "date", target_names
        train = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=31, freq="D"), "date_month": 5.0})
        test = pd.DataFrame({"date": pd.date_range("2020-02-01", periods=2, freq="D")})
        result = est.enrich(TimeSeriesDataset(train, time_col="date", target_names=["date_month"], test_data=test))
        assert (result.train_data["date_month"] == 5.0).all()
        assert "date_month" not in result.test_data.columns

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
    def test_non_fourier_calendar_features_are_known_reals(self):
        # TCN uses time_varying_known_reals as its features, and integer columns would be categoricals
        from flaml.automl.time_series.ts_data import enrich_dataset

        ds = _make_ts_dataset(60, test_len=10)
        result = enrich_dataset(ds, remove_constants=True, fourier_time=False)
        calendar = {c for c in result.train_data.columns if c.startswith(f"{ds.time_col}_")}
        # 50 training days in January and February 2020: the quarter is constant
        assert calendar == {"date_month", "date_dayofweek", "date_dayofyear"}
        assert calendar <= set(result.time_varying_known_reals)
        assert not calendar & set(result.time_varying_known_categoricals)

    @pytest.mark.parametrize("input_columns", [None, ["date"]], ids=["default", "without_target"])
    @pytest.mark.parametrize("fourier_time, target", [(False, "date_month"), (True, "date_month_sin")])
    def test_target_named_like_a_calendar_feature_is_not_generated(self, fourier_time, target, input_columns):
        # a test partition with only timestamps has no labels, so enrichment must not make them up
        from flaml.automl.time_series.ts_data import TimeSeriesDataset, enrich_dataset

        train = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=31, freq="D"), target: 5.0})
        test = pd.DataFrame({"date": pd.date_range("2020-02-01", periods=2, freq="D")})
        ds = TimeSeriesDataset(train, time_col="date", target_names=target, test_data=test)
        result = enrich_dataset(ds, fourier_degree=1, fourier_time=fourier_time, input_columns=input_columns)
        assert (result.train_data[target] == 5.0).all()
        assert target not in result.test_data.columns
        # both partitions still get the other calendar features
        assert set(result.train_data.columns) - {target} == set(result.test_data.columns)
        assert len(result.test_data.columns) > 1

    @pytest.mark.parametrize("partition", ["train_data", "test_data"])
    @pytest.mark.parametrize("fourier_time, feature", [(False, "date_month"), (True, "date_month_sin")])
    def test_feature_of_one_partition_is_not_generated_in_the_other(self, fourier_time, feature, partition):
        # otherwise the feature would have the user's values in one partition and calendar values in the other
        from flaml.automl.time_series.ts_data import enrich_dataset

        ds = _make_ts_dataset(60, test_len=10)
        getattr(ds, partition)[feature] = 1000.0
        result = enrich_dataset(ds, fourier_degree=1, fourier_time=fourier_time)
        other = result.test_data if partition == "train_data" else result.train_data
        assert (getattr(result, partition)[feature] == 1000.0).all()
        assert feature not in other.columns
        # both partitions still get the other calendar features
        assert set(getattr(result, partition).columns) - {feature} == set(other.columns)
        assert "date_dayofweek" in other.columns or "date_dayofweek_sin" in other.columns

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

    @pytest.mark.parametrize("dtype", ["object", "category"])
    def test_transform_keeps_fit_time_category_codes(self, dtype):
        from flaml.automl.time_series.ts_data import DataTransformerTS

        df = pd.DataFrame(
            {
                "date": pd.date_range("2020-01-01", periods=6, freq="D"),
                "promo": pd.Series(["no", "yes"] * 3, dtype=dtype),
            }
        )
        transformer = DataTransformerTS("date", "target")
        train = transformer.fit_transform(df)
        # The horizon holds only one of the two training categories.
        future = df[df["promo"] == "yes"].assign(promo=lambda x: x["promo"].astype(str).astype(dtype))
        codes = transformer.transform(future)["promo"].cat.codes
        assert codes.tolist() == train["promo"].cat.codes[future.index].tolist()

    def test_transform_unseen_category_warns_and_maps_to_nan(self):
        from flaml.automl.time_series.ts_data import DataTransformerTS

        dates = pd.date_range("2020-01-01", periods=6, freq="D")
        transformer = DataTransformerTS("date", "target")
        transformer.fit(pd.DataFrame({"date": dates, "promo": ["no", "yes"] * 3}))

        future = pd.DataFrame({"date": dates[:3], "promo": ["yes", "maybe", None]})
        with pytest.warns(UserWarning, match=r"'promo' contains values unseen at fit time \(e.g. \['maybe'\]\)"):
            out = transformer.transform(future)
        assert out["promo"].tolist() == ["yes", "__NAN__", "__NAN__"]

        # Missing values are not unseen categories.
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            out = transformer.transform(future.iloc[[0, 2]])
        assert out["promo"].tolist() == ["yes", "__NAN__"]

    @pytest.mark.skipif(not _can_import("statsmodels"), reason="statsmodels not installed")
    @pytest.mark.parametrize(
        "name, params",
        [
            ("ARIMA", {"p": 1, "d": 0, "q": 1}),
            ("SARIMAX", {"p": 1, "d": 0, "q": 0, "P": 0, "D": 0, "Q": 0, "s": 7}),
            (
                "HoltWinters",
                {"damped_trend": False, "trend": "add", "seasonal": None, "use_boxcox": False, "seasonal_periods": 7},
            ),
            ("Naive", {}),
        ],
    )
    def test_unseen_category_warns_after_fitting_a_forecaster(self, name, params):
        """Fitting must not leave a warning filter behind that hides the unseen-category warning."""
        from flaml.automl.time_series import ts_model
        from flaml.automl.time_series.ts_data import DataTransformerTS

        dates = pd.date_range("2020-01-01", periods=6, freq="D")
        transformer = DataTransformerTS("date", "target")
        transformer.fit(pd.DataFrame({"date": dates, "promo": ["no", "yes"] * 3}))
        estimator = getattr(ts_model, name)(task="ts_forecast", **params)
        dataset = _make_ts_dataset(n=60, test_len=10)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            estimator.fit(dataset, dataset.y_train)
            transformer.transform(pd.DataFrame({"date": dates[:1], "promo": ["maybe"]}))
            for message in EXPECTED_STATSMODELS_WARNINGS:
                warnings.warn_explicit(message, UserWarning, "model.py", 1, module="statsmodels.tsa.model")
            other = {
                "Non-stationary starting autoregressive parameters found.": "statsmodels.tsa.model",
                "Non-invertible starting MA parameters found.": "statsmodels.tsa.model",
                "another library": "another_library",
            }
            for message, module in other.items():
                warnings.warn_explicit(message, UserWarning, "model.py", 1, module=module)
        messages = [str(w.message) for w in caught]
        assert len([m for m in messages if "unseen at fit time" in m]) == 1
        assert not set(EXPECTED_STATSMODELS_WARNINGS) & set(messages)
        assert set(other) <= set(messages)

    def test_tft_hides_only_expected_lightning_warnings(self):
        from flaml.automl.time_series.tft import _ignore_expected_lightning_warnings

        expected = [
            "Attribute 'loss' is an instance of `nn.Module` and is already saved during checkpointing.",
            "The 'val_dataloader' does not have many workers which may be a bottleneck.",
            "The number of training batches (2) is smaller than the logging interval Trainer(log_every_n_steps=50).",
            "`isinstance(treespec, LeafSpec)` is deprecated, use `isinstance(treespec, TreeSpec)`",
        ]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _ignore_expected_lightning_warnings()
            for message in expected + ["another diagnostic"]:
                warnings.warn_explicit(message, UserWarning, "trainer.py", 1, module="lightning.pytorch.trainer")
            warnings.warn_explicit("another library", UserWarning, "model.py", 1, module="another_library")
        assert [str(w.message) for w in caught] == ["another diagnostic", "another library"]

    @pytest.mark.skipif(not _can_import("statsmodels"), reason="statsmodels not installed")
    def test_unseen_category_warns_after_overlapping_fits(self):
        """Fit A starts, fit B starts, A returns, B returns: the warning must still be visible."""
        from flaml.automl.time_series.ts_data import DataTransformerTS
        from flaml.automl.time_series.ts_model import Naive

        dates = pd.date_range("2020-01-01", periods=6, freq="D")
        transformer = DataTransformerTS("date", "target")
        transformer.fit(pd.DataFrame({"date": dates, "promo": ["no", "yes"] * 3}))
        dataset = _make_ts_dataset(n=60, test_len=10)
        fit_a, fit_b = Naive(task="ts_forecast"), Naive(task="ts_forecast")
        b_started, a_returned = threading.Event(), threading.Event()
        thread_b = threading.Thread(target=fit_b.fit, args=(dataset, dataset.y_train), daemon=True)
        preprocess_a, preprocess_b = fit_a.joint_preprocess, fit_b.joint_preprocess

        def start_b_inside_a(*args):
            thread_b.start()
            assert b_started.wait(30)
            return preprocess_a(*args)

        def hold_b_until_a_returns(*args):
            b_started.set()
            assert a_returned.wait(30)
            return preprocess_b(*args)

        fit_a.joint_preprocess, fit_b.joint_preprocess = start_b_inside_a, hold_b_until_a_returns
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                fit_a.fit(dataset, dataset.y_train)
            finally:
                a_returned.set()
            thread_b.join(30)
            assert fit_b._model is not None
            transformer.transform(pd.DataFrame({"date": dates[:1], "promo": ["maybe"]}))
        assert len([w for w in caught if "unseen at fit time" in str(w.message)]) == 1

    def test_autofe_transform_keeps_unseen_apart_from_missing(self):
        """AutoFE's encoder gives unseen and missing values different codes, so both must reach it."""
        from flaml.automl.time_series.ts_data import DataTransformerTS

        dates = pd.date_range("2020-01-01", periods=6, freq="D")
        transformer = DataTransformerTS("date", "target")
        train = transformer.fit_transform(
            pd.DataFrame({"date": dates, "promo": ["no", "yes"] * 3}), preserve_features=True
        )

        out = transformer.transform(pd.DataFrame({"date": dates[:2], "promo": ["maybe", None]}))
        assert out[train.columns[1]].isna().tolist() == [False, True]

    def test_transform_without_stored_categories(self):
        """Transformers pickled before the categories were stored can still transform."""
        from flaml.automl.time_series.ts_data import DataTransformerTS

        df = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=6, freq="D"), "promo": ["no", "yes"] * 3})
        transformer = DataTransformerTS("date", "target")
        transformer.fit(df)
        transformer.__dict__.pop("_cat_dtypes", None)
        assert transformer.transform(df)["promo"].tolist() == df["promo"].tolist()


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

    def test_dataframe_targets_follow_feature_rows(self):
        from flaml.automl.time_series.ts_data import TimeSeriesDataset

        X = pd.DataFrame({"time": pd.date_range("2020-01-01", periods=3)}, index=[10, 20, 30])
        y = pd.DataFrame({"sales": [1, 2, 3], "cost": [4, 5, 6]})
        original = y.copy()

        result = TimeSeriesDataset.to_dataframe(X, y, ["sales", "cost"], "time")

        pd.testing.assert_frame_equal(result, X.assign(sales=[1, 2, 3], cost=[4, 5, 6]))
        pd.testing.assert_frame_equal(y, original)

    def test_dataframe_and_series_targets_use_same_order(self):
        from flaml.automl.time_series.ts_data import normalize_ts_data

        X = pd.DataFrame({"time": pd.date_range("2020-01-01", periods=3)}, index=[2, 0, 1])
        y = pd.Series([10, 20, 30], name="sales")
        expected = normalize_ts_data(X, ["sales"], "time", y)
        result = normalize_ts_data(X, ["sales"], "time", y.to_frame())
        pd.testing.assert_frame_equal(result, expected)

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

    @pytest.mark.skipif(
        not _can_import("statsmodels"),
        reason="statsmodels not installed",
    )
    def test_regressor_named_like_a_calendar_feature(self):
        from flaml.automl.time_series.ts_data import TimeSeriesDataset
        from flaml.automl.time_series.ts_model import SARIMAX

        df, targets = _make_daily_df(80)
        df["date_month"] = np.random.randn(80)
        ds = TimeSeriesDataset(df.iloc[:70], "date", targets, test_data=df.iloc[70:].reset_index(drop=True))
        est = SARIMAX(task="ts_forecast", p=1, d=0, q=0, P=0, D=0, Q=0, s=7, fourier_time_features=0)
        est.fit(ds, budget=10)
        assert est.regressors.count("date_month") == 1
        assert len(est.predict(ds)) == 10
        # without the regressor, prediction doesn't fill it in with calendar months
        assert "date_month" not in est.enrich(df[["date"]].iloc[70:]).columns

    @pytest.mark.skipif(
        not _can_import("statsmodels"),
        reason="statsmodels not installed",
    )
    @pytest.mark.parametrize("fourier_time_features, column", [(0, "date_month"), (1, "date_month_sin")])
    # what models saved by earlier versions lack
    @pytest.mark.parametrize(
        "missing",
        [
            (),
            ("_input_columns",),
            ("_input_columns", "user_regressors"),
            ("_input_columns", "user_regressors", "X_train"),
        ],
    )
    def test_column_only_in_the_prediction_data_is_ignored(self, fourier_time_features, column, missing, monkeypatch):
        # it doesn't stand in for the calendar feature of that name, which the model was trained on
        from flaml.automl.time_series.ts_data import TimeSeriesDataset
        from flaml.automl.time_series.ts_model import SARIMAX

        ds = _make_ts_dataset(80, test_len=10)
        params = dict(p=1, d=0, q=0, P=0, D=0, Q=0, s=7, monthly_fourier_degree=0)
        est = SARIMAX(task="ts_forecast", fourier_time_features=fourier_time_features, **params)
        with monkeypatch.context() as earlier:
            if not fourier_time_features and "X_train" in missing:
                _use_earlier_calendar_features(earlier)
                column = "date_month_sin"
            est.fit(ds, budget=10)
        assert column in est.regressors
        for attribute in missing:
            delattr(est, attribute)
        expected = est.predict(ds)
        future = ds.test_data[["date"]].assign(**{column: 1000.0, "other": 1.0})
        assert np.allclose(est.predict(future), expected)
        assert np.allclose(
            est.predict(TimeSeriesDataset(ds.train_data, "date", ds.target_names, None, future)), expected
        )
        # a column that no calendar feature is named like stays
        assert "other" in est.enrich(future).columns

    @pytest.mark.skipif(
        not _can_import("statsmodels"),
        reason="statsmodels not installed",
    )
    @pytest.mark.parametrize("target", ["y", ""], ids=["named_target", "empty_target_name"])
    # the calendar feature date_hour_cos is constant for daily data, so ARIMA drops it and takes the user's
    @pytest.mark.parametrize("regressors", [[], ["price"], ["date_hour_cos"]], ids=lambda x: "_".join(x) or "none")
    @pytest.mark.parametrize(
        "fourier_time_features, missing",
        [
            (0, ()),
            (0, ("_input_columns",)),
            (0, ("_input_columns", "user_regressors")),
            (0, ("_input_columns", "user_regressors", "X_train")),
            (1, ()),
            (1, ("_input_columns", "user_regressors")),
            (1, ("_input_columns", "user_regressors", "X_train")),
        ],
    )
    def test_saved_model_forecasts_after_a_gap(self, fourier_time_features, regressors, missing, target, monkeypatch):
        # calendar features are generated for the days in between, but the user's regressor isn't known there
        from flaml.automl.time_series.ts_data import TimeSeriesDataset
        from flaml.automl.time_series.ts_model import ARIMA

        rng = np.random.default_rng(0)
        df = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=70, freq="D"), target: rng.normal(size=70)})
        df = df.assign(**{column: rng.normal(size=70) for column in regressors})
        params = dict(p=1, d=0, q=0, monthly_fourier_degree=0, fourier_time_features=fourier_time_features)
        est = ARIMA(task="ts_forecast", **params)
        with monkeypatch.context() as earlier:
            if not fourier_time_features and "X_train" in missing:
                _use_earlier_calendar_features(earlier)
            est.fit(TimeSeriesDataset(df.iloc[:60], "date", target), budget=10)
            future = df.iloc[60:].drop(columns=target)
            expected = est.predict(future).to_numpy()
        assert set(est.regressors) > set(regressors)
        for attribute in missing:
            delattr(est, attribute)
        assert np.allclose(est.predict(future), expected)
        if regressors:
            with pytest.raises(ValueError, match="Exogenous values are required for every period"):
                est.predict(future.iloc[4:7])
        else:
            assert np.allclose(est.predict(future.iloc[4:7]), expected[4:7])

    @pytest.mark.skipif(
        not _can_import("statsmodels"),
        reason="statsmodels not installed",
    )
    @pytest.mark.parametrize("estimator", ["ARIMA", "SARIMAX"])
    def test_saved_model_keeps_an_input_with_calendar_values(self, estimator, monkeypatch):
        # earlier versions never generated date_month, so it was given, even if it is the calendar month
        from flaml.automl.time_series import ts_model
        from flaml.automl.time_series.ts_data import TimeSeriesDataset

        dates = pd.date_range("2024-01-01", periods=70, freq="D")
        df = pd.DataFrame({"date": dates, "y": np.random.default_rng(0).normal(size=70), "date_month": dates.month})
        params = dict(p=1, d=0, q=0, monthly_fourier_degree=0, fourier_time_features=0)
        if estimator == "SARIMAX":
            params.update(P=0, D=0, Q=0, s=7)
        est = getattr(ts_model, estimator)(task="ts_forecast", **params)
        future = df.iloc[60:].drop(columns="y").assign(date_month=np.arange(10.0))
        with monkeypatch.context() as earlier:
            _use_earlier_calendar_features(earlier)
            est.fit(TimeSeriesDataset(df.iloc[:60], "date", "y"), budget=10)
            expected = est.predict(future).to_numpy()
        assert {"date_month", "date_dayofweek_sin"} <= set(est.regressors)
        for attribute in ("_input_columns", "user_regressors", "X_train"):
            delattr(est, attribute)
        assert np.allclose(est.predict(future), expected)
        with pytest.raises(ValueError, match="Exogenous values are required for every period"):
            est.predict(future.iloc[4:7])

    @pytest.mark.skipif(
        not _can_import("statsmodels"),
        reason="statsmodels not installed",
    )
    @pytest.mark.parametrize("fourier_time_features", [0, 1])
    def test_saved_arima_keeps_an_input_named_like_a_dropped_feature(self, fourier_time_features, monkeypatch):
        # ARIMA drops date_hour_sin, which is 0 for daily data, so it was given, even if it is almost 0
        from flaml.automl.time_series.ts_data import TimeSeriesDataset
        from flaml.automl.time_series.ts_model import ARIMA

        rng = np.random.default_rng(0)
        df = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=70, freq="D"), "y": rng.normal(size=70)})
        df["date_hour_sin"] = 1e-10 * rng.normal(size=70)
        params = dict(p=1, d=0, q=0, monthly_fourier_degree=0, fourier_time_features=fourier_time_features)
        est = ARIMA(task="ts_forecast", **params)
        future = df.iloc[60:].drop(columns="y")
        with monkeypatch.context() as earlier:
            if not fourier_time_features:
                _use_earlier_calendar_features(earlier)
            est.fit(TimeSeriesDataset(df.iloc[:60], "date", "y"), budget=10)
            expected = est.predict(future).to_numpy()
        assert {"date_hour_sin", "date_dayofweek_sin"} <= set(est.regressors)
        for attribute in ("_input_columns", "user_regressors", "X_train"):
            delattr(est, attribute)
        assert np.allclose(est.predict(future), expected)
        with pytest.raises(ValueError, match="Exogenous values are required for every period"):
            est.predict(future.iloc[4:7])

    @pytest.mark.skipif(
        not _can_import("statsmodels"),
        reason="statsmodels not installed",
    )
    def test_saved_arima_generates_constant_monthly_features(self):
        # ARIMA keeps them, unlike the other calendar features: they are constant for month starts
        from flaml.automl.time_series.ts_data import TimeSeriesDataset
        from flaml.automl.time_series.ts_model import ARIMA

        dates = pd.date_range("2019-01-01", periods=70, freq="MS")
        df = pd.DataFrame({"date": dates, "y": np.random.default_rng(0).normal(size=70)})
        est = ARIMA(task="ts_forecast", p=1, d=0, q=0, monthly_fourier_degree=1, fourier_time_features=1)
        est.fit(TimeSeriesDataset(df.iloc[:60], "date", "y"), budget=10)
        exog = est._model.model.data.orig_exog
        assert any(exog[column].nunique() == 1 for column in exog)
        future = df.iloc[60:].drop(columns="y")
        expected = est.predict(future).to_numpy()
        for attribute in ("_input_columns", "user_regressors", "X_train"):
            delattr(est, attribute)
        assert np.allclose(est.predict(future), expected)
        assert np.allclose(est.predict(future.iloc[4:7]), expected[4:7])

    @pytest.mark.skipif(
        not _can_import("statsmodels"),
        reason="statsmodels not installed",
    )
    def test_non_fourier_calendar_features_keep_an_intercept(self):
        # the cosines of whole turns used to be a constant regressor; the raw calendar values aren't
        from flaml.automl.time_series.ts_data import TimeSeriesDataset
        from flaml.automl.time_series.ts_model import SARIMAX

        dates = pd.date_range("2020-01-01", periods=400, freq="D")
        df = pd.DataFrame({"date": dates, "y": 5.0})
        ds = TimeSeriesDataset(df.iloc[:380], "date", "y", test_data=df.iloc[380:].reset_index(drop=True))
        params = dict(p=0, d=0, q=0, P=0, D=0, Q=0, s=7, monthly_fourier_degree=0, fourier_time_features=0)
        est = SARIMAX(task="ts_forecast", **params)
        est.fit(ds, budget=10)
        assert np.allclose(est.predict(ds), 5.0, atol=0.25)  # without the constant: 3 to 4.7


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
    @pytest.mark.parametrize("minimum, expected", [(-1.0, "add"), (0.0, "add"), (1.0, "mul")])
    def test_multiplicative_components_require_positive_targets(self, minimum, expected):
        from flaml.automl.time_series.ts_model import HoltWinters

        ds = _make_ts_dataset(38, test_len=10)
        ds.train_data[ds.target_names[0]] = np.tile([5.0, 4.0, 3.0, 2.0, minimum, 2.0, 4.0], 4)
        est = HoltWinters(
            task="ts_forecast",
            damped_trend=True,
            trend="mul",
            seasonal="mul",
            use_boxcox=False,
            seasonal_periods=7,
        )
        est.fit(ds, ds.y_train, budget=10)
        assert est.params["seasonal"] == expected
        assert est.params["trend"] == expected
        assert np.isfinite(est.predict(ds)).all()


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
    # a model saved before the input columns were recorded also had no raw calendar features, so the
    # non-Fourier encoding of this version is only tested with them (see
    # test_model_saved_before_input_columns_keeps_a_genuine_regressor for an earlier non-Fourier model)
    @pytest.mark.parametrize(
        "fourier_time_features, saved_before_input_columns", [(False, False), (True, False), (True, True)]
    )
    def test_predict_on_timestamps_after_fit(self, fourier_time_features, saved_before_input_columns):
        # the calendar regressors Prophet was fitted with are generated again for a timestamp-only frame
        from flaml.automl.time_series.ts_data import TimeSeriesDataset
        from flaml.automl.time_series.ts_model import Prophet as ProphetEst

        dates = pd.date_range("2024-01-01", periods=120, freq="D")
        df = pd.DataFrame({"date": dates, "y": np.arange(120.0) + np.sin(np.arange(120))})
        est = ProphetEst(task="ts_forecast", fourier_time_features=fourier_time_features, monthly_fourier_degree=0)
        est.fit(TimeSeriesDataset(df, time_col="date", target_names=["y"]))
        regressors = set(est._model.extra_regressors)
        assert regressors and "date" in est._input_columns and not regressors & set(est._input_columns)
        if saved_before_input_columns:
            # it was also enriched before the base fit recorded its regressors
            del est._input_columns
            est.user_regressors = sorted(regressors)
        future = pd.DataFrame({"date": pd.date_range(dates[-1] + pd.Timedelta(days=1), periods=5)})
        expected = est.predict(future)
        assert len(expected) == 5
        # a column the model wasn't trained on doesn't stand in for the calendar feature of its name
        assert np.allclose(est.predict(future.assign(**dict.fromkeys(regressors, 1000.0))), expected)

    @pytest.mark.skipif(
        not _can_import("prophet"),
        reason="prophet not installed",
    )
    def test_model_saved_before_input_columns_keeps_a_genuine_regressor(self):
        # a Prophet saved before the input columns were recorded: its regressors mix the calendar
        # features of that time, which are generated again, with a genuine input named date_month,
        # which must not be replaced by the calendar month
        from types import SimpleNamespace

        from flaml.automl.time_series.ts_model import Prophet as ProphetEst

        est = ProphetEst(task="ts_forecast", fourier_time_features=False, monthly_fourier_degree=0)
        est.time_col, est.user_regressors = "date", ["date_month", "date_month_sin", "date_month_cos"]
        est._model = SimpleNamespace(extra_regressors={name: {} for name in est.user_regressors})
        result = est.enrich(pd.DataFrame({"date": pd.date_range("2020-01-01", periods=5, freq="D")}))
        assert {"date_month_sin", "date_month_cos"} <= set(result.columns)
        assert "date_month" not in result.columns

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
    def test_long_forecast_uses_predicted_lags(self):
        from sklearn.linear_model import LinearRegression

        from flaml.automl.time_series.sklearn import SklearnWrapper

        # One-step forecasts must carry the previous prediction across blocks.
        X = pd.DataFrame({"constant": np.ones(12)})
        y = pd.Series(np.arange(12, dtype=float), name="target")
        wrapper = SklearnWrapper(LinearRegression, horizon=1, lags=1)
        wrapper.fit(X, y)
        future = pd.DataFrame({"constant": np.ones(1050)}, index=np.arange(12, 1062))

        preds = wrapper.predict(future)

        pd.testing.assert_index_equal(preds.index, future.index)
        np.testing.assert_allclose(preds, future.index)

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
    @pytest.mark.parametrize("power, expected_components", [(1, 1), (2, 2)])
    def test_pca_components(self, power, expected_components):
        from sklearn.linear_model import LinearRegression

        from flaml.automl.time_series.sklearn import SklearnWrapper

        # The linear feature is collinear with the lagged target, whereas the quadratic feature is not.
        t = np.arange(1, 13, dtype=float)
        X = pd.DataFrame({"feat": t**power})
        y = pd.Series(2 * t, name="target")
        wrapper = SklearnWrapper(LinearRegression, horizon=1, lags=1, pca_features=True)
        wrapper.fit(X, y)
        assert wrapper.pca.n_components_ == expected_components
        np.testing.assert_allclose(wrapper.predict(pd.DataFrame({"feat": [13.0**power]})), [26.0])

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

    @pytest.mark.skipif(not _can_import("sklearn"), reason="sklearn not installed")
    @pytest.mark.parametrize("pca_features", [False, True])
    def test_every_step_uses_its_own_regressors(self, pca_features):
        from sklearn.linear_model import LinearRegression

        from flaml.automl.time_series.sklearn import SklearnWrapper

        # The target depends only on the regressors of the same row, so no lag can predict it.
        rng = np.random.default_rng(0)
        X = pd.DataFrame({"a": rng.normal(size=68), "b": rng.integers(0, 5, 68)})
        y = (2 * X["a"] - 3 * X["b"]).rename("target")
        wrapper = SklearnWrapper(LinearRegression, horizon=3, lags=2, pca_features=pca_features)
        wrapper.fit(X[:60], y[:60])
        # 8 rows: two full blocks of 3 steps and a shorter one
        preds = wrapper.predict(X[60:])
        pd.testing.assert_index_equal(preds.index, y[60:].index)
        np.testing.assert_allclose(preds, y[60:], atol=0.02)

    @pytest.mark.skipif(not _can_import("sklearn"), reason="sklearn not installed")
    def test_saved_model_without_target_regressors(self):
        from sklearn.linear_model import LinearRegression

        from flaml.automl.time_series.sklearn import SklearnWrapper, make_lag_features

        rng = np.random.default_rng(0)
        X = pd.DataFrame({"feat": rng.normal(size=60)})
        y = (2 * X["feat"]).rename("target")
        wrapper = SklearnWrapper(LinearRegression, horizon=3, lags=2).fit(X, y)
        # Older versions fit every step on the lag features alone and saved no marker.
        features = make_lag_features(X, y, 2)
        for i, model in enumerate(wrapper.models):
            model.fit(features[: len(X) - i - 2], y[i + 2 :])
        del wrapper._target_regressors

        future = pd.DataFrame({"feat": rng.normal(size=3)})
        first = make_lag_features(pd.concat([X[-2:], future[:1]]), pd.Series([*y[-2:], None], name="target"), 2)
        expected = [model.predict(first)[0] for model in wrapper.models]
        np.testing.assert_allclose(wrapper.predict(future), expected)

    @pytest.mark.skipif(not _can_import("lightgbm"), reason="lightgbm not installed")
    def test_automl_forecast_follows_known_future_regressor(self):
        import pickle

        from flaml import AutoML

        rng = np.random.default_rng(0)
        promo = rng.integers(0, 2, 207).astype(float)
        df = pd.DataFrame({"ds": pd.date_range("2020-01-01", periods=207), "promo": promo})
        df["y"] = 10 + 100 * promo + rng.normal(size=207)
        automl = AutoML()
        automl.fit(
            dataframe=df[:200],
            label="y",
            task="ts_forecast",
            period=7,
            estimator_list=["lgbm"],
            max_iter=5,
            verbose=0,
        )
        future = df.loc[200:, ["ds", "promo"]]
        flipped = future.assign(promo=1 - future["promo"])
        for model in (automl, pickle.loads(pickle.dumps(automl))):
            effect = (model.predict(future) - model.predict(flipped)) * np.where(future["promo"] == 1, 1, -1)
            assert (effect > 50).all(), effect.tolist()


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
