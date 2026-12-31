from test._artifact_paths import artifact_path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import TimeSeriesSplit

from flaml import AutoML
from flaml.automl.time_series.ts_data import TimeSeriesDataset, create_forward_frame


def _make_stock_data(start="2024-01-01", end="2024-12-31", holidays=None):
    """Create a synthetic daily stock price dataset on business days,
    optionally dropping specific holiday dates."""
    dates = pd.bdate_range(start, end)
    if holidays is not None:
        dates = dates[~dates.isin(pd.to_datetime(holidays))]

    rng = np.random.RandomState(42)
    price = 100 + np.cumsum(rng.randn(len(dates)) * 0.5)
    volume = rng.randint(1_000, 10_000, size=len(dates)).astype(float)

    return pd.DataFrame({"ds": dates, "price": price, "volume": volume})


US_HOLIDAYS_2024 = [
    "2024-01-15",  # MLK Day
    "2024-02-19",  # Presidents' Day
    "2024-03-29",  # Good Friday
    "2024-05-27",  # Memorial Day
    "2024-06-19",  # Juneteenth
    "2024-07-04",  # Independence Day
    "2024-09-02",  # Labor Day
    "2024-11-28",  # Thanksgiving
    "2024-12-25",  # Christmas
]


def test_regular_daily():
    """Regular daily data should be inferred directly by pd.infer_freq."""
    dates = pd.date_range("2024-01-01", periods=90, freq="D")
    df = pd.DataFrame({"ds": dates, "y": np.arange(90, dtype=float)})
    ts = TimeSeriesDataset(df, time_col="ds", target_names="y")
    assert ts.frequency == "D"


def test_regular_monthly():
    """Regular month-start data should be inferred as MS."""
    dates = pd.date_range("2024-01-01", periods=24, freq="MS")
    df = pd.DataFrame({"ds": dates, "y": np.arange(24, dtype=float)})
    ts = TimeSeriesDataset(df, time_col="ds", target_names="y")
    assert ts.frequency == "MS"


def test_business_day_no_holidays():
    """Business day data without holiday gaps should be inferred as B."""
    dates = pd.bdate_range("2024-01-01", "2024-06-30")
    df = pd.DataFrame({"ds": dates, "y": np.arange(len(dates), dtype=float)})
    ts = TimeSeriesDataset(df, time_col="ds", target_names="y")
    # ``"24h"`` is what ``pd.infer_freq`` returns on some pandas/OS combos
    # (notably pandas 3.x on Windows) for the same daily cadence that yields
    # ``"D"`` elsewhere. Accept all three forms of "daily-ish".
    assert ts.frequency in ("B", "D", "24h")


def test_business_day_with_holidays():
    """Business day data with holidays removed should still succeed
    via the fallback frequency inference."""
    df = _make_stock_data(holidays=US_HOLIDAYS_2024)
    ts = TimeSeriesDataset(df, time_col="ds", target_names="price")
    assert ts.frequency is not None
    # See ``test_business_day_no_holidays`` for why ``"24h"`` is accepted.
    assert ts.frequency in ("D", "B", "24h")


def test_stock_data_multivariate():
    """Multivariate stock data (price + volume) with holidays should work."""
    df = _make_stock_data(holidays=US_HOLIDAYS_2024)
    ts = TimeSeriesDataset(df, time_col="ds", target_names=["price"])
    assert ts.frequency is not None
    assert "volume" in ts.time_varying_known_reals


def test_unsorted_input():
    """Shuffled rows should still yield a valid frequency."""
    df = _make_stock_data(holidays=US_HOLIDAYS_2024).sample(frac=1, random_state=0)
    ts = TimeSeriesDataset(df, time_col="ds", target_names="price")
    assert ts.frequency is not None


def test_single_timestamp_raises():
    """A single unique timestamp cannot have a frequency inferred."""
    df = pd.DataFrame({"ds": pd.to_datetime(["2024-01-01"]), "y": [1.0]})
    with pytest.raises(AssertionError, match="regular frequency"):
        TimeSeriesDataset(df, time_col="ds", target_names="y")


@pytest.mark.parametrize("estimator_name", ["arima", "sarimax"])
@pytest.mark.parametrize("date_features", [False, True])
@pytest.mark.parametrize("as_steps", [False, True])
def test_statsmodels_irregular_forecast_has_prediction_index(estimator_name, date_features, as_steps):
    from flaml.automl.time_series.ts_model import ARIMA, SARIMAX

    data = _make_stock_data(end="2024-03-01", holidays=US_HOLIDAYS_2024)[["ds", "price"]]
    dataset = TimeSeriesDataset(data, time_col="ds", target_names="price")
    params = {
        "task": "ts_forecast",
        "p": 1,
        "d": 0,
        "q": 0,
        "monthly_fourier_degree": 1 if date_features else 0,
        "fourier_time_features": date_features,
    }
    estimator = ARIMA(**params) if estimator_name == "arima" else SARIMAX(**params, P=0, D=0, Q=0, s=7)
    estimator.fit(dataset, budget=5)
    future = create_forward_frame(estimator.frequency, 5, estimator.end_date, estimator.time_col)
    prediction = estimator.predict(5 if as_steps else future)
    assert len(prediction) == 5
    assert np.isfinite(prediction).all()
    assert prediction.name == "price"
    pd.testing.assert_index_equal(prediction.index, pd.DatetimeIndex(future["ds"]), check_names=False)


@pytest.mark.parametrize("estimator_name", ["arima", "sarimax", "seasonal_naive"])
@pytest.mark.parametrize("last_day", ["2024-03-10", "2024-11-03"])
@pytest.mark.parametrize("as_steps", [False, True])
def test_statsmodels_daily_forecast_preserves_local_calendar(estimator_name, last_day, as_steps):
    from flaml.automl.time_series.ts_model import ARIMA, SARIMAX, SeasonalNaive

    dates = pd.date_range(end=last_day, periods=60, freq="D", tz="America/New_York")
    target = np.arange(60.0) + np.sin(np.arange(60.0))
    data = pd.DataFrame({"ds": dates, "y": target})
    dataset = TimeSeriesDataset(data, time_col="ds", target_names="y")
    params = {"p": 1, "d": 0, "q": 0, "monthly_fourier_degree": 0, "fourier_time_features": False}
    if estimator_name == "arima":
        estimator = ARIMA(**params)
    elif estimator_name == "sarimax":
        estimator = SARIMAX(**params, P=0, D=0, Q=0, s=7)
    else:
        estimator = SeasonalNaive(season=7)
    estimator.fit(dataset)

    expected_dates = pd.date_range(dates[-1], periods=3, freq="D")[1:]
    future = pd.DataFrame({"ds": expected_dates})
    forecast = estimator.predict(2 if as_steps else future)
    pd.testing.assert_index_equal(forecast.index, expected_dates, check_names=False)
    assert forecast.name == "y"
    assert np.isfinite(forecast).all()
    if estimator_name == "seasonal_naive":
        np.testing.assert_allclose(forecast, target[-7:-5])


@pytest.mark.parametrize("estimator_name", ["holt_winters", "naive", "seasonal_naive"])
@pytest.mark.parametrize("last_day", ["2024-03-10", "2024-11-03", "2024-02-15"])
@pytest.mark.parametrize("timezone", ["America/New_York", None])
@pytest.mark.parametrize("as_steps", [False, True])
def test_holt_winters_daily_forecast_preserves_dates_and_values(estimator_name, last_day, timezone, as_steps):
    from flaml.automl.time_series.ts_model import HoltWinters, Naive, SeasonalNaive

    dates = pd.date_range(end=last_day, periods=60, freq="D", tz=timezone)
    data = pd.DataFrame({"ds": dates, "y": np.arange(60.0)})
    dataset = TimeSeriesDataset(data, time_col="ds", target_names="y")
    if estimator_name == "holt_winters":
        estimator = HoltWinters(seasonal_periods=7, seasonal=None, trend="add", damped_trend=False)
        expected_values = np.arange(60.0, 63.0)
    elif estimator_name == "naive":
        estimator = Naive()
        expected_values = np.full(3, 59.0)
    else:
        estimator = SeasonalNaive(season=1)
        expected_values = np.full(3, 59.0)
    estimator.fit(dataset, None)

    expected_dates = pd.date_range(dates[-1], periods=4, freq="D")[1:]
    future = pd.DataFrame({"ds": expected_dates})
    forecast = estimator.predict(3 if as_steps else future)
    pd.testing.assert_index_equal(forecast.index, expected_dates, check_names=False)
    np.testing.assert_allclose(forecast, expected_values, atol=1e-4)
    assert forecast.name == "y"


@pytest.mark.parametrize("estimator_name", ["arima", "sarimax"])
@pytest.mark.parametrize("user_regressors", [False, True])
def test_irregular_forecast_preserves_future_gaps(estimator_name, user_regressors):
    from flaml.automl.time_series.ts_model import ARIMA, SARIMAX

    columns = ["ds", "price", "volume"] if user_regressors else ["ds", "price"]
    data = _make_stock_data(end="2024-03-01", holidays=US_HOLIDAYS_2024)[columns]
    dataset = TimeSeriesDataset(data, time_col="ds", target_names="price")
    params = {"task": "ts_forecast", "p": 1, "d": 0, "q": 0, "monthly_fourier_degree": 1}
    estimator = ARIMA(**params) if estimator_name == "arima" else SARIMAX(**params, P=0, D=0, Q=0, s=7)
    estimator.fit(dataset, budget=5)
    future = create_forward_frame(estimator.frequency, 8, estimator.end_date, estimator.time_col)
    if user_regressors:
        future["volume"] = np.arange(8, dtype=float) + 5000
    full_forecast = estimator.predict(future)
    # Compare the same horizon to isolate gap selection from batch-size-dependent rounding.
    positions = [1, len(future) - 1]
    delayed = future.iloc[positions]
    if user_regressors:
        with pytest.raises(ValueError, match="Exogenous values are required for every period"):
            estimator.predict(delayed)
    else:
        forecast = estimator.predict(delayed)
        np.testing.assert_allclose(forecast, full_forecast.iloc[positions])
        pd.testing.assert_index_equal(forecast.index, pd.DatetimeIndex(delayed["ds"]), check_names=False)
        assert forecast.name == "price"


def test_statsmodels_legacy_boundary_and_empty_forecast():
    from flaml.automl.time_series.ts_model import StatsModelsEstimator

    estimator = StatsModelsEstimator()
    estimator.time_col = "ds"
    estimator.target_names = "sales_total"
    estimator.regressors = []
    estimator.enrich = lambda frame: frame
    del estimator.train_end_date
    dates = pd.date_range("2026-01-01", periods=2)
    estimator._model = Mock()
    estimator._model.model._index_generated = True
    estimator._model.predict.side_effect = KeyError("unsupported date index")
    estimator._model.get_forecast.return_value.predicted_mean = pd.Series([1.0, 2.0], index=dates)

    forecast = estimator.predict(pd.DataFrame({"ds": dates}))
    assert forecast.tolist() == [1.0, 2.0]
    assert forecast.name == "sales_total"
    arguments = estimator._model.get_forecast.call_args.kwargs
    assert arguments["steps"] == 2
    pd.testing.assert_index_equal(arguments["index"], pd.DatetimeIndex(dates, name="ds"))

    empty = estimator.predict(pd.DataFrame({"ds": dates[:0]}))
    assert empty.empty
    assert empty.name == "sales_total"


def test_legacy_forecast_does_not_hide_unrelated_key_errors():
    from flaml.automl.time_series.ts_model import StatsModelsEstimator

    estimator = StatsModelsEstimator()
    estimator.time_col = "ds"
    estimator.target_names = ["target"]
    estimator.regressors = []
    estimator.enrich = lambda frame: frame
    del estimator.train_end_date
    estimator._model = Mock()
    estimator._model.model._index_generated = False
    estimator._model.predict.side_effect = KeyError("unrelated model parameter")
    with pytest.raises(KeyError, match="unrelated model parameter"):
        estimator.predict(pd.DataFrame({"ds": pd.date_range("2026-01-01", periods=2)}))
    estimator._model.get_forecast.assert_not_called()


def test_legacy_step_forecast_preserves_exogenous_values_and_kwargs():
    from flaml.automl.time_series.ts_model import StatsModelsEstimator

    estimator = StatsModelsEstimator()
    estimator.time_col = "ds"
    estimator.target_names = ["target"]
    estimator.regressors = ["x"]
    estimator.enrich = lambda frame: frame
    estimator._preprocess = lambda frame: frame
    del estimator.train_end_date
    estimator._model = Mock(spec=["model", "predict", "forecast"])
    estimator._model.model = Mock(_index_generated=True)
    estimator._model.predict.side_effect = KeyError("unsupported date index")
    estimator._model.forecast.return_value = pd.Series([1.0, 2.0])
    frame = pd.DataFrame({"ds": pd.date_range("2026-01-01", periods=2), "x": [3.0, 4.0]})
    forecast = estimator.predict(frame, custom_flag=True)
    pd.testing.assert_index_equal(forecast.index, pd.DatetimeIndex(frame["ds"]))
    arguments = estimator._model.forecast.call_args.kwargs
    np.testing.assert_array_equal(arguments["exog"], frame[["x"]].values)
    assert arguments["custom_flag"] is True


def test_holt_winters_integer_horizon_starts_after_fitted_training_boundary():
    from unittest.mock import patch

    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    from flaml.automl.time_series.ts_model import HoltWinters

    frame = pd.DataFrame({"ds": pd.date_range("2026-01-01", periods=25), "target": np.arange(25.0)})
    data = TimeSeriesDataset(frame.iloc[:20], "ds", "target", test_data=frame.iloc[20:])
    estimator = HoltWinters(task="ts_forecast", seasonal_periods=7, seasonal=None, trend="add", damped_trend=False)
    with patch("statsmodels.tsa.holtwinters.ExponentialSmoothing", wraps=ExponentialSmoothing) as constructor:
        estimator.fit(data, None)
    assert constructor.call_args.kwargs["initialization_method"] == "estimated"
    future = pd.DataFrame({"ds": pd.date_range("2026-01-21", periods=3)})
    by_count = estimator.predict(3)
    by_dates = estimator.predict(future)
    pd.testing.assert_index_equal(by_count.index, by_dates.index, check_names=False)
    np.testing.assert_allclose(by_count, by_dates)


@pytest.mark.parametrize("with_regressors", [False, True])
def test_forecast_cv_uses_fitted_business_day_frequency(with_regressors):
    from flaml.automl.time_series.ts_model import ARIMA

    columns = ["ds", "price", "volume"] if with_regressors else ["ds", "price"]
    data = _make_stock_data().iloc[:40][columns].drop(index=32)
    dataset = TimeSeriesDataset(data, "ds", "price")
    fold = next(dataset.cv_train_val_sets(n_splits=2, val_length=5, step_size=15))
    assert pd.infer_freq(fold.train_data["ds"]) == "B"
    assert fold.frequency != "B"
    estimator = ARIMA(p=1, d=0, q=0, monthly_fourier_degree=0, fourier_time_features=0)
    estimator.fit(fold, budget=10)

    predictions = estimator.predict(fold)
    enriched = estimator.enrich(fold)
    exog = estimator._preprocess(enriched.test_data[estimator.regressors]).values if estimator.regressors else None
    expected = estimator._model.forecast(steps=5, exog=exog)
    pd.testing.assert_series_equal(predictions, expected.rename("price"))
    if not with_regressors:
        pd.testing.assert_series_equal(estimator.predict(5), expected.rename("price"))


@pytest.mark.parametrize("future", [False, True])
@pytest.mark.parametrize("invalid", ["duplicate", "decreasing", "off_grid"])
def test_statsmodels_rejects_invalid_prediction_grid_before_model_calls(monkeypatch, future, invalid):
    from unittest.mock import Mock

    from flaml.automl.time_series.ts_model import Naive

    frame = pd.DataFrame({"ds": pd.date_range("2026-01-01", periods=30), "value": np.arange(30.0)})
    estimator = Naive(task="ts_forecast")
    estimator.fit(TimeSeriesDataset(frame, "ds", "value"))
    start = "2026-01-31" if future else "2026-01-10"
    dates = pd.date_range(start, periods=2)
    if invalid == "duplicate":
        dates = dates[[0, 0]]
    elif invalid == "decreasing":
        dates = dates[::-1]
    else:
        dates = dates + pd.Timedelta(hours=12)
    predict = Mock(wraps=estimator.model.predict)
    forecast = Mock(wraps=estimator.model.forecast)
    monkeypatch.setattr(estimator.model, "predict", predict)
    monkeypatch.setattr(estimator.model, "forecast", forecast)
    with pytest.raises(ValueError, match="unique, increasing, and aligned"):
        estimator.predict(pd.DataFrame({"ds": dates}))
    predict.assert_not_called()
    forecast.assert_not_called()


def test_generated_index_forecast_receives_explicit_future_dates():
    from types import SimpleNamespace
    from unittest.mock import Mock

    from flaml.automl.time_series.ts_model import ARIMA

    dates = pd.date_range("2026-02-01", periods=3)
    estimator = ARIMA(p=1, d=0, q=0, monthly_fourier_degree=0, fourier_time_features=0)
    estimator.time_col = "ds"
    estimator.target_names = ["value"]
    estimator.frequency = "D"
    estimator.train_end_date = pd.Timestamp("2026-01-31")
    estimator.end_date = estimator.train_end_date
    estimator.regressors = []
    estimator._model = SimpleNamespace(
        model=SimpleNamespace(_index_generated=True, _index_freq=None),
        get_forecast=Mock(),
        forecast=Mock(return_value=pd.Series(np.ones(3), index=dates)),
    )
    estimator.predict(pd.DataFrame({"ds": dates}))
    pd.testing.assert_index_equal(estimator.model.forecast.call_args.kwargs["index"], dates)


@pytest.mark.parametrize("fabric_runtime", [False, True])
@pytest.mark.parametrize("estimator_name", ["Naive", "SeasonalNaive"])
def test_simple_forecasters_use_estimated_initialization_everywhere(monkeypatch, fabric_runtime, estimator_name):
    from unittest.mock import patch

    from statsmodels.tsa.holtwinters import SimpleExpSmoothing

    from flaml.automl.time_series import ts_model

    monkeypatch.setenv("FLAML_FABRIC_RUNTIME", str(fabric_runtime))
    values = np.r_[100.0, np.full(29, 10.0)]
    data = pd.DataFrame({"ds": pd.date_range("2024-01-01", periods=len(values)), "price": values})
    estimator = getattr(ts_model, estimator_name)(task="ts_forecast", season=1)
    with patch("statsmodels.tsa.holtwinters.SimpleExpSmoothing", wraps=SimpleExpSmoothing) as constructor:
        estimator.fit(TimeSeriesDataset(data, "ds", "price"), budget=10)
    assert constructor.call_args.kwargs["initialization_method"] == "estimated"
    legacy = SimpleExpSmoothing(values, initialization_method="legacy-heuristic").fit(
        smoothing_level=estimator.smoothing_level
    )
    assert estimator.model.sse <= legacy.sse + 1e-6
    if estimator_name == "Naive":
        np.testing.assert_allclose(estimator.predict(3), values[-1])


def test_forecast_stock_data_without_holidays(budget=30):
    """End-to-end AutoML forecast: train and predict on synthetic daily
    stock price data that has business-day dates with US holidays removed."""
    df = _make_stock_data(holidays=US_HOLIDAYS_2024)[["ds", "price"]]
    time_horizon = 20
    split_idx = len(df) - time_horizon

    train_df = df.iloc[:split_idx]
    y_test = df.iloc[split_idx:]["price"]

    automl = AutoML()
    settings = {
        "time_budget": budget,
        "metric": "mape",
        "task": "ts_forecast",
        "log_file_name": artifact_path(__file__, "test/stock_forecast.log"),
        "eval_method": "holdout",
        "label": "price",
        "estimator_list": ["arima", "sarimax"],
    }

    automl.fit(dataframe=train_df, **settings, period=time_horizon)

    assert automl.best_estimator is not None, "AutoML should find a best estimator"
    assert automl.best_config is not None, "AutoML should produce a best config"

    y_pred = automl.predict(time_horizon)
    assert len(y_pred) == time_horizon, f"Expected {time_horizon} predictions, got {len(y_pred)}"
    assert not np.any(np.isnan(y_pred)), "Predictions should not contain NaN"

    from flaml.automl.ml import sklearn_metric_loss_score

    mape = sklearn_metric_loss_score("mape", y_pred, y_test.values)
    print(f"Best estimator: {automl.best_estimator}")
    print(f"Best config: {automl.best_config}")
    print(f"Test MAPE: {mape}")
    assert np.isfinite(mape), "MAPE should be finite"


def test_prettify_prediction_generates_timestamps_without_test_data():
    train_data = pd.DataFrame(
        {
            "ds": pd.date_range("2020-01-01", periods=4, freq="D"),
            "y": [1.0, 2.0, 3.0, 4.0],
        }
    )
    dataset = TimeSeriesDataset(train_data, time_col="ds", target_names="y")
    expected_times = pd.date_range("2020-01-05", periods=2, freq="D")

    for y_pred in (
        pd.DataFrame({"y": [5.0, 6.0]}, index=[10, 11]),
        pd.Series([5.0, 6.0]),
        np.array([5.0, 6.0]),
    ):
        prediction = dataset.prettify_prediction(y_pred)
        assert isinstance(prediction, pd.DataFrame)
        pd.testing.assert_series_equal(prediction["ds"], pd.Series(expected_times, name="ds"), check_index=False)
        assert prediction["y"].tolist() == [5.0, 6.0]


def test_prettify_prediction_preserves_timezone_across_dst():
    # A New York closing price forecast over the spring DST weekend.
    times = pd.bdate_range("2024-03-01", "2024-03-08", tz="America/New_York") + pd.Timedelta(hours=16)
    train = pd.DataFrame({"ds": times, "price": np.arange(len(times), dtype=float)})
    dataset = TimeSeriesDataset(train, time_col="ds", target_names="price")
    forecast = pd.DataFrame({"price": [6.0, 7.0]}, index=[10, 11])

    result = dataset.prettify_prediction(forecast)

    expected = pd.date_range("2024-03-11 16:00", periods=2, freq="B", tz="America/New_York")
    pd.testing.assert_series_equal(result["ds"], pd.Series(expected, index=[10, 11], name="ds"))


@pytest.mark.parametrize("last_day", ["2024-03-10", "2024-11-03", "2024-02-15"])
@pytest.mark.parametrize("timezone", ["America/New_York", "UTC", None])
def test_prettify_daily_prediction_continues_local_calendar(last_day, timezone):
    times = pd.date_range(end=last_day, periods=6, freq="D", tz=timezone)
    train = pd.DataFrame({"ds": times, "y": np.arange(len(times), dtype=float)})
    dataset = TimeSeriesDataset(train, time_col="ds", target_names="y")
    assert dataset.frequency == "D"

    result = dataset.prettify_prediction(np.arange(3))
    expected = pd.date_range(times[-1], periods=4, freq="D")[1:]
    pd.testing.assert_series_equal(result["ds"], pd.Series(expected, name="ds"))
    assert result["y"].tolist() == [0, 1, 2]


@pytest.mark.parametrize("frequency", ["D", "2D"])
@pytest.mark.parametrize("last_day", ["2024-03-09", "2024-03-10", "2024-11-02", "2024-11-03"])
def test_create_forward_frame_keeps_daily_wall_time(frequency, last_day):
    last = pd.Timestamp(last_day, tz="America/New_York")
    expected = pd.date_range(last, periods=4, freq=frequency)[1:]
    frame = create_forward_frame(frequency, 3, last, "ds")
    pd.testing.assert_series_equal(frame["ds"], pd.Series(expected, name="ds"))
    empty = create_forward_frame(frequency, 0, last, "ds")
    assert empty.empty
    assert empty["ds"].dtype == frame["ds"].dtype


def test_create_forward_frame_preserves_elapsed_hour_offsets():
    last = pd.Timestamp("2024-03-10", tz="America/New_York")
    frame = create_forward_frame("24h", 3, last, "ds")
    expected = pd.date_range(last + pd.Timedelta(hours=24), periods=3, freq="24h")
    pd.testing.assert_series_equal(frame["ds"], pd.Series(expected, name="ds"))


def test_prettify_prediction_generates_monthly_timestamps_without_test_data():
    train_data = pd.DataFrame(
        {
            "ds": pd.date_range("2020-01-01", periods=4, freq="MS"),
            "y": [1.0, 2.0, 3.0, 4.0],
        }
    )
    dataset = TimeSeriesDataset(train_data, time_col="ds", target_names="y")

    prediction = dataset.prettify_prediction(pd.DataFrame({"y": [5.0, 6.0]}))

    pd.testing.assert_series_equal(
        prediction["ds"],
        pd.Series(pd.date_range("2020-05-01", periods=2, freq="MS"), name="ds"),
        check_index=False,
    )
    assert prediction["y"].tolist() == [5.0, 6.0]


def test_create_forward_frame_uses_next_frequency_offset():
    # Pandas 3 uses QE-DEC while older supported versions use Q-DEC.
    quarter_end_freq = "QE-DEC"
    try:
        pd.tseries.frequencies.to_offset(quarter_end_freq)
    except ValueError:
        quarter_end_freq = "Q-DEC"

    weekly_frame = create_forward_frame("W-SUN", 2, pd.Timestamp("2020-01-05"), "ds")
    quarterly_frame = create_forward_frame(quarter_end_freq, 2, pd.Timestamp("2020-03-31"), "ds")

    pd.testing.assert_series_equal(
        weekly_frame["ds"], pd.Series(pd.date_range("2020-01-12", periods=2, freq="W-SUN"), name="ds")
    )
    pd.testing.assert_series_equal(
        quarterly_frame["ds"], pd.Series(pd.date_range("2020-06-30", periods=2, freq=quarter_end_freq), name="ds")
    )


@pytest.mark.parametrize("period", [1, 4])
@pytest.mark.parametrize("index_kind", ["default", "offset", "datetime"])
def test_cv_folds_match_time_series_split(period, index_kind):
    frame = pd.DataFrame({"ds": pd.date_range("2020-01-01", periods=24), "y": np.arange(24)})
    if index_kind == "offset":
        frame.index += 100
    elif index_kind == "datetime":
        frame.index = frame.ds
    original = frame.copy(deep=True)
    dataset = TimeSeriesDataset(frame, time_col="ds", target_names="y")
    folds = list(dataset.cv_train_val_sets(n_splits=3, val_length=period, step_size=period))
    reference = list(TimeSeriesSplit(n_splits=3, test_size=period).split(frame))

    assert len(folds) == len(reference)
    for fold, (train_indices, validation_indices) in zip(folds, reference):
        pd.testing.assert_frame_equal(fold.train_data, frame.iloc[train_indices])
        pd.testing.assert_frame_equal(fold.test_data, frame.iloc[validation_indices])
    pd.testing.assert_frame_equal(dataset.train_data, original)
    assert dataset.test_data.empty


@pytest.mark.parametrize("step_size, expected_starts", [(2, [16, 18, 20]), (7, [6, 13, 20])])
def test_cv_custom_step_sizes_end_at_latest_observation(step_size, expected_starts):
    frame = pd.DataFrame({"ds": pd.date_range("2020-01-01", periods=24), "y": np.arange(24)})
    dataset = TimeSeriesDataset(frame, time_col="ds", target_names="y")
    folds = list(dataset.cv_train_val_sets(n_splits=3, val_length=4, step_size=step_size))

    assert len(folds) == len(expected_starts)
    for fold, start in zip(folds, expected_starts):
        assert fold.test_data.y.tolist() == list(range(start, start + 4))
        assert fold.train_data.y.tolist() == list(range(start))
    assert folds[-1].test_data.ds.iloc[-1] == frame.ds.iloc[-1]


def test_automl_cv_scores_latest_observation():
    pytest.importorskip("statsmodels")
    frame = pd.DataFrame({"ds": pd.date_range("2020-01-01", periods=60), "y": np.zeros(60)})
    frame.loc[59, "y"] = 100.0
    automl = AutoML()
    automl.fit(
        dataframe=frame,
        label="y",
        task="ts_forecast",
        period=5,
        estimator_list=["avg"],
        eval_method="cv",
        n_splits=3,
        metric="mae",
        max_iter=2,
        time_budget=30,
        retrain_full=False,
        verbose=0,
    )

    # Every training fold contains only zeros. The final validation observation
    # must contribute its error to the mean across all three five-row folds.
    assert automl.best_loss == pytest.approx(100.0 / 15)


@pytest.mark.parametrize(
    "task_name,featurization,explicit_validation",
    [
        ("ts_forecast_panel", "off", False),
        ("ts_forecast_panel", "off", True),
        ("ts_forecast_panel", "auto", False),
        ("ts_forecast", "auto", False),
    ],
)
def test_panel_time_index_remains_integer_during_search_refit_and_prediction(
    task_name, featurization, explicit_validation
):
    from sklearn.dummy import DummyRegressor

    from flaml.automl.time_series.ts_model import TimeSeriesEstimator

    fitted_rows = []

    class IndexCheckingEstimator(TimeSeriesEstimator):
        @classmethod
        def search_space(cls, **kwargs):
            return {}

        def fit(self, X_train, y_train=None, **kwargs):
            super().fit(X_train, y_train, **kwargs)
            frame = X_train.train_data
            assert frame["time_idx"].dtype.kind == "i"
            assert not frame["feature"].isna().any()
            fitted_rows.append(len(frame))
            self._model = DummyRegressor().fit(np.zeros((len(frame), 1)), frame["target"])
            return 0.0

        def predict(self, X, **kwargs):
            frame = X.test_data if isinstance(X, TimeSeriesDataset) else X
            assert frame["time_idx"].dtype.kind == "i"
            return self._model.predict(np.zeros((len(frame), 1)))

    frame = pd.DataFrame(
        {
            "ds": list(pd.date_range("2026-01-01", periods=10)) * 2,
            "group": ["a"] * 10 + ["b"] * 10,
            "time_idx": list(range(10)) * 2,
            "feature": np.arange(20.0),
            "target": np.tile(np.arange(10.0), 2),
        }
    )
    frame.loc[2, "feature"] = np.nan
    original = frame.copy(deep=True)
    train = frame[frame["time_idx"] < 8] if explicit_validation else frame
    validation = frame[frame["time_idx"] >= 8]
    options = {"X_val": validation.drop(columns="target"), "y_val": validation["target"]} if explicit_validation else {}
    automl = AutoML(
        max_iter=2, n_jobs=1, verbose=0, mlflow_logging=False, featurization=featurization, retrain_full=True
    )
    automl.add_learner("panel_index", IndexCheckingEstimator)
    automl.fit(
        dataframe=train,
        label="target",
        task=task_name,
        estimator_list=["panel_index"],
        group_ids=["group"],
        period=2,
        eval_method="holdout",
        metric="mae",
        **options,
    )
    assert len(fitted_rows) >= 2
    assert fitted_rows[:-1] == [16] * (len(fitted_rows) - 1)
    assert fitted_rows[-1] == (16 if explicit_validation else 20)
    assert len(automl.predict(validation.drop(columns="target"))) == len(validation)
    pd.testing.assert_frame_equal(frame, original)


@pytest.mark.parametrize("holdout", [0, 2])
def test_to_univariate_splits_targets(holdout):
    df = pd.DataFrame(
        {
            "ds": pd.date_range("2025-01-01", periods=8),
            "price": np.arange(8.0),
            "sales": range(8),
            "orders": range(10, 18),
        }
    )
    train = df.iloc[: len(df) - holdout]
    test = df.iloc[len(df) - holdout :] if holdout else None
    data = TimeSeriesDataset(train, "ds", ["sales", "orders"], test_data=test)

    out = data.to_univariate()

    assert list(out) == ["sales", "orders"]
    for target, other in (("sales", "orders"), ("orders", "sales")):
        assert out[target].target_names == [target]
        assert out[target].regressors == ["price"]
        pd.testing.assert_frame_equal(out[target].train_data, train.drop(columns=other))
        pd.testing.assert_frame_equal(out[target].test_data, data.test_data.drop(columns=other))
    assert data.target_names == ["sales", "orders"]
