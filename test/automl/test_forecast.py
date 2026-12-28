import datetime
import os
import sys
from importlib.metadata import PackageNotFoundError, version
from test._artifact_paths import artifact_path
from test.automl._forecast_data import load_multi_dataset
from test.conftest import available_estimators
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from packaging.version import Version
from sklearn import __version__ as current_sklearn_version

from flaml import AutoML
from flaml.automl.task.time_series_task import TimeSeriesTask


def test_forecast_automl(budget=30, estimators_when_no_prophet=["arima", "sarimax", "holt-winters"]):
    # using dataframe
    import statsmodels.api as sm

    data = sm.datasets.co2.load_pandas().data["co2"].resample("MS").mean()
    data = data.bfill().ffill().to_frame().reset_index().rename(columns={"index": "ds", "co2": "y"})
    num_samples = data.shape[0]
    time_horizon = 12
    split_idx = num_samples - time_horizon
    df = data[:split_idx]
    X_test = data[split_idx:]["ds"]
    y_test = data[split_idx:]["y"]
    automl = AutoML()
    settings = {
        "time_budget": budget,  # total running time in seconds
        "metric": "mape",  # primary metric
        "task": "ts_forecast",  # task type
        "log_file_name": artifact_path(__file__, "test/CO2_forecast.log"),  # flaml log file
        "eval_method": "holdout",
        "label": "y",
    }
    """The main flaml automl API"""
    try:
        import prophet

        automl.fit(dataframe=df, **settings, period=time_horizon)
    except ImportError:
        print("not using prophet due to ImportError")
        automl.fit(
            dataframe=df,
            **settings,
            estimator_list=estimators_when_no_prophet,
            period=time_horizon,
        )
    """ retrieve best config and best learner"""
    print("Best ML leaner:", automl.best_estimator)
    print("Best hyperparmeter config:", automl.best_config)
    print(f"Best mape on validation data: {automl.best_loss}")
    print(f"Training duration of best run: {automl.best_config_train_time}s")
    print(automl.model.estimator)
    """ pickle and save the automl object """
    import pickle

    with open(artifact_path(__file__, "automl.pkl"), "wb") as f:
        pickle.dump(automl, f, pickle.HIGHEST_PROTOCOL)
    """ compute predictions of testing dataset """
    y_pred = automl.predict(X_test)
    print("Predicted labels", y_pred)
    print("True labels", y_test)
    """ compute different metric values on testing dataset"""
    from flaml.automl.ml import sklearn_metric_loss_score

    mape = sklearn_metric_loss_score("mape", y_pred, y_test)
    print("mape", "=", mape)
    assert len(y_pred) == time_horizon
    assert np.isfinite(y_pred).all()
    assert mape <= 0.0051, f"CO2 forecast MAPE {mape} exceeds the established 0.0051 ceiling"
    from flaml.automl.data import get_output_from_log

    (
        time_history,
        best_valid_loss_history,
        valid_loss_history,
        config_history,
        metric_history,
    ) = get_output_from_log(filename=settings["log_file_name"], time_budget=budget)
    for config in config_history:
        print(config)
    print(automl.resource_attr)
    print(automl.max_resource)
    print(automl.min_resource)

    X_train = df[["ds"]]
    y_train = df["y"]
    automl = AutoML()
    try:
        automl.fit(X_train=X_train, y_train=y_train, **settings, period=time_horizon)
    except ImportError:
        print("not using prophet due to ImportError")
        automl.fit(
            X_train=X_train,
            y_train=y_train,
            **settings,
            estimator_list=estimators_when_no_prophet,
            period=time_horizon,
        )


@pytest.mark.skipif(sys.platform == "darwin" or "nt" in os.name, reason="skip on mac or windows")
def test_models(budget=3):
    n = 200
    X = pd.DataFrame(
        {
            "A": pd.date_range(start="1900-01-01", periods=n, freq="D"),
        }
    )
    y = np.exp(np.random.randn(n))

    task = TimeSeriesTask("ts_forecast")

    for est in available_estimators(*task.estimators):
        if est == "tft":
            continue  # TFT is covered by its own test
        automl = AutoML()
        automl.fit(
            X_train=X[:144],  # a single column of timestamp
            y_train=y[:144],  # value for each timestamp
            estimator_list=[est],
            period=12,  # time horizon to forecast, e.g., 12 months
            task="ts_forecast",
            time_budget=budget,  # time budget in seconds
        )
        automl.predict(X[144:])


def test_simple_forecaster_sets_initialization_method(monkeypatch):
    from statsmodels.tsa.holtwinters import SimpleExpSmoothing

    initialization_methods = []

    def simple_exp_smoothing(*args, **kwargs):
        initialization_methods.append(kwargs.get("initialization_method"))
        return SimpleExpSmoothing(*args, **kwargs)

    monkeypatch.setattr("statsmodels.tsa.holtwinters.SimpleExpSmoothing", simple_exp_smoothing)

    data = pd.DataFrame(
        {
            "ds": pd.date_range("2024-01-01", periods=30, freq="D"),
            "y": np.linspace(10.0, 20.0, 30),
        }
    )
    automl = AutoML()
    automl.fit(
        dataframe=data,
        label="y",
        task="ts_forecast",
        estimator_list=["naive"],
        period=3,
        max_iter=1,
        verbose=0,
    )

    assert initialization_methods
    assert set(initialization_methods) == {"estimated"}


@pytest.mark.parametrize("estimator_name", ["average", "seasonal_average"])
def test_average_forecasters_set_training_boundary(estimator_name):
    from flaml.automl.time_series import Average, SeasonalAverage, TimeSeriesDataset

    dates = pd.date_range("2026-01-01", periods=30, freq="D")
    train_data = pd.DataFrame({"ds": dates, "y": np.sin(np.arange(30))})
    dataset = TimeSeriesDataset(train_data, time_col="ds", target_names="y")
    estimator = Average() if estimator_name == "average" else SeasonalAverage()

    estimator.fit(dataset, season=3)

    assert estimator.train_end_date == dates[-1]


def _weekly_dataset():
    from flaml.automl.time_series import TimeSeriesDataset

    t = np.arange(84)
    weekly = np.array([0.0, 5.0, 2.0, -3.0, 8.0, -6.0, 1.0])
    dates = pd.date_range("2024-01-01", periods=84, freq="D")
    train_data = pd.DataFrame({"ds": dates, "y": 100 + 0.1 * t + weekly[t % 7]})
    future = pd.DataFrame({"ds": pd.date_range(dates[-1] + pd.Timedelta(days=1), periods=14, freq="D")})
    return TimeSeriesDataset(train_data, time_col="ds", target_names="y"), train_data["y"], future


def test_naive_forecasts_last_observation():
    from flaml.automl.time_series import Naive

    dataset, y, future = _weekly_dataset()
    estimator = Naive()
    estimator.fit(dataset)

    np.testing.assert_allclose(estimator.predict(future), y.iloc[-1])
    np.testing.assert_allclose(estimator.predict(3), y.iloc[-1])


def test_seasonal_naive_repeats_last_season():
    from flaml.automl.time_series import SeasonalNaive

    dataset, y, future = _weekly_dataset()
    estimator = SeasonalNaive(season=7)
    estimator.fit(dataset)

    last_season = y.iloc[-7:].to_numpy()
    np.testing.assert_allclose(estimator.predict(future), np.tile(last_season, 2))
    np.testing.assert_allclose(estimator.predict(7), last_season)


def test_seasonal_naive_delayed_forecast_preserves_seasonal_phase():
    from flaml.automl.time_series import SeasonalNaive

    dataset, y, future = _weekly_dataset()
    estimator = SeasonalNaive(season=7)
    estimator.fit(dataset)
    future = future.iloc[3:8]

    predictions = estimator.predict(future)

    np.testing.assert_allclose(predictions, np.resize(y.iloc[-7:].to_numpy(), 14)[3:8])
    assert predictions.index.tolist() == future["ds"].tolist()


def test_seasonal_naive_predicts_in_sample_one_season_back():
    from flaml.automl.time_series import SeasonalNaive

    dataset, y, _ = _weekly_dataset()
    estimator = SeasonalNaive(season=7)
    estimator.fit(dataset)

    in_sample = dataset.train_data[["ds"]].iloc[20:40]
    np.testing.assert_allclose(estimator.predict(in_sample), y.iloc[13:33])

    sparse = dataset.train_data[["ds"]].iloc[[20, 22, 30]]
    np.testing.assert_allclose(estimator.predict(sparse), y.iloc[[13, 15, 23]])


def test_seasonal_naive_keeps_later_missing_lags_missing():
    from flaml.automl.time_series import SeasonalNaive, TimeSeriesDataset

    y = np.arange(1.0, 19.0)
    y[3] = np.nan  # January 4 is missing
    data = pd.DataFrame({"ds": pd.date_range("2024-01-01", periods=18, freq="D"), "y": y})
    estimator = SeasonalNaive(season=3)
    estimator.fit(TimeSeriesDataset(data, time_col="ds", target_names="y"))

    # Only the first season falls back to the first observation; January 7 repeats the missing January 4
    pred = estimator.predict(data[["ds"]].iloc[[1, 6, 7]])
    np.testing.assert_allclose(pred, [1.0, np.nan, 5.0])


def test_seasonal_naive_integer_horizon_starts_after_training_data():
    from flaml.automl.time_series import SeasonalNaive, TimeSeriesDataset

    _, y, _ = _weekly_dataset()
    data = pd.DataFrame({"ds": pd.date_range("2024-01-01", periods=len(y), freq="D"), "y": y})
    # 10 held-out rows, not a multiple of the season, so a forecast that started after them would be out of phase
    dataset = TimeSeriesDataset(data.iloc[:70], time_col="ds", target_names="y", test_data=data.iloc[70:80])
    estimator = SeasonalNaive(season=7)
    estimator.fit(dataset)

    np.testing.assert_allclose(estimator.predict(7), y.iloc[63:70])


@pytest.mark.parametrize("season", [0, -3, 2.5])
def test_seasonal_naive_rejects_invalid_season(season):
    from flaml.automl.time_series import SeasonalNaive

    dataset, _, _ = _weekly_dataset()
    with pytest.raises(ValueError, match="season must be a positive integer"):
        SeasonalNaive(season=season).fit(dataset)


def test_seasonal_naive_requires_a_full_season():
    from flaml.automl.time_series import SeasonalNaive

    dataset, _, _ = _weekly_dataset()
    with pytest.raises(ValueError, match="at least season=100"):
        SeasonalNaive(season=100).fit(dataset)


def test_seasonal_average_uses_tuned_season():
    from flaml.automl.time_series import SeasonalAverage

    dataset, _, _ = _weekly_dataset()
    estimator = SeasonalAverage(season=7)
    estimator.fit(dataset)

    assert estimator.season == 7


def test_seasonal_search_space_is_bounded_by_training_history():
    from flaml.automl.time_series import SeasonalNaive, TimeSeriesDataset

    data = pd.DataFrame({"ds": pd.date_range("2024-01-01", periods=5, freq="D"), "y": np.arange(5.0)})
    dataset = TimeSeriesDataset(data, time_col="ds", target_names="y")
    space = SeasonalNaive.search_space(data=dataset, task="ts_forecast", pred_horizon=7)["season"]

    assert space["init_value"] == 5
    assert space["domain"].upper == 6  # exclusive, so seasons 1 to 5


def test_seasonal_average_caps_lag_order_on_short_training_data(monkeypatch):
    from unittest.mock import Mock

    from statsmodels.tsa.ar_model import ar_select_order

    from flaml.automl.time_series import SeasonalAverage, TimeSeriesDataset

    select_order = Mock(wraps=ar_select_order)
    monkeypatch.setattr("statsmodels.tsa.ar_model.ar_select_order", select_order)
    data = pd.DataFrame({"ds": pd.date_range("2024-01-01", periods=11, freq="D"), "y": np.sin(np.arange(11.0))})
    estimator = SeasonalAverage(season=6)
    # 11 rows cannot estimate 6 lags and a constant; the lag order is selected up to (11 - 2) // 2 = 4 instead
    estimator.fit(TimeSeriesDataset(data, time_col="ds", target_names="y"))

    assert estimator.season == 6
    assert select_order.call_args.kwargs["maxlag"] == 4
    assert all(lag <= 4 for lag in estimator.model.model.ar_lags or [])


def test_seasonal_average_leaves_residual_degrees_of_freedom(monkeypatch):
    from unittest.mock import Mock

    from statsmodels.tsa.ar_model import ar_select_order

    from flaml.automl.time_series import SeasonalAverage, TimeSeriesDataset

    select_order = Mock(wraps=ar_select_order)
    monkeypatch.setattr("statsmodels.tsa.ar_model.ar_select_order", select_order)
    data = pd.DataFrame({"ds": pd.date_range("2024-01-01", periods=5, freq="D"), "y": [0.0, 0.0, 1.0, 0.0, 0.0]})
    estimator = SeasonalAverage(season=2)
    # Order selection picks AR(2) here, which on 5 rows leaves 3 observations for 2 lags and a constant;
    # the cap allows at most (5 - 2) // 2 = 1 lag
    estimator.fit(TimeSeriesDataset(data, time_col="ds", target_names="y"))

    assert estimator._model.df_resid > 0
    assert select_order.call_args.kwargs["maxlag"] == 1
    assert all(lag <= 1 for lag in estimator.model.model.ar_lags or [])


@pytest.mark.parametrize("size", [2, 3])
def test_seasonal_average_zero_order_selection_is_supported(size):
    from flaml.automl.time_series import SeasonalAverage, TimeSeriesDataset

    frame = pd.DataFrame({"ds": pd.date_range("2026-01-01", periods=size), "y": np.arange(float(size))})
    estimator = SeasonalAverage(season=1)
    estimator.fit(TimeSeriesDataset(frame, "ds", "y"))
    assert estimator.model.model.ar_lags is None
    np.testing.assert_allclose(estimator.model.fittedvalues, frame["y"].mean())


@pytest.mark.parametrize("estimator", ["snaive", "savg"])
@pytest.mark.parametrize("eval_method", ["holdout", "cv"])
def test_seasonal_forecasters_fit_short_series(estimator, eval_method):
    # 36 rows with period 6 leave 12 training rows in the first cross-validation fold, too few for 6 lags
    n = 36
    data = pd.DataFrame(
        {"ds": pd.date_range("2024-01-01", periods=n, freq="D"), "y": 10 + np.sin(np.arange(n)) + 0.01 * np.arange(n)}
    )
    automl = AutoML()
    automl.fit(
        dataframe=data,
        label="y",
        task="ts_forecast",
        estimator_list=[estimator],
        eval_method=eval_method,
        period=6,
        max_iter=5,
        time_budget=10,
        verbose=0,
    )

    assert 1 <= automl.best_config["season"] <= 6


def test_numpy():
    X_train = np.arange("2014-01", "2021-01", dtype="datetime64[M]")
    y_train = np.random.random(size=len(X_train))
    automl = AutoML()
    automl.fit(
        X_train=X_train[:72],  # a single column of timestamp
        y_train=y_train[:72],  # value for each timestamp
        period=12,  # time horizon to forecast, e.g., 12 months
        task="ts_forecast",
        time_budget=3,  # time budget in seconds
        log_file_name="test/ts_forecast.log",
        n_splits=3,  # number of splits
    )
    print(automl.predict(X_train[72:]))

    automl = AutoML()
    automl.fit(
        X_train=X_train[:72],  # a single column of timestamp
        y_train=y_train[:72],  # value for each timestamp
        period=12,  # time horizon to forecast, e.g., 12 months
        task="ts_forecast",
        time_budget=1,  # time budget in seconds
        estimator_list=["arima", "sarimax"],
        log_file_name="test/ts_forecast.log",
    )
    print(automl.predict(X_train[72:]))
    # an alternative way to specify predict steps for arima/sarimax
    print(automl.predict(12))


@pytest.mark.skipif(
    sys.platform in ["darwin"],
    reason="do not run on mac os",
)
def test_numpy_large():
    import numpy as np
    import pandas as pd

    from flaml import AutoML

    X_train = pd.date_range("2017-01-01", periods=70000, freq="min")
    y_train = pd.DataFrame(np.random.randint(6500, 7500, 70000))
    automl = AutoML()
    automl.fit(
        X_train=X_train[:-10].values,  # a single column of timestamp
        y_train=y_train[:-10].values,  # value for each timestamp
        period=10,  # time horizon to forecast, e.g., 12 months
        task="ts_forecast",
        time_budget=10,  # time budget in seconds
    )


def test_statsmodels_future_forecast_uses_training_boundary():
    import pandas as pd

    from flaml.automl.time_series.ts_data import TimeSeriesDataset
    from flaml.automl.time_series.ts_model import StatsModelsEstimator

    dates = pd.date_range("2026-01-01", periods=7, freq="D")
    train_data = pd.DataFrame({"ds": dates[:5], "y": range(5)})
    test_data = pd.DataFrame({"ds": dates[5:], "y": range(5, 7)})
    dataset = TimeSeriesDataset(train_data, time_col="ds", target_names="y", test_data=test_data)
    estimator = StatsModelsEstimator()
    estimator.fit(dataset)
    estimator.regressors = []
    estimator.enrich = lambda X: X
    estimator._model = Mock()
    estimator._model.forecast.return_value = pd.Series([5.0, 6.0])

    forecast = estimator.predict(dataset)

    estimator._model.forecast.assert_called_once_with(steps=2)
    estimator._model.predict.assert_not_called()
    assert forecast.tolist() == [5.0, 6.0]


def test_statsmodels_delayed_future_forecast():
    import pandas as pd

    from flaml.automl.time_series.ts_data import TimeSeriesDataset
    from flaml.automl.time_series.ts_model import StatsModelsEstimator

    dates = pd.date_range("2026-01-01", periods=8, freq="D")
    train_data = pd.DataFrame({"ds": dates[:4], "y": range(4)})
    dataset = TimeSeriesDataset(train_data, time_col="ds", target_names="y")
    estimator = StatsModelsEstimator()
    estimator.fit(dataset)
    estimator.regressors = []
    estimator.enrich = lambda X: X
    estimator._model = Mock()
    estimator._model.forecast.return_value = pd.Series([4.0, 5.0, 6.0, 7.0])
    delayed_data = pd.DataFrame({"ds": dates[[5, 7]]})

    forecast = estimator.predict(delayed_data)

    estimator._model.forecast.assert_called_once_with(steps=4)
    assert forecast.tolist() == [5.0, 7.0]


def test_statsmodels_delayed_future_forecast_requires_exog():
    import pandas as pd

    from flaml.automl.time_series.ts_data import TimeSeriesDataset
    from flaml.automl.time_series.ts_model import StatsModelsEstimator

    dates = pd.date_range("2026-01-01", periods=7, freq="D")
    train_data = pd.DataFrame({"ds": dates[:4], "x": range(4), "y": range(4)})
    dataset = TimeSeriesDataset(train_data, time_col="ds", target_names="y")
    estimator = StatsModelsEstimator()
    estimator.fit(dataset)
    estimator.regressors = ["x"]
    estimator.enrich = lambda X: X
    estimator._model = Mock()
    delayed_data = pd.DataFrame({"ds": dates[5:], "x": range(2)})

    with pytest.raises(ValueError, match="Exogenous values are required for every period"):
        estimator.predict(delayed_data)

    estimator._model.forecast.assert_not_called()


def test_statsmodels_generated_exog_fills_future_gap():
    from flaml.automl.time_series.ts_data import TimeSeriesDataset
    from flaml.automl.time_series.ts_model import StatsModelsEstimator

    dates = pd.date_range("2026-01-01", periods=8, freq="D")
    train_data = pd.DataFrame({"ds": dates[:4], "y": range(4)})
    dataset = TimeSeriesDataset(train_data, time_col="ds", target_names="y")
    estimator = StatsModelsEstimator()
    estimator.fit(dataset)
    estimator.regressors = ["derived"]

    def enrich(X):
        X = X.copy()
        X["derived"] = np.arange(len(X))
        return X

    estimator.enrich = enrich
    estimator._model = Mock()
    estimator._model.forecast.return_value = pd.Series([4.0, 5.0, 6.0, 7.0])
    delayed_data = pd.DataFrame({"ds": dates[[5, 7]]})

    forecast = estimator.predict(delayed_data)

    forecast_exog = estimator._model.forecast.call_args.kwargs["exog"]
    assert forecast_exog.shape == (4, 1)
    assert forecast.tolist() == [5.0, 7.0]


def test_statsmodels_rejects_mixed_training_and_future_periods():
    from flaml.automl.time_series.ts_data import TimeSeriesDataset
    from flaml.automl.time_series.ts_model import StatsModelsEstimator

    dates = pd.date_range("2026-01-01", periods=6, freq="D")
    train_data = pd.DataFrame({"ds": dates[:4], "y": range(4)})
    dataset = TimeSeriesDataset(train_data, time_col="ds", target_names="y")
    estimator = StatsModelsEstimator()
    estimator.fit(dataset)
    estimator.regressors = []
    estimator.enrich = lambda X: X
    estimator._model = Mock()
    mixed_data = pd.DataFrame({"ds": dates[[2, 4]]})

    with pytest.raises(ValueError, match="cannot span both training and future periods"):
        estimator.predict(mixed_data)

    estimator._model.predict.assert_not_called()
    estimator._model.forecast.assert_not_called()


def test_multivariate_forecast_num(budget=5, estimators_when_no_prophet=["arima", "sarimax", "holt-winters"]):
    df = load_multi_dataset()
    # split data into train and test
    time_horizon = 180
    num_samples = df.shape[0]
    split_idx = num_samples - time_horizon
    train_df = df[:split_idx]
    test_df = df[split_idx:]
    # test dataframe must contain values for the regressors / multivariate variables
    X_test = test_df[["timeStamp", "precip", "temp"]]
    y_test = test_df["demand"]
    # return
    automl = AutoML()
    settings = {
        "time_budget": budget,  # total running time in seconds
        "metric": "mape",  # primary metric
        "task": "ts_forecast",  # task type
        "log_file_name": "test/energy_forecast_numerical.log",  # flaml log file
        "eval_method": "holdout",
        "log_type": "all",
        "label": "demand",
    }
    """The main flaml automl API"""
    try:
        import prophet

        automl.fit(dataframe=train_df, **settings, period=time_horizon)
    except ImportError:
        print("not using prophet due to ImportError")
        automl.fit(
            dataframe=train_df,
            **settings,
            estimator_list=estimators_when_no_prophet,
            period=time_horizon,
        )
    """ retrieve best config and best learner"""
    print("Best ML leaner:", automl.best_estimator)
    print("Best hyperparmeter config:", automl.best_config)
    print(f"Best mape on validation data: {automl.best_loss}")
    print(f"Training duration of best run: {automl.best_config_train_time}s")
    print(automl.model.estimator)
    """ pickle and save the automl object """
    import pickle

    with open(artifact_path(__file__, "automl.pkl"), "wb") as f:
        pickle.dump(automl, f, pickle.HIGHEST_PROTOCOL)
    """ compute predictions of testing dataset """
    y_pred = automl.predict(X_test)
    assert len(y_pred) == time_horizon
    assert np.isfinite(y_pred).all()
    print("Predicted labels", y_pred)
    print("True labels", y_test)
    """ compute different metric values on testing dataset"""
    from flaml.automl.ml import sklearn_metric_loss_score

    print("mape", "=", sklearn_metric_loss_score("mape", y_pred, y_test))
    from flaml.automl.data import get_output_from_log

    (
        time_history,
        best_valid_loss_history,
        valid_loss_history,
        config_history,
        metric_history,
    ) = get_output_from_log(filename=settings["log_file_name"], time_budget=budget)
    for config in config_history:
        print(config)
    print(automl.resource_attr)
    print(automl.max_resource)
    print(automl.min_resource)

    # import matplotlib.pyplot as plt
    #
    # plt.figure()
    # plt.plot(X_test["timeStamp"], y_test, label="Actual Demand")
    # plt.plot(X_test["timeStamp"], y_pred, label="FLAML Forecast")
    # plt.xlabel("Date")
    # plt.ylabel("Energy Demand")
    # plt.legend()
    # plt.show()


def load_multi_dataset_cat(time_horizon):
    df = load_multi_dataset()

    df = df[["timeStamp", "demand", "temp"]]

    # feature engineering - use discrete values to denote different categories
    def season(date):
        date = (date.month, date.day)
        spring = (3, 20)
        summer = (6, 21)
        fall = (9, 22)
        winter = (12, 21)
        if date < spring or date >= winter:
            return "winter"  # winter 0
        elif spring <= date < summer:
            return "spring"  # spring 1
        elif summer <= date < fall:
            return "summer"  # summer 2
        elif fall <= date < winter:
            return "fall"  # fall 3

    def get_monthly_avg(data):
        data["month"] = data["timeStamp"].dt.month
        data = data[["month", "temp"]].groupby("month")
        data = data.agg({"temp": "mean"})
        return data

    monthly_avg = get_monthly_avg(df).to_dict().get("temp")

    def above_monthly_avg(date, temp):
        month = date.month
        if temp > monthly_avg.get(month):
            return 1
        else:
            return 0

    df["season"] = df["timeStamp"].apply(season)
    df["above_monthly_avg"] = df.apply(lambda x: above_monthly_avg(x["timeStamp"], x["temp"]), axis=1)

    # split data into train and test
    num_samples = df.shape[0]
    split_idx = num_samples - time_horizon
    train_df = df[:split_idx]
    test_df = df[split_idx:]

    del train_df["temp"], train_df["month"]

    return train_df, test_df


def test_multivariate_forecast_cat(budget=5, estimators_when_no_prophet=["arima", "sarimax", "holt-winters"]):
    time_horizon = 180
    train_df, test_df = load_multi_dataset_cat(time_horizon)
    X_test = test_df[
        ["timeStamp", "season", "above_monthly_avg"]
    ]  # test dataframe must contain values for the regressors / multivariate variables
    y_test = test_df["demand"]
    automl = AutoML()
    settings = {
        "time_budget": budget,  # total running time in seconds
        "metric": "mape",  # primary metric
        "task": "ts_forecast",  # task type
        "log_file_name": "test/energy_forecast_categorical.log",  # flaml log file
        "eval_method": "holdout",
        "log_type": "all",
        "label": "demand",
    }
    """The main flaml automl API"""
    try:
        import prophet

        automl.fit(dataframe=train_df, **settings, period=time_horizon)
    except ImportError:
        print("not using prophet due to ImportError")
        automl.fit(
            dataframe=train_df,
            **settings,
            estimator_list=estimators_when_no_prophet,
            period=time_horizon,
        )
    """ retrieve best config and best learner"""
    print("Best ML leaner:", automl.best_estimator)
    print("Best hyperparmeter config:", automl.best_config)
    print(f"Best mape on validation data: {automl.best_loss}")
    print(f"Training duration of best run: {automl.best_config_train_time}s")
    print(automl.model.estimator)
    """ pickle and save the automl object """
    import pickle

    with open(artifact_path(__file__, "automl.pkl"), "wb") as f:
        pickle.dump(automl, f, pickle.HIGHEST_PROTOCOL)
    """ compute predictions of testing dataset """
    y_pred = automl.predict(X_test)
    assert len(y_pred) == time_horizon
    assert np.isfinite(y_pred).all()
    print("Predicted labels", y_pred)
    print("True labels", y_test)
    """ compute different metric values on testing dataset"""
    from flaml.automl.ml import sklearn_metric_loss_score

    print("mape", "=", sklearn_metric_loss_score("mape", y_pred, y_test))
    print("rmse", "=", sklearn_metric_loss_score("rmse", y_pred, y_test))
    print("mse", "=", sklearn_metric_loss_score("mse", y_pred, y_test))
    print("mae", "=", sklearn_metric_loss_score("mae", y_pred, y_test))
    from flaml.automl.data import get_output_from_log

    (
        time_history,
        best_valid_loss_history,
        valid_loss_history,
        config_history,
        metric_history,
    ) = get_output_from_log(filename=settings["log_file_name"], time_budget=budget)
    for config in config_history:
        print(config)
    print(automl.resource_attr)
    print(automl.max_resource)
    print(automl.min_resource)

    # import matplotlib.pyplot as plt
    #
    # plt.figure()
    # plt.plot(X_test["timeStamp"], y_test, label="Actual Demand")
    # plt.plot(X_test["timeStamp"], y_pred, label="FLAML Forecast")
    # plt.xlabel("Date")
    # plt.ylabel("Energy Demand")
    # plt.legend()
    # plt.show()


def test_forecast_classification(budget=5):
    from hcrystalball.utils import get_sales_data

    time_horizon = 30
    df = get_sales_data(n_dates=180, n_assortments=1, n_states=1, n_stores=1)
    df = df[["Sales", "Open", "Promo", "Promo2"]]
    # feature engineering
    import numpy as np

    df["above_mean_sales"] = np.where(df["Sales"] > df["Sales"].mean(), 1, 0)
    df.reset_index(inplace=True)
    train_df = df[:-time_horizon]
    test_df = df[-time_horizon:]
    X_train, X_test = (
        train_df[["Date", "Open", "Promo", "Promo2"]],
        test_df[["Date", "Open", "Promo", "Promo2"]],
    )
    y_train, y_test = train_df["above_mean_sales"], test_df["above_mean_sales"]
    automl = AutoML()
    settings = {
        "time_budget": budget,  # total running time in seconds
        "metric": "accuracy",  # primary metric
        "task": "ts_forecast_classification",  # task type
        "log_file_name": "test/sales_classification_forecast.log",  # flaml log file
        "eval_method": "holdout",
    }
    """The main flaml automl API"""
    automl.fit(X_train=X_train, y_train=y_train, **settings, period=time_horizon)
    """ retrieve best config and best learner"""
    print("Best ML leaner:", automl.best_estimator)
    print("Best hyperparmeter config:", automl.best_config)
    print(f"Best mape on validation data: {automl.best_loss}")
    print(f"Training duration of best run: {automl.best_config_train_time}s")
    print(automl.model.estimator)
    """ pickle and save the automl object """
    import pickle

    with open(artifact_path(__file__, "automl.pkl"), "wb") as f:
        pickle.dump(automl, f, pickle.HIGHEST_PROTOCOL)
    """ compute predictions of testing dataset """
    y_pred = automl.predict(X_test)
    """ compute different metric values on testing dataset"""
    from flaml.automl.ml import sklearn_metric_loss_score

    print(y_test)
    print(y_pred)
    print("accuracy", "=", 1 - sklearn_metric_loss_score("accuracy", y_pred, y_test))
    from flaml.automl.data import get_output_from_log

    (
        time_history,
        best_valid_loss_history,
        valid_loss_history,
        config_history,
        metric_history,
    ) = get_output_from_log(filename=settings["log_file_name"], time_budget=budget)
    for config in config_history:
        print(config)
    print(automl.resource_attr)
    print(automl.max_resource)
    print(automl.min_resource)
    # import matplotlib.pyplot as plt
    #
    # plt.title("Learning Curve")
    # plt.xlabel("Wall Clock Time (s)")
    # plt.ylabel("Validation Accuracy")
    # plt.scatter(time_history, 1 - np.array(valid_loss_history))
    # plt.step(time_history, 1 - np.array(best_valid_loss_history), where="post")
    # plt.show()


def make_sales_panel():
    """Build a monthly panel with enough history for TFT training and two six-month holdouts."""
    data = pd.MultiIndex.from_product(
        [
            ["Agency_01", "Agency_02", "Agency_03", "Agency_04"],
            ["SKU_01", "SKU_02", "SKU_03"],
            pd.date_range("2013-01-01", periods=60, freq="MS"),
        ],
        names=["agency", "sku", "date"],
    ).to_frame(index=False)
    agency = pd.Categorical(data.agency).codes.astype(float)
    sku = pd.Categorical(data.sku).codes.astype(float)
    season = np.sin(2 * np.pi * data.date.dt.month / 12)
    data["avg_population_2017"] = 80000 + 10000 * agency
    data["avg_yearly_household_income_2017"] = 30000 + 2000 * agency
    data["price_regular"] = 10 + 2 * sku
    data["discount_in_percent"] = 5.0 * ((data.date.dt.month + sku) % 3)
    data["industry_volume"] = 10000 + 1000 * season
    data["soda_volume"] = 5000 + 400 * season
    data["avg_max_temp"] = 24 + agency - 5 * season
    data["volume"] = 100 + 15 * agency + 8 * sku + 12 * season + data.discount_in_percent
    # add time index - For datasets with no missing values, FLAML will automate this process
    data["time_idx"] = data["date"].dt.year * 12 + data["date"].dt.month
    data["time_idx"] -= data["time_idx"].min()
    # add additional features
    data["month"] = data.date.dt.month.astype(str).astype("category")  # categories have be strings
    data["log_volume"] = np.log(data.volume + 1e-8)
    data["avg_volume_by_sku"] = data.groupby(["time_idx", "sku"], observed=True).volume.transform("mean")
    data["avg_volume_by_agency"] = data.groupby(["time_idx", "agency"], observed=True).volume.transform("mean")
    # Keep the grouped categoricals, including multiple events in one month.
    special_days = {
        "easter_day": 4,
        "good_friday": 4,
        "new_year": 1,
        "christmas": 12,
        "labor_day": 5,
        "independence_day": 9,
        "revolution_day_memorial": 11,
        "regional_games": 6,
        "beer_capital": 7,
        "music_fest": 8,
    }
    for day, month in special_days.items():
        data[day] = pd.Categorical(np.where(data.date.dt.month == month, day, "-"))
    return data, list(special_days)


def test_panel_fixture_is_reproducible():
    data, special_days = make_sales_panel()
    pd.testing.assert_frame_equal(data, make_sales_panel()[0])
    assert not data.duplicated(["agency", "sku", "date"]).any()
    groups = data.groupby(["agency", "sku"], observed=True)
    assert data.agency.nunique() > 1 and data.sku.nunique() > 1
    assert groups.size().eq(data.time_idx.nunique()).all()
    assert (data.volume > 0).all()
    for day in special_days:
        assert set(data[day]) == {"-", day}
    assert data[special_days].ne("-").sum(axis=1).ge(2).any()


@pytest.mark.parametrize(
    "python_version,forecasting_version,sklearn_version,should_skip",
    [
        ((3, 11), None, "1.8.0", True),
        ((3, 11), "0.10.3", "1.8.0", True),
        ((3, 11), "0.10.3", "1.1.3", False),
        ((3, 11), "1.0.0", "1.8.0", False),
        ((3, 11), "1.8.0", "1.8.0", False),
        ((3, 12), "1.8.0", "1.8.0", False),
    ],
)
def test_panel_skip_policy_uses_actual_forecasting_version(
    monkeypatch, python_version, forecasting_version, sklearn_version, should_skip
):
    from types import SimpleNamespace

    def installed_version(package):
        assert package == "pytorch-forecasting"
        if forecasting_version is None:
            raise PackageNotFoundError(package)
        return forecasting_version

    load_data = Mock(side_effect=RuntimeError("panel path enabled"))
    monkeypatch.setitem(globals(), "sys", SimpleNamespace(version_info=python_version))
    monkeypatch.setitem(globals(), "version", installed_version)
    monkeypatch.setitem(globals(), "current_sklearn_version", sklearn_version)
    monkeypatch.setitem(globals(), "make_sales_panel", load_data)
    if should_skip:
        with pytest.raises(pytest.skip.Exception):
            test_forecast_panel()
        load_data.assert_not_called()
    else:
        with pytest.raises(RuntimeError, match="panel path enabled"):
            test_forecast_panel()
        load_data.assert_called_once_with()


def test_forecast_panel(budget=30):
    try:
        forecasting_version = Version(version("pytorch-forecasting"))
    except PackageNotFoundError:
        pytest.skip("pytorch_forecasting not installed")
    if (
        sys.version_info[:2] == (3, 11)
        and forecasting_version < Version("1.0")
        and Version(current_sklearn_version) > Version("1.2")
    ):
        pytest.skip("legacy pytorch_forecasting on Python 3.11 requires scikit-learn <1.2")
    data, special_days = make_sales_panel()
    time_horizon = 6  # predict six months
    training_cutoff = data["time_idx"].max() - time_horizon
    data["time_idx"] = data["time_idx"].astype("int")
    ts_col = data.pop("date")
    data.insert(0, "date", ts_col.apply(lambda x: np.datetime64(x, "ns")))
    # FLAML assumes input is not sorted, but we sort here for comparison purposes with y_test
    data = data.sort_values(["agency", "sku", "date"])
    X_train = data[lambda x: x.time_idx <= training_cutoff]
    X_test = data[lambda x: x.time_idx > training_cutoff]
    y_train = X_train.pop("volume")
    y_test = X_test.pop("volume")
    automl = AutoML()
    settings = {
        "time_budget": budget,  # total running time in seconds
        "metric": "mape",  # primary metric
        "task": "ts_forecast_panel",  # task type
        "log_file_name": artifact_path(__file__, "test/stallion_forecast.log"),  # flaml log file
        "eval_method": "holdout",
        "model_history": False,
        "featurization": "off",
    }
    fit_kwargs_by_estimator = {
        "tft": {
            "max_encoder_length": 24,
            "static_categoricals": ["agency", "sku"],
            "static_reals": ["avg_population_2017", "avg_yearly_household_income_2017"],
            "time_varying_known_categoricals": ["special_days", "month"],
            "variable_groups": {
                "special_days": special_days
            },  # group of categorical variables can be treated as one variable
            "time_varying_known_reals": [
                "time_idx",
                "price_regular",
                "discount_in_percent",
            ],
            "time_varying_unknown_categoricals": [],
            "time_varying_unknown_reals": [
                "volume",  # target column
                "log_volume",
                "industry_volume",
                "soda_volume",
                "avg_max_temp",
                "avg_volume_by_agency",
                "avg_volume_by_sku",
            ],
            "batch_size": 256,
            "max_epochs": 1,
            "gpu_per_trial": -1,
        }
    }
    """The main flaml automl API"""
    automl.fit(
        X_train=X_train,
        y_train=y_train,
        **settings,
        period=time_horizon,
        group_ids=["agency", "sku"],
        fit_kwargs_by_estimator=fit_kwargs_by_estimator,
    )
    """ retrieve best config and best learner"""
    print("Best ML leaner:", automl.best_estimator)
    print("Best hyperparmeter config:", automl.best_config)
    print(f"Best mape on validation data: {automl.best_loss}")
    print(f"Training duration of best run: {automl.best_config_train_time}s")
    print(automl.model.estimator)
    """ pickle and save the automl object """
    import pickle

    with open(artifact_path(__file__, "automl.pkl"), "wb") as f:
        pickle.dump(automl, f, pickle.HIGHEST_PROTOCOL)
    """ compute predictions of testing dataset """
    y_pred = automl.predict(X_test)
    """ compute different metric values on testing dataset"""
    from flaml.automl.ml import sklearn_metric_loss_score

    print(y_test)
    print(y_pred)
    assert len(y_pred) == len(y_test)
    assert np.isfinite(np.asarray(y_pred)).all()
    print("mape", "=", sklearn_metric_loss_score("mape", y_pred, y_test))

    def smape(y_pred, y_test):
        import numpy as np

        y_test, y_pred = np.array(y_test), np.array(y_pred)
        denominator = np.abs(y_pred) + np.abs(y_test)
        ratios = np.divide(
            2 * np.abs(y_pred - y_test),
            denominator,
            out=np.zeros_like(denominator, dtype=float),
            where=denominator != 0,
        )
        return float(np.mean(ratios) * 100)

    error = smape(y_pred, y_test)
    print("smape", "=", error)
    # A threefold scale error gives 100% SMAPE. Allow for variation after one epoch.
    assert error < 100
    # TODO: compute prediction for a specific time series
    # """compute prediction for a specific time series"""
    # a01_sku01_preds = automl.predict(X_test[(X_test["agency"] == "Agency_01") & (X_test["sku"] == "SKU_01")])
    # print("Agency01 SKU_01 predictions: ", a01_sku01_preds)
    from flaml.automl.data import get_output_from_log

    (
        time_history,
        best_valid_loss_history,
        valid_loss_history,
        config_history,
        metric_history,
    ) = get_output_from_log(filename=settings["log_file_name"], time_budget=budget)
    for config in config_history:
        print(config)
    print(automl.resource_attr)
    print(automl.max_resource)
    print(automl.min_resource)


def test_cv_step():
    n = 300
    time_col = "date"
    df = pd.DataFrame(
        {
            time_col: pd.date_range(start="1/1/2001", periods=n, freq="D"),
            "y": np.sin(np.linspace(start=0, stop=200, num=n)),
        }
    )

    def split_by_date(df: pd.DataFrame, dt: datetime.date):
        dt = datetime.datetime(dt.year, dt.month, dt.day)
        return df[df[time_col] <= dt], df[df[time_col] > dt]

    horizon = 60
    data_end = df.date.max()
    train_end = data_end - datetime.timedelta(days=horizon)

    train_df, val_df = split_by_date(df, train_end)
    from flaml import AutoML

    tgts = ["y"]
    # tgt = "SERIES_SANCTIONS"

    preds = {}
    for tgt in tgts:
        features = []  # [c for c in train_df.columns if "SERIES" not in c and c != time_col]

        automl = AutoML(time_budget=5, metric="mae", task="ts_forecast", eval_method="cv")

        automl.fit(
            dataframe=train_df[[time_col] + features + [tgt]],
            label=tgt,
            period=horizon,
            time_col=time_col,
            verbose=4,
            n_splits=5,
            cv_step_size=5,
        )

        pred = automl.predict(val_df)

        if isinstance(pred, pd.DataFrame):
            pred = pred[tgt]
        assert not np.isnan(pred.sum())

        import matplotlib.pyplot as plt

        preds[tgt] = pred
        # plt.figure(figsize=(16, 8), dpi=80)
        # plt.plot(df[time_col], df[tgt])
        # plt.plot(val_df[time_col], pred)
        # plt.legend(["actual", "predicted"])
        # plt.show()

    print("yahoo!")


def test_log_training_metric_ts_models():
    """Test log_training_metric=True for the selected time-series estimators."""
    import statsmodels.api as sm

    from flaml.automl.task.time_series_task import TimeSeriesTask

    estimators_all = TimeSeriesTask("forecast").estimators.keys()
    estimators_to_test = ["xgboost", "arima", "lassolars", "tcn", "snaive", "prophet", "orbit"]
    estimators = [
        est for est in estimators_to_test if est in estimators_all
    ]  # not all estimators available in current python env
    print(f"Testing estimators: {estimators}")

    # Prepare data
    data = sm.datasets.co2.load_pandas().data["co2"]
    data = data.resample("MS").mean()
    data = data.bfill().ffill()
    data = data.to_frame().reset_index()
    data = data.rename(columns={"index": "ds", "co2": "y"})
    num_samples = data.shape[0]
    time_horizon = 12
    split_idx = num_samples - time_horizon
    df = data[:split_idx]

    # Test each time series model with log_training_metric=True
    for estimator in estimators:
        print(f"\nTesting {estimator} with log_training_metric=True")
        automl = AutoML()
        settings = {
            "time_budget": 3,
            "metric": "mape",
            "task": "forecast",
            "eval_method": "holdout",
            "label": "y",
            "log_training_metric": True,  # This should not cause errors
            "estimator_list": [estimator],
        }
        automl.fit(dataframe=df, **settings, period=time_horizon, force_cancel=True)
        print(f"  ✅ {estimator} SUCCESS with log_training_metric=True")
        if automl.best_estimator:
            assert automl.best_estimator == estimator


def test_sarimax_overlapping_lags_validation():
    from flaml.automl.time_series import SARIMAX, TimeSeriesDataset

    n = 120
    data = pd.DataFrame(
        {
            "ds": pd.date_range(start="2010-01-01", periods=n, freq="MS"),
            "y": np.sin(np.arange(n) / 4) + np.random.RandomState(2023).randn(n) * 0.1,
        }
    )
    # Config from issue #845: p = 4 >= s = 4 with P = 1 > 0 and q = 5 >= s = 4
    # with Q = 2 > 0, so both AR and MA lags overlap the seasonal lags and
    # statsmodels would raise ValueError without clamping.
    estimator = SARIMAX(task="ts_forecast", **{"p": 4, "d": 0, "q": 5, "P": 1, "D": 3, "Q": 2, "s": 4})
    assert estimator.params["p"] == 3, "p must be clamped below the seasonal period s"
    assert estimator.params["q"] == 3, "q must be clamped below the seasonal period s"
    # fitting must complete instead of raising the overlapping-lag ValueError
    estimator.fit(TimeSeriesDataset(data, time_col="ds", target_names="y"))
    assert len(estimator.predict(6)) == 6

    # AR overlap only: p >= s with P > 0 must clamp p, q < s must stay unchanged.
    estimator = SARIMAX(task="ts_forecast", **{"p": 3, "d": 0, "q": 2, "P": 2, "D": 1, "Q": 0, "s": 3})
    assert estimator.params["p"] == 2
    assert estimator.params["q"] == 2
    estimator.fit(TimeSeriesDataset(data, time_col="ds", target_names="y"))
    assert len(estimator.predict(6)) == 6

    # MA overlap only: q >= s with Q > 0 must clamp q, p < s must stay unchanged.
    estimator = SARIMAX(task="ts_forecast", **{"p": 1, "d": 0, "q": 3, "P": 0, "D": 0, "Q": 1, "s": 3})
    assert estimator.params["p"] == 1
    assert estimator.params["q"] == 2
    estimator.fit(TimeSeriesDataset(data, time_col="ds", target_names="y"))
    assert len(estimator.predict(6)) == 6

    # Non-overlapping configs must pass through untouched.
    estimator = SARIMAX(task="ts_forecast", **{"p": 2, "d": 1, "q": 2, "P": 1, "D": 0, "Q": 1, "s": 12})
    assert (estimator.params["p"], estimator.params["q"]) == (2, 2)

    # The defensive fit() fallback must clamp only the overlapping component:
    # here only AR overlaps (P > 0, Q = 0), so the valid q must be preserved.
    estimator = SARIMAX(task="ts_forecast", **{"p": 1, "d": 0, "q": 1, "P": 1, "D": 0, "Q": 1, "s": 4})
    estimator.params.update({"p": 4, "q": 6, "P": 1, "Q": 0})
    estimator.fit(TimeSeriesDataset(data, time_col="ds", target_names="y"))
    assert (estimator.params["p"], estimator.params["q"]) == (3, 6)
    assert len(estimator.predict(6)) == 6

    # MA-only overlap (P = 0, Q > 0): the valid p must be preserved.
    estimator = SARIMAX(task="ts_forecast", **{"p": 1, "d": 0, "q": 1, "P": 1, "D": 0, "Q": 1, "s": 4})
    estimator.params.update({"p": 6, "q": 4, "P": 0, "Q": 4})
    estimator.fit(TimeSeriesDataset(data, time_col="ds", target_names="y"))
    assert (estimator.params["p"], estimator.params["q"]) == (6, 3)
    assert len(estimator.predict(6)) == 6

    # Flexible (sparse) lag specifications must pass through unchanged instead
    # of raising TypeError when compared against the scalar seasonal period.
    sparse_config = {"p": (0, 1, 13), "d": 0, "q": (0, 3), "P": 0, "D": 1, "Q": (0, 12), "s": 12}
    estimator = SARIMAX(task="ts_forecast", **sparse_config)
    assert estimator.params["p"] == (0, 1, 13)
    assert estimator.params["Q"] == (0, 12)
    estimator = SARIMAX(task="ts_forecast", **{"p": (1, 13), "d": 0, "q": 2, "P": 2, "D": 0, "Q": 1, "s": 12})
    assert estimator.params["p"] == (1, 13)
    assert estimator.params["q"] == 2

    # An overlapping sparse order cannot be repaired by clamping, so fit() must
    # surface statsmodels' error after a single construction attempt, without a
    # fallback warning or a pointless retry of an order that cannot change.
    from unittest.mock import patch

    import statsmodels.tsa.statespace.sarimax as sarimax_module

    estimator = SARIMAX(task="ts_forecast", **{"p": 1, "d": 0, "q": 1, "P": 1, "D": 0, "Q": 1, "s": 4})
    estimator.params.update({"p": (1, 4), "q": 0, "P": 1, "Q": 0, "s": 4})
    with patch.object(sarimax_module, "SARIMAX", wraps=sarimax_module.SARIMAX) as constructor:
        with pytest.raises(ValueError, match="are in both the seasonal and non-seasonal"):
            estimator.fit(TimeSeriesDataset(data, time_col="ds", target_names="y"))
    constructor.assert_called_once()
    assert estimator.params["p"] == (1, 4)

    # A mixed residual config: the scalar AR side can be clamped, but the sparse
    # MA side still overlaps, so the retry fails and the reported orders must
    # stay unchanged.
    estimator = SARIMAX(task="ts_forecast", **{"p": 1, "d": 0, "q": 1, "P": 1, "D": 0, "Q": 1, "s": 4})
    estimator.params.update({"p": 4, "q": (4,), "P": 1, "Q": 1, "s": 4})
    with pytest.raises(ValueError, match="are in both the seasonal and non-seasonal"):
        estimator.fit(TimeSeriesDataset(data, time_col="ds", target_names="y"))
    assert estimator.params["p"] == 4
    assert estimator.params["q"] == (4,)


@pytest.mark.parametrize("stage", ["construction", "fitting"])
def test_sarimax_unrelated_valueerror_propagates(stage):
    from unittest.mock import MagicMock, patch

    import statsmodels.tsa.statespace.sarimax as sarimax_module

    from flaml.automl.time_series import SARIMAX, TimeSeriesDataset

    n = 120
    data = pd.DataFrame(
        {
            "ds": pd.date_range(start="2010-01-01", periods=n, freq="MS"),
            "y": np.sin(np.arange(n) / 4) + np.random.RandomState(2023).randn(n) * 0.1,
        }
    )
    estimator = SARIMAX(task="ts_forecast", **{"p": 1, "d": 0, "q": 1, "P": 1, "D": 0, "Q": 1, "s": 4})
    if stage == "construction":
        side_effect = ValueError("some unrelated construction error")
        with patch.object(sarimax_module, "SARIMAX", side_effect=side_effect) as constructor:
            with pytest.raises(ValueError, match="unrelated construction"):
                estimator.fit(TimeSeriesDataset(data, time_col="ds", target_names="y"))
        constructor.assert_called_once()
    else:
        mock_model = MagicMock()
        mock_model.fit.side_effect = ValueError("some unrelated fitting error")
        with patch.object(sarimax_module, "SARIMAX", return_value=mock_model) as constructor:
            with pytest.raises(ValueError, match="unrelated fitting"):
                estimator.fit(TimeSeriesDataset(data, time_col="ds", target_names="y"))
        constructor.assert_called_once()
        mock_model.fit.assert_called_once()
    # The unrelated error must propagate without retrying or changing the orders.
    assert (estimator.params["p"], estimator.params["q"]) == (1, 1)


if __name__ == "__main__":
    # test_forecast_automl(60)
    # test_multivariate_forecast_num(5)
    # test_multivariate_forecast_cat(5)
    # test_numpy()
    # test_forecast_classification(5)
    # test_forecast_panel()
    # test_cv_step()
    test_log_training_metric_ts_models()
