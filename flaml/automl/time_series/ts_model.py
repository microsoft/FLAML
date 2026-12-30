import logging
import math
import os
import time
import warnings
from datetime import datetime
from typing import List, Optional, Union

try:
    import pandas as pd
    from pandas import DataFrame, Series, to_datetime
except ImportError:

    class PD:
        pass

    pd = PD()
    pd.DataFrame = None
    pd.Series = None
    DataFrame = Series = None


import numpy as np

from flaml import tune
from flaml.automl.data import TS_TIMESTAMP_COL, TS_VALUE_COL
from flaml.automl.model import (
    CatBoostEstimator,
    ExtraTreesEstimator,
    LassoLarsEstimator,
    LGBMEstimator,
    RandomForestEstimator,
    SKLearnEstimator,
    XGBoostLimitDepthEstimator,
    XGBoostSklearnEstimator,
    logger,
    suppress_stdout_stderr,
)
from flaml.automl.task import Task
from flaml.automl.time_series.ts_data import (
    TimeSeriesDataset,
    _legacy_generated_columns,
    create_forward_frame,
    enrich_dataframe,
    enrich_dataset,
    next_forecast_timestamp,
    normalize_ts_data,
)


def _ignore_expected_statsmodels_warnings():
    """Hide the statsmodels warnings that are expected while many configurations are tried.

    The filters stay active for the rest of the process, so they only match these messages. Call this after
    importing the statsmodels model, because that import puts its own "always" filters in front.
    """
    for message in (
        "No frequency information was provided",
        "(Maximum Likelihood o|O)ptimization failed to converge",
        "Too few observations to estimate starting parameters",
    ):
        warnings.filterwarnings("ignore", message=message)


class TimeSeriesEstimator(SKLearnEstimator):
    # whether an earlier version enriched the training data before the base fit recorded it, so that its
    # regressors include the calendar features (Prophet and TCN)
    _legacy_regressors_enriched = False

    def __init__(self, task="ts_forecast", n_jobs=1, **params):
        super().__init__(task, **params)
        self.time_col: Optional[str] = None
        self.target_names: Optional[Union[str, List[str]]] = None
        self.frequency: Optional[str] = None
        self.end_date: Optional[datetime] = None
        self.train_end_date: Optional[datetime] = None
        self.regressors: Optional[List[str]] = None
        self.user_regressors: List[str] = []

    def enrich(
        self,
        X: Union[int, TimeSeriesDataset, DataFrame],
        remove_constants: bool = False,
    ):
        X = normalize_ts_data(X, None, self.time_col, None)
        if isinstance(X, int):
            X = create_forward_frame(self.frequency, X, self.end_date, self.time_col)

        fourier_degree = self.params.get("monthly_fourier_degree", 4)
        # a model saved before the non-Fourier calendar features were raw values still gets the features
        # it was trained on
        enrich_kwargs = dict(
            remove_constants=remove_constants,
            fourier_time=self.params.get("fourier_time_features"),
            input_columns=self._training_input_columns(X),
            required_columns=self._trained_feature_columns(),
        )

        if isinstance(X, TimeSeriesDataset):
            return enrich_dataset(X, fourier_degree, **enrich_kwargs)

        return enrich_dataframe(X, fourier_degree, **enrich_kwargs)

    def _training_input_columns(self, X):
        # the columns given for training, None before that
        input_columns = getattr(self, "_input_columns", None)
        if input_columns is not None or getattr(self, "time_col", None) is None:
            return input_columns
        regressors = self._legacy_regressors()
        if regressors is None or self._legacy_regressors_enriched:
            # these also include the calendar features enrichment added then, which must be generated again.
            # An input can't have had such a name, because enrichment raised an error for it. It never
            # generated raw calendar names such as date_month, so a regressor of that name was an input
            trained = self._trained_feature_columns() if regressors is None else regressors
            data = X.train_data if isinstance(X, TimeSeriesDataset) else pd.DataFrame(X)
            fourier_degree = self.params.get("monthly_fourier_degree", 4)
            generated = set()
            for column in data.columns:
                # a date column that the model wasn't trained on had no calendar features
                known = column == self.time_col or column in trained
                if known and pd.api.types.is_datetime64_any_dtype(data[column]):
                    generated |= _legacy_generated_columns(column, fourier_degree)
            regressors = [c for c in trained if c not in generated]
        return [self.time_col, *self._target_columns(), *regressors]

    def _legacy_regressors(self):
        # the regressors that a model saved before the input columns were recorded has, or else those of its
        # training data. None if it has neither
        regressors = getattr(self, "user_regressors", None)
        if regressors is None:
            regressors = getattr(getattr(self, "X_train", None), "regressors", None)
        return regressors

    def _target_columns(self):
        targets = getattr(self, "target_names", None)
        if targets is None:
            return []
        return [targets] if isinstance(targets, str) else list(targets)

    def _training_regressors(self, X):
        # the regressors given for training, without the calendar features that enrichment adds
        others = {self.time_col, *self._target_columns()}
        return [column for column in self._training_input_columns(X) or () if column not in others]

    def _trained_feature_columns(self):
        # the feature columns the fitted model takes, which enrichment must produce
        return [*(getattr(self, "regressors", None) or ()), *(getattr(self, "feature_cols", None) or ())]

    def _remember_input_columns(self, X):
        # the columns given for training, before calendar features are added
        data = X.train_data if isinstance(X, TimeSeriesDataset) else X
        self._input_columns = list(getattr(data, "columns", ()))

    @classmethod
    def search_space(cls, data: TimeSeriesDataset, task: Task, pred_horizon: int):
        space = cls._search_space(data=data, task=task, pred_horizon=pred_horizon)
        space.update(cls.top_search_space())
        return space

    @staticmethod
    def adjust_scale(scale: int, data_len: int, pred_horizon: int):
        points = data_len - pred_horizon
        max_lags = math.floor(points / scale)

        while scale > 2:
            if max_lags >= 2:
                break
            scale = math.ceil(scale / 1.7)
            max_lags = math.floor(points / scale)

        assert scale >= 2 and max_lags >= 2, f"Too few points ({data_len}) for prediction horizon {pred_horizon}"

        return scale, max_lags

    @classmethod
    def top_search_space(cls):
        return {
            "monthly_fourier_degree": {
                "domain": tune.randint(lower=0, upper=8),
                "init_value": 4,
                "low_cost_init_value": 2,
            },
            "fourier_time_features": {
                "domain": tune.randint(lower=0, upper=2),  # tune.choice([True, False]),
                "init_value": 1,
                "low_cost_init_value": 0,
            },
            "pca_features": {  # disable for now, will deal with occasional svd fail later
                "domain": tune.choice([False]),
                "init_value": False,
                "low_cost_init_value": False,
            },
        }

    @classmethod
    def top_level_params(cls):
        return ["monthly_fourier_degree"]

    def _join(self, X_train, y_train):
        assert TS_TIMESTAMP_COL in X_train, (
            "Dataframe for training ts_forecast model must have column"
            f' "{TS_TIMESTAMP_COL}" with the dates in X_train.'
        )
        y_train = DataFrame(y_train, columns=[TS_VALUE_COL])
        train_df = X_train.join(y_train)
        return train_df

    def fit(self, X_train: TimeSeriesDataset, y_train=None, budget=None, **kwargs):
        # TODO purge y_train
        self.time_col = X_train.time_col
        self.target_names = X_train.target_names
        self.X_train = X_train
        self.regressors = None
        self._remember_input_columns(X_train)
        self.frequency = self.X_train.frequency
        self.end_date = self.X_train.end_date
        self.train_end_date = self.X_train.train_data.iloc[-1][self.time_col]
        self.user_regressors = self.X_train.regressors

    def score(self, X_val: DataFrame, y_val: Series, **kwargs):
        """Evaluate the forecast.

        Returns:
            Without `metric`: the accuracy for classes, else the R² score. Higher is better.
            With `metric`: the loss of that metric, for example 1 - accuracy for "accuracy". Lower is better.
        """
        from sklearn.metrics import accuracy_score, r2_score

        from ..ml import metric_loss_score

        # the statistical models pass the other keyword arguments on to their library
        metric = kwargs.pop("metric", None)
        y_pred = self.predict(X_val, **kwargs)
        if isinstance(X_val, TimeSeriesDataset):
            y_val = X_val.test_data[X_val.target_names[0]]
        if metric:
            return metric_loss_score(metric, y_pred, y_val)
        elif self._task.is_classification():
            return accuracy_score(y_val, y_pred)
        else:
            return r2_score(y_val, y_pred)


class Orbit(TimeSeriesEstimator):
    def fit(self, X_train: TimeSeriesDataset, y_train=None, budget=None, **kwargs):
        # This may be needed to get PyStan to run, needed for Orbit
        os.environ["KMP_DUPLICATE_LIB_OK"] = "True"
        from orbit.models import DLT

        # y_train is ignored, just need it for signature compatibility with other classes
        super().fit(X_train, y_train, budget=budget, **kwargs)
        current_time = time.time()
        self.logger = logging.getLogger("orbit").setLevel(logging.WARNING)

        model_class = self.params.get("model_class", DLT)
        self._model = model_class(
            response_col=X_train.target_names[0],
            date_col=X_train.time_col,
            regressor_col=X_train.regressors,
            # TODO: infer seasonality from frequency
            **self.params,
        )

        with suppress_stdout_stderr():
            self._model.fit(df=X_train.train_data.copy())

        train_time = time.time() - current_time
        return train_time

    def predict(self, X: Union[TimeSeriesDataset, DataFrame], **kwargs):
        if isinstance(X, int):
            X = create_forward_frame(
                self.frequency,
                X,
                self.end_date,
                self.time_col,
            )

        elif isinstance(X, TimeSeriesDataset):
            data = X
            # By default we predict on the dataset's test partition.
            # Some internal call paths (e.g., training-metric logging) may pass a
            # dataset whose test partition is empty; fall back to train partition.
            if data.test_data is not None and len(data.test_data):
                X = data.test_data[data.regressors + [data.time_col]]
            else:
                X = data.train_data[data.regressors + [data.time_col]]

        if self._model is not None:
            forecast = self._model.predict(X, **kwargs)
            out = (
                DataFrame(
                    forecast[
                        [
                            self.time_col,
                            "prediction",
                            "prediction_5",
                            "prediction_95",
                        ]
                    ]
                )
                .reset_index(drop=True)
                .rename(
                    columns={
                        "prediction": self.target_names[0],
                    }
                )
            )

            return out
        else:
            self.logger.warning("Estimator is not fit yet. Please run fit() before predict().")
            return None

    @classmethod
    def _search_space(cls, **params):
        # TODO: fill in a proper search space
        space = {}
        return space


class Prophet(TimeSeriesEstimator):
    """The class for tuning Prophet."""

    _legacy_regressors_enriched = True

    @classmethod
    def _search_space(cls, **params):
        space = {
            "changepoint_prior_scale": {
                "domain": tune.loguniform(lower=0.001, upper=0.05),
                "init_value": 0.05,
                "low_cost_init_value": 0.001,
            },
            "seasonality_prior_scale": {
                "domain": tune.loguniform(lower=0.01, upper=10),
                "init_value": 10,
            },
            "holidays_prior_scale": {
                "domain": tune.loguniform(lower=0.01, upper=10),
                "init_value": 10,
            },
            "seasonality_mode": {
                "domain": tune.choice(["additive", "multiplicative"]),
                "init_value": "multiplicative",
            },
        }
        return space

    def fit(self, X_train, y_train=None, budget=None, **kwargs):
        from prophet import Prophet

        self._model = None  # its regressors must not carry over to this fit
        # the base fit records the input columns, so it sees them before calendar features are added
        super().fit(X_train, y_train, budget=budget, **kwargs)
        X_train = self.enrich(X_train)

        current_time = time.time()

        if isinstance(X_train, TimeSeriesDataset):
            data = X_train
            target_col = data.target_names[0]
            time_col = data.time_col
            regressors = data.regressors
            # this class only supports univariate regression
            train_df = data.train_data[regressors + [target_col, time_col]]
            train_df = train_df.rename(columns={target_col: "y", time_col: "ds"})
        else:
            train_df = self._join(X_train, y_train)

            regressors = list(train_df.columns)
            regressors.remove(TS_TIMESTAMP_COL)
            regressors.remove(TS_VALUE_COL)

        train_df = self._preprocess(train_df)
        logging.getLogger("prophet").setLevel(logging.WARNING)
        nice_params = {k: v for k, v in self.params.items() if k in self._search_space()}
        model = Prophet(**nice_params)
        for regressor in regressors:
            model.add_regressor(regressor)
        with suppress_stdout_stderr():
            model.fit(train_df)
        train_time = time.time() - current_time
        self._model = model
        return train_time

    def _trained_feature_columns(self):
        # Prophet keeps its regressors in the fitted model, also in a model saved by an earlier version
        model = getattr(self, "_model", None)
        return [*super()._trained_feature_columns(), *(getattr(model, "extra_regressors", None) or ())]

    def predict(self, X, **kwargs):
        X = self.enrich(X)
        if isinstance(X, int):
            raise ValueError(
                "predict() with steps is only supported for arima/sarimax."
                " For Prophet, pass a dataframe with the first column containing"
                " the timestamp values."
            )

        if isinstance(X, TimeSeriesDataset):
            data = X
            # By default we predict on the dataset's test partition.
            # Some internal call paths (e.g., training-metric logging) may pass a
            # dataset whose test partition is empty; fall back to train partition.
            if data.test_data is not None and len(data.test_data):
                X = data.test_data[data.regressors + [data.time_col]]
            else:
                X = data.train_data[data.regressors + [data.time_col]]

        X = X.rename(columns={self.time_col: "ds"})
        if self._model is not None:
            X = self._preprocess(X)
            forecast = self._model.predict(X, **kwargs)
            out = forecast["yhat"]
            out.name = self.target_names[0]
            return out

        else:
            logger.warning("Estimator is not fit yet. Please run fit() before predict().")
            return np.ones(X.shape[0])


class StatsModelsEstimator(TimeSeriesEstimator):
    # whether fit drops the calendar features that are constant in the training data
    _drops_constant_features = False

    def _target_name(self) -> str:
        # ``self.target_names`` is set either as a string (e.g., ARIMA.fit
        # at line 447) or as a list (the TimeSeriesEstimator default), so
        # indexing with ``[0]`` on a string would yield only the first
        # character of the column name. Normalize via type check.
        names = self.target_names
        if isinstance(names, str):
            return names
        return names[0]

    def _forecast_frequency(self):
        model_frequency = getattr(getattr(self._model, "model", None), "_index_freq", None)
        return (
            model_frequency
            if isinstance(model_frequency, pd.DateOffset)
            else pd.tseries.frequencies.to_offset(self.frequency)
        )

    def _legacy_regressors(self):
        regressors = super()._legacy_regressors()
        exog = getattr(getattr(getattr(self._model, "model", None), "data", None), "orig_exog", None)
        if regressors is None and self.regressors and exog is not None:
            # A name doesn't tell whether a regressor was given: ARIMA drops constant calendar features, so an
            # input can have the name of one. But the fitted model keeps the training values of its regressors,
            # and those of a calendar feature follow from the dates. Raw calendar names such as date_month weren't
            # generated then, so a regressor of that name was given, also if its values are the calendar months.
            # So was one with the name of a feature that ARIMA dropped, however close its values are
            fourier_degree = self.params.get("monthly_fourier_degree", 4)
            calendar = enrich_dataframe(
                pd.DataFrame({self.time_col: exog.index}),
                fourier_degree,
                remove_constants=self._drops_constant_features,
                fourier_time=self.params.get("fourier_time_features"),
                required_columns=self.regressors,
            )
            generated = _legacy_generated_columns(self.time_col, fourier_degree).intersection(calendar)
            regressors = [c for c in self.regressors if c not in generated or not np.allclose(calendar[c], exog[c])]
        return regressors

    def predict(self, X, **kwargs) -> pd.Series:
        if self._model is None or self._model is False:
            return np.ones(X if isinstance(X, int) else X.shape[0])

        train_end_date = getattr(self, "train_end_date", None)
        if train_end_date is None:
            fitted_index = getattr(getattr(self._model, "model", None), "_index", None)
            if isinstance(fitted_index, pd.DatetimeIndex) and len(fitted_index):
                train_end_date = fitted_index[-1]
        if isinstance(X, int) and train_end_date is not None:
            X = create_forward_frame(self._forecast_frequency(), X, train_end_date, self.time_col)

        if (
            isinstance(X, int)
            and not self.regressors
            and not hasattr(self._model, "get_forecast")
            and self.end_date == getattr(self, "train_end_date", None)
        ):
            forecast = self._model.forecast(steps=X)
            forecast.name = self._target_name()
            return forecast

        X = self.enrich(X)

        if isinstance(X, TimeSeriesDataset):
            data = X
            # By default we predict on the dataset's test partition.
            # Some internal call paths (e.g., training-metric logging) may pass a
            # dataset whose test partition is empty; fall back to train partition.
            if data.test_data is not None and len(data.test_data):
                X = data.test_data[data.regressors + [data.time_col]]
            else:
                X = data.train_data[data.regressors + [data.time_col]]
        else:
            X = X[self.regressors + [self.time_col]]

        if isinstance(X, DataFrame):
            if X.shape[0] == 0:
                return pd.Series([], name=self._target_name(), dtype=float)
            requested_dates = pd.DatetimeIndex(X[self.time_col])
            if requested_dates.hasnans or not requested_dates.is_unique or not requested_dates.is_monotonic_increasing:
                raise ValueError(
                    "Prediction timestamps must be unique, increasing, and aligned with the training frequency."
                )
            start, end = requested_dates[0], requested_dates[-1]
            exog = self._preprocess(X[self.regressors]).values if len(self.regressors) else None
            if train_end_date is not None and start > train_end_date:
                # A regular CV training fold can have a different calendar from the full dataset.
                frequency = self._forecast_frequency()
                first_forecast_date = next_forecast_timestamp(train_end_date, frequency)
                forecast_dates = pd.date_range(start=first_forecast_date, end=end, freq=frequency)
                positions = forecast_dates.get_indexer(requested_dates)
                if (positions < 0).any() or (positions[1:] <= positions[:-1]).any():
                    raise ValueError(
                        "Prediction timestamps must be unique, increasing, and aligned with the training frequency."
                    )
                if exog is not None and len(forecast_dates) != len(requested_dates):
                    if self._training_regressors(X):
                        raise ValueError(
                            "Exogenous values are required for every period between the training data and requested predictions."
                        )
                    forecast_frame = pd.DataFrame({self.time_col: forecast_dates})
                    forecast_frame = self.enrich(forecast_frame)
                    exog = self._preprocess(forecast_frame[self.regressors]).values
                forecast_kwargs = kwargs.copy()
                if (
                    hasattr(self._model, "get_forecast")
                    and getattr(getattr(self._model, "model", None), "_index_generated", False) is True
                ):
                    # statsmodels 0.15 requires an explicit index when training dates were irregular.
                    forecast_kwargs.setdefault("index", forecast_dates)
                positional_forecast = False
                if (
                    isinstance(self, (HoltWinters, Naive, SeasonalNaive))
                    and not isinstance(self._model, SeasonalRandomWalk)
                    and isinstance(frequency, pd.offsets.Day)
                    and pd.Timestamp(train_end_date).tz is not None
                ):
                    from statsmodels.tsa.holtwinters.results import HoltWintersResults, HoltWintersResultsWrapper

                    positional_forecast = isinstance(self._model, (HoltWintersResults, HoltWintersResultsWrapper))
                if positional_forecast:
                    # Holt-Winters can resolve date labels using elapsed hours rather than local calendar days.
                    # Forecast by observation position so both the values and their labels stay aligned.
                    n = len(self._model.fittedvalues)
                    forecast = self._model.predict(start=n, end=n + len(forecast_dates) - 1, **forecast_kwargs)
                elif exog is not None:
                    forecast = self._model.forecast(steps=len(forecast_dates), exog=exog, **forecast_kwargs)
                else:
                    forecast = self._model.forecast(steps=len(forecast_dates), **forecast_kwargs)
                if len(forecast) != len(forecast_dates):
                    raise ValueError("Forecast output length does not match the requested time grid.")
                if "index" not in kwargs and (
                    not isinstance(forecast.index, pd.DatetimeIndex)
                    or (positional_forecast and not forecast.index.equals(forecast_dates))
                ):
                    forecast = forecast.copy()
                    forecast.index = forecast_dates.rename(self.time_col)
                if len(forecast_dates) != len(requested_dates):
                    forecast = forecast.iloc[positions]
            elif train_end_date is not None and end > train_end_date:
                raise ValueError("Prediction timestamps cannot span both training and future periods.")
            elif (
                train_end_date is None
                and getattr(getattr(self._model, "model", None), "_index_generated", False) is True
            ):
                # Legacy irregular models cannot resolve dates against a generated integer index.
                forecast_kwargs = kwargs.copy()
                if exog is not None:
                    forecast_kwargs["exog"] = exog
                if hasattr(self._model, "get_forecast"):
                    forecast_kwargs.setdefault("index", pd.DatetimeIndex(X[self.time_col]))
                    forecast = self._model.get_forecast(steps=len(X), **forecast_kwargs).predicted_mean
                else:
                    forecast = self._model.forecast(steps=len(X), **forecast_kwargs)
                if len(forecast) != len(requested_dates):
                    raise ValueError("Forecast output length does not match the requested timestamps.")
                if "index" not in kwargs and not isinstance(forecast.index, pd.DatetimeIndex):
                    forecast = forecast.copy()
                    forecast.index = requested_dates
            else:
                fitted_index = getattr(getattr(self._model, "model", None), "_index", None)
                if not isinstance(fitted_index, pd.DatetimeIndex):
                    fitted_index = getattr(getattr(self._model, "fittedvalues", None), "index", None)
                if isinstance(fitted_index, pd.DatetimeIndex) and (fitted_index.get_indexer(requested_dates) < 0).any():
                    raise ValueError(
                        "Prediction timestamps must be unique, increasing, and aligned with the training frequency."
                    )
                if exog is not None:
                    forecast = self._model.predict(start=start, end=end, exog=exog, **kwargs)
                else:
                    forecast = self._model.predict(start=start, end=end, **kwargs)
                # The model predicts every period from start to end; keep only the requested timestamps
                positions = pd.DatetimeIndex(forecast.index).get_indexer(requested_dates)
                if (positions < 0).any() or (positions[1:] <= positions[:-1]).any():
                    raise ValueError(
                        "Prediction timestamps must be unique, increasing, and aligned with the training frequency."
                    )
                if len(positions) != len(forecast):
                    forecast = forecast.iloc[positions]
        else:
            raise ValueError(
                "X needs to be either a pandas Dataframe with dates as the first column"
                " or an int number of periods for predict()."
            )
        forecast.name = self._target_name()
        return forecast


class ARIMA(StatsModelsEstimator):
    """The class for tuning ARIMA."""

    _drops_constant_features = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if not all([p in self.params for p in ["p", "d", "q"]]):
            print("arima params at init time:")
            print(self.params)
            try:
                raise ValueError("ARIMA initialized without required params p, d, q")
            except Exception as e:
                import traceback

                print(traceback.format_exc())
                raise e

    @classmethod
    def _search_space(cls, data: TimeSeriesDataset, task: Task, pred_horizon: int, **params):
        scale, _ = cls.adjust_scale(data.next_scale(), len(data.train_data), pred_horizon)
        space = {
            "p": {
                "domain": tune.qrandint(lower=0, upper=2 * scale, q=1),
                "init_value": scale,
                "low_cost_init_value": 0,
            },
            "d": {
                "domain": tune.qrandint(lower=0, upper=6, q=1),
                "init_value": 1,
                "low_cost_init_value": 0,
            },
            "q": {
                "domain": tune.qrandint(lower=0, upper=2 * scale, q=1),
                "init_value": scale,
                "low_cost_init_value": 0,
            },
        }
        return space

    def _join(self, X_train, y_train):
        train_df = super()._join(X_train, y_train)
        train_df.index = to_datetime(train_df[TS_TIMESTAMP_COL])
        train_df = train_df.drop(TS_TIMESTAMP_COL, axis=1)
        return train_df

    def fit(self, X_train, y_train=None, budget=None, **kwargs):
        super().fit(X_train, y_train, budget=budget, **kwargs)
        X_train = self.enrich(X_train, remove_constants=self._drops_constant_features)

        from statsmodels.tsa.arima.model import ARIMA as ARIMA_estimator

        _ignore_expected_statsmodels_warnings()
        current_time = time.time()

        if isinstance(X_train, TimeSeriesDataset):
            data = X_train
            # this class only supports univariate regression
            target_col = data.target_names[0] if isinstance(data.target_names, list) else data.target_names
            self.regressors = data.regressors
            train_df = data.train_data[self.regressors + [target_col]]
            train_df.index = to_datetime(data.train_data[data.time_col])
            self.time_col = data.time_col
            self.target_names = target_col
        else:
            target_col = TS_VALUE_COL
            train_df = self._join(X_train, y_train)
            self.regressors = list(train_df)
            self.regressors.remove(TS_VALUE_COL)

        train_df = self._preprocess(train_df)

        if len(self.regressors):
            model = ARIMA_estimator(
                train_df[[target_col]],
                exog=train_df[self.regressors],
                order=(self.params["p"], self.params["d"], self.params["q"]),
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
        else:
            model = ARIMA_estimator(
                train_df,
                order=(self.params["p"], self.params["d"], self.params["q"]),
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
        with suppress_stdout_stderr():
            model = model.fit()
        train_time = time.time() - current_time
        self._model = model
        return train_time


class SARIMAX(StatsModelsEstimator):
    """The class for tuning SARIMA."""

    @classmethod
    def _search_space(cls, data: TimeSeriesDataset, task: Task, pred_horizon: int, **params):
        scale, max_lags = cls.adjust_scale(data.next_scale(), len(data.train_data), pred_horizon)

        # TODO: instead, downscale the dataset and take next_scale from that for P and Q
        scales = [
            s for s in [scale, 2 * scale, 3 * scale, 4 * scale] if s * max_lags <= len(data.train_data) - pred_horizon
        ]

        space = {
            "p": {
                "domain": tune.qrandint(lower=0, upper=scale - 1, q=1),
                "init_value": scale - 1,
                "low_cost_init_value": 0,
            },
            "d": {
                "domain": tune.qrandint(lower=0, upper=6, q=1),
                "init_value": 0,
                "low_cost_init_value": 0,
            },
            "q": {
                "domain": tune.qrandint(lower=0, upper=scale - 1, q=1),
                "init_value": scale - 1,
                "low_cost_init_value": 0,
            },
            "P": {
                "domain": tune.qrandint(lower=0, upper=min(10, max_lags), q=1),
                "init_value": 3,
                "low_cost_init_value": 0,
            },
            "D": {
                "domain": tune.qrandint(lower=0, upper=6, q=1),
                "init_value": 0,
                "low_cost_init_value": 0,
            },
            "Q": {
                "domain": tune.qrandint(lower=0, upper=min(10, max_lags), q=1),
                "init_value": 3,
                "low_cost_init_value": 0,
            },
            "s": {
                "domain": tune.choice(scales),
                "init_value": scale,
            },
        }
        return space

    def fit(self, X_train, y_train=None, budget=None, **kwargs):
        super().fit(X_train, y_train, budget=budget, **kwargs)
        X_train = self.enrich(X_train)

        from statsmodels.tsa.statespace.sarimax import SARIMAX as SARIMAX_estimator

        _ignore_expected_statsmodels_warnings()
        current_time = time.time()

        if isinstance(X_train, TimeSeriesDataset):
            data = X_train
            target_col = data.target_names[0]
            self.regressors = data.regressors
            # this class only supports univariate regression
            train_df = data.train_data[self.regressors + [target_col]]
            train_df.index = to_datetime(data.train_data[data.time_col])
        else:
            target_col = TS_VALUE_COL
            train_df = self._join(X_train, y_train)
            self.regressors = list(train_df)
            self.regressors.remove(TS_VALUE_COL)

        train_df = self._preprocess(train_df)
        # regressors = list(train_df)
        # regressors.remove(target_col)
        if self.regressors:
            # With fourier_time_features off, the calendar features once included cosines of whole
            # turns, constant 1, that gave an undifferenced model its intercept; the raw calendar
            # values don't, so ask for the constant when no regressor provides one.
            exog = train_df[self.regressors]
            trend = (
                "c"
                if not self.params.get("fourier_time_features")
                and self.params["d"] == 0
                and self.params["D"] == 0
                and not ((exog.nunique(dropna=False) == 1) & exog.iloc[0].ne(0)).any()
                else None
            )
            model = SARIMAX_estimator(
                train_df[[target_col]],
                exog=exog,
                trend=trend,
                order=(self.params["p"], self.params["d"], self.params["q"]),
                seasonal_order=(
                    self.params["P"],
                    self.params["D"],
                    self.params["Q"],
                    self.params["s"],
                ),
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
        else:
            model = SARIMAX_estimator(
                train_df,
                order=(self.params["p"], self.params["d"], self.params["q"]),
                seasonal_order=(
                    self.params["P"],
                    self.params["D"],
                    self.params["Q"],
                    self.params["s"],
                ),
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
        with suppress_stdout_stderr():
            model = model.fit()
        train_time = time.time() - current_time
        self._model = model
        return train_time


class HoltWinters(StatsModelsEstimator):
    """
    The class for tuning Holt Winters model, aka 'Triple Exponential Smoothing'.
    """

    @classmethod
    def _search_space(cls, data: TimeSeriesDataset, task: Task, pred_horizon: int, **params):
        space = {
            "damped_trend": {"domain": tune.choice([True, False]), "init_value": False},
            "trend": {"domain": tune.choice(["add", "mul", None]), "init_value": "add"},
            "seasonal": {
                "domain": tune.choice(["add", "mul", None]),
                "init_value": "add",
            },
            "use_boxcox": {"domain": tune.choice([False, True]), "init_value": False},
            "seasonal_periods": {  # statsmodels casts this to None if "seasonal" is None
                "domain": tune.choice([7, 12, 4, 52, 6]),  # weekly, yearly, quarterly, weekly w yearly data
                "init_value": 7,
            },
        }
        return space

    def fit(self, X_train, y_train, budget=None, free_mem_ratio=0, **kwargs):
        from statsmodels.tsa.holtwinters import (
            ExponentialSmoothing as HWExponentialSmoothing,
        )

        _ignore_expected_statsmodels_warnings()
        current_time = time.time()
        super().fit(X_train, y_train, budget=budget, **kwargs)
        X_train = self.enrich(X_train)

        self.regressors = []
        if isinstance(X_train, TimeSeriesDataset):
            data = X_train
            target_col = data.target_names[0]
            regressors = data.regressors
            # this class only supports univariate regression
            train_df = data.train_data[self.regressors + [target_col]]
            train_df.index = to_datetime(data.train_data[data.time_col])
        else:
            target_col = TS_VALUE_COL
            train_df = self._join(X_train, y_train)
            regressors = list(train_df)
            regressors.remove(TS_VALUE_COL)

        if regressors:
            logger.warning("Regressors are ignored for Holt-Winters ETS models.")

        train_df = self._preprocess(train_df)

        # Override incompatible parameters
        if (
            train_df.shape[0] < 2 * self.params["seasonal_periods"]
        ):  # this would prevent heuristic initialization to work properly
            self.params["seasonal"] = None
        # Statsmodels requires strictly positive observations for multiplicative components.
        if "mul" in (self.params["seasonal"], self.params["trend"]) and (train_df[target_col] <= 0).any():
            if self.params["seasonal"] == "mul":
                self.params["seasonal"] = "add"
            if self.params["trend"] == "mul":
                self.params["trend"] = "add"
        if not self.params["seasonal"] or self.params["trend"] not in ["mul", "add"]:
            self.params["damped_trend"] = False
        model = HWExponentialSmoothing(
            train_df[[target_col]],
            damped_trend=self.params["damped_trend"],
            seasonal=self.params["seasonal"],
            seasonal_periods=self.params["seasonal_periods"] if self.params["seasonal"] else None,
            trend=self.params["trend"],
            initialization_method="estimated",
        )
        with suppress_stdout_stderr():
            model = model.fit()
        train_time = time.time() - current_time
        self._model = model
        return train_time


class SimpleForecaster(StatsModelsEstimator):
    """Base class for Naive Forecaster like Seasonal Naive, Naive, Seasonal Average, Average"""

    @classmethod
    def _search_space(cls, data: TimeSeriesDataset, task: Task, pred_horizon: int, **params):
        # A season cannot be longer than the training history; with holdout, data.train_data
        # excludes the validation rows, and every cross-validation fold has at least pred_horizon rows
        max_season = max(1, min(pred_horizon, len(data.train_data)))
        return {
            "season": {
                "domain": tune.randint(1, max_season + 1),
                "init_value": max_season,
            }
        }

    def joint_preprocess(self, X_train, y_train=None):
        super().fit(X_train, y_train)
        X_train = self.enrich(X_train)

        self.regressors = []

        if isinstance(X_train, TimeSeriesDataset):
            data = X_train
            target_col = data.target_names[0]
            # this class only supports univariate regression
            train_df = data.train_data[self.regressors + [target_col]]
            train_df.index = to_datetime(data.train_data[data.time_col])
        else:
            target_col = TS_VALUE_COL
            train_df = self._join(X_train, y_train)

        self.time_col = data.time_col
        self.target_names = data.target_names

        train_df = self._preprocess(train_df)
        return train_df, target_col

    def fit(self, X_train, y_train=None, budget=None, **kwargs):
        from statsmodels.tsa.holtwinters import SimpleExpSmoothing

        _ignore_expected_statsmodels_warnings()
        self.season = self.params.get("season", 1)
        current_time = time.time()
        train_df, target_col = self.joint_preprocess(X_train, y_train)

        model = SimpleExpSmoothing(
            train_df[[target_col]],
            initialization_method="estimated",
        )
        with suppress_stdout_stderr():
            model = model.fit(smoothing_level=self.smoothing_level)
        train_time = time.time() - current_time
        self._model = model
        return train_time


class SeasonalRandomWalk:
    """Point forecasts of a seasonal random walk, where each value repeats the one a season earlier."""

    def __init__(self, y: pd.Series, season: int, frequency: str):
        self.season = season
        self.frequency = frequency
        self.last_date = y.index[-1]
        self.last_cycle = y.to_numpy()[-season:]
        # In-sample predictions; only the first season has no earlier value and uses the first
        # observation, while a missing target later on stays missing one season ahead
        self.fittedvalues = y.shift(season)
        self.fittedvalues.iloc[:season] = y.iloc[0]

    def forecast(self, steps: int, **kwargs) -> pd.Series:
        start = next_forecast_timestamp(self.last_date, pd.tseries.frequencies.to_offset(self.frequency))
        index = pd.date_range(start=start, periods=steps, freq=self.frequency)
        return pd.Series(np.resize(self.last_cycle, steps), index=index)

    def predict(self, start, end, **kwargs) -> pd.Series:
        return self.fittedvalues.loc[start:end]


class SeasonalNaive(SimpleForecaster):
    smoothing_level = 1.0

    def fit(self, X_train, y_train=None, budget=None, **kwargs):
        season = self.params.get("season", 1)
        if isinstance(season, bool) or not isinstance(season, (int, np.integer)) or season < 1:
            raise ValueError(f"season must be a positive integer, got {season!r}.")
        if season == 1:
            return super().fit(X_train, y_train, budget=budget, **kwargs)
        current_time = time.time()
        self.season = int(season)
        train_df, target_col = self.joint_preprocess(X_train, y_train)
        if len(train_df) < self.season:
            raise ValueError(
                f"SeasonalNaive needs at least season={self.season} training observations, got {len(train_df)}."
            )
        self._model = SeasonalRandomWalk(train_df[target_col], self.season, self.frequency)
        return time.time() - current_time


class Naive(SimpleForecaster):
    smoothing_level = 1.0

    @classmethod
    def _search_space(cls, data: TimeSeriesDataset, task: Task, pred_horizon: int, **params):
        return {}


class SeasonalAverage(SimpleForecaster):
    def fit(self, X_train, y_train=None, budget=None, **kwargs):
        from statsmodels.tsa.ar_model import AutoReg, ar_select_order

        start_time = time.time()

        self.season = kwargs.get("season", self.params.get("season", 1))  # seasonality period
        train_df, target_col = self.joint_preprocess(X_train, y_train)
        # The lag order is selected up to the season, as far as the training rows allow: after
        # dropping the first maxlag rows, the maxlag lags and the constant need one residual degree of freedom
        maxlag = min(self.season, (len(train_df) - 2) // 2)
        selection_res = ar_select_order(train_df[target_col], maxlag=maxlag)

        # Fit autoregressive model with optimal order
        model = AutoReg(train_df[target_col], lags=selection_res.ar_lags)
        self._model = model.fit()
        end_time = time.time()

        return end_time - start_time


class Average(SimpleForecaster):
    @classmethod
    def _search_space(cls, data: TimeSeriesDataset, task: Task, pred_horizon: int, **params):
        return {}

    def fit(self, X_train, y_train=None, budget=None, **kwargs):
        from statsmodels.tsa.ar_model import AutoReg

        start_time = time.time()
        train_df, target_col = self.joint_preprocess(X_train, y_train)
        model = AutoReg(train_df[target_col], lags=0)
        self._model = model.fit()
        end_time = time.time()

        return end_time - start_time


class TS_SKLearn(TimeSeriesEstimator):
    """The class for tuning SKLearn Regressors for time-series forecasting"""

    base_class = SKLearnEstimator
    GPU_PER_TRIAL_PASSTHROUGH = True  # handed on to the regressors inside, which do the GPU handling

    @classmethod
    def _search_space(cls, data: TimeSeriesDataset, task: Task, pred_horizon: int, **params):
        data_size = data.train_data.shape
        space = cls.base_class.search_space(data_size=data_size, task=task, **params)

        scale, _ = cls.adjust_scale(data.next_scale(), len(data.train_data), pred_horizon)

        max_lags = max(3 * scale, int(np.sqrt(data_size[0])))
        max_lags = min(max_lags, data_size[0] - pred_horizon - 1)

        space.update(
            {
                "lags": {
                    "domain": tune.randint(lower=1, upper=max_lags),
                    "init_value": min(max_lags, scale),
                },
            }
        )
        return space

    def __init__(self, task="ts_forecast", **params):
        # TODO: pass task objects throughout
        super().__init__(task, **params)
        self._model = None
        self.ts_task = task

    def fit(self, X_train, y_train=None, budget=None, **kwargs):
        super().fit(X_train, y_train, budget=budget, **kwargs)
        X_train = self.enrich(X_train)

        current_time = time.time()
        if isinstance(X_train, TimeSeriesDataset):
            data = X_train
            X_train = data.train_data[data.regressors + [data.time_col]]
            self.regressors = data.regressors
            # this class only supports univariate regression
            y_train = data.y_train
            self.time_col = data.time_col
            self.target_names = data.target_names
        elif isinstance(X_train, DataFrame):
            self.time_col = X_train.columns.tolist()[0]

            # X_train = self.transform_X(X_train)
            self.regressors = X_train.columns.tolist()[1:]
        else:
            raise ValueError("Unknown X type")

        X_train = self._preprocess(X_train)

        est_params = {k: v for k, v in self.params.items() if k not in self.top_search_space().keys()}

        from flaml.automl.time_series.sklearn import SklearnWrapper

        horizon = kwargs.pop("period")
        lags = est_params.pop("lags")
        est_params["task"] = self._task
        if kwargs.get("gpu_per_trial"):
            est_params["gpu_per_trial"] = kwargs["gpu_per_trial"]
            # what the caller really supplied, so that FLAML's defaults stay replaceable by GPU settings
            est_params["_explicit_params"] = self._explicit_params
        self._model = SklearnWrapper(
            self.base_class,
            horizon=horizon,
            lags=lags,
            init_params=est_params,
            pca_features=self.params.get("pca_features", False),
        )
        self._model.fit(X_train[self.regressors], y_train)

        train_time = time.time() - current_time
        return train_time

    def predict(self, X, **kwargs):
        X = self.enrich(X)
        if isinstance(X, TimeSeriesDataset):
            data = X
            X = data.test_data
            # By default we predict on the dataset's test partition.
            # Some internal call paths (e.g., training-metric logging) may pass a
            # dataset whose test partition is empty; fall back to train partition.
            if data.test_data is not None and len(data.test_data):
                X = data.test_data
            else:
                X = data.train_data

        if self._model is not None:
            # The horizon models consume regressors in chronological order, including recursive forecasts.
            dates = X.get(self.time_col)
            order = None
            if not self._task.is_ts_forecastpanel() and dates is not None and not dates.is_monotonic_increasing:
                order = dates.array.argsort(kind="stable")
                request_index = X.index
                X = X.iloc[order]

            X = X[self.regressors]
            # X = self.transform_X(X)
            X = self._preprocess(X)
            forecast = self._model.predict(X)
            if order is not None:
                # Restore request positions even when the caller's index has duplicate labels.
                forecast = forecast.iloc[order.argsort()]
                forecast.index = request_index
            if isinstance(forecast, Series):
                forecast.name = self.target_names[0]

            return forecast
        else:
            logger.warning("Estimator is not fit yet. Please run fit() before predict().")
            return np.ones(X.shape[0])


class LGBM_TS(TS_SKLearn):
    """The class for tuning LGBM Regressor for time-series forecasting"""

    base_class = LGBMEstimator


class XGBoost_TS(TS_SKLearn):
    """The class for tuning XGBoost Regressor for time-series forecasting"""

    base_class = XGBoostSklearnEstimator


class RF_TS(TS_SKLearn):
    """The class for tuning Random Forest Regressor for time-series forecasting"""

    base_class = RandomForestEstimator


class ExtraTrees_TS(TS_SKLearn):
    """The class for tuning Extra Trees Regressor for time-series forecasting"""

    base_class = ExtraTreesEstimator


class XGBoostLimitDepth_TS(TS_SKLearn):
    """The class for tuning XGBoost Regressor with unlimited depth for time-series forecasting"""

    base_class = XGBoostLimitDepthEstimator


# catboost regressor is invalid because it has a `name` parameter, making it incompatible with hcrystalball
class CatBoost_TS(TS_SKLearn):
    base_class = CatBoostEstimator


class LassoLars_TS(TS_SKLearn):
    base_class = LassoLarsEstimator
