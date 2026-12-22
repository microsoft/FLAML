import logging
import math
import os
import re
import time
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
    create_forward_frame,
    enrich_dataframe,
    enrich_dataset,
    normalize_ts_data,
)


class TimeSeriesEstimator(SKLearnEstimator):
    def __init__(self, task="ts_forecast", n_jobs=1, **params):
        super().__init__(task, **params)
        self.time_col: Optional[str] = None
        self.target_names: Optional[Union[str, List[str]]] = None
        self.frequency: Optional[str] = None
        self.end_date: Optional[datetime] = None
        self.train_end_date: Optional[datetime] = None
        self.regressors: Optional[List[str]] = None
        self.user_regressors: List[str] = []
        self.generated_features: List[str] = []

    def _required_user_regressors(self) -> List[str]:
        # Only user regressors the fitted model actually consumes are
        # required at prediction time. Estimators that ignore covariates
        # (Holt-Winters, Naive family) set ``self.regressors = []``; their
        # original column names are still reserved against generated-name
        # collisions, but missing values must not block prediction.
        # ``self.regressors is None`` means the estimator tracks consumed
        # features elsewhere (Prophet, TCN, Orbit), so all user regressors
        # are required.
        generated = set(getattr(self, "generated_features", None) or ())
        candidates = [name for name in self.user_regressors if name not in generated]
        if self.regressors is None:
            # Legacy TCN models track consumed features in ``feature_cols``
            # instead of ``regressors``; only those inputs (and the datetime
            # sources their generated derivatives are rebuilt from) are
            # required, not unused integer/string covariates.
            feature_cols = list(getattr(self, "feature_cols", None) or [])
            if feature_cols:
                consumed_generated = {col for col in feature_cols if col in generated}
                train_data = getattr(getattr(self, "X_train", None), "train_data", None)

                def is_source(name: str) -> bool:
                    # Match the exact names enrichment generates from a
                    # datetime source, not any shared prefix: with an
                    # unused ``event`` covariate next to a datetime
                    # ``event_date``, the consumed ``event_date_month_sin``
                    # must not make ``event`` mandatory. When the saved
                    # training data shows the candidate itself is not a
                    # datetime column, it cannot be a source at all.
                    if (
                        train_data is not None
                        and name in train_data.columns
                        and not pd.api.types.is_datetime64_any_dtype(train_data[name])
                    ):
                        return False
                    exact = {
                        f"{name}_{component}{suffix}"
                        for component in ("month", "hour", "minute", "second", "dayofweek", "dayofyear", "quarter")
                        for suffix in ("", "_sin", "_cos")
                    }
                    if exact & consumed_generated:
                        return True
                    prefix = re.escape(name) + r"_(?:sin|cos)\d+$"
                    return any(re.match(prefix, col) for col in consumed_generated)

                return [name for name in candidates if name in feature_cols or is_source(name)]
            return candidates
        return [name for name in candidates if name in self.regressors]

    def _legacy_generated_features(self) -> List[str]:
        # Estimators pickled before ``generated_features`` existed do not
        # call ``__init__`` on unpickling. Infer the enrichment-owned names
        # from the fitted schema by deriving exactly what the feature
        # generator would have produced from each datetime source (the
        # time column, plus original regressors that are datetime columns
        # in the saved training data -- Prophet's legacy schema keeps its
        # generated names in ``user_regressors`` too), rather than matching
        # a suffix pattern that would also claim legitimate regressors
        # such as ``promotion_sin1``. A numeric regressor is never a
        # source: treating ``promotion`` as one would claim and drop a
        # genuine ``promotion_sin1`` that enrichment cannot regenerate.
        fitted = (
            list(self.regressors or [])
            + list(getattr(self, "feature_cols", None) or [])
            + list(getattr(self, "user_regressors", None) or [])
        )
        try:
            degree = int(self.params.get("monthly_fourier_degree", 4))
        except (AttributeError, TypeError, ValueError):
            degree = 4
        sources = {self.time_col}
        train_data = getattr(getattr(self, "X_train", None), "train_data", None)
        if train_data is not None:
            sources |= {
                name
                for name in getattr(self, "user_regressors", None) or []
                if name in train_data.columns and pd.api.types.is_datetime64_any_dtype(train_data[name])
            }
        # A fitted name that merely *looks* generated may be a genuine
        # user column: e.g. legacy ARIMA fits with ``remove_constants=True``
        # dropped the generated constant ``time_month_cos``/``time_hour_sin``
        # and consumed the user's varying columns of those names instead.
        # Estimators that track consumed features in ``regressors`` save the
        # *unenriched* training data, so any candidate already present
        # there is user-owned. Prophet/TCN save enriched data (and leave
        # ``regressors`` as None), so for them compare the saved values
        # against what enrichment would have generated from the source
        # timestamps -- a mismatch means the column was user-supplied.
        unenriched_saved = train_data is not None and self.regressors is not None
        expected = []
        if train_data is not None and not unenriched_saved:
            source_cols = [source for source in sources if source and source in train_data.columns]
            if source_cols:
                for fourier_time, legacy_calendar in ((True, False), (False, True)):
                    expected.append(
                        enrich_dataframe(
                            train_data[source_cols],
                            degree,
                            fourier_time=fourier_time,
                            legacy_calendar_fourier=legacy_calendar,
                        )
                    )

        def is_user_owned(name: str) -> bool:
            if train_data is None or name not in train_data.columns:
                return False
            if unenriched_saved:
                return True
            try:
                saved = pd.to_numeric(train_data[name], errors="raise").to_numpy(dtype=float)
            except (TypeError, ValueError):
                return True
            return not any(
                name in frame.columns
                and np.allclose(saved, frame[name].to_numpy(dtype=float), rtol=1e-9, atol=1e-12, equal_nan=True)
                for frame in expected
            )

        generated = set()
        for source in sources:
            if not source:
                continue
            names = {
                f"{source}_{component}_{suffix}"
                for component in ("month", "hour", "minute", "second", "dayofweek", "dayofyear", "quarter")
                for suffix in ("sin", "cos")
            } | {f"{source}_{suffix}{d}" for d in range(1, degree + 1) for suffix in ("cos", "sin")}
            generated |= {name for name in names & set(fitted) if not is_user_owned(name)}
        return sorted(generated)

    def _target_name_list(self) -> List[str]:
        if isinstance(self.target_names, str):
            return [self.target_names]
        return list(self.target_names or [])

    def enrich(
        self,
        X: Union[int, TimeSeriesDataset, DataFrame],
        remove_constants: bool = False,
        fresh_fit: bool = False,
        validate_prediction: bool = True,
    ):
        X = normalize_ts_data(X, None, self.time_col, None)
        if isinstance(X, int):
            X = create_forward_frame(self.frequency, X, self.end_date, self.time_col)
        if isinstance(X, Series):
            # enrich_dataframe supports Series inputs; convert before the
            # column validation/bookkeeping below accesses ``X.columns``.
            X = DataFrame(X)

        fourier_degree = self.params.get("monthly_fourier_degree", 4)
        fourier_time = self.params.get("fourier_time_features")

        # Estimators unpickled from before ``generated_features`` existed
        # lack the attribute; infer it from the fitted schema. A legacy
        # non-Fourier model references the old calendar ``_sin``/``_cos``
        # columns, so preserve that encoding for it while new fits use the
        # raw calendar features.
        legacy = not hasattr(self, "generated_features") and not fresh_fit
        if fresh_fit:
            # A fresh fit re-decides name ownership from its own training
            # columns; ownership left over from an earlier fit must not
            # reclaim a column the user now supplies as a regressor.
            # (Prophet/TCN enrich before the base fit, which therefore
            # must not reset the mapping they just established.)
            self.generated_features = []
        elif legacy:
            self.generated_features = self._legacy_generated_features()
        # New non-Fourier fits never generate calendar ``_sin``/``_cos``
        # names, so their presence in the fitted mapping identifies the
        # legacy encoding on every enrich call, not just the first.
        legacy_calendar_fourier = not fourier_time and any(
            re.match(r"^.+_(?:month|hour|minute|second|dayofweek|dayofyear|quarter)_(?:sin|cos)$", name)
            for name in self.generated_features
        )

        # Carry the fitted name-ownership mapping into prediction: generated
        # calendar/Fourier features must never substitute for a missing user
        # regressor (or pose as the target) just because the prediction
        # frame does not contain that column, and a supplied column whose
        # name enrichment owns is regenerated rather than consumed as-is.
        reserved = (set(self.user_regressors) - set(self.generated_features)) | set(self._target_name_list())
        generated = set(self.generated_features) - reserved
        required = self._required_user_regressors()

        if isinstance(X, TimeSeriesDataset):
            # Validate the partition used for prediction: the test partition
            # when it is nonempty, otherwise the training partition (the
            # training-metrics fallback). A required regressor present only
            # in training cannot be supplied for the prediction period, and
            # enrichment must not synthesize it.
            prediction = X.test_data if X.test_data is not None and len(X.test_data) else X.train_data
            missing = [name for name in required if name not in prediction.columns]
            if missing and validate_prediction:
                raise ValueError(
                    f"Missing user regressor(s) {missing} required by the fitted model; "
                    "provide their values for the prediction period."
                )
            enriched = enrich_dataset(
                X,
                fourier_degree,
                remove_constants=remove_constants,
                fourier_time=fourier_time,
                reserved_names=reserved,
                generated_names=generated,
                legacy_calendar_fourier=legacy_calendar_fourier,
            )
            self.generated_features = sorted(
                set(self.generated_features) | (set(enriched.train_data.columns) - set(X.train_data.columns))
            )
            return enriched

        missing = [name for name in required if name not in X.columns]
        if missing and validate_prediction:
            raise ValueError(
                f"Missing user regressor(s) {missing} required by the fitted model; "
                "provide their values for the prediction period."
            )
        enriched = enrich_dataframe(
            X,
            fourier_degree,
            remove_constants=remove_constants,
            fourier_time=fourier_time,
            reserved_names=reserved,
            generated_names=generated,
            legacy_calendar_fourier=legacy_calendar_fourier,
        )
        self.generated_features = sorted(set(self.generated_features) | (set(enriched.columns) - set(X.columns)))
        return enriched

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
        self.frequency = self.X_train.frequency
        self.end_date = self.X_train.end_date
        self.train_end_date = self.X_train.train_data.iloc[-1][self.time_col]
        self.user_regressors = self.X_train.regressors

    def score(self, X_val: DataFrame, y_val: Series, **kwargs):
        from sklearn.metrics import r2_score

        from ..ml import metric_loss_score

        y_pred = self.predict(X_val, **kwargs)
        if isinstance(X_val, TimeSeriesDataset):
            y_val = X_val.test_data[X_val.target_names[0]]
        self._metric = kwargs.get("metric", None)
        if self._metric:
            return metric_loss_score(self._metric, y_pred, y_val)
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

        # Enrichment runs before the base fit here, so capture the original
        # user regressors first; otherwise generated calendar/Fourier
        # columns would be recorded as user-owned and timestamp-only
        # prediction frames would be rejected as missing regressors.
        original_regressors = list(X_train.regressors) if isinstance(X_train, TimeSeriesDataset) else []
        self.user_regressors = original_regressors
        self.regressors = None
        if isinstance(X_train, TimeSeriesDataset):
            # Reserve the current target, not a previous fit's, during
            # enrichment (the base fit that sets it runs afterwards).
            self.target_names = X_train.target_names
            self.time_col = X_train.time_col
        # Prophet fits only train_data, so a future partition missing a
        # training regressor must not block fitting; that check belongs
        # to predict(), as in the ARIMA/SARIMAX fit paths.
        X_train = self.enrich(X_train, fresh_fit=True, validate_prediction=False)
        super().fit(X_train, y_train, budget=budget, **kwargs)
        self.user_regressors = original_regressors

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
                first_forecast_date = train_end_date + frequency
                forecast_dates = pd.date_range(start=first_forecast_date, end=end, freq=frequency)
                positions = forecast_dates.get_indexer(requested_dates)
                if (positions < 0).any() or (positions[1:] <= positions[:-1]).any():
                    raise ValueError(
                        "Prediction timestamps must be unique, increasing, and aligned with the training frequency."
                    )
                if exog is not None and len(forecast_dates) != len(requested_dates):
                    if self.user_regressors:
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
                if exog is not None:
                    forecast = self._model.forecast(steps=len(forecast_dates), exog=exog, **forecast_kwargs)
                else:
                    forecast = self._model.forecast(steps=len(forecast_dates), **forecast_kwargs)
                if len(forecast) != len(forecast_dates):
                    raise ValueError("Forecast output length does not match the requested time grid.")
                if "index" not in kwargs and not isinstance(forecast.index, pd.DatetimeIndex):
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
        import warnings

        super().fit(X_train, y_train, budget=budget, **kwargs)
        X_train = self.enrich(X_train, remove_constants=True, fresh_fit=True, validate_prediction=False)

        warnings.filterwarnings("ignore")
        from statsmodels.tsa.arima.model import ARIMA as ARIMA_estimator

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
        import warnings

        super().fit(X_train, y_train, budget=budget, **kwargs)
        # Training-only fit: prediction inputs are validated at predict
        # time, not against a possibly regressor-less test partition here.
        X_train = self.enrich(X_train, fresh_fit=True, validate_prediction=False)

        warnings.filterwarnings("ignore")
        from statsmodels.tsa.statespace.sarimax import SARIMAX as SARIMAX_estimator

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
            model = SARIMAX_estimator(
                train_df[[target_col]],
                exog=train_df[self.regressors],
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
        import warnings

        warnings.filterwarnings("ignore")
        from statsmodels.tsa.holtwinters import (
            ExponentialSmoothing as HWExponentialSmoothing,
        )

        current_time = time.time()
        super().fit(X_train, y_train, budget=budget, **kwargs)
        # Covariates are ignored; declare that before enrichment so missing
        # values in a validation partition do not block fitting.
        self.regressors = []
        X_train = self.enrich(X_train, fresh_fit=True)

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
        if (
            self.params["seasonal"] == "mul" and (train_df[target_col] == 0).sum() > 0
        ):  # cannot have multiplicative seasonality in this case
            self.params["seasonal"] = "add"
        if self.params["trend"] == "mul" and (train_df[target_col] == 0).sum() > 0:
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
        # Covariates are ignored; declare that before enrichment so missing
        # values in a validation partition do not block fitting.
        self.regressors = []
        X_train = self.enrich(X_train, fresh_fit=True)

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
        import warnings

        warnings.filterwarnings("ignore")
        from statsmodels.tsa.holtwinters import SimpleExpSmoothing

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
        start = self.last_date + pd.tseries.frequencies.to_offset(self.frequency)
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
        # Training-only fit: defer prediction-input validation to predict.
        X_train = self.enrich(X_train, fresh_fit=True, validate_prediction=False)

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
            X = X[self.regressors]
            # X = self.transform_X(X)
            X = self._preprocess(X)
            forecast = self._model.predict(X)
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
