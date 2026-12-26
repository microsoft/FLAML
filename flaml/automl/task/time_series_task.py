import copy
import datetime
import logging
import time
from typing import List

import numpy as np
import pandas as pd
from scipy.sparse import issparse
from sklearn.model_selection import (
    GroupKFold,
    TimeSeriesSplit,
)

from flaml.automl.ml import default_cv_score_agg_func, get_val_loss
from flaml.automl.task.task import (
    TS_FORECAST,
    TS_FORECASTPANEL,
    Task,
    get_classification_objective,
)
from flaml.automl.time_series.ts_data import (
    DataTransformerTS,
    TimeSeriesDataset,
    has_datetime_feature_name_collision,
    normalize_ts_data,
)

logger = logging.getLogger(__name__)


class TimeSeriesTask(Task):
    @property
    def estimators(self):
        if self._estimators is None:
            # put this into a function to avoid circular dependency
            from flaml.automl.time_series import (
                ARIMA,
                LGBM_TS,
                RF_TS,
                SARIMAX,
                Average,
                CatBoost_TS,
                ExtraTrees_TS,
                HoltWinters,
                LassoLars_TS,
                Naive,
                Orbit,
                Prophet,
                SeasonalAverage,
                SeasonalNaive,
                TCNEstimator,
                TemporalFusionTransformerEstimator,
                XGBoost_TS,
                XGBoostLimitDepth_TS,
            )

            self._estimators = {
                "xgboost": XGBoost_TS,
                "xgb_limitdepth": XGBoostLimitDepth_TS,
                "rf": RF_TS,
                "lgbm": LGBM_TS,
                "extra_tree": ExtraTrees_TS,
                "arima": ARIMA,
                "sarimax": SARIMAX,
                "holt-winters": HoltWinters,
                "catboost": CatBoost_TS,
                "tft": TemporalFusionTransformerEstimator,
                "lassolars": LassoLars_TS,
                "tcn": TCNEstimator,
                "snaive": SeasonalNaive,
                "naive": Naive,
                "savg": SeasonalAverage,
                "avg": Average,
            }

            if self._estimators["tcn"] is None:
                # remove TCN if import failed
                del self._estimators["tcn"]
                logger.info("Couldn't import pytorch_lightning, skipping TCN estimator")

            try:
                from prophet import Prophet as foo

                self._estimators["prophet"] = Prophet
            except ImportError:
                logger.info("Couldn't import Prophet, skipping")

            try:
                from orbit.models import DLT

                self._estimators["orbit"] = Orbit
            except ImportError:
                logger.info("Couldn't import orbit, skipping")

        return self._estimators

    # processed
    def validate_data(
        self,
        automl,
        state,
        X_train_all,
        y_train_all,
        dataframe,
        label,
        X_val=None,
        y_val=None,
        groups_val=None,
        groups=None,
    ):
        group_ids = state.fit_kwargs.get("group_ids")
        requested = getattr(state, "_requested_estimators", None)
        missing_groups = group_ids is None or isinstance(group_ids, list) and not group_ids
        if missing_groups and (requested is None or requested == "auto" or "tft" in requested):
            group_ids = (getattr(state, "fit_kwargs_by_estimator", None) or {}).get("tft", {}).get("group_ids")
        if group_ids is not None and not isinstance(group_ids, list):
            raise ValueError("Panel forecasting requires a nonempty list of group_ids.")
        if group_ids or self.is_ts_forecastpanel():
            if not group_ids:
                raise ValueError("Panel forecasting requires a nonempty list of group_ids.")
            self.name = TS_FORECASTPANEL
            self.group_ids = group_ids.copy()
            state.fit_kwargs["group_ids"] = group_ids.copy()
        automl._df = True
        # first beat the data into a TimeSeriesDataset shape
        if isinstance(X_train_all, TimeSeriesDataset):
            # in this case, we're most likely being called by another FLAML instance
            # so all the preliminary cleaning has already been done
            pre_data = X_train_all
        else:
            if label is None and dataframe is not None:
                raise ValueError("If data is specified via dataframe parameter, you must also specify label")

            if isinstance(y_train_all, pd.Series):
                label = y_train_all.name
            elif isinstance(y_train_all, np.ndarray):
                label = "y"  # Prophet convention

            if isinstance(label, str):
                target_names = [label]
            else:
                target_names = label

            time_col_inferred = getattr(self, "time_col", None) is None
            if time_col_inferred:
                self.time_col = None
                if isinstance(X_train_all, pd.DataFrame):
                    assert dataframe is None, "One of dataframe and X arguments must be None"
                    if len(X_train_all.columns) > 0:
                        self.time_col = X_train_all.columns[0]
                elif dataframe is not None:
                    assert X_train_all is None, "One of dataframe and X arguments must be None"
                    self.time_col = next((col for col in dataframe.columns if col not in target_names), None)
                else:
                    self.time_col = "ds"

            automl._df = True

            if X_train_all is not None:
                assert y_train_all is not None, "If X_train_all is not None, y_train_all must also be"
                assert dataframe is None, "If X_train_all is provided, dataframe must be None"
                if isinstance(X_train_all, pd.DataFrame):
                    needs_promotion = self._needs_datetime_index_promotion(
                        X_train_all,
                        time_col=self.time_col,
                        is_inferred=time_col_inferred,
                        allow_index_fallback=False,
                    )
                    X_train_all, y_train_all = self._align_y_to_X_and_promote(
                        X_train_all,
                        y_train_all,
                        needs_promotion=needs_promotion,
                    )
                    if needs_promotion:
                        X_train_all, promoted_time_col = self._promote_datetime_index_if_needed(
                            X_train_all,
                            time_col=self.time_col,
                            is_inferred=time_col_inferred,
                            allow_index_fallback=False,
                            reserved_cols=target_names,
                        )
                        if promoted_time_col is not None:
                            self.time_col = promoted_time_col
                            if isinstance(y_train_all, (pd.DataFrame, pd.Series)):
                                y_train_all = y_train_all.reset_index(drop=True)
                    if not time_col_inferred and self.time_col not in X_train_all.columns:
                        raise ValueError(
                            f"For '{TS_FORECAST}' task, time column {self.time_col} must contain timestamp values."
                        )
                dataframe = TimeSeriesDataset.to_dataframe(X_train_all, y_train_all, target_names, self.time_col)

            elif dataframe is not None:
                assert label is not None, "A label or list of labels must be provided."
                assert isinstance(dataframe, pd.DataFrame), "dataframe must be a pandas DataFrame"
                assert label in dataframe.columns, f"{label} must a column name in dataframe"
                needs_promotion = self._needs_datetime_index_promotion(
                    dataframe,
                    time_col=self.time_col,
                    is_inferred=time_col_inferred,
                    allow_index_fallback=False,
                )
                if needs_promotion:
                    dataframe, promoted_time_col = self._promote_datetime_index_if_needed(
                        dataframe,
                        time_col=self.time_col,
                        is_inferred=time_col_inferred,
                        allow_index_fallback=False,
                        reserved_cols=target_names,
                    )
                    if promoted_time_col is not None:
                        self.time_col = promoted_time_col
                if not time_col_inferred and self.time_col not in dataframe.columns:
                    raise ValueError(
                        f"For '{TS_FORECAST}' task, time column {self.time_col} must contain timestamp values."
                    )
            else:
                raise ValueError("Must supply either X_train_all and y_train_all, or dataframe and label")

            if self.time_col is None:
                raise ValueError(f"For '{TS_FORECAST}' task, a timestamp column or DatetimeIndex is required.")

            dataframe = dataframe.copy()
            try:
                dataframe[self.time_col] = pd.to_datetime(dataframe[self.time_col])
            except Exception:
                raise ValueError(
                    f"For '{TS_FORECAST}' task, time column {self.time_col} must contain timestamp values."
                )

            dataframe = remove_ts_duplicates(
                dataframe,
                self.time_col,
                allow_repeated_timestamps=self.is_ts_forecastpanel() or bool(state.fit_kwargs.get("group_ids")),
            )

            if X_val is not None:
                assert y_val is not None, "If X_val is not None, y_val must also be"
                if isinstance(X_val, pd.DataFrame):
                    needs_promotion_val = self._needs_datetime_index_promotion(
                        X_val,
                        time_col=self.time_col,
                        is_inferred=False,
                        allow_index_fallback=True,
                    )
                    X_val, y_val = self._align_y_to_X_and_promote(
                        X_val,
                        y_val,
                        needs_promotion=needs_promotion_val,
                    )
                    if needs_promotion_val:
                        X_val, promoted_time_col_val = self._promote_datetime_index_if_needed(
                            X_val,
                            time_col=self.time_col,
                            is_inferred=False,
                            allow_index_fallback=True,
                            reserved_cols=target_names,
                        )
                        if promoted_time_col_val is not None:
                            if isinstance(y_val, (pd.DataFrame, pd.Series)):
                                y_val = y_val.reset_index(drop=True)
                    if self.time_col not in X_val.columns:
                        raise ValueError(
                            f"For '{TS_FORECAST}' task, time column {self.time_col} must contain timestamp values."
                        )
                val_df = TimeSeriesDataset.to_dataframe(X_val, y_val, target_names, self.time_col)
                val_df = val_df.copy()
                val_df[self.time_col] = pd.to_datetime(val_df[self.time_col])
            else:
                val_df = None

            pre_data = TimeSeriesDataset(
                train_data=dataframe,
                time_col=self.time_col,
                target_names=target_names,
                test_data=val_df,
            )

        # TODO: should the transformer be a property of the dataset instead?
        self.time_col = pre_data.time_col
        self.target_names = pre_data.target_names
        if self.is_ts_forecastpanel():
            for frame in (pre_data.train_data, pre_data.test_data):
                if len(frame) and (
                    pre_data.time_idx not in frame
                    or frame[pre_data.time_idx].dtype.kind != "i"
                    or frame[pre_data.time_idx].isna().any()
                ):
                    raise ValueError("Panel time_idx must contain nonmissing signed integer values.")
                if len(frame) and (not set(group_ids).issubset(frame.columns) or frame[group_ids].isna().any().any()):
                    raise ValueError("Panel group_ids must refer to nonmissing group keys.")
        self._preprocess_for_autofe = (
            getattr(automl, "_featurization", "off") != "off" and not self.is_ts_forecastpanel()
        )
        automl._transformer = DataTransformerTS(self.time_col, label, time_idx=pre_data.time_idx)
        if self._preprocess_for_autofe:
            # The fitted trial preprocessor owns both feature statistics and target encoding.
            data = pre_data
            automl._transformer.label_transformer = None
        else:
            from flaml.automl.time_series.ts_data import _concat_panel_frames

            features = (
                _concat_panel_frames(
                    [frame.dropna(axis=1, how="all") for frame in (pre_data.X_train, pre_data.X_val)],
                    group_ids,
                )
                if self.is_ts_forecastpanel()
                else pre_data.X_all
            )
            Xt, yt = automl._transformer.fit_transform(
                features,
                pre_data.y_all,
                protected_columns=pre_data.X_train.columns if self.is_ts_forecastpanel() else (),
                group_columns=group_ids if self.is_ts_forecastpanel() else (),
            )
            df_t = pd.concat([Xt, yt], axis=1)
            data = TimeSeriesDataset(
                train_data=df_t.iloc[: len(pre_data.train_data)],
                time_col=pre_data.time_col,
                target_names=pre_data.target_names,
                time_idx=pre_data.time_idx,
                test_data=df_t.iloc[len(pre_data.train_data) :],
            )

        # now setup the properties of all the other relevant objects

        # TODO: where are these used? Replace with pointers to data?
        automl._X_train_all, automl._y_train_all = data.X_train, data.y_train

        # TODO: where are these used?
        automl._nrow, automl._ndim = data.X_train.shape

        # make a property instead? Or just fix the call?
        automl._label_transformer = automl._transformer.label_transformer

        automl._feature_names_in_ = (
            automl._X_train_all.columns.to_list() if hasattr(automl._X_train_all, "columns") else None
        )

        self.time_col = data.time_col
        self.target_names = data.target_names

        automl._state.X_val = data
        automl._state.X_train = data
        automl._state.y_train = None
        automl._state.y_val = None
        automl._state.X_train_all = TimeSeriesDataset(
            data.train_data.copy(), data.time_col, data.target_names, time_idx=data.time_idx
        )
        automl._state.y_train_all = None

        automl._state.data_size = data.train_data.shape
        automl.data_size_full = len(data.train_data)
        automl._state.groups = None
        automl._sample_weight_full = None

    def prepare_data(
        self,
        state,
        X_train_all,
        y_train_all,
        auto_argument,
        eval_method,
        split_type,
        split_ratio,
        n_splits,
        data_is_df,
        sample_weight_full,
        time_col=None,
    ):
        state._panel_group_sorted = False
        if self.is_ts_forecastpanel() and eval_method != "holdout":
            raise ValueError("Panel forecast cross-validation is not supported; use eval_method='holdout'.")
        state.kf = None
        state.data_size_full = len(y_train_all)

        if split_type in ["uniform", "stratified"]:
            raise ValueError(f"Split type {split_type} is not valid for time series")

        state.groups = None
        state.groups_all = None
        state.groups_val = None

        ts_data = state.X_val
        no_test_data = ts_data is None or ts_data.test_data is None or len(ts_data.test_data) == 0
        if no_test_data and eval_method == "holdout":
            # NOTE: _prepare_data is before kwargs is updated to fit_kwargs_by_estimator
            period = state.fit_kwargs["period"]

            if self.name == TS_FORECASTPANEL:
                state._panel_group_sorted = True
                # TODO: move this into the TimeSeriesDataset class
                X_train_all = ts_data.X_train
                y_train_all = ts_data.y_train

                ids = state.fit_kwargs["group_ids"].copy()
                ids.append(ts_data.time_col)
                ids.append(ts_data.time_idx)
                y_train_all = pd.DataFrame(y_train_all)
                y_train_all[ids] = X_train_all[ids]
                X_train_all = X_train_all.sort_values(ids)
                y_train_all = y_train_all.sort_values(ids)
                training_cutoff = X_train_all[ts_data.time_idx].max() - period
                X_train = X_train_all[lambda x: x[ts_data.time_idx] <= training_cutoff]
                y_train = y_train_all[lambda x: x[ts_data.time_idx] <= training_cutoff].drop(columns=ids)
                X_val = X_train_all[lambda x: x[ts_data.time_idx] > training_cutoff]
                y_val = y_train_all[lambda x: x[ts_data.time_idx] > training_cutoff].drop(columns=ids)

                train_data = normalize_ts_data(
                    X_train,
                    ts_data.target_names,
                    ts_data.time_col,
                    y_train,
                )
                test_data = normalize_ts_data(
                    X_val,
                    ts_data.target_names,
                    ts_data.time_col,
                    y_val,
                )
                ts_data = TimeSeriesDataset(
                    train_data,
                    ts_data.time_col,
                    ts_data.target_names,
                    time_idx=ts_data.time_idx,
                    test_data=test_data,
                )
                state.X_val = ts_data
                state.X_train = ts_data

            else:
                # if eval_method = holdout, make holdout data
                num_samples = ts_data.train_data.shape[0]
                assert period < num_samples, f"period={period}>#examples={num_samples}"
                state.X_val = ts_data.move_validation_boundary(-period)
                state.X_train = state.X_val

        state.data_size = state.X_train.train_data.shape
        if eval_method != "holdout":
            if self.name != TS_FORECASTPANEL:
                period = state.fit_kwargs[
                    "period"
                ]  # NOTE: _prepare_data is before kwargs is updated to fit_kwargs_by_estimator
                step_size = state.fit_kwargs.get("cv_step_size", period)

                ts_data = state.X_train
                if n_splits * step_size + 2 * period > ts_data.y_train.size:
                    n_splits = int((ts_data.y_train.size - 2 * period) / step_size)
                    assert n_splits >= 2, (
                        f"cross validation for forecasting period={period}"
                        f" requires input data with at least {2*period + 2*step_size} examples."
                    )
                    logger.info(f"Using nsplits={n_splits} due to data size limit.")
                state.kf = TimeSeriesSplit(n_splits=n_splits, test_size=period)
                state.kf.step_size = step_size

            else:
                n_groups = ts_data.X_train.groupby(state.fit_kwargs.get("group_ids")).ngroups
                period = state.fit_kwargs["period"]
                state.kf = TimeSeriesSplit(n_splits=n_splits, test_size=period * n_groups)

    # TODO: move task detection to Task.__init__!
    def decide_split_type(
        self,
        split_type,
        y_train_all,
        fit_kwargs,
        groups=None,
    ) -> str:
        # TODO: move into task creation!!!
        if self.name == "classification":
            self.name = get_classification_objective(len(np.unique(y_train_all)))

        # TODO: do we need this?
        if not isinstance(split_type, str):
            assert hasattr(split_type, "split") and hasattr(
                split_type, "get_n_splits"
            ), "split_type must be a string or a splitter object with split and get_n_splits methods."
            assert (
                not isinstance(split_type, GroupKFold) or groups is not None
            ), "GroupKFold requires groups to be provided."
            return split_type

        else:
            assert split_type in ["auto", "time"]
            period = fit_kwargs.get("period")
            if not isinstance(period, int) or isinstance(period, bool) or period < 1:
                raise ValueError(f"'period' must be a positive integer for '{TS_FORECAST}' task.")
            if fit_kwargs.get("group_ids"):
                # TODO (MARK) This will likely not play well with the task class
                self.name = TS_FORECASTPANEL
                assert isinstance(
                    fit_kwargs.get("group_ids"), list
                ), f"missing a required List[str] 'group_ids' for '{TS_FORECASTPANEL}' task."
            return "time"

    # TODO: merge with preprocess() below
    def _preprocess(self, X, transformer=None):
        if isinstance(X, List):
            try:
                if isinstance(X[0], List):
                    X = [x for x in zip(*X)]
                X = pd.DataFrame(
                    dict(
                        [
                            (
                                (transformer._str_columns[idx], X[idx])
                                if isinstance(X[0], List)
                                else (transformer._str_columns[idx], [X[idx]])
                            )
                            for idx in range(len(X))
                        ]
                    )
                )
            except IndexError:
                raise IndexError("Test data contains more columns than training data, exiting")
        elif isinstance(X, int):
            return X
        elif issparse(X):
            X = X.tocsr()
        if self.is_ts_forecast():
            X = pd.DataFrame(X)
        if transformer:
            X = transformer.transform(X)
        return X

    @staticmethod
    def _is_valid_timestamp_col(df, col):
        """Check if col in df is a valid datetime-like column without numeric nanosecond coercion."""
        if col is None or not isinstance(df, pd.DataFrame) or col not in df.columns:
            return False
        series = df[col]
        if pd.api.types.is_datetime64_any_dtype(series):
            return True
        if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
            return False
        non_null = series.dropna()
        if non_null.empty:
            return False
        first_val = non_null.iloc[0]
        if not isinstance(first_val, (str, datetime.date, datetime.datetime, pd.Timestamp, np.datetime64)):
            return False
        try:
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                converted = pd.to_datetime(series, errors="raise")
            return not converted.isna().all()
        except Exception:
            return False

    @classmethod
    def _needs_datetime_index_promotion(cls, df, time_col=None, is_inferred=False, allow_index_fallback=False):
        """Determine whether df's DatetimeIndex needs to be promoted to a column."""
        if not isinstance(df, pd.DataFrame) or not isinstance(df.index, pd.DatetimeIndex):
            return False
        if allow_index_fallback:
            return time_col is not None and time_col not in df.columns
        if is_inferred:
            if time_col is not None and cls._is_valid_timestamp_col(df, time_col):
                return False
            return True
        return False

    @classmethod
    def _align_y_to_X_and_promote(cls, X, y, needs_promotion=False):
        """Align y to X before index promotion or dataset construction.

        When needs_promotion is True, X's DatetimeIndex will be promoted to the time column.
        In that case, if y also has a DatetimeIndex, validate that index labels match and
        align y to X by label. If y has a RangeIndex (or is a Series without DatetimeIndex),
        pair y with X positionally.

        When needs_promotion is False (e.g. X already has a valid timestamp column),
        preserve the baseline positional contract for Series (y.index = X.index).
        For DataFrame targets, align by label if unique labels match, or raise ValueError.
        """
        if not isinstance(X, pd.DataFrame) or not isinstance(y, (pd.DataFrame, pd.Series)):
            return X, y

        if len(X) != len(y):
            raise ValueError(f"Target length ({len(y)}) does not match feature length ({len(X)}).")

        # When X's DatetimeIndex is being promoted to the time column:
        if needs_promotion:
            if isinstance(X.index, pd.DatetimeIndex) and isinstance(y.index, pd.DatetimeIndex):
                if not y.index.equals(X.index):
                    if not X.index.is_unique or not y.index.is_unique:
                        raise ValueError("Duplicate index labels are not supported.")
                    try:
                        if not X.index.difference(y.index).empty or not y.index.difference(X.index).empty:
                            raise ValueError("Target index labels do not match feature index labels.")
                    except TypeError:
                        raise ValueError("Target index labels do not match feature index labels.")
                    y = y.reindex(X.index)
                return X, y
            # Positional pairing when promotion is needed and y has RangeIndex / non-DatetimeIndex
            y = y.copy()
            y.index = X.index
            return X, y

        # When promotion is NOT needed (e.g. X already has a timestamp column):
        if isinstance(y, pd.Series):
            y = y.copy()
            y.index = X.index
            return X, y
        elif isinstance(y, pd.DataFrame):
            if not y.index.equals(X.index):
                if not X.index.is_unique or not y.index.is_unique:
                    raise ValueError("Duplicate index labels are not supported.")
                try:
                    if not X.index.difference(y.index).empty or not y.index.difference(X.index).empty:
                        raise ValueError("Target index labels do not match feature index labels.")
                except TypeError:
                    raise ValueError("Target index labels do not match feature index labels.")
                y = y.reindex(X.index)
            return X, y

        return X, y

    @classmethod
    def _promote_datetime_index_if_needed(
        cls, df, time_col=None, is_inferred=False, allow_index_fallback=False, reserved_cols=None
    ):
        """Promote a DatetimeIndex to a guaranteed-unique column if needed.

        Args:
            df: A pandas DataFrame.
            time_col: The current timestamp column name (if known).
            is_inferred: Whether time_col was inferred rather than explicitly specified.
            allow_index_fallback: Whether to allow falling back to df.index when time_col is absent.
            reserved_cols: Additional column names to avoid colliding with (e.g. target names).

        Returns:
            Tuple of (df_processed, promoted_col_name or None).
        """
        if not cls._needs_datetime_index_promotion(
            df,
            time_col=time_col,
            is_inferred=is_inferred,
            allow_index_fallback=allow_index_fallback,
        ):
            return df, None

        if is_inferred:
            base_name = "ds" if df.index.name is None else df.index.name
            reserved = set(df.columns).union(reserved_cols or ())
            datetime_cols = df.select_dtypes(include=["datetime", "datetimetz"]).columns
            target_col = base_name
            i = 1
            while (
                target_col in reserved
                or has_datetime_feature_name_collision(target_col, reserved)
                # Generated datetime feature names stringify their column labels.
                or any(str(col) == str(target_col) for col in datetime_cols)
                or any(has_datetime_feature_name_collision(col, {target_col}) for col in datetime_cols)
            ):
                target_col = f"{base_name}_{i}"
                i += 1
        else:
            target_col = time_col

        df_out = df.copy()
        df_out.insert(0, target_col, df.index)
        df_out = df_out.reset_index(drop=True)
        logger.info(f"Timestamp column not found, promoted DataFrame index as '{target_col}'.")
        return df_out, target_col

    def preprocess(self, X, transformer=None):
        orig_index = getattr(X, "index", None)
        if isinstance(X, pd.DataFrame):
            X, _ = self._promote_datetime_index_if_needed(
                X,
                time_col=self.time_col,
                is_inferred=False,
                allow_index_fallback=True,
                reserved_cols=self.target_names,
            )
        if isinstance(X, (pd.DataFrame, np.ndarray, pd.Series)):
            X = normalize_ts_data(X.copy(), self.target_names, self.time_col)
            if (
                isinstance(X, pd.DataFrame)
                and self.time_col in X.columns
                and not pd.api.types.is_datetime64_any_dtype(X[self.time_col])
                and self._is_valid_timestamp_col(X, self.time_col)
            ):
                X = X.copy()
                X[self.time_col] = pd.to_datetime(X[self.time_col])
            X = self._preprocess(X, transformer)
            if (
                isinstance(X, pd.DataFrame)
                and self.time_col in X.columns
                and not pd.api.types.is_datetime64_any_dtype(X[self.time_col])
                and self._is_valid_timestamp_col(X, self.time_col)
            ):
                X = X.copy()
                X[self.time_col] = pd.to_datetime(X[self.time_col])
            if orig_index is not None and isinstance(X, pd.DataFrame) and len(X) == len(orig_index):
                if orig_index.name is not None and orig_index.name in X.columns:
                    X.index = orig_index.rename(None)
                else:
                    X.index = orig_index
            return X
        elif isinstance(X, int):
            return X
        else:
            raise ValueError(f"unknown type of X, {X.__class__}")

    def evaluate_model_CV(
        self,
        config,
        estimator,
        X_train_all,
        y_train_all,
        budget,
        kf,
        eval_metric,
        best_val_loss,
        cv_score_agg_func=None,
        log_training_metric=False,
        fit_kwargs={},
        free_mem_ratio=0,  # what is this for?
    ):
        if cv_score_agg_func is None:
            cv_score_agg_func = default_cv_score_agg_func
        start_time = time.time()
        val_loss_folds = []
        log_metric_folds = []
        metric = None
        train_time = pred_time = 0
        total_fold_num = 0
        n = kf.get_n_splits()
        if self.is_classification() and y_train_all is not None:
            labels = np.unique(y_train_all)
        else:
            labels = fit_kwargs.get("label_list")  # pass the label list on to compute the evaluation metric
        ts_data = X_train_all
        budget_per_train = budget / n if budget is not None and budget > 0 else None
        ts_data = X_train_all
        for data in ts_data.cv_train_val_sets(kf.n_splits, kf.test_size, kf.step_size):
            estimator.cleanup()
            val_loss_i, metric_i, train_time_i, pred_time_i = get_val_loss(
                config,
                estimator,
                X_train=data,
                y_train=None,
                X_val=data,
                y_val=None,
                eval_metric=eval_metric,
                labels=labels,
                budget=budget_per_train,
                log_training_metric=log_training_metric,
                fit_kwargs=fit_kwargs,
                task=self,
                weight_val=None,
                groups_val=None,
                free_mem_ratio=free_mem_ratio,
            )
            if isinstance(metric_i, dict) and "intermediate_results" in metric_i:
                del metric_i["intermediate_results"]
            total_fold_num += 1
            val_loss_folds.append(val_loss_i)
            log_metric_folds.append(metric_i)
            train_time += train_time_i
            pred_time += pred_time_i
            if budget is not None and budget > 0 and time.time() - start_time >= budget:
                break
        val_loss, metric = cv_score_agg_func(val_loss_folds, log_metric_folds)
        n = total_fold_num
        pred_time /= n
        return val_loss, metric, train_time, pred_time

    def default_estimator_list(self, estimator_list: List[str], is_spark_dataframe: bool) -> List[str]:
        assert not is_spark_dataframe, "Spark is not yet supported for time series"

        # TODO: why not do this if/then in the calling function?
        if "auto" != estimator_list:
            return estimator_list

        if self.is_ts_forecastpanel():
            return ["tft"]

        estimator_list = [
            "lgbm",
            "rf",
            "xgboost",
            "extra_tree",
            "xgb_limitdepth",
        ]

        # Catboost appears to be way slower than the others, don't include it by default
        # try:
        #     import catboost
        #
        #     estimator_list.append("catboost")
        # except ImportError:
        #     pass

        if self.is_regression():
            estimator_list += ["arima", "sarimax"]

            try:
                import prophet

                estimator_list.append("prophet")
            except ImportError:
                pass

        return estimator_list

    def default_metric(self, metric: str) -> str:
        assert self.is_ts_forecast(), "If this is not a TS forecasting task, this code should never have been called"
        if metric == "auto":
            return "mape"
        else:
            return metric

    @staticmethod
    def prepare_sample_train_data(automlstate, sample_size):
        # we take the tail, rather than the head, for compatibility with time series

        if sample_size <= 0:
            raise ValueError("Forecast sample_size must be positive.")
        sampled_X_train = copy.copy(automlstate.X_train)
        sampled_X_train.train_data = automlstate.X_train.train_data.iloc[-sample_size:].copy()

        return sampled_X_train, None, None, None


def remove_ts_duplicates(
    X,
    time_col,
    *,
    allow_repeated_timestamps=False,
):
    """Drop identical labeled rows; reject conflicting timestamps outside panel tasks."""

    duplicates = X.duplicated()

    if any(duplicates):
        logger.warning("Duplicate timestamp values found in timestamp column. " f"\n{X.loc[duplicates, time_col]}")
        X = X.drop_duplicates()
        logger.warning("Removed duplicate rows based on all columns")
    if not allow_repeated_timestamps and X[time_col].duplicated().any():
        raise ValueError("Duplicate timestamp values have different values for other columns.")

    return X
