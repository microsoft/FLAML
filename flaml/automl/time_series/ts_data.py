import copy
import datetime
import math
import time
import warnings
from dataclasses import dataclass, field
from typing import Callable, Dict, Generator, List, Optional, Union

import numpy as np

try:
    import pandas as pd
    from pandas import DataFrame, Series, to_datetime
    from pandas.api.types import is_datetime64_any_dtype
    from scipy.sparse import issparse
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import LabelEncoder

    from .feature import monthly_fourier_features
except ImportError:

    class PD:
        pass

    pd = PD()
    pd.DataFrame = None
    pd.Series = None
    DataFrame = Series = None
    is_datetime64_any_dtype = None


# dataclass will remove empty default value even with field(default_factory=lambda: [])
# Change into default=None to place the attr
@dataclass
class TimeSeriesDataset:
    train_data: pd.DataFrame
    time_idx: str
    time_col: str
    target_names: List[str]
    frequency: str
    test_data: pd.DataFrame
    time_varying_known_categoricals: List[str] = field(default=None)
    time_varying_known_reals: List[str] = field(default=None)
    time_varying_unknown_categoricals: List[str] = field(default=None)
    time_varying_unknown_reals: List[str] = field(default=None)

    def __init__(
        self,
        train_data: pd.DataFrame,
        time_col: str,
        target_names: Union[str, List[str]],
        time_idx: str = "time_idx",
        test_data: Optional[pd.DataFrame] = None,
    ):
        if not train_data[time_col].is_monotonic_increasing:
            train_data = train_data.iloc[train_data[time_col].array.argsort(kind="stable")]
        self.train_data = train_data
        self.time_col = time_col
        self.time_idx = time_idx
        self.target_names = [target_names] if isinstance(target_names, str) else list(target_names)
        assert isinstance(self.target_names, list)
        assert len(self.target_names)

        # ``sorted(...)`` on a Python list raises ``TypeError`` for
        # non-orderable mixed types (e.g., strings + datetimes, tz-aware +
        # tz-naive). Use pandas' Series sort, which handles ``NaT`` and
        # datetime dtypes more robustly and bubbles the same error only for
        # genuinely unsortable inputs.
        sorted_times = train_data[time_col].drop_duplicates().sort_values(ignore_index=True)
        try:
            self.frequency = pd.infer_freq(sorted_times)
        except (ValueError, TypeError):
            # ``pd.infer_freq`` raises ``ValueError`` when fewer than 3 dates
            # are provided and ``TypeError`` when the input isn't
            # datetime-like; either case should fall through to the
            # delta-mode fallback below.
            self.frequency = None
        if self.frequency is None and len(sorted_times) >= 2 and pd.api.types.is_datetime64_any_dtype(sorted_times):
            # Fallback: infer from the most common time delta (e.g., business day data with holidays).
            # Gated on a datetime-like ``sorted_times`` so we don't recurse
            # into ``.diff()`` for non-datetime input — that would raise its
            # own ``TypeError`` and defeat the point of catching the
            # ``pd.infer_freq`` ``TypeError`` above.
            deltas = sorted_times.diff().dropna()
            # ``deltas`` (and therefore ``deltas.mode()``) can still be empty
            # — e.g., ``time_col`` contains ``NaT`` values so consecutive
            # diffs are ``NaT`` and ``dropna()`` removes everything. Skip
            # the fallback gracefully so the assertion below produces the
            # intended error message instead of an opaque ``IndexError``.
            if not deltas.empty:
                # Pick the smallest tied mode value so the inferred
                # frequency is deterministic across pandas versions (which
                # don't guarantee a stable order for ``Series.mode()`` on
                # ties).
                mode_values = deltas.mode().sort_values()
                if not mode_values.empty:
                    mode_delta = mode_values.iloc[0]
                    try:
                        self.frequency = pd.tseries.frequencies.to_offset(mode_delta).freqstr
                    except (ValueError, TypeError):
                        pass
        assert self.frequency is not None, "Only time series of regular frequency are currently supported."

        float_cols = list(train_data.select_dtypes(include=["floating"]).columns)
        self.time_varying_known_reals = list(set(float_cols) - set(self.target_names))

        self.time_varying_known_categoricals = list(
            set(train_data.columns) - set(self.time_varying_known_reals) - set(self.target_names) - {time_col}
        )
        if test_data is not None:
            self.test_data = test_data
        else:
            self.test_data = pd.DataFrame(columns=self.train_data.columns)

    def add_test_data(self, X: pd.DataFrame) -> "TimeSeriesDataset":
        assert self.time_col in X.columns
        train_data = self.all_data[self.all_data[self.time_col] < X[self.time_col].min()]
        return TimeSeriesDataset(train_data, self.time_col, self.target_names, self.time_idx, X)

    @staticmethod
    def to_dataframe(X, y, target_names: Union[str, List[str]], time_col: str):
        assert len(X) == len(y), "X_val and y_val must have the same length"
        validate_data_basic(X, y)
        # coerce them into a dataframe
        val_df = normalize_ts_data(X, target_names, time_col, y)
        return val_df

    @property
    def all_data(self):
        if len(self.test_data):
            return pd.concat([self.train_data, self.test_data], axis=0)
        else:
            return self.train_data

    @property
    def regressors(self):
        return self.time_varying_known_categoricals + self.time_varying_known_reals

    @property
    def end_date(self):
        test_len = 0 if self.test_data is None else len(self.test_data)
        data = self.test_data if test_len else self.train_data
        return data.iloc[-1][self.time_col]

    def _X(self, df: pd.DataFrame):
        features = [col for col in df.columns if col not in self.target_names]
        return df[features]

    def _y(self, df: pd.DataFrame):
        if len(self.target_names) > 1:
            return df[self.target_names]
        else:
            return df[self.target_names[0]]

    @property
    def X_train(self) -> pd.DataFrame:
        return self._X(self.train_data)

    @property
    def X_val(self) -> pd.DataFrame:
        return self._X(self.test_data)

    @property
    def X_all(self) -> pd.DataFrame:
        # Remove empty or all-NA columns before concatenation
        X_train_filtered = self.X_train.dropna(axis=1, how="all")
        X_val_filtered = self.X_val.dropna(axis=1, how="all")

        # Concatenate the filtered DataFrames
        return pd.concat([X_train_filtered, X_val_filtered], axis=0)

    @property
    def y_train(self) -> pd.DataFrame:
        return self._y(self.train_data)

    @property
    def y_val(self) -> pd.DataFrame:
        return self._y(self.test_data)

    @property
    def y_all(self) -> pd.DataFrame:
        return self._y(self.all_data)

    def next_scale(self) -> int:
        scale_map = {"D": 7, "MS": 12}
        return scale_map.get(self.frequency, 8)

    def known_features_to_floats(self, train: bool, drop_first: bool = True) -> np.ndarray:
        # this is a bit tricky as shapes for train and test data must match, so need to encode together
        combined = pd.concat(
            [
                self.train_data,
                self.test_data,
            ],
            ignore_index=True,
        )

        features = combined[self.time_varying_known_reals].values.astype(float)
        if self.time_varying_known_categoricals:
            cat_one_hots = pd.get_dummies(
                combined[self.time_varying_known_categoricals],
                columns=self.time_varying_known_categoricals,
                drop_first=drop_first,
            ).values.astype(float)
            features = np.concatenate([features, cat_one_hots], axis=1)

        if train:
            return features[: len(self.train_data)]
        else:
            return features[len(self.train_data) :]

    def to_univariate(self) -> Dict[str, "TimeSeriesDataset"]:
        """Split a dataset with several targets into one dataset per target.

        Returns:
            A dict mapping each target name to a dataset that keeps the time column,
            the regressors and that target only.
        """
        out = {}
        for target in self.target_names:
            others = [name for name in self.target_names if name != target]
            out[target] = copy.copy(self)
            out[target].target_names = [target]
            out[target].train_data = self.train_data.drop(columns=others)
            out[target].test_data = self.test_data.drop(columns=others, errors="ignore")
        return out

    def move_validation_boundary(self, steps: int) -> "TimeSeriesDataset":
        out = copy.copy(self)
        if steps > 0:
            out.train_data = pd.concat([self.train_data, self.test_data[:steps]])
            out.test_data = self.test_data[steps:]
        elif steps < 0:
            out.train_data = self.train_data[:steps]
            if len(self.test_data):
                out.test_data = pd.concat([self.train_data[steps:], self.test_data])
            else:
                out.test_data = self.train_data[steps:]

        return out

    def cv_train_val_sets(
        self, n_splits: int, val_length: int, step_size: int
    ) -> Generator["TimeSeriesDataset", None, None]:
        num_samples = len(self.train_data)
        for i in range(n_splits):
            out = copy.copy(self)
            val_start = num_samples - (n_splits - i - 1) * step_size - val_length
            out.train_data = self.train_data[:val_start]
            out.test_data = self.train_data[val_start : val_start + val_length]
            yield out

    def filter(self, filter_fun: Callable) -> "TimeSeriesDataset":
        if filter_fun is None:
            return self
        out = copy.copy(self)
        out.train_data = self.train_data[filter_fun]
        out.test_data = self.test_data[filter_fun]
        return out

    def prettify_prediction(self, y_pred: Union[pd.DataFrame, pd.Series, np.ndarray]):
        if isinstance(y_pred, pd.DataFrame):
            y_pred = y_pred.copy(deep=False)

        if self.test_data is not None and len(self.test_data):
            assert len(y_pred) == len(self.test_data)

            if isinstance(y_pred, np.ndarray):
                y_pred = pd.DataFrame(data=y_pred, columns=self.target_names, index=self.test_data.index)
            elif isinstance(y_pred, pd.Series):
                assert len(self.target_names) == 1, "Not enough columns in y_pred"
                y_pred = y_pred.to_frame(name=self.target_names[0])
                y_pred.index = self.test_data.index
            elif isinstance(y_pred, pd.DataFrame):
                y_pred.index = self.test_data.index

            if self.time_col not in y_pred.columns:
                y_pred[self.time_col] = self.test_data[self.time_col]

        else:
            if isinstance(y_pred, np.ndarray):
                y_pred = pd.DataFrame(data=y_pred, columns=self.target_names)
            elif isinstance(y_pred, pd.Series):
                assert len(self.target_names) == 1, "Not enough columns in y_pred"
                y_pred = pd.DataFrame({self.target_names[0]: y_pred})
            if self.time_col not in y_pred.columns:
                forward_frame = create_forward_frame(self.frequency, len(y_pred), self.end_date, self.time_col)
                # Assign by position without converting timezone-aware timestamps to naive UTC.
                y_pred[self.time_col] = forward_frame[self.time_col].array

        assert isinstance(y_pred, pd.DataFrame)
        assert self.time_col in y_pred.columns
        assert all([t in y_pred.columns for t in self.target_names])
        return y_pred

    def merge_prediction_with_target(self, y_pred: Union[pd.DataFrame, pd.Series, np.ndarray]):
        y_pred = self.prettify_prediction(y_pred)
        return pd.concat([self.train_data[[self.time_col] + self.target_names], y_pred], axis=0)


def _concat_panel_frames(frames, group_ids, *, ignore_index=False):
    """Concatenate panel partitions without rounding numerically incompatible group keys."""
    frames = list(frames)
    populated = [frame for frame in frames if len(frame)]
    casts = {}
    for name in group_ids:
        columns = [frame[name] for frame in populated if name in frame]
        if not columns:
            continue
        if all(column.dtype == columns[0].dtype for column in columns):
            if any(name in frame and frame[name].dtype != columns[0].dtype for frame in frames):
                casts[name] = columns[0].dtype
            continue
        dtypes = [
            column.cat.categories.dtype if isinstance(column.dtype, pd.CategoricalDtype) else column.dtype
            for column in columns
        ]
        if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in dtypes):
            continue
        columns = [
            column.astype(object) if isinstance(column.dtype, pd.CategoricalDtype) else column for column in columns
        ]
        if all(pd.api.types.is_integer_dtype(dtype) for dtype in dtypes):
            lower = min(int(column.min()) for column in columns)
            upper = max(int(column.max()) for column in columns)
            if np.iinfo(np.int64).min <= lower and upper <= np.iinfo(np.int64).max:
                casts[name] = "int64"
            elif 0 <= lower and upper <= np.iinfo(np.uint64).max:
                casts[name] = "uint64"
            else:
                casts[name] = object
        else:
            if any(
                int(value) != int(float(value))
                for column, dtype in zip(columns, dtypes)
                if pd.api.types.is_integer_dtype(dtype)
                for value in column.unique()
            ):
                casts[name] = object
    return pd.concat(
        [
            frame.astype({name: dtype for name, dtype in casts.items() if name in frame}) if casts else frame
            for frame in frames
        ],
        ignore_index=ignore_index,
    )


def _empty_forecast_frame(train_data, test_data, input_targets, output_targets):
    empty = train_data.iloc[:0].copy()
    if test_data is not None:
        empty = empty.drop(
            columns=[output for source, output in zip(input_targets, output_targets) if source not in test_data],
            errors="ignore",
        )
        empty.index = test_data.index.copy()
    return empty


def _transform_ts_dataset(
    data: TimeSeriesDataset, transform_frame: Callable, *, target_names=None
) -> tuple[TimeSeriesDataset, float]:
    """Transform both partitions while timing only held-out rows."""
    if target_names is not None and len(target_names) != len(data.target_names):
        raise ValueError("Forecast target columns must match the fitted target count.")
    train_data = transform_frame(data.train_data)
    test_data = data.test_data
    validation_time = 0.0
    if test_data is not None:
        if len(test_data):
            start = time.perf_counter()
            test_data = transform_frame(test_data)
            validation_time = time.perf_counter() - start
        else:
            test_data = _empty_forecast_frame(
                train_data, test_data, data.target_names, data.target_names if target_names is None else target_names
            )
    return (
        TimeSeriesDataset(
            train_data,
            data.time_col,
            data.target_names if target_names is None else target_names,
            time_idx=data.time_idx,
            test_data=test_data,
        ),
        validation_time,
    )


def enrich_dataframe(
    df: Union[pd.DataFrame, pd.Series],
    fourier_degree: int,
    remove_constants: bool = False,
    fourier_time: bool = True,
    input_columns=None,
    required_columns=(),
) -> pd.DataFrame:
    """Add calendar features for each datetime column of df.

    input_columns are the columns given to train a model, by default those of df. A calendar feature
    never takes the name of one: it keeps its values, and when it is missing (a regressor or label at
    prediction time), it isn't silently replaced by calendar values. Any other column of df doesn't
    stand in for the calendar feature of its name, but is replaced by it. required_columns are features
    a fitted model needs: those that only the encoding used before raw calendar values produced are
    added back, so models saved with fourier_time=False keep predicting.
    """
    if isinstance(df, pd.Series):
        df = pd.DataFrame(df)

    taken = set(df.columns if input_columns is None else input_columns)
    new_cols = []
    for col in df.columns:
        if is_datetime64_any_dtype is not None and is_datetime64_any_dtype(df[col]):
            extras = monthly_fourier_features(df[col], fourier_degree)
            extras.columns = [f"{col}_{c}" for c in extras.columns]
            extras.index = df.index
            extras = extras[[c for c in extras.columns if c not in taken]]
            taken.update(extras.columns)
            new_cols.append(extras)
            calendar = date_feature_dict_fourier(df[col]) if fourier_time else date_feature_dict(df[col])
            date_feat = {k: v for k, v in calendar.items() if k not in taken}
            if not fourier_time:
                # only a model saved before the calendar values were raw needs any of these
                needed = [k for k in required_columns if k not in taken]
                legacy = _legacy_date_feature_dict(calendar, needed)
                date_feat.update({k: legacy[k] for k in needed if k in legacy})
            if remove_constants:
                re_date_feat = {k: v for k, v in date_feat.items() if v.nunique(dropna=False) >= 2}
            else:
                re_date_feat = date_feat
            taken.update(re_date_feat)

            date_feat = pd.DataFrame(re_date_feat, index=df.index)
            new_cols.append(date_feat)

    generated = {c for features in new_cols for c in features.columns}
    df = df[[c for c in df.columns if c not in generated]]
    return pd.concat([df] + new_cols, axis=1, verify_integrity=True)


def enrich_dataset(
    X: TimeSeriesDataset,
    fourier_degree: int = 0,
    remove_constants: bool = False,
    fourier_time: bool = True,
    input_columns=None,
    required_columns=(),
) -> TimeSeriesDataset:
    """Add calendar features to both partitions, see enrich_dataframe.

    By default, input_columns are the columns of both partitions, so that a feature which only one
    of them has isn't silently a calendar feature in the other. The targets always count as input columns.
    """
    if input_columns is None:
        input_columns = [*X.train_data.columns, *(() if X.test_data is None else X.test_data.columns)]
    input_columns = [*input_columns, *X.target_names]

    def enrich(df):
        return enrich_dataframe(df, fourier_degree, remove_constants, fourier_time, input_columns, required_columns)

    new_train = enrich(X.train_data)
    new_test = None if X.test_data is None else enrich(X.test_data)
    return TimeSeriesDataset(
        train_data=new_train,
        time_col=X.time_col,
        target_names=X.target_names,
        time_idx=X.time_idx,
        test_data=new_test,
    )


def _datetime_property(dt_properties, modern: str, legacy: str):
    """Read a pandas datetime property through its modern name when available.

    ``dayofweek``/``dayofyear`` are deprecated aliases (PDEP-8) that pandas 3.1
    warns about and a later release removes, so prefer ``day_of_week``/
    ``day_of_year``. The property is evaluated at most once either way, unlike
    a ``hasattr`` check followed by a read.
    """
    value = getattr(dt_properties, modern, None)
    return getattr(dt_properties, legacy) if value is None else value


def date_feature_dict(timestamps: pd.Series) -> dict:
    tmp_dt = timestamps.dt
    column = timestamps.name
    pre_columns_dict = {
        # f"{column}_year": tmp_dt.year, # not stationary
        f"{column}_month": tmp_dt.month,
        # f"{column}_day": tmp_dt.day,# taken care of with monthly fourier features
        f"{column}_hour": tmp_dt.hour,
        f"{column}_minute": tmp_dt.minute,
        f"{column}_second": tmp_dt.second,
        f"{column}_dayofweek": _datetime_property(tmp_dt, "day_of_week", "dayofweek"),
        f"{column}_dayofyear": _datetime_property(tmp_dt, "day_of_year", "dayofyear"),
        f"{column}_quarter": tmp_dt.quarter,
    }

    # The raw calendar values, as floats: fourier_series expects values in [0, 1), and maps every
    # integer to sin 0 and cos 1, so the integers can't go through it. Floats keep the columns in
    # TimeSeriesDataset.time_varying_known_reals, which TCN uses as its features; integer columns
    # would become categoricals instead.
    return {k: v.astype(float) for k, v in pre_columns_dict.items()}


def _legacy_generated_columns(column, fourier_degree: int) -> set:
    """Names of the features enrichment added for a datetime column before it kept raw calendar values:
    the monthly Fourier features and the sin and cos of each calendar value, with either encoding."""
    timestamps = pd.Series(pd.DatetimeIndex([]), name=column)
    names = {f"{column}_{c}" for c in monthly_fourier_features(timestamps, fourier_degree).columns}
    names.update(_legacy_date_feature_dict(date_feature_dict(timestamps)))
    return names


def _legacy_date_feature_dict(calendar: dict, needed=None) -> dict:
    # what date_feature_dict returned before it kept the raw values: fourier_series of the integer
    # calendar values (sin and cos of whole turns), which models saved then still ask for by name.
    # Computes only the pairs of which needed has a name, by default all of them
    new_columns_dict = {}
    for k, v in calendar.items():
        if needed is None or f"{k}_sin" in needed or f"{k}_cos" in needed:
            new_columns_dict.update(fourier_series(v, k))
    return new_columns_dict


def date_feature_dict_fourier(timestamps: pd.Series) -> dict:
    tmp_dt = timestamps.dt
    column = timestamps.name
    pre_columns_dict = {
        # f"{column}_year": tmp_dt.year, # not stationary
        f"{column}_month": tmp_dt.month / 12.0,
        # f"{column}_day": tmp_dt.day,# taken care of with monthly fourier features
        f"{column}_hour": tmp_dt.hour / 24.0,
        f"{column}_minute": tmp_dt.minute / 60.0,
        f"{column}_second": tmp_dt.second / 60.0,
        f"{column}_dayofweek": _datetime_property(tmp_dt, "day_of_week", "dayofweek") / 7.0,
        f"{column}_dayofyear": _datetime_property(tmp_dt, "day_of_year", "dayofyear") / 366.0,
        f"{column}_quarter": tmp_dt.quarter / 4.0,
    }

    new_columns_dict = {}
    for k, v in pre_columns_dict.items():
        new_columns_dict.update(fourier_series(v, k))

    return new_columns_dict


def fourier_series(feature: pd.Series, name: str):
    """
    Assume feature goes from 0 to 1 cyclically, transform that into Fourier
    @param feature: input feature
    @return: sin(2pi*feature), cos(2pi*feature)
    """
    return {
        name + "_sin": np.sin(2 * math.pi * feature),
        name + "_cos": np.cos(2 * math.pi * feature),
    }


class DataTransformerTS:
    """Transform input time series training data."""

    def __init__(self, time_col: str, label: Union[str, List[str]], time_idx: str = "time_idx"):
        self.time_col = time_col
        self.time_idx = time_idx
        self.label = label
        self.cat_columns = []
        self.num_columns = []
        self.datetime_columns = []
        self.drop_columns = []
        self.transformer = None
        self.label_transformer = None
        self._preserve_features = False

    @property
    def _drop(self):
        return len(self.drop_columns)

    def fit(
        self,
        X: Union[DataFrame, np.array],
        y=None,
        *,
        transform_features=True,
        preserve_features=False,
        protected_columns=(),
        group_columns=(),
    ):
        """Fit transformer.

        Args:
            X: A numpy array or a pandas dataframe of training data.
            y: A numpy array or a pandas series of labels.
        """
        assert isinstance(X, DataFrame)
        X = X.copy()
        n = X.shape[0]
        self._skip_feature_transform = not transform_features
        self._preserve_features = preserve_features
        protected_columns = set(protected_columns)
        self._column_mapping = {}
        if preserve_features:
            from flaml.automl.data import _make_column_name_mapping

            self._column_mapping = _make_column_name_mapping(X.columns)
            self._column_mapping.pop(self.time_col, None)
            self._column_mapping.pop(self.time_idx, None)
            X = X.rename(columns=self._column_mapping)

        assert len(self.num_columns) == 0, "Trying to call fit() twice, something is wrong"

        for column in X.columns if transform_features else []:
            # Imputation must not drop structural time fields or promote integer indexes to floats.
            if column in (self.time_col, self.time_idx) or column in group_columns:
                continue

            # Robust datetime detection (covers datetime64[ms/us/ns], tz-aware, etc.)
            if is_datetime64_any_dtype is not None and is_datetime64_any_dtype(X[column]):
                self.datetime_columns.append(column)
                continue

            # sklearn/utils/validation.py needs int/float values
            if X[column].dtype.name in ("object", "category", "string", "str"):
                if (
                    not preserve_features
                    and column not in protected_columns
                    and (
                        # drop columns where all values are the same
                        X[column].nunique() == 1
                        # this drops UID-type cols
                        or X[column].nunique(dropna=True) == n - X[column].isnull().sum()
                    )
                ):
                    self.drop_columns.append(column)
                elif column != self.time_idx:
                    self.cat_columns.append(column)
            elif not preserve_features and column not in protected_columns and X[column].nunique(dropna=True) < 2:
                self.drop_columns.append(column)
            elif X[column].dtype.name in ["datetime64[ns]", "datetime64[s]"]:
                pass  # these will be processed at model level,
                # so they can also be done in the predict method
            else:
                self.num_columns.append(column)

        self._cat_dtypes = {}
        for column in self.cat_columns if not preserve_features else []:
            values = X[column].astype("category")
            if "__NAN__" not in values.cat.categories:
                values = values.cat.add_categories("__NAN__")
            self._cat_dtypes[column] = values.dtype

        if self.num_columns:
            imputer_kwargs = {"keep_empty_features": True} if preserve_features else {}
            self.transformer = ColumnTransformer(
                [
                    (
                        "continuous",
                        SimpleImputer(missing_values=np.nan, strategy="median", **imputer_kwargs),
                        self.num_columns,
                    )
                ]
            )

            self.transformer.fit(X[self.num_columns])
        else:
            self.transformer = None

        # TODO: revisit for multivariate series, and recast for a single df input anyway
        if y is None:
            self.label_transformer = None
            return
        if isinstance(y, Series):
            y = y.rename(self.label)

        if isinstance(y, pd.DataFrame):
            ycol = y[y.columns[0]]
        elif isinstance(y, pd.Series):
            ycol = y
        else:
            raise ValueError("y must be either a pd.Series or a pd.DataFrame at this stage")

        if not pd.api.types.is_numeric_dtype(ycol):
            self.label_transformer = LabelEncoder()
            self.label_transformer.fit(ycol)
        else:
            self.label_transformer = None

    def transform(self, X: Union[DataFrame, np.array], y=None):
        X = X.copy()
        if self.time_col in X and not pd.api.types.is_datetime64_any_dtype(X[self.time_col]):
            X[self.time_col] = pd.to_datetime(X[self.time_col])
        if getattr(self, "_column_mapping", None):
            X = X.rename(columns=self._column_mapping)
        # TODO: revisit for multivariate series, and recast for a single df input anyway
        if self.label_transformer is not None and y is not None:
            if isinstance(y, pd.DataFrame):
                ycol = y[y.columns[0]]
            elif isinstance(y, pd.Series):
                ycol = y
            else:
                raise ValueError("y must be either a pd.Series or a pd.DataFrame at this stage")
            y_tr = self.label_transformer.transform(ycol)
            # pandas 3 forbids in-place assignment of a numeric ndarray into a
            # string-dtype column (`y.iloc[:] = y_tr` raises TypeError). Build a
            # new container of the appropriate dtype instead.
            if isinstance(y, pd.DataFrame):
                y = y.copy()
                y[y.columns[0]] = y_tr.reshape(-1)
            else:
                y = pd.Series(y_tr.reshape(-1), index=y.index, name=y.name)

        X = X.drop(columns=self.drop_columns)

        # Pickles from older versions have no `_cat_dtypes` and fall back to inferring categories from X.
        cat_dtypes = getattr(self, "_cat_dtypes", {})
        for col in self.cat_columns:
            if getattr(self, "_preserve_features", False):
                # AutoFE encodes by value and tells unseen values from missing ones, so do not pin here.
                X[col] = X[col].astype("category")
            elif col in cat_dtypes:
                # Pin codes to the categories seen at fit time, as DataTransformer does (see issue #1101).
                values = X[col].astype(object)
                known = values.isin(cat_dtypes[col].categories)
                unseen = values[~known & values.notna()]
                if len(unseen):
                    samples = sorted({str(v) for v in unseen.unique()})[:5]
                    warnings.warn(
                        f"Column '{col}' contains values unseen at fit time "
                        f"(e.g. {samples}); these rows will be encoded as '__NAN__' "
                        "and predictions may be unreliable.",
                        UserWarning,
                        stacklevel=2,
                    )
                X[col] = values.where(known, "__NAN__").astype(cat_dtypes[col])
            elif X[col].dtype.name == "category":
                if "__NAN__" not in X[col].cat.categories:
                    X[col] = X[col].cat.add_categories("__NAN__").fillna("__NAN__")
            else:
                X[col] = X[col].fillna("__NAN__").infer_objects(copy=False)
                X[col] = X[col].astype("category")

        for column in self.num_columns:
            X[column] = X[column].fillna(np.nan)

        if self.transformer is not None and len(X):
            X[self.num_columns] = self.transformer.transform(X[self.num_columns])

        if y is None:
            return X
        return X, y

    def fit_transform(self, X: Union[DataFrame, np.array], y=None, **fit_params):
        self.fit(X, y, **fit_params)
        return self.transform(X, y)


def next_forecast_timestamp(last_timestamp: datetime.datetime, offset):
    if isinstance(offset, pd.offsets.Day) and pd.Timestamp(last_timestamp).tz is not None:
        # A calendar day may not be 24 elapsed hours across a DST transition.
        return pd.date_range(start=last_timestamp, periods=2, freq=offset)[1]
    return last_timestamp + offset


def create_forward_frame(
    frequency: str,
    steps: int,
    last_timestamp: datetime.datetime,
    time_col: str,
):
    if frequency is None:
        raise ValueError("frequency cannot be None")
    if last_timestamp is None or pd.isna(last_timestamp):
        raise ValueError(f"last_timestamp cannot be None or NaT, got {last_timestamp!r}")
    try:
        offset = pd.tseries.frequencies.to_offset(frequency)
    except ValueError as e:
        raise ValueError(f"Invalid frequency {frequency!r}; expected a pandas offset alias.") from e
    start_date = next_forecast_timestamp(last_timestamp, offset)
    times = pd.date_range(
        start=start_date,
        periods=steps,
        freq=frequency,
    )
    return pd.DataFrame({time_col: times})


def normalize_ts_data(X_train_all, target_names, time_col, y_train_all=None):
    if isinstance(X_train_all, TimeSeriesDataset):
        return X_train_all

    if issparse(X_train_all):
        X_train_all = X_train_all.tocsr()

    if isinstance(X_train_all, np.ndarray) and len(X_train_all.shape) == 1:
        X_train_all = np.reshape(X_train_all, (X_train_all.size, 1))

    if isinstance(X_train_all, np.ndarray):
        X_train_all = pd.DataFrame(
            X_train_all,
            columns=[time_col] + [f"x{i}" for i in range(X_train_all.shape[1] - 1)],
        )

    if y_train_all is None:
        return X_train_all
    else:
        if isinstance(target_names, str):
            target_names = [target_names]
        if isinstance(y_train_all, np.ndarray):
            # TODO: will need to revisit this when doing multivariate y
            y_train_all = pd.DataFrame(
                y_train_all.reshape(len(X_train_all), -1),
                columns=target_names,
                index=X_train_all.index,
            )
        elif isinstance(y_train_all, pd.DataFrame) and not y_train_all.index.equals(X_train_all.index):
            # Pair targets by position, as for Series and arrays, before concat aligns labels.
            y_train_all = y_train_all.set_axis(X_train_all.index, axis=0)
        elif isinstance(y_train_all, pd.Series):
            if target_names is None:
                raise ValueError("target_names must be provided when y_train_all is a pandas Series.")
            y_train_all = pd.DataFrame(y_train_all)
            y_train_all.columns = target_names
            y_train_all.index = X_train_all.index

        dataframe = pd.concat([X_train_all, y_train_all], axis=1)

        return dataframe


def validate_data_basic(X_train_all, y_train_all):
    assert isinstance(X_train_all, (np.ndarray, DataFrame)) or issparse(
        X_train_all
    ), "X_train_all must be a numpy array, a pandas dataframe, or Scipy sparse matrix."

    assert isinstance(
        y_train_all, (np.ndarray, pd.Series, pd.DataFrame)
    ), "y_train_all must be a numpy array or a pandas series or DataFrame."

    assert X_train_all.size != 0 and y_train_all.size != 0, "Input data must not be empty, use None if no data"

    assert X_train_all.shape[0] == y_train_all.shape[0], "# rows in X_train must match length of y_train."
