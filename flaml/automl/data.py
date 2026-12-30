# !
#  * Copyright (c) Microsoft Corporation. All rights reserved.
#  * Licensed under the MIT License. See LICENSE file in the
#  * project root for license information.
import json
import logging
import math
import os
import random
import re
import uuid
import warnings
from datetime import datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import TYPE_CHECKING, Union

import numpy as np

from flaml.automl.spark import DataFrame, F, Series, T, _spark_ansi_guard, pd, ps, psDataFrame, psSeries
from flaml.automl.training_log import training_log_reader

try:
    from pandas.api.types import is_datetime64_any_dtype
except ImportError:
    is_datetime64_any_dtype = None

try:
    from scipy.sparse import issparse, vstack
except ImportError:
    pass

if TYPE_CHECKING:
    from flaml.automl.task import Task


logger = logging.getLogger(__name__)

TS_TIMESTAMP_COL = "ds"
TS_VALUE_COL = "y"


def _write_openml_cache(filepath, dataset):
    import pickle
    import tempfile

    directory = os.path.dirname(os.path.abspath(filepath))
    os.makedirs(directory, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".openml-", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(descriptor, "wb") as output:
            pickle.dump(dataset, output, pickle.HIGHEST_PROTOCOL)
        try:
            os.replace(temporary, filepath)
        except PermissionError:
            # A competing writer may have published a cache now held open by a Windows reader.
            if not os.path.isfile(filepath):
                raise
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_openml_dataset(dataset_id, data_dir=None, random_state=0, dataset_format="dataframe"):
    """Load dataset from open ML.

    If the file is not cached locally, download it from open ML.
    Cache publication is atomic so concurrent readers do not observe partial pickles.

    Args:
        dataset_id: An integer of the dataset id in openml.
        data_dir: A string of the path to store and load the data.
        random_state: An integer of the random seed for splitting data.
        dataset_format: A string specifying the format of returned dataset. Default is 'dataframe'.
            Can choose from ['dataframe', 'array'].
            If 'dataframe', the returned dataset will be a Pandas DataFrame.
            If 'array', the returned dataset will be a NumPy array or a SciPy sparse matrix.

    Returns:
        X_train: Training data.
        X_test:  Test data.
        y_train: A series or array of labels for training data.
        y_test:  A series or array of labels for test data.
    """
    import pickle

    try:
        import openml
    except ImportError:
        openml = None
    from sklearn.model_selection import train_test_split

    filename = "openml_ds" + str(dataset_id) + ".pkl"
    filepath = os.path.join(data_dir, filename)
    if os.path.isfile(filepath):
        logger.info("load dataset from %s", filepath)
        with open(filepath, "rb") as f:
            dataset = pickle.load(f)
    else:
        logger.info("download dataset from openml")
        dataset = openml.datasets.get_dataset(dataset_id) if openml else None
        _write_openml_cache(filepath, dataset)
    if dataset:
        logger.info("Dataset name: %s", dataset.name)
    try:
        X, y, *__ = dataset.get_data(target=dataset.default_target_attribute, dataset_format=dataset_format)
    except (ValueError, AttributeError, TypeError):
        from inspect import signature

        from sklearn.datasets import fetch_openml

        options = {
            "data_id": dataset_id,
            "return_X_y": True,
            "data_home": data_dir,
            "as_frame": dataset_format == "dataframe",
        }
        if "parser" in signature(fetch_openml).parameters:
            # The pandas ARFF parser can apply string quote stripping to numeric categories.
            options["parser"] = "liac-arff"
        X, y = fetch_openml(**options)
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=random_state)
    logger.info(
        "X_train.shape: %s, y_train.shape: %s;\nX_test.shape: %s, y_test.shape: %s",
        X_train.shape,
        y_train.shape,
        X_test.shape,
        y_test.shape,
    )
    return X_train, X_test, y_train, y_test


def load_openml_task(task_id, data_dir):
    """Load task from open ML.

    Use the first fold of the task.
    If the file is not cached locally, download it from open ML.
    Cache publication is atomic so concurrent readers do not observe partial pickles.

    Args:
        task_id: An integer of the task id in openml.
        data_dir: A string of the path to store and load the data.

    Returns:
        X_train: A dataframe of training data.
        X_test:  A dataframe of test data.
        y_train: A series of labels for training data.
        y_test:  A series of labels for test data.
    """
    import pickle

    import openml

    task = openml.tasks.get_task(task_id)
    filename = "openml_task" + str(task_id) + ".pkl"
    filepath = os.path.join(data_dir, filename)
    if os.path.isfile(filepath):
        logger.info("load_openml_task: loading task_id=%s from cache filepath=%r", task_id, filepath)
        with open(filepath, "rb") as f:
            dataset = pickle.load(f)
    else:
        logger.info("load_openml_task: downloading task_id=%s from openml", task_id)
        dataset = task.get_dataset()
        _write_openml_cache(filepath, dataset)
    X, y, _, _ = dataset.get_data(task.target_name)
    train_indices, test_indices = task.get_train_test_split_indices(
        repeat=0,
        fold=0,
        sample=0,
    )
    X_train = X.iloc[train_indices]
    y_train = y[train_indices]
    X_test = X.iloc[test_indices]
    y_test = y[test_indices]
    logger.info(
        "load_openml_task: task_id=%s X_train.shape=%s y_train.shape=%s X_test.shape=%s y_test.shape=%s",
        task_id,
        X_train.shape,
        y_train.shape,
        X_test.shape,
        y_test.shape,
    )
    return X_train, X_test, y_train, y_test


def get_output_from_log(filename, time_budget):
    """Get output from log file.

    Args:
        filename: A string of the log file name.
        time_budget: A float of the time budget in seconds.

    Returns:
        search_time_list: A list of the finished time of each logged iter.
        best_error_list: A list of the best validation error after each logged iter.
        error_list: A list of the validation error of each logged iter.
        config_list: A list of the estimator, sample size and config of each logged iter.
        logged_metric_list: A list of the logged metric of each logged iter.
    """

    best_config = None
    best_learner = None
    best_val_loss = float("+inf")

    search_time_list = []
    config_list = []
    best_error_list = []
    error_list = []
    logged_metric_list = []
    best_config_list = []
    with training_log_reader(filename) as reader:
        for record in reader.records():
            time_used = record.wall_clock_time
            val_loss = record.validation_loss
            config = record.config
            learner = record.learner.split("_")[0]
            sample_size = record.sample_size
            metric = record.logged_metric

            if time_used < time_budget and np.isfinite(val_loss):
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_config = config
                    best_learner = learner
                    best_config_list.append(best_config)
                search_time_list.append(time_used)
                best_error_list.append(best_val_loss)
                logged_metric_list.append(metric)
                error_list.append(val_loss)
                config_list.append(
                    {
                        "Current Learner": learner,
                        "Current Sample": sample_size,
                        "Current Hyper-parameters": record.config,
                        "Best Learner": best_learner,
                        "Best Hyper-parameters": best_config,
                    }
                )

    return (
        search_time_list,
        best_error_list,
        error_list,
        config_list,
        logged_metric_list,
    )


@_spark_ansi_guard
def concat(X1, X2):
    """concatenate two matrices vertically."""
    if type(X1) != type(X2):
        if isinstance(X2, (psDataFrame, psSeries)):
            X1 = ps.from_pandas(pd.DataFrame(X1))
        elif isinstance(X1, (psDataFrame, psSeries)):
            X2 = ps.from_pandas(pd.DataFrame(X2))
        else:
            X1 = pd.DataFrame(X1)
            X2 = pd.DataFrame(X2)

    if isinstance(X1, (DataFrame, Series)):
        df = pd.concat([X1, X2], sort=False)
        df = df.reset_index(drop=True)
        if isinstance(X1, DataFrame):
            cat_columns = X1.select_dtypes(include="category").columns
            if len(cat_columns):
                df[cat_columns] = df[cat_columns].astype("category")
        return df
    if isinstance(X1, (psDataFrame, psSeries)):
        df = ps.concat([X1, X2], ignore_index=True)
        if isinstance(X1, psDataFrame):
            cat_columns = X1.select_dtypes(include="category").columns.values.tolist()
            if len(cat_columns):
                df[cat_columns] = df[cat_columns].astype("category")
        return df
    if issparse(X1):
        return vstack((X1, X2))
    else:
        return np.concatenate([X1, X2])


def _nat_aware_int_series(values: "pd.Series", index: "pd.Index") -> "pd.Series":
    """Build a nullable ``Int64`` Series from int-coercible values aligned to
    ``index``; rows whose ``values`` slot is missing become ``pd.NA``.

    Preserve missing timestamps in the calendar-index branches of
    ``add_time_idx_col`` without promoting integer indexes to float64.
    """
    not_na = values.notna()
    out = pd.Series(pd.NA, index=index, dtype="Int64")
    if not_na.any():
        out.loc[not_na] = values[not_na].astype("int64").values
    return out


def _datetime_unit(values) -> str:
    return getattr(values, "unit", None) or "ns"


def _ticks_per_day(values) -> int:
    return int(np.timedelta64(1, "D") // np.timedelta64(1, _datetime_unit(values)))


def _wall_datetime(dates: "pd.DatetimeIndex") -> "pd.DatetimeIndex":
    return dates.tz_localize(None) if dates.tz is not None else dates


def _calendar_day_coords(dates: "pd.DatetimeIndex") -> np.ndarray:
    wall = _wall_datetime(dates)
    return wall.asi8 // _ticks_per_day(wall)


def _calendar_month_coords(dates: "pd.DatetimeIndex") -> np.ndarray:
    days = _calendar_day_coords(dates).astype("datetime64[D]")
    return days.astype("datetime64[M]").astype("int64")


def _same_time_of_day(wall: "pd.DatetimeIndex") -> bool:
    """Whether all wall-clock timestamps sit at the same time of day, allowing
    small jitter that should not change the calendar step unit."""
    ticks_per_day = _ticks_per_day(wall)
    time_of_day = wall.asi8 % ticks_per_day
    jitter_ticks = max(ticks_per_day // 24, 1)
    return bool(int(time_of_day.max()) - int(time_of_day.min()) <= jitter_ticks)


def _daily_grid_coords(wall: "pd.DatetimeIndex"):
    """Local day coordinates snapped to the anchor's time of day, or None for wide jitter."""
    ticks_per_day = _ticks_per_day(wall)
    days, times = np.divmod(wall.asi8, ticks_per_day)
    relative_times = times - times[0]
    # Round to the nearest recurrence of the anchor time, even across midnight.
    # Split into days and times first so a wide datetime span cannot overflow.
    day_adjustment = (relative_times + ticks_per_day // 2) // ticks_per_day
    jitter = relative_times - day_adjustment * ticks_per_day
    if jitter.max() - jitter.min() > max(ticks_per_day // 24, 1):
        return None
    return days + day_adjustment


def _frequency_alignment_error(freq_label) -> ValueError:
    return ValueError(f"Timestamps in {TS_TIMESTAMP_COL!r} do not align with the supplied frequency {freq_label!r}.")


def _assign_time_idx_steps(X, time_idx, dates, ts, valid, steps):
    positions = dates.get_indexer(ts.loc[valid])
    if (positions < 0).any():
        raise ValueError("Timestamps must match the inferred time-index grid.")
    row_steps = [int(steps[int(position)]) for position in positions]
    if row_steps and max(row_steps) > np.iinfo(np.int64).max:
        time_idx = time_idx.astype(object)
    time_idx.iloc[np.flatnonzero(valid.to_numpy())] = row_steps
    X["time_idx"] = time_idx
    return X


def add_time_idx_col(X, freq=None):
    """Add a nullable step index, retaining the legacy month-start calendar index.

    ``freq`` optionally supplies a known pandas frequency/offset (for example
    ``"D"``) to define and validate the step without materializing a dense grid.
    """
    ts = X[TS_TIMESTAMP_COL]
    if ts.dtype == object or isinstance(ts.dtype, pd.StringDtype):
        had_nonnull_before = ts.notna().any()
        try:
            ts = pd.to_datetime(ts, errors="coerce")
        except (ValueError, TypeError):
            ts = X[TS_TIMESTAMP_COL]
        else:
            if had_nonnull_before and not ts.notna().any():
                raise TypeError(
                    f"Column {TS_TIMESTAMP_COL!r} must be datetime-like to compute time_idx; "
                    "all non-null values were unparseable. Convert with pd.to_datetime first."
                )
            X = X.copy()
            X[TS_TIMESTAMP_COL] = ts
    unique_dates = ts.dropna().drop_duplicates()
    if len(unique_dates) and not (
        pd.api.types.is_datetime64_any_dtype(unique_dates) or isinstance(unique_dates.dtype, pd.DatetimeTZDtype)
    ):
        raise TypeError(
            f"Column {TS_TIMESTAMP_COL!r} must be datetime-like to compute time_idx; "
            f"got dtype {unique_dates.dtype!r}. Convert with pd.to_datetime first."
        )
    time_idx = pd.Series(pd.NA, index=X.index, dtype="Int64")
    valid = ts.notna()

    if freq is not None:
        try:
            offset = pd.tseries.frequencies.to_offset(freq)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid frequency {freq!r} for {TS_TIMESTAMP_COL!r}.") from exc
        if not len(unique_dates):
            X["time_idx"] = time_idx
            return X
        dates = pd.DatetimeIndex(unique_dates.sort_values())
        freq_label = getattr(offset, "freqstr", None) or str(offset)
        if freq_label in ("MS", "Y"):
            wall = _wall_datetime(dates)
            if not _same_time_of_day(wall):
                raise _frequency_alignment_error(freq_label)
            for timestamp in wall:
                try:
                    aligned = bool(offset.is_on_offset(timestamp))
                except (TypeError, ValueError):
                    aligned = False
                if not aligned:
                    raise _frequency_alignment_error(freq_label)
            keys = _calendar_month_coords(wall)
            if freq_label == "Y":
                keys = keys // 12
            if (np.diff(keys) <= 0).any():
                raise _frequency_alignment_error(freq_label)
            if freq_label == "MS":
                raw = ts.dt.year * 12 + ts.dt.month
                X["time_idx"] = _nat_aware_int_series(raw, X.index)
            else:
                X["time_idx"] = _nat_aware_int_series(ts.dt.year, X.index)
            return X
        if _is_fixed_duration_offset(offset):
            steps = _fixed_duration_steps(dates, int(offset.nanos), freq_label)
        elif isinstance(offset, pd.offsets.Day):
            steps = _calendar_day_offset_steps(dates, int(offset.n), freq_label)
        elif _is_generic_date_offset(offset):
            steps = _generic_date_offset_steps(dates, offset, freq_label)
        else:
            steps = _calendar_offset_steps(dates, offset, freq_label)
        return _assign_time_idx_steps(X, time_idx, dates, ts, valid, steps)

    if len(unique_dates) < 2:
        time_idx.iloc[np.flatnonzero(valid.to_numpy())] = 0
        X["time_idx"] = time_idx
        return X

    dates = pd.DatetimeIndex(unique_dates.sort_values())
    try:
        freq = pd.infer_freq(dates)
    except (TypeError, ValueError, OverflowError):
        freq = None
    if freq is None and dates.tz is not None and len(dates) >= 3:
        try:
            freq = pd.infer_freq(dates.tz_localize(None))
        except (TypeError, ValueError, OverflowError):
            freq = None
        if freq is not None and not _is_regular_grid(dates, freq):
            freq = None

    if freq == "MS":
        raw = ts.dt.year * 12 + ts.dt.month
        X["time_idx"] = _nat_aware_int_series(raw, X.index)
    elif freq == "Y":
        X["time_idx"] = _nat_aware_int_series(ts.dt.year, X.index)
    elif freq is not None:
        X["time_idx"] = pd.Series(dates.get_indexer(ts), index=X.index, dtype="Int64").mask(~valid)
    elif (month_steps := _calendar_month_steps(dates)) is not None:
        X["time_idx"] = pd.Series(month_steps[dates.get_indexer(ts)], index=X.index, dtype="Int64").mask(~valid)
    elif (day_steps := _calendar_day_steps(dates)) is not None:
        positions = dates.get_indexer(ts.loc[valid])
        if (positions < 0).any():
            raise ValueError("Timestamps must match the inferred time-index grid.")
        time_idx.iloc[np.flatnonzero(valid.to_numpy())] = list(day_steps[positions])
        X["time_idx"] = time_idx
    else:
        axis = dates
        if dates.tz is not None and _has_whole_day_steps(dates.tz_localize(None)):
            axis = dates.tz_localize(None)
        # Retain the native datetime unit and use Python integers only when
        # the span can overflow int64; neither NaT nor float arithmetic participates.
        values = axis.asi8
        if int(values[-1]) - int(values[0]) > np.iinfo(np.int64).max:
            values = values.astype(object)
        step = _gcd_time_gaps(np.diff(values))
        if step <= 0:
            raise ValueError("Distinct timestamps must have a positive indexing interval.")
        steps = (values - int(values[0])) // step
        if int(max(steps)) > np.iinfo(np.int64).max:
            time_idx = time_idx.astype(object)
        positions = dates.get_indexer(ts.loc[valid])
        if (positions < 0).any():
            raise ValueError("Timestamps must match the inferred time-index grid.")
        time_idx.iloc[np.flatnonzero(valid.to_numpy())] = list(steps[positions])
        X["time_idx"] = time_idx
    return X


def _make_column_name_mapping(columns):
    columns = list(columns)
    if not pd.Index(columns).is_unique:
        raise ValueError("Feature column labels must be unique.")
    names = {column for column in columns if isinstance(column, str)}
    mapping = {}
    nonstring_columns = sorted(
        (column for column in columns if not isinstance(column, str)),
        key=lambda column: (type(column).__module__, type(column).__qualname__, repr(column)),
    )
    for index, column in enumerate(nonstring_columns):
        name = f"flaml_column_{index}"
        while name in names:
            name = "flaml_" + name
        names.add(name)
        mapping[column] = name
    return mapping


def _is_fixed_duration_offset(offset) -> bool:
    tick = getattr(pd.offsets, "Tick", None)
    return tick is not None and isinstance(offset, tick) and not isinstance(offset, pd.offsets.Day)


def _is_generic_date_offset(offset) -> bool:
    return type(offset) is pd.DateOffset


def _is_intraday_calendar_offset(offset) -> bool:
    classes = tuple(
        cls
        for cls in (
            getattr(pd.offsets, "BusinessHour", None),
            getattr(pd.offsets, "CustomBusinessHour", None),
        )
        if cls is not None
    )
    return bool(classes) and isinstance(offset, classes)


def _ns_per_datetime_unit(dates) -> int:
    factors = {"s": 10**9, "ms": 10**6, "us": 10**3, "ns": 1}
    unit = _datetime_unit(dates)
    if unit in factors:
        return factors[unit]
    return int(np.timedelta64(1, unit) // np.timedelta64(1, "ns"))


def _fixed_duration_steps(dates, step_ns, freq_label):
    if step_ns <= 0:
        raise ValueError("Distinct timestamps must have a positive indexing interval.")
    factor = _ns_per_datetime_unit(dates)
    values = [int(value) * factor for value in dates.asi8]
    base = values[0]
    positions = []
    for value in values:
        delta = value - base
        if delta < 0 or delta % step_ns:
            raise _frequency_alignment_error(freq_label)
        positions.append(delta // step_ns)
    return positions


def _strict_wall_dates(dates, freq_label):
    # Distinct instants may coincide or run backwards across a DST fold.
    wall = _wall_datetime(dates)
    if not wall.is_unique or not wall.is_monotonic_increasing:
        raise _frequency_alignment_error(freq_label)
    return wall


def _calendar_day_offset_steps(dates, step, freq_label):
    if step <= 0:
        raise ValueError("Distinct timestamps must have a positive indexing interval.")
    days = _daily_grid_coords(_wall_datetime(dates))
    if days is None:
        raise _frequency_alignment_error(freq_label)
    gaps = np.diff(days)
    if (gaps <= 0).any() or (gaps % step != 0).any():
        raise _frequency_alignment_error(freq_label)
    return (days - int(days[0])) // step


def _is_whole_offset_component(value) -> bool:
    if isinstance(value, (int, np.integer)):
        return True
    try:
        return value == int(value)
    except (TypeError, ValueError, OverflowError):
        return False


def _date_offset_units(offset):
    kwds = getattr(offset, "kwds", None) or {}
    if not kwds:
        # ``DateOffset()`` and ``DateOffset(n)`` mean an n-day step.
        kwds = {"days": 1}
    n = getattr(offset, "n", 1)
    n = 1 if n is None else int(n)
    units = (
        "years",
        "months",
        "weeks",
        "days",
        "hours",
        "minutes",
        "seconds",
        "milliseconds",
        "microseconds",
        "nanoseconds",
    )
    # Singular keys replace fields (including zero values such as minute=0).
    # Neither replacement nor normalization is a fixed additive displacement.
    if offset.normalize or any(key not in units for key in kwds):
        return None
    return {unit: n * (kwds.get(unit, 0) or 0) for unit in units}


def _fractional_subday_offset_steps(dates, offset, freq_label):
    """Use the original offset's arithmetic to recover its exact fixed step."""
    unit = _datetime_unit(dates)
    try:
        sample = pd.Timestamp(np.datetime64("2000-01-01T00:00:00", unit))
        successor = _add_offset_once(sample, offset)
    except (TypeError, ValueError, OverflowError) as exc:
        raise _frequency_alignment_error(freq_label) from exc
    if successor is None:
        raise _frequency_alignment_error(freq_label)
    step_ns = int((successor - sample).value)
    return _fixed_duration_steps(dates, step_ns, freq_label)


def _generic_date_offset_steps(dates, offset, freq_label):
    """Step positions for a generic ``pd.DateOffset``.

    Offsets carrying months or years are applied sequentially because adding a
    multiplied offset to the anchor is not equivalent to repeated application
    once day-of-month clamping occurs. Fixed components stay arithmetic.
    Fractional components are delegated to the original offset so pandas'
    rounding and mixed calendar/duration semantics are preserved.
    """
    units = _date_offset_units(offset)
    if units is None:
        return _sequential_offset_steps(dates, offset, freq_label, floor=False)
    if any(not _is_whole_offset_component(value) for value in units.values()):
        months = 12 * units["years"] + units["months"]
        days = units["days"] + 7 * units["weeks"]
        if not months and not _is_whole_offset_component(days):
            # Scalar DateOffset addition can truncate fractional days, unlike
            # DatetimeIndex addition. Keep the entire wall-clock duration.
            wall = _strict_wall_dates(dates, freq_label)
            duration = {key: value for key, value in units.items() if key not in ("years", "months")}
            try:
                step_ns = pd.Timedelta(**duration).value
            except (TypeError, ValueError, OverflowError) as exc:
                raise _frequency_alignment_error(freq_label) from exc
            return _fixed_duration_steps(wall, step_ns, freq_label)
        if months or days:
            return _sequential_offset_steps(dates, offset, freq_label, floor=False)
        return _fractional_subday_offset_steps(dates, offset, freq_label)

    months = int(12 * units["years"] + units["months"])
    days = int(units["days"] + 7 * units["weeks"])
    subday_ns = (
        (int(units["hours"]) * 3600 + int(units["minutes"]) * 60 + int(units["seconds"])) * 10**9
        + int(units["milliseconds"]) * 10**6
        + int(units["microseconds"]) * 10**3
        + int(units["nanoseconds"])
    )
    if months:
        return _sequential_offset_steps(dates, offset, freq_label, floor=subday_ns == 0)
    if days and not subday_ns:
        return _calendar_day_offset_steps(dates, days, freq_label)
    if not days and subday_ns:
        return _fixed_duration_steps(dates, subday_ns, freq_label)
    if days and subday_ns:
        wall = _strict_wall_dates(dates, freq_label)
        return _fixed_duration_steps(wall, days * 86400 * 10**9 + subday_ns, freq_label)
    raise ValueError("Distinct timestamps must have a positive indexing interval.")


def _add_offset_once(value, offset):
    try:
        candidate = value + offset
    except (OverflowError, TypeError, ValueError):
        return None
    return None if pd.isna(candidate) else candidate


# Allow long sparse calendar histories, but bound the extra work when opposing
# components cancel to a tiny step. Observed timestamps do not consume this budget.
_MAX_MISSING_OFFSET_STEPS = 10_000


def _sequential_offset_steps(dates, offset, freq_label, *, floor):
    """Monotonic single-pass stepping for offsets whose multiplication is not
    equivalent to repeated application."""
    axis = dates if _is_intraday_calendar_offset(offset) else _strict_wall_dates(dates, freq_label)
    base = _floor_wall_dates(axis) if floor else axis
    if floor and not base.is_unique:
        raise _frequency_alignment_error(freq_label)

    def advance(current):
        candidate = _add_offset_once(current, offset)
        if candidate is None:
            raise _frequency_alignment_error(freq_label)
        if candidate <= current:
            raise ValueError("Distinct timestamps must have a positive indexing interval.")
        return candidate

    # Even a singleton must reject a nonadvancing frequency.
    first = advance(base[0])
    if floor and not _same_time_of_day(axis):
        raise _frequency_alignment_error(freq_label)
    positions = [0]
    current = base[0]
    position = 0
    limit = len(base) - 1 + _MAX_MISSING_OFFSET_STEPS
    for target in base[1:]:
        while current < target:
            if position >= limit:
                raise ValueError(f"Frequency {freq_label!r} requires too many missing steps to validate sequentially.")
            current = advance(current) if position else first
            position += 1
        if current != target:
            raise _frequency_alignment_error(freq_label)
        positions.append(position)
    return positions


def _floor_wall_dates(dates: "pd.DatetimeIndex") -> "pd.DatetimeIndex":
    wall = _wall_datetime(dates)
    ticks_per_day = _ticks_per_day(wall)
    values = wall.asi8
    days = values // ticks_per_day
    if not np.any(values % ticks_per_day):
        return wall
    unit = _datetime_unit(wall)
    normalized = pd.DatetimeIndex(days.astype("datetime64[D]").astype(f"datetime64[{unit}]"))
    if not np.array_equal(normalized.asi8 // ticks_per_day, days):
        raise ValueError("Cannot normalize Timestamp without integer overflow")
    return normalized


def _add_offset_steps(anchor, offset, count):
    try:
        candidate = anchor + offset * count
    except (OverflowError, TypeError, ValueError):
        return None
    return None if pd.isna(candidate) else candidate


def _offset_step_position(anchor, target, offset, freq_label, lower_bound=0):
    if target == anchor:
        return 0
    if target < anchor:
        raise _frequency_alignment_error(freq_label)
    low, high = lower_bound, lower_bound + 1
    while True:
        candidate = _add_offset_steps(anchor, offset, high)
        if candidate is None or candidate >= target:
            break
        low = high
        high *= 2
        if high > 10**18:
            raise _frequency_alignment_error(freq_label)
    left, right = low + 1, high
    while left <= right:
        mid = (left + right) // 2
        candidate = _add_offset_steps(anchor, offset, mid)
        if candidate is None or candidate > target:
            right = mid - 1
        elif candidate < target:
            left = mid + 1
        else:
            return mid
    raise _frequency_alignment_error(freq_label)


def _calendar_offset_steps(dates, offset, freq_label):
    n = getattr(offset, "n", 1)
    if n is not None and n <= 0:
        raise ValueError("Distinct timestamps must have a positive indexing interval.")
    # Validate the actual anchor, without constructing a nanosecond range or
    # requiring an out-of-bounds successor for a singleton.
    try:
        aligned = offset.is_on_offset(dates[0])
    except (TypeError, ValueError, OverflowError) as exc:
        raise _frequency_alignment_error(freq_label) from exc
    if not aligned:
        raise _frequency_alignment_error(freq_label)
    intraday = _is_intraday_calendar_offset(offset)
    if offset.kwds.get("offset") or (intraday and offset.normalize):
        # Each step must apply the extra duration or business-hour normalization.
        return _sequential_offset_steps(dates, offset, freq_label, floor=False)
    if intraday or offset.normalize:
        base = dates
    else:
        wall = _wall_datetime(dates)
        if not _same_time_of_day(wall):
            raise _frequency_alignment_error(freq_label)
        base = _floor_wall_dates(wall)
    if not base.is_unique:
        raise _frequency_alignment_error(freq_label)
    anchor = base[0]
    positions = [0]
    previous = 0
    for target in base[1:]:
        try:
            on_offset = bool(offset.is_on_offset(target))
        except (TypeError, ValueError):
            on_offset = True
        if not on_offset:
            raise _frequency_alignment_error(freq_label)
        position = _offset_step_position(anchor, target, offset, freq_label, previous)
        positions.append(position)
        previous = position
    return positions


def _calendar_day_steps(dates):
    """Whole-day steps for observations close to distinct daily grid points."""
    wall = _wall_datetime(dates)
    if len(wall) < 2 or not wall.is_monotonic_increasing or not wall.is_unique:
        return None
    day_offsets = _daily_grid_coords(wall)
    if day_offsets is None:
        return None
    gaps = np.diff(day_offsets)
    if (gaps <= 0).any():
        return None
    step = _gcd_time_gaps(gaps)
    if step <= 0:
        raise ValueError("Distinct timestamps must have a positive indexing interval.")
    return (day_offsets - int(day_offsets[0])) // step


def _calendar_month_steps(dates):
    """Month steps (or multiples, e.g. quarters) for dates that are all month ends, or all the same
    day of the month, at one time of day; None for any other series."""
    wall = _wall_datetime(dates)
    if len(wall) < 2 or not _same_time_of_day(wall):
        return None
    days = (wall.asi8 // _ticks_per_day(wall)).astype("datetime64[D]")
    months = days.astype("datetime64[M]")
    month_start = months.astype("datetime64[D]")
    day_of_month = (days - month_start).astype("int64") + 1
    next_month = (months + np.timedelta64(1, "M")).astype("datetime64[D]")
    is_month_end = (next_month - days).astype("int64") == 1
    if not (np.all(is_month_end) or len(np.unique(day_of_month)) == 1):
        return None
    month_coords = months.astype("int64")
    if (np.diff(month_coords) <= 0).any():
        # two dates in one month, e.g. both DST fold hours of the same day, need distinct steps
        return None
    steps = month_coords - int(month_coords[0])
    return steps // int(np.gcd.reduce(np.diff(steps)))


def _gcd_time_gaps(gaps):
    if gaps.dtype != object:
        return int(np.gcd.reduce(gaps))
    step = 0
    for gap in gaps:
        step = math.gcd(step, int(gap))
        if step == 1:
            break
    return step


def _has_whole_day_steps(dates):
    if len(dates) < 2 or not dates.is_monotonic_increasing or not dates.is_unique:
        return False
    day = _ticks_per_day(dates)
    return bool(np.all(dates.asi8 % day == int(dates.asi8[0]) % day))


def _is_regular_grid(dates, freq):
    try:
        # one candidate per date: an endpoint-bounded range can be huge for a sub-second freq
        grid = pd.date_range(dates[0], periods=len(dates), freq=freq)
    except Exception:
        # e.g. an ambiguous or nonexistent local time on the generated grid (older pandas
        # raises pytz errors that are not ValueErrors)
        return False
    return grid.equals(dates)


class DataTransformer:
    """Transform input training data."""

    def fit_transform(
        self,
        X: Union[DataFrame, np.ndarray],
        y,
        task: Union[str, "Task"],
        *,
        transform_features=True,
        preserve_features=False,
    ):
        """Fit transformer and process the input training data according to the task type.

        Args:
            X: A numpy array or a pandas dataframe of training data.
            y: A numpy array or a pandas series of labels.
            task: An instance of type Task, or a str such as 'classification', 'regression'.
            transform_features: Fit feature statistics, or only normalize target labels and record input schema.
            preserve_features: Keep constant/identifier columns for fold-local AutoFE to select explicitly.

        Returns:
            X: Processed numpy array or pandas dataframe of training data.
            y: Processed numpy array or pandas series of labels.
        """
        if isinstance(task, str):
            from flaml.automl.task.factory import task_factory

            task = task_factory(task, X, y)

        self._skip_feature_transform = not transform_features
        self._preserve_features = preserve_features
        if preserve_features and isinstance(X, np.ndarray):
            X = pd.DataFrame(X).infer_objects()
        if preserve_features or not transform_features:
            self._original_columns = list(X.columns) if isinstance(X, DataFrame) else list(range(X.shape[1]))
            self._str_columns = self._original_columns
        self._column_mapping = (
            _make_column_name_mapping(X.columns) if preserve_features and isinstance(X, DataFrame) else {}
        )
        if self._column_mapping:
            X = X.rename(columns=self._column_mapping)

        if not transform_features:
            X = X.copy()
        elif task.is_nlp():
            # if the mode is NLP, check the type of input, each column must be either string or
            # ids (input ids, token type id, attention mask, etc.)
            str_columns = []
            for column in X.columns:
                if isinstance(X[column].iloc[0], str):
                    str_columns.append(column)
            if len(str_columns) > 0:
                X[str_columns] = X[str_columns].astype("string")
            self._str_columns = str_columns
        elif isinstance(X, DataFrame):
            # Calendar features have string names. Map integer labels before expanding dates so
            # the imputer and estimators never receive a mix of integer and string feature names.
            if (
                not task.is_ts_forecast()
                and X.columns.inferred_type == "integer"
                and is_datetime64_any_dtype is not None
                and any(is_datetime64_any_dtype(dtype) for dtype in X.dtypes)
            ):
                self._column_mapping = _make_column_name_mapping(X.columns)
                X = X.rename(columns=self._column_mapping)
            else:
                X = X.copy()
            n = X.shape[0]
            cat_columns, num_columns, datetime_columns = [], [], []
            drop = False
            if task.is_ts_forecast():
                X = X.rename(columns={X.columns[0]: TS_TIMESTAMP_COL})
                if task.is_ts_forecastpanel():
                    if "time_idx" not in X:
                        X = add_time_idx_col(X)
                ds_col = X.pop(TS_TIMESTAMP_COL)
                if isinstance(y, Series):
                    y = y.rename(TS_VALUE_COL)
            for column in X.columns:
                # sklearn\utils\validation.py needs int/float values
                if X[column].dtype.name in ("object", "category", "string", "str"):
                    if not preserve_features and (
                        X[column].nunique() == 1 or X[column].nunique(dropna=True) == n - X[column].isnull().sum()
                    ):
                        X = X.drop(columns=column)
                        drop = True
                    elif X[column].dtype.name == "category":
                        if preserve_features:
                            X[column] = X[column].cat.remove_unused_categories()
                        else:
                            current_categories = X[column].cat.categories
                            if "__NAN__" not in current_categories:
                                X[column] = X[column].cat.add_categories("__NAN__")
                            X[column] = X[column].fillna("__NAN__")
                        cat_columns.append(column)
                    else:
                        if not preserve_features:
                            X[column] = X[column].fillna("__NAN__")
                        cat_columns.append(column)
                elif not preserve_features and X[column].nunique(dropna=True) < 2:
                    X = X.drop(columns=column)
                    drop = True
                else:  # datetime or numeric
                    if is_datetime64_any_dtype is not None and is_datetime64_any_dtype(X[column]):
                        tmp_dt = X[column].dt
                        new_columns_dict = {
                            f"year_{column}": tmp_dt.year,
                            f"month_{column}": tmp_dt.month,
                            f"day_{column}": tmp_dt.day,
                            f"hour_{column}": tmp_dt.hour,
                            f"minute_{column}": tmp_dt.minute,
                            f"second_{column}": tmp_dt.second,
                            f"dayofweek_{column}": tmp_dt.day_of_week
                            if hasattr(tmp_dt, "day_of_week")
                            else tmp_dt.dayofweek,
                            f"dayofyear_{column}": tmp_dt.day_of_year
                            if hasattr(tmp_dt, "day_of_year")
                            else tmp_dt.dayofyear,
                            f"quarter_{column}": tmp_dt.quarter,
                        }
                        for key, value in new_columns_dict.items():
                            if key not in X.columns and value.nunique(dropna=False) >= 2:
                                X[key] = value
                                num_columns.append(key)
                        X[column] = X[column].map(lambda x: datetime.toordinal(x) if pd.notna(x) else np.nan)
                        datetime_columns.append(column)
                        del tmp_dt
                    X[column] = X[column].fillna(np.nan)
                    num_columns.append(column)
            X = X[cat_columns + num_columns]
            if task.is_ts_forecast():
                X.insert(0, TS_TIMESTAMP_COL, ds_col)
            if cat_columns:
                X[cat_columns] = X[cat_columns].astype("category")
                from sklearn.preprocessing import OrdinalEncoder

                categories = [X[column].cat.categories.to_numpy(dtype=object) for column in cat_columns]
                if preserve_features:
                    self._ordinal_encoder = None
                    self._cat_categories = dict(zip(cat_columns, categories))
                else:
                    self._ordinal_encoder = OrdinalEncoder(
                        categories=[np.arange(len(values)) for values in categories],
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                    )
                    self._ordinal_encoder.fit(np.column_stack([X[column].cat.codes for column in cat_columns]))
                    self._ordinal_encoder.categories_ = categories
            if num_columns:
                X_num = X[num_columns]
                try:
                    is_int_cols = np.issubdtype(X_num.columns.dtype, np.integer)
                except TypeError:
                    is_int_cols = False
                if is_int_cols and (drop or min(X_num.columns) != 0 or max(X_num.columns) != X_num.shape[1] - 1):
                    X_num.columns = range(X_num.shape[1])
                    drop = True
                else:
                    drop = False
                from sklearn.compose import ColumnTransformer
                from sklearn.impute import SimpleImputer

                imputer_kwargs = {"keep_empty_features": True} if preserve_features else {}
                self.transformer = ColumnTransformer(
                    [
                        (
                            "continuous",
                            SimpleImputer(missing_values=np.nan, strategy="median", **imputer_kwargs),
                            X_num.columns,
                        )
                    ]
                )
                X[num_columns] = self.transformer.fit_transform(X_num)
            self._cat_columns, self._num_columns, self._datetime_columns = (
                cat_columns,
                num_columns,
                datetime_columns,
            )
            self._drop = drop
        if y is None:
            self.label_transformer = None
        elif task.is_classification() or not pd.api.types.is_numeric_dtype(y) and not task.is_nlg():
            if not task.is_token_classification():
                from sklearn.preprocessing import LabelEncoder

                self.label_transformer = LabelEncoder()
            else:
                from flaml.automl.nlp.utils import LabelEncoderforTokenClassification

                self.label_transformer = LabelEncoderforTokenClassification()
            y = self.label_transformer.fit_transform(y)
        else:
            self.label_transformer = None
        self._task = task
        return X, y

    def __sklearn_is_fitted__(self):
        """sklearn 1.8 hook used by `check_is_fitted` (e.g. when this
        transformer is wrapped in a Pipeline). `_task` is the canonical
        attribute set by `fit_transform`."""
        return hasattr(self, "_task")

    def transform(self, X: Union[DataFrame, np.array]):
        """Process data using fit transformer.

        Args:
            X: A numpy array or a pandas dataframe of training data.

        Returns:
            X: Processed numpy array or pandas dataframe of training data.
        """
        X = X.copy()
        if getattr(self, "_skip_feature_transform", False):
            return X
        if getattr(self, "_preserve_features", False) and isinstance(X, np.ndarray):
            X = pd.DataFrame(X, columns=self._original_columns).infer_objects()
        if getattr(self, "_column_mapping", None) and isinstance(X, DataFrame):
            X = X.rename(columns=self._column_mapping)

        if self._task.is_nlp():
            # if the mode is NLP, check the type of input, each column must be either string or
            # ids (input ids, token type id, attention mask, etc.)
            if len(self._str_columns) > 0:
                X[self._str_columns] = X[self._str_columns].astype("string")
        elif isinstance(X, DataFrame) and not hasattr(self, "_cat_columns"):
            # The training data was not a DataFrame: the columns are matched by position.
            # pandas < 3.1 rejects na_value=np.nan for all-integer frames, even with nothing missing.
            X = X.to_numpy(na_value=np.nan) if X.isna().any(axis=None) else X.to_numpy()
        elif isinstance(X, DataFrame):
            cat_columns, num_columns, datetime_columns = (
                self._cat_columns,
                self._num_columns,
                self._datetime_columns,
            )
            if self._task.is_ts_forecast():
                X = X.rename(columns={X.columns[0]: TS_TIMESTAMP_COL})
                ds_col = X.pop(TS_TIMESTAMP_COL)
            for column in datetime_columns:
                tmp_dt = X[column].dt
                new_columns_dict = {
                    f"year_{column}": tmp_dt.year,
                    f"month_{column}": tmp_dt.month,
                    f"day_{column}": tmp_dt.day,
                    f"hour_{column}": tmp_dt.hour,
                    f"minute_{column}": tmp_dt.minute,
                    f"second_{column}": tmp_dt.second,
                    f"dayofweek_{column}": tmp_dt.day_of_week if hasattr(tmp_dt, "day_of_week") else tmp_dt.dayofweek,
                    f"dayofyear_{column}": tmp_dt.day_of_year if hasattr(tmp_dt, "day_of_year") else tmp_dt.dayofyear,
                    f"quarter_{column}": tmp_dt.quarter,
                }
                for new_col_name, new_col_value in new_columns_dict.items():
                    if new_col_name not in X.columns and new_col_name in num_columns:
                        X[new_col_name] = new_col_value
                X[column] = X[column].map(lambda x: datetime.toordinal(x) if pd.notna(x) else np.nan)
                del tmp_dt
            X = X[cat_columns + num_columns].copy()
            if self._task.is_ts_forecast():
                X.insert(0, TS_TIMESTAMP_COL, ds_col)
            for column in cat_columns:
                if getattr(self, "_preserve_features", False):
                    continue
                if X[column].dtype.name in ("object", "string", "str"):
                    X[column] = X[column].fillna("__NAN__")
                elif X[column].dtype.name == "category":
                    current_categories = X[column].cat.categories
                    if "__NAN__" not in current_categories:
                        X[column] = X[column].cat.add_categories("__NAN__")
                    X[column] = X[column].fillna("__NAN__")
            if cat_columns:
                X[cat_columns] = X[cat_columns].astype("category")
                # Pin codes to the categories seen at fit time so they do not
                # drift when the predict-time column has a different value
                # distribution than the fit-time column (see issue #1101).
                # Three-tier fallback for cross-version pickle compatibility:
                #   1. `_ordinal_encoder` (post-#1564)  — sklearn OrdinalEncoder is
                #      the source of truth for allowed categories;
                #   2. `_cat_categories` (post-#1561)   — ad-hoc dict from the
                #      defensive patch that landed before this refactor;
                #   3. neither (pre-#1561 pickle)       — fall through to
                #      whatever `astype("category")` inferred above.
                encoder = getattr(self, "_ordinal_encoder", None)
                saved_cats_map = getattr(self, "_cat_categories", None)
                if getattr(self, "_preserve_features", False) and saved_cats_map:
                    for column in cat_columns:
                        X[column] = pd.Categorical(X[column], categories=saved_cats_map[column])
                elif encoder is not None:
                    for col_idx, column in enumerate(cat_columns):
                        known_cats = list(encoder.categories_[col_idx])
                        # Include "__NAN__" as the sentinel slot even if the
                        # fit-time data did not contain missing values.
                        pinned_cats = list(known_cats)
                        if "__NAN__" not in pinned_cats:
                            pinned_cats.append("__NAN__")
                        current = X[column].astype(object)
                        unseen_mask = ~current.isin(pinned_cats) & current.notna()
                        if unseen_mask.any():
                            samples = sorted({str(v) for v in current[unseen_mask].unique()})[:5]
                            warnings.warn(
                                f"Column '{column}' contains values unseen at fit time "
                                f"(e.g. {samples}); these rows will be encoded as '__NAN__' "
                                "and predictions may be unreliable.",
                                UserWarning,
                                stacklevel=2,
                            )
                            current = current.where(~unseen_mask, "__NAN__")
                        X[column] = pd.Categorical(current, categories=pinned_cats)
                elif saved_cats_map:
                    for column in cat_columns:
                        saved_cats = saved_cats_map.get(column)
                        if saved_cats is None:
                            continue
                        current = X[column].astype(object)
                        unseen_mask = ~current.isin(saved_cats) & current.notna()
                        if unseen_mask.any():
                            samples = sorted({str(v) for v in current[unseen_mask].unique()})[:5]
                            warnings.warn(
                                f"Column '{column}' contains values unseen at fit time "
                                f"(e.g. {samples}); these rows will be encoded as '__NAN__' "
                                "and predictions may be unreliable.",
                                UserWarning,
                                stacklevel=2,
                            )
                            current = current.where(~unseen_mask, "__NAN__")
                        X[column] = pd.Categorical(current, categories=saved_cats)
            if num_columns:
                X_num = X[num_columns].fillna(np.nan)
                if self._drop:
                    X_num.columns = range(X_num.shape[1])
                X[num_columns] = self.transformer.transform(X_num)
        return X


def group_counts(groups):
    _, i, c = np.unique(groups, return_counts=True, return_index=True)
    return c[np.argsort(i)]


def get_random_dataframe(n_rows: int = 200, ratio_none: float = 0.1, seed: int = 42) -> DataFrame:
    """Generate a random pandas DataFrame with various data types for testing.
    This function creates a DataFrame with multiple column types including:
    - Timestamps
    - Integers
    - Floats
    - Categorical values
    - Booleans
    - Lists (tags)
    - Decimal strings
    - UUIDs
    - Binary data (as hex strings)
    - JSON blobs
    - Nullable text fields
    Parameters
    ----------
    n_rows : int, default=200
        Number of rows in the generated DataFrame
    ratio_none : float, default=0.1
        Probability of generating None values in applicable columns
    seed : int, default=42
        Random seed for reproducibility
    Returns
    -------
    pd.DataFrame
        A DataFrame with 14 columns of various data types
    Examples
    --------
    >>> df = get_random_dataframe(100, 0.05, 123)
    >>> df.shape
    (100, 14)
    >>> df.dtypes
    timestamp       datetime64[ns]
    id                       int64
    score                  float64
    status                  object
    flag                    object
    count                   object
    value                   object
    tags                    object
    rating                  object
    uuid                    object
    binary                  object
    json_blob               object
    category              category
    nullable_text           object
    dtype: object
    """

    np.random.seed(seed)
    random.seed(seed)

    def random_tags():
        tags = ["AI", "ML", "data", "robotics", "vision"]
        return random.sample(tags, k=random.randint(1, 3)) if random.random() > ratio_none else None

    def random_decimal():
        return (
            str(Decimal(random.uniform(1, 5)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
            if random.random() > ratio_none
            else None
        )

    def random_json_blob():
        blob = {"a": random.randint(1, 10), "b": random.random()}
        return json.dumps(blob) if random.random() > ratio_none else None

    def random_binary():
        return bytes(random.randint(0, 255) for _ in range(4)).hex() if random.random() > ratio_none else None

    data = {
        "timestamp": [
            datetime(2020, 1, 1) + timedelta(days=np.random.randint(0, 1000)) if np.random.rand() > ratio_none else None
            for _ in range(n_rows)
        ],
        "id": range(1, n_rows + 1),
        "score": np.random.uniform(0, 100, n_rows),
        "status": np.random.choice(
            ["active", "inactive", "pending", None],
            size=n_rows,
            p=[(1 - ratio_none) / 3, (1 - ratio_none) / 3, (1 - ratio_none) / 3, ratio_none],
        ),
        "flag": np.random.choice(
            [True, False, None], size=n_rows, p=[(1 - ratio_none) / 2, (1 - ratio_none) / 2, ratio_none]
        ),
        "count": [np.random.randint(0, 100) if np.random.rand() > ratio_none else None for _ in range(n_rows)],
        "value": [round(np.random.normal(50, 15), 2) if np.random.rand() > ratio_none else None for _ in range(n_rows)],
        "tags": [random_tags() for _ in range(n_rows)],
        "rating": [random_decimal() for _ in range(n_rows)],
        "uuid": [str(uuid.uuid4()) if np.random.rand() > ratio_none else None for _ in range(n_rows)],
        "binary": [random_binary() for _ in range(n_rows)],
        "json_blob": [random_json_blob() for _ in range(n_rows)],
        "category": pd.Categorical(
            np.random.choice(
                ["A", "B", "C", None],
                size=n_rows,
                p=[(1 - ratio_none) / 3, (1 - ratio_none) / 3, (1 - ratio_none) / 3, ratio_none],
            )
        ),
        "nullable_text": [random.choice(["Good", "Bad", "Average", None]) for _ in range(n_rows)],
    }

    return pd.DataFrame(data)


# Allowlist of Spark SQL types accepted by ``_spark_try_cast``. Strict
# matching prevents arbitrary tokens from being interpolated into the
# generated ``try_cast(... as <type>)`` expression by an upstream caller.
_SPARK_CAST_ALLOWED_TYPES = frozenset(
    {"int", "bigint", "long", "double", "float", "string", "boolean", "timestamp", "date"}
)

# Float64 mantissa is 52 bits, so integers in the range ``[-2**53, 2**53]``
# (53 bits including the implicit leading 1) are exactly representable.
# Values at or beyond ``2**53`` start losing the unit's place — e.g.,
# ``2**53 + 1`` rounds to ``2**53`` on conversion to ``float64``. Used by
# ``auto_convert_dtypes_pandas`` to gate precision-preserving Int64
# re-derivation in the ``pd.to_numeric`` fallback path.
_FLOAT64_SAFE_INT_CEILING = 2**53


def _spark_try_cast(col_name: str, sql_type: str):
    """Cast ``col_name`` to ``sql_type`` returning NULL for unparseable values.

    Wraps Spark SQL's ``try_cast`` (available since Spark 3.2) so the call does
    not raise ``NumberFormatException`` under ANSI mode, which is enabled by
    default in Spark 4.x. Embedded backticks in the column name are escaped by
    doubling so the generated expression remains valid. ``sql_type`` is
    checked against ``_SPARK_CAST_ALLOWED_TYPES`` so untrusted callers can't
    inject additional SQL tokens via the type string.
    """
    if sql_type not in _SPARK_CAST_ALLOWED_TYPES:
        raise ValueError(
            f"_spark_try_cast: unsupported sql_type {sql_type!r}; "
            f"expected one of {sorted(_SPARK_CAST_ALLOWED_TYPES)}"
        )
    escaped = col_name.replace("`", "``")
    return F.expr(f"try_cast(`{escaped}` as {sql_type})")


def _spark_column(col_name: str):
    return F.col(f"`{col_name.replace('`', '``')}`")


def _spark_decimal_key(column):
    """Normalize numeric text without first rounding it through a fixed-scale decimal."""
    text = F.regexp_replace(column.cast("string"), r"^\s+|\s+$", "")
    valid = text.rlike(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
    pattern = r"^[+-]?(\d*)(?:\.(\d*))?(?:[eE]([+-]?\d+))?$"
    whole = F.regexp_extract(text, pattern, 1)
    fraction = F.regexp_extract(text, pattern, 2)
    exponent_text = F.regexp_extract(text, pattern, 3)
    exponent = F.when(exponent_text == "", F.lit(0)).when(F.length(exponent_text) <= 9, exponent_text.cast("int"))
    digits = F.regexp_replace(F.concat(whole, fraction), r"^0+", "")
    significant = F.regexp_replace(digits, r"0+$", "")
    zero = significant == ""
    power = exponent - F.length(fraction) + F.length(digits) - F.length(significant)
    return F.when(
        valid & exponent.isNotNull(),
        F.struct(
            F.when(zero, F.lit(False)).otherwise(text.startswith("-")).alias("negative"),
            F.when(zero, F.lit("0")).otherwise(significant).alias("digits"),
            F.when(zero, F.lit(0)).otherwise(power).alias("exponent"),
        ),
    )


def _spark_integral_value(col_name: str):
    escaped = col_name.replace("`", "``")
    decimal_sql = f"try_cast(`{escaped}` as decimal(38,18))"
    rounded = F.expr(f"try_cast(round({decimal_sql}) as bigint)")
    whole = _spark_decimal_key(_spark_column(col_name))["exponent"] >= 0
    return F.when(whole, F.coalesce(_spark_try_cast(col_name, "bigint"), rounded))


def _spark_numeric_precision_loss(col_name: str):
    escaped = col_name.replace("`", "``")
    numeric = _spark_try_cast(col_name, "double")
    exact = F.expr(f"try_cast(`{escaped}` as decimal(38,18))")
    roundtrip = F.expr(f"try_cast(try_cast(`{escaped}` as double) as decimal(38,18))")
    literal = F.regexp_replace(_spark_column(col_name), r"^\s+|\s+$", "").rlike(
        r"^[+-]?(?:(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
        r"|0[xX](?:[0-9a-fA-F]+(?:\.[0-9a-fA-F]*)?|\.[0-9a-fA-F]+)[pP][+-]?\d+)[dDfF]?$"
    )
    finite = numeric.isNotNull() & ~F.isnan(numeric) & ~numeric.isin(float("inf"), float("-inf"))
    return (finite & _spark_decimal_key(_spark_column(col_name)).isNull()) | (
        literal
        & (
            ~finite
            | ~_spark_decimal_key(_spark_column(col_name)).eqNullSafe(_spark_decimal_key(numeric))
            | ((numeric % 1 == 0) & (exact % 1 != 0))
            | (
                (F.abs(numeric) >= _FLOAT64_SAFE_INT_CEILING)
                & (exact.isNull() | roundtrip.isNull() | (exact != roundtrip))
            )
        )
    )


def _validate_na_values_list(na_values, *, arg_name: str = "na_values"):
    """Validate ``na_values`` and return it materialized as a ``list[str]``.

    Both ``auto_convert_dtypes_pandas`` and ``auto_convert_dtypes_spark``
    document ``na_values`` as a list of strings and later call
    ``str.lower`` / ``re.escape`` on each element. Three classes of bad
    input are caught here so failures happen at the public entry point
    instead of deep inside the per-column loop:

    1. ``str`` / ``bytes`` for ``na_values`` itself — iterating would
       silently treat it as a sequence of single characters (e.g.,
       ``na_values="NA"`` would behave like ``["N", "A"]``).
    2. Non-``str`` elements (``None``, numbers, ``bytes``, …) — would
       otherwise raise an opaque ``AttributeError`` from ``v.lower()``
       or ``TypeError`` from ``re.escape(v)``.
    3. One-shot iterables (generators / iterators) — would be consumed
       by the per-element check below and then behave as empty when
       the caller iterates them again to build the lowered list /
       regex. Materializing to ``list`` once here avoids that pitfall.

    The error message names the offending index and type so callers
    can immediately see the problem. Returns the materialized list so
    callers can re-bind the local name and use it safely downstream.
    """
    if isinstance(na_values, (str, bytes)):
        raise TypeError(
            f"{arg_name} must be a non-string iterable of str (e.g., list/tuple), "
            f"got {type(na_values).__name__}: {na_values!r}"
        )
    try:
        materialized = list(na_values)
    except TypeError as exc:
        raise TypeError(
            f"{arg_name} must be a non-string iterable of str (e.g., list/tuple), "
            f"got non-iterable {type(na_values).__name__}: {na_values!r}"
        ) from exc
    for i, v in enumerate(materialized):
        if not isinstance(v, str):
            raise TypeError(f"{arg_name}[{i}] must be a str, got {type(v).__name__}: {v!r}")
    return materialized


def _validate_skip_columns(skip_columns, *, arg_name: str = "skip_columns", require_str: bool = False):
    """Validate ``skip_columns`` and return it materialized as a ``list`` (or ``None``).

    ``set(skip_columns)`` would silently expand a bare ``str``/``bytes``
    into its characters (``set("abc") == {"a","b","c"}``), causing
    unrelated single-character columns to be skipped. Reject those
    upfront and materialize generators / iterators to ``list`` so callers
    can iterate them more than once without surprises (e.g., consuming
    a generator during validation and then having ``set(skip_columns)``
    see an empty iterable).

    By default, allow any *hashable* column labels — pandas DataFrames
    legitimately have non-string column labels (``int``, ``tuple``, …),
    and ``set()``-based membership only needs hashability. When
    ``require_str=True`` (Spark callers, where column names are always
    strings), enforce ``str`` elements as well. ``None`` is allowed and
    means "skip no columns"; ``None`` is returned unchanged so callers
    can keep their existing ``set(skip_columns) if skip_columns else
    set()`` pattern.
    """
    if skip_columns is None:
        return None
    if isinstance(skip_columns, (str, bytes)):
        raise TypeError(
            f"{arg_name} must be None or a non-string iterable of column labels, "
            f"got {type(skip_columns).__name__}: {skip_columns!r}"
        )
    try:
        materialized = list(skip_columns)
    except TypeError as exc:
        raise TypeError(
            f"{arg_name} must be None or a non-string iterable of column labels, "
            f"got non-iterable {type(skip_columns).__name__}: {skip_columns!r}"
        ) from exc
    for i, v in enumerate(materialized):
        if require_str:
            if not isinstance(v, str):
                raise TypeError(f"{arg_name}[{i}] must be a str, got {type(v).__name__}: {v!r}")
        else:
            try:
                hash(v)
            except TypeError as exc:
                raise TypeError(f"{arg_name}[{i}] must be hashable, got {type(v).__name__}: {v!r}") from exc
    return materialized


def auto_convert_dtypes_spark(
    df: psDataFrame,
    na_values: list = None,
    category_threshold: float = 0.3,
    convert_threshold: float = 0.6,
    sample_ratio: float = 0.1,
    skip_columns: list = None,
) -> tuple[psDataFrame, dict]:
    """Automatically convert data types in a PySpark DataFrame using heuristics.

    This function analyzes a sample of the DataFrame to infer appropriate data types
    and applies the conversions. It handles timestamps, numeric values, and
    categorical (low-cardinality) string fields. Already-typed boolean columns are
    coerced to ``int`` (Spark ``bool``→``int``) so downstream pipelines that expect
    numeric features keep working; boolean *detection* from string values
    (``"true"``/``"false"``/``"yes"``/``"no"``/``"0"``/``"1"``) is **not**
    performed — such columns are inferred as ``"category"`` (low cardinality) or
    ``"int"`` (``"0"``/``"1"`` strings cast through ``try_cast(... as int)``)
    depending on the values present.

    Args:
        df: A PySpark DataFrame to convert.
        na_values: List of strings to be considered as NA/NaN. Defaults to
            ['NA', 'na', 'NULL', 'null', ''].
        category_threshold: Maximum ratio of unique values to total values
            to consider a column categorical. Defaults to 0.3.
        convert_threshold: Minimum ratio of successfully converted values required
            to apply a type conversion. Defaults to 0.6.
        sample_ratio: Fraction of data to sample for type inference. Defaults to 0.1.
        skip_columns: Optional iterable of column names to leave untouched.
            Listed columns are not analyzed, not NA-normalized, and keep their
            original Spark dtype. They still appear in the returned schema
            dict with their existing dtype. Defaults to None (no skipping).

    Returns:
        tuple: (The DataFrame with converted types, A dictionary mapping column names to
                their inferred types as strings)

    Note:
        - 'category' in the schema dict is conceptual as PySpark doesn't have a true
            category type like pandas
        - The function uses sampling for efficiency with large datasets
        - Numeric and timestamp candidates must also meet convert_threshold on the
            full non-null column. An accepted conversion can coerce nonmatching
            values to null; use skip_columns to preserve a column unchanged.
    """
    if not (0 < sample_ratio <= 1):
        # Match the pandas-path validation so misuses are caught
        # consistently across both code paths. ``0`` or negative
        # values would silently bottom out on the 100-row floor in
        # the sampling math below, and values greater than 1 would
        # silently become a full sample — surprising callers either
        # way. Validate BEFORE ``df.count()`` so an invalid call
        # doesn't trigger a Spark job (full-input scan) only to
        # immediately fail.
        raise ValueError(f"sample_ratio must be in (0, 1], got {sample_ratio!r}")
    n_rows = df.count()
    if na_values is None:
        na_values = ["NA", "na", "NULL", "null", ""]
    na_values = _validate_na_values_list(na_values)
    skip_columns = _validate_skip_columns(skip_columns, require_str=True)
    skip_set = set(skip_columns) if skip_columns else set()
    # Precompute the lowered NA values once; reused for every string column
    # below so we don't rebuild the list per column inside the Spark loop.
    na_values_lowered = [v.lower() for v in na_values]

    # Empty DataFrame: there's no data to sample, infer from, or normalize;
    # still apply the same dtype rules (notably boolean → int) so the
    # returned schema/dtypes are consistent with the non-empty path. Reaching
    # the main loop below would compute ``100 / n_rows`` and divide by zero.
    if n_rows == 0:
        original_dtypes = dict(df.dtypes)
        schema = {}
        for colname in df.columns:
            if colname in skip_set:
                schema[colname] = original_dtypes[colname]
            else:
                schema[colname] = "int" if original_dtypes[colname] == "boolean" else original_dtypes[colname]
        for colname, inferred_type in schema.items():
            if colname in skip_set:
                continue
            if inferred_type == "int":
                df = df.withColumn(colname, _spark_try_cast(colname, "int"))
        return df, schema

    # Normalize NA-like values (skip columns in ``skip_set``)
    for colname, coltype in df.dtypes:
        if coltype == "string" and colname not in skip_set:
            df = df.withColumn(
                colname,
                F.when(F.trim(F.lower(_spark_column(colname))).isin(na_values_lowered), None).otherwise(
                    _spark_column(colname)
                ),
            )

    schema = {}
    original_dtypes = dict(df.dtypes)
    # ``sample_ratio_to_use`` depends only on ``n_rows`` and ``sample_ratio``
    # (constant across all columns), so compute it once outside the loop
    # rather than re-deriving it per column. ``n_rows`` is guaranteed > 0
    # here because the empty-DataFrame early-return short-circuited above.
    sample_ratio_to_use = min(1.0, sample_ratio if n_rows * sample_ratio > 100 else 100 / n_rows)
    for colname in df.columns:
        # Honor skip_columns: record the existing dtype and move on.
        if colname in skip_set:
            schema[colname] = original_dtypes[colname]
            continue

        # Sample once at an appropriate ratio (constant across columns).
        col_sample = (
            df.select(_spark_column(colname))
            .sample(withReplacement=False, fraction=sample_ratio_to_use, seed=0)
            .filter(_spark_column(colname).isNotNull())
        )

        inferred_type = "string"  # Default

        if col_sample.dtypes[0][1] != "string":
            existing = col_sample.dtypes[0][1]
            # Cast already-boolean columns to int (1/0/null). FLAML's
            # downstream estimators treat booleans as numeric features
            # anyway, and a bool dtype trips sklearn's early-conversion
            # path when mixed with string categoricals in a single
            # ColumnTransformer.
            if existing == "boolean":
                schema[colname] = "int"
            else:
                schema[colname] = existing
            continue

        # Consolidate ALL per-column metrics into a single ``.agg(...)``
        # so the entire inference for this column requires exactly one
        # Spark action (one job) instead of the historical 2-3 actions
        # Integer inference uses the original literal, not a rounded double.
        # Invalid casts remain null under ANSI mode; NaN/Infinity are not whole values.
        double_col = _spark_try_cast(colname, "double")
        is_finite_num = double_col.isNotNull() & ~F.isnan(double_col) & ~double_col.isin(float("inf"), float("-inf"))
        integral_value = _spark_integral_value(colname)
        ts_parsed = _spark_try_cast(colname, "timestamp")
        metrics = col_sample.agg(
            F.count("*").alias("sample_count"),
            F.sum(F.when(is_finite_num, 1).otherwise(0)).alias("numeric_count"),
            F.sum(
                F.when(is_finite_num & (_spark_decimal_key(_spark_column(colname))["exponent"] >= 0), 1).otherwise(0)
            ).alias("whole_count"),
            F.sum(F.when(integral_value.between(-(2**31), 2**31 - 1), 1).otherwise(0)).alias("int32_count"),
            F.sum(F.when(integral_value.isNotNull(), 1).otherwise(0)).alias("int64_count"),
            F.sum(F.when(ts_parsed.isNotNull(), 1).otherwise(0)).alias("ts_count"),
            F.countDistinct(_spark_column(colname)).alias("distinct_count"),
        ).collect()[0]
        sample_count = metrics["sample_count"]
        numeric_count = metrics["numeric_count"] or 0
        whole_count = metrics["whole_count"] or 0
        int32_count = metrics["int32_count"] or 0
        int64_count = metrics["int64_count"] or 0
        ts_count = metrics["ts_count"] or 0
        distinct_count = metrics["distinct_count"] or 0

        if sample_count == 0:
            schema[colname] = "string"
            continue

        if numeric_count >= sample_count * convert_threshold:
            all_whole = whole_count == numeric_count
            if not all_whole:
                inferred_type = "double"
            elif int32_count == numeric_count:
                inferred_type = "int"
            elif int64_count == numeric_count:
                inferred_type = "bigint"
            else:
                logger.warning(
                    "Column %r cannot be represented as signed 64-bit integers; preserving strings.", colname
                )

        # Check if timestamp BEFORE the low-cardinality check: a column of
        # string timestamps with limited diversity (e.g., daily timestamps
        # over a short window, or repeated event timestamps) would otherwise
        # be classified as ``category`` and never converted to ``timestamp``,
        # losing all temporal semantics for downstream feature engineering /
        # forecasting. The numeric check above stays first because a column
        # that parses as numeric AND as timestamp (rare, e.g., Unix epoch
        # seconds as digit-only strings) is almost always meant as numeric;
        # the timestamp check is what users actually want for strings like
        # ``"2024-01-15"``.
        elif ts_count >= sample_count * convert_threshold:
            inferred_type = "timestamp"

        # Check low-cardinality (category-like)
        elif sample_count > 0 and distinct_count / sample_count <= category_threshold:
            inferred_type = "category"  # Will just be string, but marked as such

        schema[colname] = inferred_type

    conversion_columns = [
        name
        for name, dtype in schema.items()
        if name not in skip_set
        and original_dtypes[name] == "string"
        and dtype in {"int", "bigint", "double", "timestamp"}
    ]
    if conversion_columns:
        # Revalidate candidate types together; a biased sample must not choose
        # a cast whose full-column support is below the requested threshold.
        checks = []
        for index, name in enumerate(conversion_columns):
            value = _spark_integral_value(name)
            numeric = _spark_try_cast(name, "double")
            finite = numeric.isNotNull() & ~F.isnan(numeric) & ~numeric.isin(float("inf"), float("-inf"))
            supported = _spark_try_cast(name, "timestamp").isNotNull() if schema[name] == "timestamp" else finite
            checks.extend(
                [
                    F.count(_spark_column(name)).alias(f"total_{index}"),
                    F.sum(F.when(supported, 1).otherwise(0)).alias(f"supported_{index}"),
                ]
            )
            if schema[name] in {"int", "bigint"}:
                precision_loss = _spark_numeric_precision_loss(name)
                fractional = F.coalesce(_spark_decimal_key(_spark_column(name))["exponent"] < 0, F.lit(False))
                checks.extend(
                    [
                        F.max(
                            F.when(value.isNotNull() & ~value.between(-(2**31), 2**31 - 1), 1).otherwise(0)
                        ).alias(f"wide_{index}"),
                        F.sum(
                            F.when(
                                (finite & value.isNull() & ~fractional) | (~finite & precision_loss),
                                1,
                            ).otherwise(0)
                        ).alias(f"invalid_{index}"),
                        F.max(F.when(finite & fractional & value.isNull(), 1).otherwise(0)).alias(
                            f"fractional_{index}"
                        ),
                        F.max(F.when(precision_loss, 1).otherwise(0)).alias(f"lossy_{index}"),
                    ]
                )
            elif schema[name] == "double":
                checks.append(
                    F.max(F.when(_spark_numeric_precision_loss(name), 1).otherwise(0)).alias(f"lossy_{index}")
                )
        validation = df.agg(*checks).collect()[0]
        for index, name in enumerate(conversion_columns):
            total = validation[f"total_{index}"]
            supported = validation[f"supported_{index}"] or 0
            if total == 0 or supported < total * convert_threshold:
                logger.warning(
                    "Column %r does not meet the full-column %s conversion threshold; preserving strings.",
                    name,
                    schema[name],
                )
                schema[name] = "string"
            elif schema[name] in {"int", "bigint"}:
                if validation[f"invalid_{index}"]:
                    raise ValueError(
                        f"Column {name!r} has finite numeric values incompatible with its inferred integer type. "
                        "Use skip_columns to preserve the original values."
                    )
                if validation[f"fractional_{index}"]:
                    schema[name] = "string" if validation[f"lossy_{index}"] else "double"
                    if schema[name] == "string":
                        logger.warning("Column %r cannot be widened losslessly to double; preserving strings.", name)
                elif validation[f"wide_{index}"]:
                    schema[name] = "bigint"
            elif schema[name] == "double" and validation[f"lossy_{index}"]:
                logger.warning("Column %r cannot be converted losslessly to double; preserving strings.", name)
                schema[name] = "string"

    # Apply inferred schema
    for colname, inferred_type in schema.items():
        if colname in skip_set:
            continue
        # Use ``try_cast`` for numeric conversions so any rows that survived
        # the sampling-based inference but are not actually castable become
        # NULL rather than raising under Spark ANSI mode.
        if inferred_type == "int" and original_dtypes[colname] == "boolean":
            df = df.withColumn(colname, _spark_column(colname).cast("int"))
        elif inferred_type in {"int", "bigint"} and original_dtypes[colname] == "string":
            df = df.withColumn(colname, _spark_integral_value(colname).cast(inferred_type))
        elif inferred_type == "double":
            df = df.withColumn(colname, _spark_try_cast(colname, "double"))
        elif inferred_type == "timestamp":
            df = df.withColumn(colname, _spark_try_cast(colname, "timestamp"))
        elif inferred_type == "category":
            df = df.withColumn(colname, _spark_column(colname).cast(T.StringType()))  # Marked conceptually

        # otherwise keep as string (or original type)

    return df, schema


# Regex used by ``auto_convert_dtypes_pandas`` to decide whether a string value
# plausibly represents a timedelta before delegating to ``pd.to_timedelta``.
# ``pd.to_timedelta`` is overly permissive: it interprets bare integers as
# nanoseconds and silently extracts a leading signed number from strings such
# as "31-40" or "60+", which would otherwise mis-classify categorical labels
# as timedeltas. The pattern is matched with ``str.fullmatch`` so the entire
# string must match — substrings like ``"v1:2"`` or ``"foo1:2bar"`` cannot
# accidentally satisfy it. A value is accepted only if it matches one of:
#   * an ISO 8601 duration like ``P1DT2H`` / ``PT30S`` (must contain at least
#     one valid ``<number><Y|M|W|D|H|S>`` token, so ``"P31-40"`` is rejected),
#   * one or more ``<number><unit>`` segments — possibly compact like
#     ``"2h30m"`` or ``"1d2h"``, possibly followed by a ``HH:MM:SS`` clock,
#   * a bare ``HH:MM:SS[.fff]`` clock segment.
# Recognized units: ``days``, ``weeks``, ``hours``, ``hrs``, ``minutes``,
# ``mins``, ``min``, ``seconds``, ``secs``, ``sec``, ``milliseconds``,
# ``microseconds``, ``nanoseconds``, ``ms``, ``us``, ``µs``, ``ns``, or
# single-letter ``d``/``h``/``m``/``s``/``w``.
_TIMEDELTA_UNIT = (
    r"days?|weeks?|hours?|hrs?|minutes?|mins?|min|seconds?|secs?|sec"
    r"|milliseconds?|microseconds?|nanoseconds?"
    r"|ms|us|µs|ns"
    r"|[dhmsw]"
)
_TIMEDELTA_LIKE_PATTERN = re.compile(
    r"\s*[+-]?(?:"
    # ISO 8601 duration. Requires a date part with valid letters [WD] and/or
    # a time part introduced by ``T`` with valid letters [HMS]. We exclude
    # years (``Y``) and the date-part ``M`` (months) here because
    # ``pd.to_timedelta`` does not support them as unambiguous timedeltas —
    # accepting them would inflate the timedelta-like count during
    # thresholding and then fail (or become NaT) during the actual
    # ``pd.to_timedelta`` conversion. The time-part ``M`` (minutes) is still
    # accepted because it appears AFTER the ``T`` separator. Strings like
    # ``"P31-40"`` are still rejected because ``-`` is not a valid ISO
    # unit letter.
    r"P(?:(?:\d+(?:\.\d+)?[WD])+(?:T(?:\d+(?:\.\d+)?[HMS])+)?" r"|T(?:\d+(?:\.\d+)?[HMS])+)" r"|"
    # One or more ``<number><unit>`` segments, optionally followed by a clock
    # segment. Whitespace and a single comma between segments are tolerated.
    # The clock allows 1- or 2-digit minutes/seconds (``"1:2:3"``, ``"0:0:5"``)
    # to mirror what ``pd.to_timedelta`` actually parses.
    rf"(?:\d+(?:\.\d+)?\s*(?:{_TIMEDELTA_UNIT})\s*,?\s*)+" r"(?:\d{1,4}:\d{1,2}:\d{1,2}(?:\.\d+)?)?" r"|"
    # Bare ``HH:MM:SS[.fff]`` clock (pandas requires the seconds segment).
    r"\d{1,4}:\d{1,2}:\d{1,2}(?:\.\d+)?" r")\s*",
    re.IGNORECASE,
)

# Cheap "does this string smell like a date?" pre-check used before handing a
# column to ``pd.to_datetime``. A genuine date or datetime string almost
# always contains AT LEAST one of:
#   * a 4-digit run (a year, e.g. "2024" in "2024-01-15" or "01/15/2024"),
#   * a colon (a time component, e.g. "14:30:00"), or
#   * a 3+ letter alphabetic run (a month or weekday name, e.g. "Jan", "Sun"), or
#   * a complete three-component numeric date with a two-digit year.
# Strings like ``"1-2"``, ``"31-40"``, ``"60+"``, ``"S+"`` and other range or
# bucket labels match NONE of these and historically tripped permissive
# ``pd.to_datetime`` parsing on some platforms (e.g. Windows + pandas 3.x
# parses ``"5-6"`` as ``0005-06-01``), causing categorical columns to be
# silently coerced to ``datetime64``. The guard is intentionally
# conservative: we only skip the datetime branch when EVERY non-null value
# fails the smell test, so any column with even one date-shaped entry still
# gets a chance to be classified as a timestamp.
_DATETIME_LIKE_HINT = re.compile(r"\d{4}|:|[A-Za-z]{3,}|^\s*\d{1,2}[./-]\d{1,2}[./-]\d{2}\s*$")


def _numeric_conversion_loses_precision(source, parsed):
    if isinstance(source, str):
        try:
            exact = Decimal(source.strip())
        except InvalidOperation:
            return False
    elif isinstance(source, Decimal):
        exact = source
    elif isinstance(source, (int, np.integer)):
        exact = Decimal(int(source))
    else:
        return False
    if not exact.is_finite():
        return False
    try:
        value = float(parsed)
    except (TypeError, ValueError, OverflowError):
        return True
    return not math.isfinite(value) or (
        Decimal(str(value)) != exact
        or value.is_integer()
        and exact != exact.to_integral_value()
        or exact.copy_abs() >= _FLOAT64_SAFE_INT_CEILING
        and Decimal.from_float(value) != exact
    )


_DATETIME_CHUNK = 8192


def _datetime_parse_cannot_reach(values, required):
    if len(values) <= 2 * _DATETIME_CHUNK or not (
        pd.api.types.is_object_dtype(values.dtype) or pd.api.types.is_string_dtype(values.dtype)
    ):
        return False
    try:
        from pandas.core.tools.datetimes import _guess_datetime_format_for_array

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fmt = _guess_datetime_format_for_array(np.asarray(values, dtype=object)) or "mixed"
        notnull = values.notna().to_numpy()
        remaining = int(notnull.sum())
        parsed = 0
        for start in range(0, len(values), _DATETIME_CHUNK):
            chunk = slice(start, start + _DATETIME_CHUNK)
            parsed += int(pd.to_datetime(values.iloc[chunk], format=fmt, errors="coerce").notna().sum())
            remaining -= int(notnull[chunk].sum())
            if parsed + remaining < required:
                for w in caught:
                    warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
                return True
            if parsed >= required:
                return False
    except Exception:
        pass
    return False


def _has_datetime_hint(values):
    values = values.dropna()
    strings = values[values.map(lambda value: isinstance(value, str))]
    return len(strings) != len(values) or strings.empty or strings.str.contains(_DATETIME_LIKE_HINT, regex=True).any()


def auto_convert_dtypes_pandas(
    df: DataFrame,
    na_values: list = None,
    category_threshold: float = 0.3,
    convert_threshold: float = 0.6,
    sample_ratio: float = 0.1,
    skip_columns: list = None,
) -> tuple[DataFrame, dict]:
    """Automatically convert data types in a pandas DataFrame using heuristics.

    This function analyzes the DataFrame to infer appropriate data types
    and applies the conversions. It handles timestamps, timedeltas, numeric values,
    and categorical fields.

    Integer and numeric decisions always inspect the full column to preserve
    values. Sampling supplies cheap datetime hints only; timedelta, datetime,
    and categorical decisions are validated on the full column without
    repeating expensive parsing on a sample.

    Args:
        df: A pandas DataFrame to convert.
        na_values: List of strings to be considered as NA/NaN. Defaults to
            ['NA', 'na', 'NULL', 'null', ''].
        category_threshold: Maximum ratio of unique values to total values
            to consider a column categorical. Defaults to 0.3.
        convert_threshold: Minimum ratio of successfully converted values required
            to apply a type conversion. Defaults to 0.6.
        sample_ratio: Fraction of rows used by the initial datetime, timedelta,
            and categorical heuristics. Integer/numeric decisions and final
            conversion checks always use the full column. Must be in ``(0, 1]``.
            Defaults to 0.1, matching ``auto_convert_dtypes_spark``. The effective
            ratio is ``min(1.0, sample_ratio if n_rows * sample_ratio > 100 else
            100 / n_rows)`` so small frames (``n_rows <= 100``) are always
            inferred in full and larger frames see at least 100 rows. Pass
            ``sample_ratio=1.0`` to force full-frame inference (the previous
            default behavior).
        skip_columns: Optional iterable of column names to leave untouched.
            Listed columns are not analyzed, not NA-normalized, and keep their
            original dtype and values in the returned DataFrame. They still
            appear in the returned schema dict with their existing dtype.
            Defaults to None (no skipping).

    Returns:
        tuple: (The DataFrame with converted types, A dictionary mapping column names to
                their inferred types as strings)
    """
    if not (0 < sample_ratio <= 1.0):
        raise ValueError(f"sample_ratio must be in (0, 1], got {sample_ratio!r}")

    if na_values is None:
        na_values = ["NA", "na", "NULL", "null", ""]
    na_values = _validate_na_values_list(na_values)
    skip_columns = _validate_skip_columns(skip_columns)
    skip_set = set(skip_columns) if skip_columns else set()
    has_blank = "" in na_values
    # Remove the empty string separately; whitespace-only strings should
    # only be treated as NA when the caller includes ``""`` in
    # ``na_values`` — matching the Spark path, which only normalizes
    # whitespace-only values to NULL when ``""`` is in ``na_values``.
    vals = [re.escape(v) for v in na_values if v != ""]
    # Build inner alternation group. Match case-insensitively so callers
    # supplying ``["NA"]`` also normalize lowercase ``"na"`` — consistent
    # with the Spark path which lowercases values for comparison.
    inner = "|".join(vals) if vals else ""
    if inner:
        if has_blank:
            # Whitespace-only OR any of the explicit NA tokens (possibly
            # padded by whitespace) match.
            pattern = re.compile(rf"^(?:\s*$|\s*(?:{inner})\s*)$", re.IGNORECASE)
        else:
            # Only the explicit NA tokens (with optional surrounding
            # whitespace) match; whitespace-only strings are kept as-is.
            pattern = re.compile(rf"^\s*(?:{inner})\s*$", re.IGNORECASE)
    elif has_blank:
        pattern = re.compile(r"^\s*$")
    else:
        # No NA tokens at all — use a pattern that never matches.
        pattern = re.compile(r"(?!)")

    # ``df.copy()`` (shallow-data-but-distinct-frame) is used here instead of
    # ``df.convert_dtypes()`` because EVERY column in the loop below
    # explicitly overwrites ``df_converted[col]`` along one of the
    # inference branches (Int64 fast path, numeric, timedelta, datetime,
    # category, string fallback, ``except`` fallback). The
    # ``convert_dtypes()`` call would do a full-frame nullable-dtype
    # rewrite up front, then every column is overwritten anyway — pure
    # wasted work (and memory) proportional to the input size, with no
    # observable behavior change. ``df.copy()`` preserves the
    # frame-level structure (column order, index) without the per-column
    # dtype-inference pass.
    df_converted = df.copy()
    schema = {}

    n_full = len(df)

    # Apply the same floor formula as ``auto_convert_dtypes_spark``: use at
    # least ~100 rows for inference when the frame is large enough, and never
    # exceed ``sample_ratio=1.0`` (i.e., always inferred in full for small
    # frames). Empty frames skip the formula to avoid division by zero. Use
    # ceil + clamping so the documented "at least 100 rows" floor is not
    # violated by floating-point rounding (e.g., 99.999... -> 99).
    if n_full > 0:
        sample_ratio_to_use = min(1.0, sample_ratio if n_full * sample_ratio > 100 else 100 / n_full)
        target_n = max(1, min(n_full, math.ceil(n_full * sample_ratio_to_use)))
    else:
        sample_ratio_to_use = 1.0
        target_n = 0
    candidate_columns = [
        name
        for name in df.columns
        if name not in skip_set and (df[name].dtype == object or isinstance(df[name].dtype, pd.StringDtype))
    ]
    if 0 < target_n < n_full and candidate_columns:
        inference_df = df[candidate_columns].sample(n=target_n, random_state=0)
    else:
        inference_df = df

    sampled = inference_df is not df

    for col in df.columns:
        # Honor skip_columns: preserve the original column verbatim.
        if col in skip_set:
            df_converted[col] = df[col]
            schema[col] = str(df[col].dtype)
            continue

        full_series = df[col]
        inf_series = inference_df[col] if sampled and col in inference_df else full_series

        # Replace NA-like values for any string-like dtype (``object`` *or*
        # pandas ``StringDtype``). Without this, ``StringDtype`` columns
        # would keep literal ``"NA"`` / ``"null"`` strings and skew the
        # downstream nunique / category-threshold checks.
        is_string_like = full_series.dtype == object or isinstance(full_series.dtype, pd.StringDtype)
        if is_string_like and not isinstance(full_series.dtype, pd.CategoricalDtype):
            if isinstance(full_series.dtype, pd.StringDtype):
                # ``StringDtype`` is guaranteed to contain ``str`` (or
                # NA) values, so ``.str.match`` is safe without an
                # ``isinstance(v, str)`` pre-filter. ``fillna(False)``
                # collapses any NA returned by ``str.match`` (for NA
                # cells) so the result is a plain bool mask.
                #
                # Use ``pd.NA`` (the canonical missing-value sentinel
                # for ``StringDtype``) rather than ``np.nan`` when
                # masking out NA-like tokens — assigning ``np.nan``
                # into a ``StringDtype`` Series coerces it to
                # ``object`` dtype, silently dropping the
                # ``StringDtype`` extension dtype that downstream
                # callers may rely on. ``pd.NA`` preserves
                # ``StringDtype`` through the ``.where`` call so the
                # column stays on the same extension dtype it
                # entered with.
                full_mask = full_series.str.match(pattern).fillna(False)
                full_cleaned = full_series.where(~full_mask, pd.NA)
                if sampled:
                    inf_mask = inf_series.str.match(pattern).fillna(False)
                    inf_cleaned = inf_series.where(~inf_mask, pd.NA)
                else:
                    inf_cleaned = full_cleaned
            else:
                # Object dtype may contain arbitrary non-string objects
                # (lists, dicts, custom classes, numbers). The previous
                # ``full_series.astype(str).str.match(pattern)`` forced
                # ``str()`` on every element, which (a) can raise when
                # an element's ``__str__`` itself raises, and (b)
                # applies the NA-token regex to representations like
                # ``"[1, 2]"`` / ``"<MyObj 0x...>"`` that have no
                # business being treated as NA tokens. Restrict the
                # match to elements that are ALREADY ``str``: use
                # ``isinstance`` masking and only apply ``.str.match``
                # to the string subset. Non-string elements stay
                # unmasked (and hence un-NA-replaced), which is the
                # correct behavior — they aren't string NA tokens
                # regardless of their repr.
                is_str_full = full_series.map(lambda v: isinstance(v, str))
                full_mask = pd.Series(False, index=full_series.index)
                if is_str_full.any():
                    full_mask.loc[is_str_full] = full_series.loc[is_str_full].str.match(pattern).fillna(False).values
                full_cleaned = full_series.where(~full_mask, np.nan)
                if sampled:
                    is_str_inf = inf_series.map(lambda v: isinstance(v, str))
                    inf_mask = pd.Series(False, index=inf_series.index)
                    if is_str_inf.any():
                        inf_mask.loc[is_str_inf] = inf_series.loc[is_str_inf].str.match(pattern).fillna(False).values
                    inf_cleaned = inf_series.where(~inf_mask, np.nan)
                else:
                    inf_cleaned = full_cleaned
        else:
            full_cleaned = full_series
            inf_cleaned = inf_series

        # Skip conversion if already non-object dtype. Boolean columns
        # (``bool`` numpy or ``BooleanDtype`` pandas extension) are cast to
        # ``Int64`` (nullable int) instead of being left as-is, because
        # ``is_bool_dtype``-True columns trip sklearn's pandas
        # early-conversion path (e.g. ``SimpleImputer`` inside a
        # ``ColumnTransformer`` that also handles string-typed categoricals
        # fails with "Cannot cast string dtype to float64"). FLAML's own
        # ``DataTransformer`` routes booleans down its numeric branch
        # anyway, so the int representation is consistent end-to-end and
        # preserves ``pd.NA``.
        if pd.api.types.is_bool_dtype(full_cleaned.dtype) and not isinstance(full_cleaned.dtype, pd.CategoricalDtype):
            df_converted[col] = full_series.astype("Int64")
            schema[col] = "int"
            continue
        if not isinstance(full_cleaned.dtype, pd.StringDtype) and full_cleaned.dtype != "object":
            # Keep the original data type for non-object dtypes, but record
            # a canonical schema label so the schema dict doesn't mix raw
            # dtype strings (e.g. ``"datetime64[ns]"``, ``"Int64"``) with
            # the inferred labels (``"timestamp"``, ``"int"``) used by the
            # conversion paths below.
            df_converted[col] = full_series
            dtype = full_cleaned.dtype
            if pd.api.types.is_datetime64_any_dtype(dtype) or isinstance(dtype, pd.DatetimeTZDtype):
                schema[col] = "timestamp"
            elif pd.api.types.is_timedelta64_dtype(dtype):
                schema[col] = "timedelta"
            elif pd.api.types.is_integer_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype):
                schema[col] = "int"
            elif pd.api.types.is_float_dtype(dtype):
                schema[col] = "double"
            elif isinstance(dtype, pd.CategoricalDtype):
                schema[col] = "category"
            else:
                schema[col] = str(dtype)
            continue

        # Compute the non-null counts ONCE per column for the threshold
        # checks below. Using the non-null count as the denominator
        # (instead of the raw row count ``n_full`` / ``n_inference``)
        # matches the Spark backend, which calls ``col_sample.dropna()``
        # before its own threshold check. Without this, a column whose
        # non-null values are entirely parseable can still be misclassified
        # as ``string`` purely because of a high fraction of missing
        # values — e.g., 60% NA + 100% of the remaining 40% parseable
        # would yield ``0.4 >= 0.6`` (False) under the old denominator,
        # versus ``1.0 >= 0.6`` (True) under the non-null denominator,
        # matching user intent and matching Spark. Columns with zero
        # non-null values fall through to the ``string`` default.
        n_full_nonnull = full_cleaned.notna().sum()
        n_inf_nonnull = inf_cleaned.notna().sum() if sampled else n_full_nonnull

        # Try integer parsing FIRST without a ``float64`` intermediate.
        # ``pd.to_numeric(..., errors="coerce")`` produces ``float64``
        # whenever NA values are present, and casting a ``float64``
        # series to pandas' nullable ``Int64`` silently loses precision
        # for integers > ``2**53`` (the float64 mantissa limit) — a
        # surveyed customer DataFrame with 19-digit IDs would round to
        # the nearest representable double and back. Match a strict
        # integer shape (optional sign + digits, with an optional
        # ``.0+`` tail so ``"3.0"`` still counts as int), strip the
        # trailing zeros, and parse directly to ``Int64`` via
        # ``pd.array(..., dtype="Int64")`` so arbitrarily-large valid
        # integers round-trip exactly. Only fall through to the
        # ``pd.to_numeric`` / ``double`` path when the column doesn't
        # match the integer shape.
        int_parsed = False
        int_overflow = False
        try:
            s_str = full_cleaned.astype("string")
            int_like = s_str.str.fullmatch(r"\s*[+-]?\d+(?:\.0+)?\s*").fillna(False)
            # Require EVERY non-null value to be integer-shaped before
            # taking the direct-Int64 fast path. The existing
            # ``pd.to_numeric`` path below uses ``(numeric.dropna() % 1
            # == 0).all()`` to gate the int branch, which means a
            # single decimal value (e.g., ``"1.5"`` among "1", "2",
            # "3") flips the inferred type to ``double`` to preserve
            # the fractional value. A threshold check here (e.g.,
            # ``>= n_full_nonnull * convert_threshold``) would let a
            # 60%-int column infer as ``int`` and silently null out
            # the fractional rows, contradicting the documented
            # all-or-nothing int-vs-double rule and breaking the
            # corresponding regression test.
            if n_full_nonnull > 0 and int_like.sum() == n_full_nonnull:
                try:
                    ints = s_str.where(int_like).str.strip().str.replace(r"\.0+$", "", regex=True)
                    # ``pd.array(dtype="Int64")`` returns an ``IntegerArray``
                    # which exposes ``isna()`` but not ``notna()``. Wrap in
                    # a ``Series`` so the subsequent threshold check uses
                    # the same ``notna()`` API as the ``numeric_full`` path
                    # below.
                    int_full = pd.Series(pd.array(ints, dtype="Int64"), index=full_cleaned.index)
                except (OverflowError, TypeError, ValueError):
                    # The column was confirmed integer-shaped by the
                    # ``int_like`` regex (every non-null value matches
                    # ``\s*[+-]?\d+(?:\.0+)?\s*``), yet
                    # ``pd.array(dtype="Int64")`` still rejected at least
                    # one element:
                    #   * ``OverflowError`` — value outside the int64
                    #     range (e.g., a 20+ digit ID column).
                    #   * ``TypeError`` / ``ValueError`` — defensive
                    #     catch for any element the regex accepted but
                    #     pandas' ``Int64`` parser declined (unlikely
                    #     after the regex prefilter, but treat it
                    #     symmetrically with overflow so a future
                    #     pandas/numpy stricter parser doesn't silently
                    #     flip the column to ``double``).
                    # In either case, falling through to ``pd.to_numeric``
                    # → ``float64`` → ``astype('double')`` would round
                    # large integers above ``2**53`` (~16 decimal
                    # digits) and silently corrupt ID values. Mark for
                    # the string-preservation branch below instead so
                    # the exact original digits round-trip.
                    int_overflow = True
                else:
                    if int_full.notna().sum() >= n_full_nonnull * convert_threshold:
                        df_converted[col] = int_full
                        schema[col] = "int"
                        int_parsed = True
        except MemoryError:
            # Process-wide memory exhaustion is NOT a per-column
            # stringification failure — masking it as "not int-like"
            # and continuing the conversion would either retry the
            # allocation in a downstream branch (same OOM, possibly
            # with a less informative traceback) or silently truncate
            # the conversion mid-frame. Re-raise so the caller sees
            # the actual condition. ``MemoryError`` IS a subclass of
            # ``Exception`` so without this explicit branch the
            # broad ``except Exception`` below would swallow it.
            raise
        except Exception:  # noqa: BLE001
            # ``astype("string")`` / ``str.fullmatch`` can invoke per-
            # element ``__str__`` on object-dtype columns. A single
            # element whose ``__str__`` itself raises (potentially
            # with a non-TypeError exception — e.g. a custom class
            # whose ``__str__`` raises ``RuntimeError`` /
            # ``AttributeError`` / a library-specific subclass) would
            # otherwise abort the WHOLE column's dtype conversion.
            # Catch ``Exception`` broadly here and treat the result
            # as "not int-like" so the offending column falls through
            # to the other inference branches (numeric / timedelta /
            # datetime / category) instead of crashing the whole
            # auto_convert_dtypes_pandas call.
            #
            # Int64-construction failures (``OverflowError`` /
            # ``TypeError`` / ``ValueError``) are caught by the INNER
            # ``try/except`` above so they still trigger the
            # ``int_overflow`` string-preservation branch — only
            # genuine stringification errors land here.
            pass
        if int_parsed:
            continue
        if int_overflow:
            # Column is uniformly integer-shaped but holds at least one
            # value beyond int64 range. Skip numeric / timedelta /
            # datetime / category inference and persist as ``string``
            # so the original lossless digit sequence survives. Going
            # through ``pd.to_numeric`` here would coerce to
            # ``float64`` and silently round the value (e.g.,
            # ``"123456789012345678901"`` → ``1.2345678901234568e+20``),
            # which is exactly the data-corruption risk the
            # direct-Int64 fast path was added to prevent — falling
            # through would defeat the entire fast-path mitigation.
            # ``category`` is also skipped: huge-ID columns are
            # typically high-cardinality so the category branch would
            # land at ``string`` anyway, and even in the rare low-
            # cardinality case the safer choice for out-of-range
            # integers is to preserve the verbatim string rather
            # than introduce a category-code encoding that obscures
            # the original value.
            df_converted[col] = full_cleaned.astype("string")
            schema[col] = "string"
            continue

        # Try numeric (int or float). The integer-vs-double decision is made
        # from the FULL converted series so a sample that happened to miss
        # decimal values can't cause silent truncation via ``astype("int")``.
        # Validate against the FULL column even when sampling is enabled:
        # gating the full check on the sample passing first (the pre-iter-63
        # behavior) meant an unlucky sample could miss enough numeric-looking
        # values to drop below ``convert_threshold`` and prevent a numeric
        # conversion that would have met the threshold on the full data —
        # a real risk now that ``sample_ratio`` defaults to ``0.1``.
        # ``pd.to_numeric`` itself can raise ``TypeError`` when the column
        # contains non-scalar objects (lists, dicts, custom objects) that
        # ``errors='coerce'`` can't reduce. Treat that as "not numeric" so
        # the function can keep going and try datetime / timedelta /
        # category / string instead of aborting the whole DataFrame.
        try:
            numeric_full = pd.to_numeric(full_cleaned, errors="coerce")
        except (TypeError, ValueError):
            numeric_full = None
        if (
            numeric_full is not None
            and n_full_nonnull > 0
            and numeric_full.notna().sum() >= n_full_nonnull * convert_threshold
        ):
            if (numeric_full.dropna() % 1 == 0).all():
                # ``pd.to_numeric(..., errors='coerce')`` on string/object
                # input routes through ``float64`` (NA support requires a
                # nullable container, and the non-Int64 fast path lands
                # here precisely because some values failed the strict
                # integer regex above and were coerced to NaN). For
                # mixed columns, exact strings/Decimals can lose fractional
                # parts even below 2**53. Validate their source integrality,
                # not just the already-rounded float projection.
                nf_nonnull = numeric_full.dropna()
                needs_precision_preserve = (not nf_nonnull.empty) and (
                    (nf_nonnull.abs() >= _FLOAT64_SAFE_INT_CEILING).any()
                    or any(isinstance(value, (str, Decimal)) for value in full_cleaned)
                )
                if needs_precision_preserve:
                    try:
                        # Re-parse each source value via Python ``int``
                        # so values above 2**53 keep full precision. NA
                        # markers (and source values that ``pd.to_numeric``
                        # coerced to NaN — the < convert_threshold tail
                        # we tolerate) map to ``pd.NA`` so the Int64 array
                        # stays index-aligned with the source. A source
                        # value like ``"1.0"`` would not match strict
                        # ``int(...)``; route those through the float64
                        # value only when the float is within the safe
                        # range and is exactly an integer.
                        #
                        # For non-string numeric sources (``float``,
                        # ``np.floating``, ``Decimal``, ``np.integer``),
                        # the safe-integer ceiling check does NOT apply
                        # to the value itself — those types ARE the
                        # source representation, so whatever value the
                        # caller stored (even one already truncated by
                        # an earlier float64 cast) IS the truth and
                        # writing it back as Int64 preserves the
                        # observed semantics. The safe-integer ceiling
                        # guard exists specifically to prevent
                        # rewriting a STRING source's high-precision
                        # digits as a rounded float; it should not drop
                        # valid float-source rows (e.g.,
                        # ``pd.Series([9007199254740992.0])`` is a
                        # perfectly representable IEEE-754 value and
                        # the user explicitly stored it as a float —
                        # there's nothing more precise to recover).
                        def _precise_int_or_na(src, parsed_float):
                            if isinstance(src, (str, Decimal)):
                                try:
                                    exact = src if isinstance(src, Decimal) else Decimal(src.strip())
                                except InvalidOperation as exc:
                                    if pd.isna(parsed_float):
                                        return pd.NA
                                    raise ValueError("Numeric input cannot be parsed losslessly") from exc
                                if not exact.is_finite() and pd.isna(parsed_float):
                                    return pd.NA
                                if not exact.is_finite() or exact != exact.to_integral_value():
                                    raise ValueError("Numeric input is not an exact integer")
                                limits = np.iinfo(np.int64)
                                if exact < int(limits.min) or exact > int(limits.max):
                                    raise OverflowError("Numeric input is outside the nullable Int64 range")
                                return int(exact)
                            if pd.isna(parsed_float):
                                return pd.NA
                            if isinstance(src, (bool, np.bool_)):
                                return int(src)
                            # Integer sources (``int``, ``np.integer``)
                            # are already exact — no float64
                            # intermediate to lose precision through.
                            if isinstance(src, (int, np.integer)):
                                try:
                                    return int(src)
                                except (TypeError, ValueError, OverflowError):
                                    return pd.NA
                            # Other numeric sources (``float``,
                            # ``np.floating``, ``Decimal``, anything
                            # exposing ``__int__``): the source IS the
                            # precision ceiling — there's no
                            # higher-precision representation to
                            # recover. Accept any finite whole-number
                            # value WITHOUT the safe-integer ceiling
                            # guard so that, e.g.,
                            # ``pd.Series([9007199254740992.0])``
                            # round-trips intact instead of dropping
                            # to NA.
                            try:
                                f = float(src)
                            except (TypeError, ValueError, OverflowError):
                                return pd.NA
                            if math.isfinite(f) and f == int(f):
                                try:
                                    return int(src)
                                except (TypeError, ValueError, OverflowError):
                                    try:
                                        return int(f)
                                    except (TypeError, ValueError, OverflowError):
                                        return pd.NA
                            return pd.NA

                        precise_ints = [
                            _precise_int_or_na(src, parsed) for src, parsed in zip(full_cleaned, numeric_full)
                        ]
                        precise = pd.Series(pd.array(precise_ints, dtype="Int64"), index=full_cleaned.index)
                        if precise.notna().sum() < n_full_nonnull * convert_threshold:
                            raise ValueError("Lossless integer conversion did not meet the conversion threshold")
                        df_converted[col] = precise
                        schema[col] = "int"
                        continue
                    except MemoryError:
                        # Process-wide OOM during precision-preserving
                        # parse — re-raise rather than masking as
                        # ``not int-like`` (would either retry the
                        # allocation downstream or silently truncate).
                        raise
                    except (TypeError, ValueError, OverflowError):
                        logger.warning("Column %r cannot be converted losslessly to Int64; preserving strings.", col)
                        df_converted[col] = full_cleaned.astype("string")
                        schema[col] = "string"
                        continue
                try:
                    # ``"Int64"`` is pandas' nullable integer dtype, which
                    # preserves NA semantics. ``"int"`` (numpy int64) is
                    # NOT nullable and raises on series containing NaN,
                    # silently routing integer columns with NAs into the
                    # ``double`` fallback below. (Reached only when the
                    # direct-Int64 fast path above didn't apply, e.g.,
                    # numeric source ``Series[float64]`` whose values
                    # happen to all be whole numbers — small enough to
                    # round-trip through float64 without precision loss.)
                    df_converted[col] = numeric_full.astype("Int64")
                    schema[col] = "int"
                    continue
                except (TypeError, ValueError, OverflowError):
                    # Narrowly scoped: only swallow the dtype-conversion
                    # errors ``astype("Int64")`` can legitimately raise
                    # (e.g., out-of-range values). Programmer errors
                    # like ``AttributeError`` / ``NameError`` propagate.
                    pass
            if any(
                _numeric_conversion_loses_precision(value, parsed) for value, parsed in zip(full_cleaned, numeric_full)
            ):
                logger.warning("Column %r cannot be converted losslessly to double; preserving strings.", col)
                df_converted[col] = full_cleaned.astype("string")
                schema[col] = "string"
                continue
            df_converted[col] = numeric_full.astype("double")
            schema[col] = "double"
            continue

        # Check durations before dates so time-only values do not become today's timestamps.
        try:
            if n_full_nonnull > 0:
                if pd.api.types.infer_dtype(full_cleaned, skipna=True) == "string":
                    full_matches = full_cleaned.str.fullmatch(_TIMEDELTA_LIKE_PATTERN).fillna(False).astype(bool)
                else:
                    is_str_full = full_cleaned.map(lambda value: isinstance(value, str))
                    full_matches = pd.Series(False, index=full_cleaned.index)
                    if is_str_full.any():
                        full_matches.loc[is_str_full] = (
                            full_cleaned.loc[is_str_full].str.fullmatch(_TIMEDELTA_LIKE_PATTERN).fillna(False).values
                        )
                if full_matches.sum() >= n_full_nonnull * convert_threshold:
                    timedelta_full = pd.to_timedelta(full_cleaned.where(full_matches, np.nan), errors="coerce")
                    if timedelta_full.notna().sum() >= n_full_nonnull * convert_threshold:
                        df_converted[col] = timedelta_full
                        schema[col] = "timedelta"
                        continue
        except (TypeError, ValueError):
            pass

        # A failed sample hint cannot rule out valid dates elsewhere in the column.
        datetime_full = None
        try:
            if n_full_nonnull > 0 and (
                n_inf_nonnull > 0 and _has_datetime_hint(inf_cleaned) or sampled and _has_datetime_hint(full_cleaned)
            ):
                if not _datetime_parse_cannot_reach(full_cleaned, n_full_nonnull * convert_threshold):
                    datetime_full = pd.to_datetime(full_cleaned, errors="coerce")
        except (TypeError, ValueError):
            datetime_full = None

        if (
            datetime_full is not None
            and n_full_nonnull > 0
            and datetime_full.notna().sum() >= n_full_nonnull * convert_threshold
        ):
            df_converted[col] = datetime_full
            schema[col] = "timestamp"
            continue

        # Full-column, non-null cardinality avoids sample and missing-value bias.
        try:
            unique_ratio_full = full_cleaned.nunique(dropna=True) / n_full_nonnull if n_full_nonnull > 0 else 1.0
            if unique_ratio_full <= category_threshold:
                df_converted[col] = full_cleaned.astype("category")
                schema[col] = "category"
                continue
        except (TypeError, ValueError, ArithmeticError):
            # Narrow set: ``nunique`` / division / ``astype("category")``
            # may legitimately fail with these for exotic value
            # combinations; anything else (e.g., AttributeError from a
            # malformed object) is a programming bug and should surface.
            pass
        # Final fallback: cast to pandas ``StringDtype``. This call
        # invokes per-element ``__str__`` on object-dtype columns, so
        # an element whose ``__str__`` itself raises (a custom class
        # raising e.g. ``RuntimeError`` / ``AttributeError``) would
        # otherwise abort the WHOLE ``auto_convert_dtypes_pandas`` call
        # at the very last step — even though earlier branches
        # (direct-Int64 fast path, NA normalization) already
        # defensively guarded against the same hazard. Wrap in a broad
        # ``except Exception`` and fall back to leaving the column as
        # the original object dtype so a single misbehaving cell can't
        # corrupt the entire conversion for the rest of the frame.
        try:
            df_converted[col] = full_cleaned.astype("string")
            schema[col] = "string"
        except MemoryError:
            # Same rationale as the direct-Int64 fast path's MemoryError
            # branch: process-wide OOM is NOT a per-column ``__str__``
            # failure. Silently falling back to the original object
            # dtype would discard the genuine memory-exhaustion signal
            # and leave the caller with an unexpected mix of converted
            # and unconverted columns (depending on which column happened
            # to trigger the allocation that finally pushed the process
            # over the limit). Re-raise so the actual condition is
            # visible. ``MemoryError`` is a subclass of ``Exception`` so
            # this explicit branch is required to escape the broad
            # ``except Exception`` below.
            raise
        except Exception:  # noqa: BLE001
            df_converted[col] = full_series
            schema[col] = str(full_series.dtype)

    return df_converted, schema
