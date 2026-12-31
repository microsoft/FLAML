from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from flaml.automl.data import add_time_idx_col, auto_convert_dtypes_pandas


@pytest.mark.parametrize(
    "values,expected",
    [
        (["1e16", "2e16", "3e16"], [10**16, 2 * 10**16, 3 * 10**16]),
        (["9.007199254740993e15", "9007199254740994.0", "-1e16"], [9007199254740993, 9007199254740994, -(10**16)]),
    ],
)
def test_scientific_notation_integers_are_preserved(values, expected):
    result, schema = auto_convert_dtypes_pandas(pd.DataFrame({"value": values}))
    assert schema["value"] == "int"
    assert result["value"].tolist() == expected


def test_unrepresentable_integer_notation_is_not_rounded_or_dropped():
    source = ["1e40", "2e40", "3e40"]
    result, schema = auto_convert_dtypes_pandas(pd.DataFrame({"value": source}))
    assert schema["value"] == "string"
    assert result["value"].tolist() == source


@pytest.mark.parametrize("boolean", [True, False, np.bool_(True), np.bool_(False)])
def test_large_integer_conversion_preserves_boolean_cells(boolean):
    frame = pd.DataFrame({"value": pd.Series([9007199254740993, 9007199254740994, boolean], dtype=object)})
    converted, schema = auto_convert_dtypes_pandas(frame)
    assert schema["value"] == "int"
    assert converted["value"].tolist() == [9007199254740993, 9007199254740994, int(boolean)]


@pytest.mark.parametrize("fraction", [Decimal("4503599627370496.5"), "4503599627370496.5"])
@pytest.mark.parametrize("companion", [2, "1.5"])
def test_fractional_sources_below_safe_integer_ceiling_do_not_round_to_whole_values(fraction, companion):
    source = [fraction, 1, companion]
    converted, schema = auto_convert_dtypes_pandas(pd.DataFrame({"value": pd.Series(source, dtype=object)}))
    assert schema["value"] == "string"
    assert converted["value"].tolist() == list(map(str, source))


@pytest.mark.parametrize("factory", [str, Decimal])
def test_distinct_fractional_literals_do_not_collapse_to_the_same_double(factory):
    source = [factory("0.50000000000000001"), factory("0.50000000000000002")]
    converted, schema = auto_convert_dtypes_pandas(pd.DataFrame({"value": pd.Series(source, dtype=object)}))
    assert schema["value"] == "string"
    assert converted["value"].tolist() == list(map(str, source))


def test_numeric_overflow_in_integer_candidate_is_not_replaced_with_missing():
    source = ["1", "2", "1e400"]
    converted, schema = auto_convert_dtypes_pandas(pd.DataFrame({"value": source}))
    assert schema["value"] == "string"
    assert converted["value"].tolist() == source


@pytest.mark.parametrize("missing", [False, True])
def test_direct_nullable_integer_path_preserves_decimal_digits(missing):
    source = ["9007199254740993", "-9007199254740993", "9223372036854775807"]
    expected = [9007199254740993, -9007199254740993, 2**63 - 1]
    if missing:
        source.append("NA")
        expected.append(pd.NA)
    converted, schema = auto_convert_dtypes_pandas(pd.DataFrame({"value": source}))
    assert schema["value"] == "int"
    pd.testing.assert_series_equal(converted["value"], pd.Series(expected, dtype="Int64", name="value"))


def test_direct_integer_overflow_preserves_original_identifier_digits():
    source = ["9223372036854775808", "-9223372036854775809", "1"]
    converted, schema = auto_convert_dtypes_pandas(pd.DataFrame({"value": source}))
    assert schema["value"] == "string"
    assert converted["value"].tolist() == source


def test_sampled_datetime_candidates_are_parsed_only_once(monkeypatch):
    frame = pd.DataFrame({"date": pd.date_range("2026-01-01", periods=200).strftime("%Y-%m-%d")})
    original = pd.to_datetime
    parsed_sizes = []

    def parse(values, *args, **kwargs):
        parsed_sizes.append(len(values))
        return original(values, *args, **kwargs)

    monkeypatch.setattr(pd, "to_datetime", parse)
    converted, schema = auto_convert_dtypes_pandas(frame, sample_ratio=0.1)
    assert schema["date"] == "timestamp"
    assert pd.api.types.is_datetime64_any_dtype(converted["date"])
    assert parsed_sizes == [len(frame)]


@pytest.mark.parametrize("days,expected", [([0, 1, 3], [0, 1, 3]), ([0, 2, 5, 7], [0, 2, 5, 7])])
def test_tied_timestamp_steps_do_not_merge_observations(days, expected):
    timestamps = pd.Timestamp("2024-01-01") + pd.to_timedelta(days, unit="D")
    result = add_time_idx_col(pd.DataFrame({"ds": timestamps, "value": np.arange(len(days))}))
    assert result["time_idx"].tolist() == expected
    assert result["time_idx"].is_unique


@pytest.mark.parametrize("repeated_hour_only", [False, True])
def test_fall_dst_keeps_distinct_elapsed_observations(repeated_hour_only):
    timestamps = pd.date_range("2024-11-03 00:00", periods=5, freq="h", tz="America/New_York")
    if repeated_hour_only:
        timestamps = timestamps[1:3]
    result = add_time_idx_col(pd.DataFrame({"ds": timestamps}))
    assert result["time_idx"].tolist() == list(range(len(timestamps)))
    assert result["time_idx"].is_unique


@pytest.mark.parametrize("time_named_index", [False, True])
def test_shuffled_training_rows_have_chronological_validation_boundaries(time_named_index):
    from flaml.automl.time_series import TimeSeriesDataset

    frame = pd.DataFrame({"ds": pd.date_range("2025-01-01", periods=8), "y": np.arange(8), "group": list("aabbccdd")})
    if time_named_index:
        frame = frame.set_index("ds", drop=False)
    frame = frame.iloc[[3, 0, 7, 5, 1, 6, 2, 4]]
    original = frame.copy(deep=True)
    data = TimeSeriesDataset(frame, "ds", "y")
    assert data.train_data["ds"].is_monotonic_increasing
    assert data.train_data["y"].tolist() == list(range(8))
    assert data.train_data["group"].tolist() == list("aabbccdd")
    splits = [data.move_validation_boundary(-2), *data.cv_train_val_sets(2, 2, 1)]
    for split in splits:
        assert split.train_data["ds"].max() < split.test_data["ds"].min()
    assert data.end_date == pd.Timestamp("2025-01-08")
    pd.testing.assert_frame_equal(frame, original)


def test_explicit_forecast_request_order_is_preserved():
    from flaml.automl.time_series import TimeSeriesDataset

    frame = pd.DataFrame({"ds": pd.date_range("2025-01-01", periods=8), "y": np.arange(8)})
    future = pd.DataFrame(
        {"ds": pd.to_datetime(["2025-01-11", "2025-01-09", "2025-01-10"]), "y": [10, 8, 9]},
        index=["last", "first", "middle"],
    )
    data = TimeSeriesDataset(frame.iloc[::-1], "ds", "y", test_data=future)
    pd.testing.assert_frame_equal(data.test_data, future)


@pytest.mark.parametrize("dtype", ["object", "string"])
def test_timestamp_coercion_replaces_string_dtype(dtype):
    frame = pd.DataFrame({"ds": pd.Series(["2026-01-01", "2026-01-02", "2026-01-03"], dtype=dtype)})
    result = add_time_idx_col(frame)
    assert pd.api.types.is_datetime64_any_dtype(result["ds"])
    assert result["time_idx"].tolist() == [0, 1, 2]


@pytest.mark.parametrize("values", ["NA", b"NA", [None], [1], [b"NA"]])
def test_invalid_na_value_collections_are_rejected(values):
    with pytest.raises(TypeError, match="na_values"):
        auto_convert_dtypes_pandas(pd.DataFrame({"value": ["NA", "1"]}), na_values=values)


def test_na_value_generator_is_materialized_once():
    result, _ = auto_convert_dtypes_pandas(
        pd.DataFrame({"value": ["NULL", "NA", "3"]}), na_values=(value for value in ["NULL", "NA"])
    )
    assert result["value"].isna().tolist() == [True, True, False]


@pytest.mark.parametrize("columns", ["value", b"value", [["value"]]])
def test_invalid_skip_column_collections_are_rejected(columns):
    with pytest.raises(TypeError, match="skip_columns"):
        auto_convert_dtypes_pandas(pd.DataFrame({"value": ["1", "2"]}), skip_columns=columns)


def test_spark_skip_columns_requires_string_names():
    from flaml.automl.data import _validate_skip_columns

    with pytest.raises(TypeError, match="must be a str"):
        _validate_skip_columns([1], require_str=True)


def test_spark_cast_type_and_identifier_guards(monkeypatch):
    from types import SimpleNamespace

    import flaml.automl.data as module

    monkeypatch.setattr(module, "F", SimpleNamespace(expr=lambda expression: expression))
    with pytest.raises(ValueError, match="unsupported sql_type"):
        module._spark_try_cast("value", "int); SELECT 1")
    assert module._spark_try_cast("a`b", "bigint") == "try_cast(`a``b` as bigint)"


@pytest.mark.parametrize("values", [[1, 2, 3], ["not-a-date", "still-not-a-date", "never-a-date"]])
def test_invalid_timestamp_inputs_raise_explicitly(values):
    with pytest.raises(TypeError, match="datetime"):
        add_time_idx_col(pd.DataFrame({"ds": values}))


def test_nanosecond_span_and_index_overflow_are_lossless():
    dates = [pd.Timestamp.min, pd.Timestamp.min + pd.Timedelta(1, "ns"), pd.Timestamp.max]
    result = add_time_idx_col(pd.DataFrame({"ds": dates}))
    assert result["time_idx"].tolist() == [0, 1, pd.Timestamp.max.value - pd.Timestamp.min.value]
    assert result["time_idx"].dtype == object


def test_wide_nanosecond_span_uses_calendar_day_coordinates():
    dates = pd.DatetimeIndex(["1700-01-01", "1900-02-02", "2100-01-05"], dtype="datetime64[ns]")
    result = add_time_idx_col(pd.DataFrame({"ds": dates}))
    assert result["time_idx"].tolist() == [0, 73080, 146101]


@pytest.mark.parametrize("frequency", ["MS", "BMS", pd.offsets.BYearBegin().freqstr, pd.offsets.BYearEnd().freqstr])
def test_regular_calendar_frequencies_follow_public_step_indexing(frequency):
    dates = pd.date_range("2020-01-01", periods=8, freq=frequency)
    result = add_time_idx_col(pd.DataFrame({"ds": dates}))
    expected = dates.year * 12 + dates.month if frequency == "MS" else np.arange(len(dates))
    assert result["time_idx"].tolist() == expected.tolist()


@pytest.mark.parametrize("step", [0, -1])
def test_nonpositive_computed_timestamp_step_is_rejected(monkeypatch, step):
    monkeypatch.setattr("flaml.automl.data._gcd_time_gaps", lambda gaps: step)
    with pytest.raises(ValueError, match="positive indexing interval"):
        add_time_idx_col(pd.DataFrame({"ds": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-04"])}))


def test_regular_calendar_steps_preserve_missing_and_shared_timestamps():
    dates = list(pd.date_range("2026-01-31", periods=3, freq=pd.offsets.MonthEnd()))
    frame = pd.DataFrame({"ds": [dates[1], pd.NaT, dates[0], dates[2], dates[0]]}, index=[10, 30, 20, 40, 20])
    result = add_time_idx_col(frame)
    expected = pd.Series([1, pd.NA, 0, 2, 0], index=frame.index, dtype="Int64", name="time_idx")
    pd.testing.assert_series_equal(result["time_idx"], expected)


def test_explicit_calendar_offset_does_not_generate_unneeded_successor():
    dates = pd.DatetimeIndex(["2262-03-31"], dtype="datetime64[ns]")
    result = add_time_idx_col(pd.DataFrame({"ds": dates}), freq=pd.offsets.MonthEnd())
    assert result["time_idx"].tolist() == [0]


def test_irregular_datetime_units_are_not_forced_into_nanosecond_bounds():
    from packaging.version import Version

    if Version(pd.__version__) < Version("2.0"):
        pytest.skip("Older pandas requires nanosecond datetime storage.")
    dates = np.array(["1000-01-01", "1000-01-02", "1000-01-04"], dtype="datetime64[us]")
    result = add_time_idx_col(pd.DataFrame({"ds": dates}))
    assert result["time_idx"].tolist() == [0, 1, 3]

    month_ends = np.array(["1000-01-31", "1000-02-28"], dtype="datetime64[us]")
    result = add_time_idx_col(pd.DataFrame({"ds": month_ends}), freq=pd.offsets.MonthEnd())
    assert result["time_idx"].tolist() == [0, 1]


@pytest.mark.parametrize("calendar", ["MS", "Y"])
def test_nullable_calendar_indexes_preserve_duplicate_row_labels(monkeypatch, calendar):
    dates = pd.date_range("2020-01-01", periods=3, freq="MS" if calendar == "MS" else "YS")
    if calendar == "Y":
        monkeypatch.setattr(pd, "infer_freq", lambda values: "Y")
    frame = pd.DataFrame({"ds": [dates[1], pd.NaT, dates[0], dates[2], dates[0]]}, index=[4, 4, 2, 8, 2])
    base_values = dates.year * 12 + dates.month if calendar == "MS" else dates.year
    expected = pd.Series(
        [base_values[1], pd.NA, base_values[0], base_values[2], base_values[0]],
        index=frame.index,
        dtype="Int64",
        name="time_idx",
    )
    pd.testing.assert_series_equal(add_time_idx_col(frame)["time_idx"], expected)


def test_irregular_steps_preserve_duplicate_index_and_missing_timestamp():
    frame = pd.DataFrame(
        {"ds": pd.to_datetime(["2026-01-01", None, "2026-01-02", "2026-01-04", "2026-01-07"])},
        index=[1, 1, 1, 2, 2],
    )
    expected = pd.Series([0, pd.NA, 1, 3, 6], index=frame.index, dtype="Int64", name="time_idx")
    pd.testing.assert_series_equal(add_time_idx_col(frame)["time_idx"], expected)


@pytest.mark.parametrize("wide", [False, True])
def test_irregular_gcd_does_not_expand_every_gap_into_python_arguments(monkeypatch, wide):
    import math

    original = math.gcd

    def bounded_gcd(*values):
        assert len(values) <= 2
        return original(*values)

    monkeypatch.setattr(math, "gcd", bounded_gcd)
    dates = (
        [
            pd.Timestamp.min,
            pd.Timestamp.min + pd.Timedelta(1, "ns"),
            pd.Timestamp.min + pd.Timedelta(3, "ns"),
            pd.Timestamp.max,
        ]
        if wide
        else pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-04", "2026-01-07", "2026-01-11"])
    )
    result = add_time_idx_col(pd.DataFrame({"ds": dates}))
    assert result["time_idx"].is_unique


@pytest.mark.parametrize("sample_ratio", [0.1, 1.0])
def test_complete_two_digit_year_dates_are_timestamps(sample_ratio):
    source = ["01/02/24", "01/03/24", "01/04/24"] * 50
    result, schema = auto_convert_dtypes_pandas(pd.DataFrame({"value": source}), sample_ratio=sample_ratio)
    assert schema["value"] == "timestamp"
    expected = pd.to_datetime(pd.Series(source), format="%m/%d/%y")
    pd.testing.assert_series_equal(result["value"], expected, check_names=False)


def test_all_null_inference_sample_still_validates_full_timedelta_column():
    frame = pd.DataFrame({"duration": ["PT1H"] * 1000}, index=np.arange(1000) + 500)
    frame.loc[frame.sample(n=100, random_state=0).index, "duration"] = None
    sampled, sampled_schema = auto_convert_dtypes_pandas(frame)
    full, full_schema = auto_convert_dtypes_pandas(frame, sample_ratio=1.0)
    assert sampled_schema == full_schema == {"duration": "timedelta"}
    pd.testing.assert_frame_equal(sampled, full)
    assert sampled["duration"].isna().sum() == 100
    assert (sampled["duration"].dropna() == pd.Timedelta(hours=1)).all()
