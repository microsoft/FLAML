import calendar

import pandas as pd
import pytest

from flaml.automl.data import add_time_idx_col


def test_daily_time_idx_counts_steps():
    X = pd.DataFrame({"ds": pd.date_range("2024-01-01", periods=5, freq="D")})
    X = add_time_idx_col(X)
    assert X["time_idx"].tolist() == [0, 1, 2, 3, 4]


def test_daily_time_idx_with_shared_timestamps():
    # panel data: every group repeats the same timestamps
    dates = list(pd.date_range("2024-01-01", periods=3, freq="D"))
    X = pd.DataFrame({"ds": dates * 2, "group": ["a"] * 3 + ["b"] * 3})
    X = add_time_idx_col(X)
    assert X["time_idx"].tolist() == [0, 1, 2, 0, 1, 2]


def test_month_end_time_idx_with_shared_timestamps():
    dates = list(pd.date_range("2021-01-31", periods=6, freq=pd.offsets.MonthEnd()))
    X = pd.DataFrame({"ds": dates * 2, "group": ["a"] * 6 + ["b"] * 6})
    X = add_time_idx_col(X)
    assert X["time_idx"].tolist() == [0, 1, 2, 3, 4, 5] * 2


def test_tz_aware_daily_time_idx_across_dst():
    dates = list(pd.date_range("2021-03-12", periods=6, freq="D", tz="America/New_York"))
    X = pd.DataFrame({"ds": dates * 2, "group": ["a"] * 6 + ["b"] * 6})
    X = add_time_idx_col(X)
    assert X["time_idx"].tolist() == [0, 1, 2, 3, 4, 5] * 2


def test_tz_aware_business_day_time_idx_across_dst():
    dates = list(pd.date_range("2021-03-10", periods=6, freq="B", tz="America/New_York"))
    X = pd.DataFrame({"ds": dates * 2, "group": ["a"] * 6 + ["b"] * 6})
    X = add_time_idx_col(X)
    assert X["time_idx"].tolist() == [0, 1, 2, 3, 4, 5] * 2


def test_irregular_time_idx_keeps_gaps():
    dates = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-05"])
    X = pd.DataFrame({"ds": dates})
    X = add_time_idx_col(X)
    assert X["time_idx"].tolist() == [0, 1, 2, 4]


def test_irregular_time_idx_uses_a_step_that_divides_every_gap():
    # the most common gap (2 days) is larger than the smallest one (1 day)
    dates = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-04", "2024-01-06"])
    X = pd.DataFrame({"ds": dates})
    X = add_time_idx_col(X)
    assert X["time_idx"].tolist() == [0, 1, 3, 5]


def test_tz_aware_hourly_time_idx_keeps_a_missing_dst_fold_hour():
    # drop the second 01:00 (01:00-05:00) of the fall-back day
    dates = list(pd.date_range("2021-11-07 00:00", periods=7, freq="h", tz="America/New_York").delete(2))
    X = pd.DataFrame({"ds": dates * 2, "group": ["a"] * 6 + ["b"] * 6})
    X = add_time_idx_col(X)
    assert X["time_idx"].tolist() == [0, 1, 3, 4, 5, 6] * 2


def test_tz_aware_irregular_daily_time_idx_across_dst():
    # 2021-03-14 is missing and is also the 23 hour day
    dates = list(
        pd.to_datetime(["2021-03-12", "2021-03-13", "2021-03-15", "2021-03-16"]).tz_localize("America/New_York")
    )
    X = pd.DataFrame({"ds": dates * 2, "group": ["a"] * 4 + ["b"] * 4})
    X = add_time_idx_col(X)
    assert X["time_idx"].tolist() == [0, 1, 3, 4] * 2


def test_sparse_month_end_time_idx_counts_months():
    # April 30 is missing; months differ in length, so the step must stay one month
    dates = list(pd.to_datetime(["2021-01-31", "2021-02-28", "2021-03-31", "2021-05-31"]))
    X = pd.DataFrame({"ds": dates * 2, "group": ["a"] * 4 + ["b"] * 4})
    X = add_time_idx_col(X)
    assert X["time_idx"].tolist() == [0, 1, 2, 4] * 2


def test_sparse_quarter_end_time_idx_counts_quarters():
    dates = pd.to_datetime(["2021-03-31", "2021-06-30", "2021-12-31", "2022-03-31"])
    X = pd.DataFrame({"ds": dates})
    X = add_time_idx_col(X)
    assert X["time_idx"].tolist() == [0, 1, 3, 4]


@pytest.mark.parametrize("frequency", ["D", pd.offsets.MonthEnd()])
def test_sparse_time_idx_preserves_missing_timestamps(frequency):
    dates = pd.date_range("2024-01-01", periods=4, freq=frequency)
    X = add_time_idx_col(pd.DataFrame({"ds": [dates[0], pd.NaT, dates[2], dates[3]]}))

    assert X["time_idx"].dropna().tolist() == [0, 2, 3]
    assert pd.isna(X["time_idx"].iloc[1])
    assert isinstance(X["time_idx"].dtype, pd.Int64Dtype)


def test_time_idx_preserves_missing_timestamps_and_distinct_dst_fold_hours():
    dates = list(
        pd.to_datetime(["2021-11-07 05:30", "2021-11-07 06:30", "2021-12-07 06:30"])
        .tz_localize("UTC")
        .tz_convert("America/New_York")
    )
    X = add_time_idx_col(pd.DataFrame({"ds": [dates[0], dates[1], pd.NaT, dates[2]]}))

    assert X["time_idx"].dropna().tolist() == [0, 1, 721]
    assert pd.isna(X["time_idx"].iloc[2])
    assert isinstance(X["time_idx"].dtype, pd.Int64Dtype)


def test_tz_aware_same_day_of_month_time_idx_keeps_both_dst_fold_hours():
    # 01:30 on the 7th each month, and the 7th of November 2021 has two 01:30s in New York
    dates = list(
        pd.to_datetime(["2021-10-07 05:30", "2021-11-07 05:30", "2021-11-07 06:30"])
        .tz_localize("UTC")
        .tz_convert("America/New_York")
    )
    X = pd.DataFrame({"ds": dates * 2, "group": ["a"] * 3 + ["b"] * 3}).sample(frac=1, random_state=0)
    X = add_time_idx_col(X)
    assert X.sort_values(["group", "ds"])["time_idx"].tolist() == [0, 744, 745] * 2


def test_tz_aware_dst_fold_hours_then_same_day_of_month_get_distinct_time_idx():
    dates = list(
        pd.to_datetime(["2021-11-07 05:30", "2021-11-07 06:30", "2021-12-07 06:30", "2022-01-07 06:30"])
        .tz_localize("UTC")
        .tz_convert("America/New_York")
    )
    X = add_time_idx_col(pd.DataFrame({"ds": dates}))
    assert X["time_idx"].tolist() == [0, 1, 721, 1465]


def test_regular_grid_check_builds_one_candidate_per_date(monkeypatch):
    # 1 ms apart on the wall clock, but across the New York fall-back hour
    dates = list(
        pd.to_datetime(["2021-11-07 05:00:00.000", "2021-11-07 06:00:00.001", "2021-11-07 06:00:00.002"])
        .tz_localize("UTC")
        .tz_convert("America/New_York")
    )
    real_date_range = pd.date_range
    sizes = []

    def recording_date_range(*args, **kwargs):
        grid = real_date_range(*args, **kwargs)
        sizes.append(len(grid))
        return grid

    monkeypatch.setattr(pd, "date_range", recording_date_range)
    X = add_time_idx_col(pd.DataFrame({"ds": dates}))
    assert sizes and max(sizes) <= len(dates)
    assert X["time_idx"].tolist() == [0, 3600001, 3600002]


def test_tz_aware_jittered_daily_time_idx_across_dst():
    dates = [
        pd.Timestamp("2021-03-12 00:00:00"),
        pd.Timestamp("2021-03-13 00:00:01"),
        pd.Timestamp("2021-03-15 00:00:00"),
        pd.Timestamp("2021-03-16 00:00:00") + pd.Timedelta(500, "ms"),
    ]
    dates = pd.DatetimeIndex(dates).tz_localize("America/New_York")
    X = pd.DataFrame({"ds": list(dates) * 2, "group": ["a"] * 4 + ["b"] * 4})
    result = add_time_idx_col(X)
    assert result["time_idx"].tolist() == [0, 1, 3, 4] * 2
    assert result["time_idx"].dtype == pd.Int64Dtype()


def test_explicit_daily_frequency_validates_jittered_grid():
    dates = pd.DatetimeIndex(
        [
            pd.Timestamp("2021-03-12 00:00:00"),
            pd.Timestamp("2021-03-13 00:00:01"),
            pd.Timestamp("2021-03-15 00:00:00"),
            pd.Timestamp("2021-03-16 00:00:00"),
        ]
    ).tz_localize("America/New_York")
    result = add_time_idx_col(pd.DataFrame({"ds": dates}), freq="D")
    assert result["time_idx"].tolist() == [0, 1, 3, 4]

    with pytest.raises(ValueError, match="do not align"):
        add_time_idx_col(pd.DataFrame({"ds": pd.to_datetime(["2024-01-05", "2024-01-06"])}), freq="B")
    with pytest.raises(ValueError, match="Invalid frequency"):
        add_time_idx_col(pd.DataFrame({"ds": dates}), freq="not-a-frequency")


@pytest.mark.parametrize("freq", [None, "D", pd.DateOffset(days=1)])
@pytest.mark.parametrize(
    "dates,tz",
    [
        (["2024-01-01 23:59:59", "2024-01-03 00:00:01", "2024-01-05 00:00:00"], None),
        (["2024-01-02 00:00:01", "2024-01-02 23:59:59", "2024-01-05 00:00:00"], None),
        (["2024-03-09 23:59:59", "2024-03-11 00:00:01", "2024-03-13 00:00:00"], "America/New_York"),
        (["2024-11-02 23:59:59", "2024-11-04 00:00:01", "2024-11-06 00:00:00"], "America/New_York"),
    ],
)
def test_daily_time_idx_handles_jitter_across_midnight(freq, dates, tz):
    first, second, third = pd.DatetimeIndex(dates, tz=tz)
    frame = pd.DataFrame({"ds": [third, first, pd.NaT, second, first]}, index=[3, 1, 4, 2, 1])
    result = add_time_idx_col(frame, freq=freq)
    expected = pd.Series([3, 0, pd.NA, 1, 0], index=frame.index, dtype="Int64", name="time_idx")
    pd.testing.assert_series_equal(result["time_idx"], expected)


@pytest.mark.parametrize("freq", ["2D", pd.DateOffset(days=2)])
def test_explicit_multiday_grid_counts_steps_after_midnight_jitter(freq):
    dates = pd.DatetimeIndex(["2024-01-01 23:59:59", "2024-01-04 00:00:01", "2024-01-08 00:00:00"])
    result = add_time_idx_col(pd.DataFrame({"ds": dates}), freq=freq)
    assert result["time_idx"].tolist() == [0, 1, 3]

    off_grid = pd.DataFrame({"ds": [dates[0], pd.Timestamp("2024-01-03 00:00:01")]})
    with pytest.raises(ValueError, match="do not align"):
        add_time_idx_col(off_grid, freq=freq)


@pytest.mark.parametrize(
    "dates",
    [
        ["2024-01-01 23:59:59", "2024-01-02 00:00:01"],
        ["2024-01-01 23:59:59", "2024-01-03 01:00:00"],
        ["2024-01-01 23:59:59", "2024-01-02 23:20:00", "2024-01-04 00:40:00"],
    ],
)
def test_explicit_daily_grid_rejects_collisions_and_large_jitter_across_midnight(dates):
    with pytest.raises(ValueError, match="do not align"):
        add_time_idx_col(pd.DataFrame({"ds": pd.DatetimeIndex(dates)}), freq="D")


def test_explicit_month_start_frequency_validates_alignment_and_collisions():
    with pytest.raises(ValueError, match="do not align"):
        add_time_idx_col(pd.DataFrame({"ds": pd.to_datetime(["2024-01-05", "2024-01-06"])}), freq="MS")
    colliding = pd.DatetimeIndex([pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-01 12:00")])
    with pytest.raises(ValueError, match="do not align"):
        add_time_idx_col(pd.DataFrame({"ds": colliding}), freq="MS")

    jittered = pd.DatetimeIndex(["2024-01-01 00:00", "2024-02-01 12:00"])
    with pytest.raises(ValueError, match="do not align"):
        add_time_idx_col(pd.DataFrame({"ds": jittered}), freq="MS")

    dates = pd.date_range("2024-01-01", periods=3, freq="MS")
    result = add_time_idx_col(pd.DataFrame({"ds": dates}), freq="MS")
    assert result["time_idx"].tolist() == (dates.year * 12 + dates.month).tolist()


@pytest.mark.parametrize("start", ["2021-03-14 00:00", "2021-11-07 00:00"])
def test_explicit_hourly_frequency_preserves_dst_instants(start):
    dates = pd.date_range(start, periods=5, freq="h", tz="America/New_York")
    result = add_time_idx_col(pd.DataFrame({"ds": dates}), freq="h")
    assert result["time_idx"].tolist() == [0, 1, 2, 3, 4]
    assert result["time_idx"].dtype == pd.Int64Dtype()


def test_explicit_hourly_frequency_distinguishes_repeated_dst_hour():
    dates = pd.date_range("2021-11-07 00:00", periods=5, freq="h", tz="America/New_York")[1:3]
    result = add_time_idx_col(pd.DataFrame({"ds": dates}), freq="h")
    assert result["time_idx"].tolist() == [0, 1]


@pytest.mark.parametrize("minutes", [[0, 60], [0, 45, 75]])
@pytest.mark.parametrize(
    "offset", [pd.DateOffset(days=1, hours=-23), pd.DateOffset(days=1, minutes=-1425), pd.DateOffset(days=1, hour=1)]
)
def test_explicit_calendar_offsets_reject_repeated_or_reversed_wall_times(minutes, offset):
    start = pd.Timestamp("2021-11-07 05:00", tz="UTC")
    dates = (start + pd.to_timedelta(minutes, unit="min")).tz_convert("America/New_York")
    frame = pd.DataFrame({"ds": [*dates, pd.NaT, dates[0]]})
    with pytest.raises(ValueError, match="do not align"):
        add_time_idx_col(frame, freq=offset)

    elapsed = add_time_idx_col(frame, freq=pd.DateOffset(minutes=15))
    assert elapsed["time_idx"].tolist() == [*(minute // 15 for minute in minutes), pd.NA, 0]


@pytest.mark.parametrize(
    "start,offset",
    [
        ("2023-02-01", pd.DateOffset(months=1, days=-28, microseconds=1)),
        ("2024-01-01", pd.DateOffset(months=1, days=-31, nanoseconds=1)),
    ],
)
def test_explicit_cancelling_calendar_offsets_bound_missing_steps(monkeypatch, start, offset):
    import flaml.automl.data as data

    original = data._add_offset_once
    calls = 0
    monkeypatch.setattr(data, "_MAX_MISSING_OFFSET_STEPS", 8)

    def bounded_add(*args):
        nonlocal calls
        calls += 1
        assert calls <= 10
        return original(*args)

    monkeypatch.setattr(data, "_add_offset_once", bounded_add)
    dates = pd.date_range(start, periods=2, freq="D")
    # Older pandas can drop the nanosecond component of a mixed calendar offset.
    expected = "positive indexing interval" if dates[0] + offset == dates[0] else "too many missing steps"
    with pytest.raises(ValueError, match=expected):
        add_time_idx_col(pd.DataFrame({"ds": dates}), freq=offset)


def test_explicit_nanosecond_frequency_uses_bounded_indexing(monkeypatch):
    timestamps = pd.DatetimeIndex([pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-01 01:00")])
    real_date_range = pd.date_range

    def recording_date_range(*args, **kwargs):
        if "end" in kwargs or len(args) > 1:
            raise AssertionError("explicit frequency materialized a dense grid")
        assert int(kwargs.get("periods", 0)) <= len(timestamps)
        return real_date_range(*args, **kwargs)

    monkeypatch.setattr(pd, "date_range", recording_date_range)
    for offset in ("ns", pd.DateOffset(nanoseconds=1)):
        result = add_time_idx_col(pd.DataFrame({"ds": timestamps}), freq=offset)
        assert result["time_idx"].tolist() == [0, 3_600_000_000_000]
        assert result["time_idx"].dtype == pd.Int64Dtype()


def test_explicit_custom_business_day_preserves_holidays():
    offset = pd.offsets.CustomBusinessDay(holidays=["2024-01-15"])
    dates = pd.DatetimeIndex(["2024-01-12", "2024-01-16", "2024-01-17"])
    result = add_time_idx_col(pd.DataFrame({"ds": dates}), freq=offset)
    assert result["time_idx"].tolist() == [0, 1, 2]


def test_explicit_elapsed_hour_offset_is_not_a_calendar_day():
    dates = pd.DatetimeIndex([pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-02 12:00"), pd.Timestamp("2024-01-04")])
    result = add_time_idx_col(pd.DataFrame({"ds": dates}), freq=pd.offsets.Hour(36))
    assert result["time_idx"].tolist() == [0, 1, 2]


def test_explicit_hourly_frequency_keeps_missing_hour():
    dates = pd.date_range("2024-01-01", periods=5, freq=pd.offsets.Hour()).delete(2)
    result = add_time_idx_col(pd.DataFrame({"ds": dates}), freq=pd.offsets.Hour())
    assert result["time_idx"].tolist() == [0, 1, 3, 4]
    assert result["time_idx"].dtype == pd.Int64Dtype()


def test_jittered_week_and_month_calendar_steps():
    weekly = pd.DatetimeIndex(
        [
            pd.Timestamp("2021-01-01 00:00:00"),
            pd.Timestamp("2021-01-08 00:00:01"),
            pd.Timestamp("2021-01-15 00:00:00"),
        ]
    )
    assert add_time_idx_col(pd.DataFrame({"ds": weekly}))["time_idx"].tolist() == [0, 1, 2]

    month_ends = pd.DatetimeIndex(
        [
            pd.Timestamp("2021-01-31 00:00:00"),
            pd.Timestamp("2021-02-28 00:00:01"),
            pd.Timestamp("2021-04-30 00:00:00"),
            pd.Timestamp("2021-05-31 00:00:00"),
        ]
    )
    assert add_time_idx_col(pd.DataFrame({"ds": month_ends}))["time_idx"].tolist() == [0, 1, 3, 4]


def test_infer_freq_receives_datetime_index(monkeypatch):
    seen = []
    real_infer_freq = pd.infer_freq

    def recording_infer_freq(values):
        seen.append(values)
        return real_infer_freq(values)

    monkeypatch.setattr("flaml.automl.data.pd.infer_freq", recording_infer_freq)
    dates = pd.date_range("2021-03-12", periods=4, freq="D", tz="America/New_York")
    result = add_time_idx_col(pd.DataFrame({"ds": dates}))
    assert seen and isinstance(seen[0], pd.DatetimeIndex)
    assert result["time_idx"].tolist() == [0, 1, 2, 3]


@pytest.mark.parametrize(
    "dates",
    [
        ["1800-01-01", "2200-01-01"],
        ["1800-01-01", "2200-01-02"],
    ],
)
def test_wide_timestamp_span_does_not_overflow(dates):
    result = add_time_idx_col(pd.DataFrame({"ds": pd.to_datetime(dates)}))
    assert result["time_idx"].tolist() == [0, 1]


def test_nanosecond_precision_is_preserved():
    timestamps = pd.DatetimeIndex([pd.Timestamp("2021-01-01"), pd.Timestamp("2021-05-01") + pd.Timedelta(3, "ns")])
    result = add_time_idx_col(pd.DataFrame({"ds": timestamps}))
    assert result["time_idx"].tolist() == [0, 1]


def test_fine_subsecond_grid_uses_int64_result():
    base = pd.Timestamp("2021-01-01")
    offsets = [0, 1000, 3600000001000, 7200000001000]
    timestamps = [base + pd.Timedelta(ns, unit="ns") for ns in offsets]
    result = add_time_idx_col(pd.DataFrame({"ds": timestamps}))
    assert result["time_idx"].tolist() == [0, 1, 3600000001, 7200000001]
    assert result["time_idx"].dtype == pd.Int64Dtype()


def test_explicit_frequency_validates_singleton():
    singleton = pd.DataFrame({"ds": pd.to_datetime(["2024-01-01"])})
    with pytest.raises(ValueError, match="Invalid frequency"):
        add_time_idx_col(singleton, freq="not-a-frequency")
    with pytest.raises(ValueError, match="Invalid frequency"):
        add_time_idx_col(pd.DataFrame({"ds": pd.to_datetime([None, None])}), freq="not-a-frequency")
    all_missing = add_time_idx_col(pd.DataFrame({"ds": pd.to_datetime([None, None])}), freq="D")
    assert all_missing["time_idx"].isna().all()
    assert all_missing["time_idx"].dtype == pd.Int64Dtype()

    with pytest.raises(ValueError, match="do not align"):
        add_time_idx_col(pd.DataFrame({"ds": pd.to_datetime(["2024-01-05"])}), freq="MS")
    aligned = add_time_idx_col(singleton, freq="MS")
    assert aligned["time_idx"].tolist() == [2024 * 12 + 1]

    with pytest.raises(ValueError, match="do not align"):
        add_time_idx_col(pd.DataFrame({"ds": pd.to_datetime(["2024-01-15"])}), freq=pd.offsets.MonthEnd())
    month_end = add_time_idx_col(pd.DataFrame({"ds": pd.to_datetime(["2024-01-31"])}), freq=pd.offsets.MonthEnd())
    assert month_end["time_idx"].tolist() == [0]

    daily = add_time_idx_col(pd.DataFrame({"ds": pd.to_datetime(["2024-01-01 07:00:00"])}), freq="D")
    assert daily["time_idx"].tolist() == [0]
    monthly = add_time_idx_col(singleton, freq=pd.DateOffset(months=1))
    assert monthly["time_idx"].tolist() == [0]

    with pytest.raises(ValueError, match="positive indexing interval"):
        add_time_idx_col(singleton, freq=pd.DateOffset(months=-1))
    with pytest.raises(ValueError, match="positive indexing interval"):
        add_time_idx_col(singleton, freq=pd.DateOffset(months=1, days=-40))

    month_end_singleton = pd.DataFrame({"ds": pd.to_datetime(["2024-01-31"])})
    for offset in (
        pd.DateOffset(days=1) * 0,
        pd.DateOffset(hours=1) * 0,
        pd.offsets.MonthEnd(0),
        pd.offsets.MonthEnd(-1),
        pd.offsets.MonthBegin(0),
        pd.offsets.Week(0),
        pd.offsets.BusinessHour(0),
    ):
        with pytest.raises(ValueError, match="positive indexing interval"):
            add_time_idx_col(month_end_singleton if isinstance(offset, pd.offsets.MonthEnd) else singleton, freq=offset)


@pytest.mark.parametrize(
    "offset",
    [
        pd.offsets.Hour(0),
        pd.offsets.Hour(-2),
        pd.offsets.Day(0),
        pd.offsets.Day(-1),
        pd.DateOffset(days=-1),
        pd.DateOffset(hours=-1),
        pd.DateOffset(months=-1),
        pd.DateOffset(months=1, days=-40),
        pd.offsets.MonthEnd(-1),
        pd.offsets.MonthBegin(0),
        pd.offsets.Week(-1),
        pd.offsets.BusinessHour(0),
    ],
)
def test_explicit_nonpositive_offsets_are_rejected(offset):
    dates = pd.date_range("2024-01-01", periods=3, freq="D")
    with pytest.raises(ValueError, match="positive indexing interval"):
        add_time_idx_col(pd.DataFrame({"ds": dates}), freq=offset)


def test_explicit_nonpositive_offsets_take_precedence_over_alignment():
    jittered = pd.DatetimeIndex(["2024-01-01 00:00:00", "2024-01-02 12:00:00"])
    for offset in (pd.offsets.Day(-1), pd.DateOffset(days=-1), pd.DateOffset(months=-1)):
        with pytest.raises(ValueError, match="positive indexing interval"):
            add_time_idx_col(pd.DataFrame({"ds": jittered}), freq=offset)

    misaligned = pd.DatetimeIndex(["2024-01-15 00:30:00"])
    for offset in (
        pd.offsets.MonthEnd(0),
        pd.offsets.MonthEnd(-1),
        pd.offsets.Week(0),
        pd.offsets.BusinessHour(0),
    ):
        with pytest.raises(ValueError, match="positive indexing interval"):
            add_time_idx_col(pd.DataFrame({"ds": misaligned}), freq=offset)


def test_explicit_generic_offset_stalling_after_positive_step_is_rejected():
    offset = pd.DateOffset(months=1, days=-29)
    dates = pd.DatetimeIndex(["2024-01-15", "2024-02-15"])
    with pytest.raises(ValueError, match="positive indexing interval"):
        add_time_idx_col(pd.DataFrame({"ds": dates}), freq=offset)


def test_explicit_offsets_reject_off_grid_timestamps():
    hourly = pd.DatetimeIndex(["2024-01-01 00:00:00", "2024-01-01 01:30:00"])
    with pytest.raises(ValueError, match="do not align"):
        add_time_idx_col(pd.DataFrame({"ds": hourly}), freq="h")

    days = pd.DatetimeIndex(["2024-01-01", "2024-01-02", "2024-01-03"])
    with pytest.raises(ValueError, match="do not align"):
        add_time_idx_col(pd.DataFrame({"ds": days}), freq=pd.offsets.Day(2))

    same_day = pd.DatetimeIndex(["2024-01-01 00:00:00", "2024-01-01 00:30:00"])
    with pytest.raises(ValueError, match="do not align"):
        add_time_idx_col(pd.DataFrame({"ds": same_day}), freq=pd.DateOffset(days=1))

    month_ends = pd.DatetimeIndex(["2024-01-31 00:00:00", "2024-02-29 12:00:00", "2024-04-30 00:00:00"])
    with pytest.raises(ValueError, match="do not align"):
        add_time_idx_col(pd.DataFrame({"ds": month_ends}), freq=pd.offsets.MonthEnd())

    colliding_month_end = pd.DatetimeIndex(["2024-01-31 00:00:00", "2024-01-31 00:30:00"])
    with pytest.raises(ValueError, match="do not align"):
        add_time_idx_col(pd.DataFrame({"ds": colliding_month_end}), freq=pd.offsets.MonthEnd())


def test_explicit_daily_frequency_rejects_substantial_time_jitter():
    jittered = pd.DatetimeIndex(["2024-01-01 00:00:00", "2024-01-02 12:00:00", "2024-01-04 00:00:00"])
    for frequency in ("D", pd.offsets.Day(), pd.DateOffset(days=1)):
        with pytest.raises(ValueError, match="do not align"):
            add_time_idx_col(pd.DataFrame({"ds": jittered}), freq=frequency)

    small_jitter = pd.DatetimeIndex(["2024-01-01 00:00:00", "2024-01-02 00:30:00", "2024-01-04 00:10:00"])
    result = add_time_idx_col(pd.DataFrame({"ds": small_jitter}), freq=pd.DateOffset(days=1))
    assert result["time_idx"].tolist() == [0, 1, 3]


@pytest.mark.parametrize("offset", [pd.DateOffset(hours=1), pd.DateOffset(minutes=15)])
def test_explicit_generic_intraday_offset_preserves_time(offset):
    dates = pd.date_range("2024-01-01 12:34:00", periods=4, freq=offset)
    result = add_time_idx_col(pd.DataFrame({"ds": dates}), freq=offset)
    assert result["time_idx"].tolist() == [0, 1, 2, 3]
    assert result["time_idx"].dtype == pd.Int64Dtype()


@pytest.mark.parametrize(
    ("offset", "off_grid_gap"),
    [
        (pd.DateOffset(), pd.Timedelta(hours=12)),
        (pd.DateOffset(2), pd.Timedelta(days=1)),
    ],
)
def test_explicit_default_dateoffset_uses_day_components(offset, off_grid_gap):
    dates = pd.date_range("2024-01-31", periods=4, freq=offset)
    result = add_time_idx_col(pd.DataFrame({"ds": dates}), freq=offset)
    assert result["time_idx"].tolist() == [0, 1, 2, 3]
    assert result["time_idx"].dtype == pd.Int64Dtype()

    off_grid = pd.DatetimeIndex([dates[0], dates[0] + off_grid_gap])
    with pytest.raises(ValueError, match="do not align"):
        add_time_idx_col(pd.DataFrame({"ds": off_grid}), freq=offset)


@pytest.mark.parametrize(
    ("offset", "step"),
    [
        (pd.DateOffset(hours=1.5), pd.Timedelta(hours=1.5)),
        (pd.DateOffset(n=2, hours=1.5), pd.Timedelta(hours=3)),
    ],
)
def test_explicit_fractional_dateoffset_preserves_step(offset, step):
    dates = pd.date_range("2024-01-31", periods=4, freq=offset)
    assert all(dates[index + 1] - dates[index] == step for index in range(len(dates) - 1))
    result = add_time_idx_col(pd.DataFrame({"ds": dates}), freq=offset)
    assert result["time_idx"].tolist() == [0, 1, 2, 3]
    assert result["time_idx"].dtype == pd.Int64Dtype()

    off_grid = pd.DatetimeIndex([dates[0], dates[0] + pd.Timedelta(hours=1)])
    with pytest.raises(ValueError, match="do not align"):
        add_time_idx_col(pd.DataFrame({"ds": off_grid}), freq=offset)


@pytest.mark.parametrize(
    "offset",
    [pd.DateOffset(months=1, hours=1.5), pd.DateOffset(days=1, hours=1.5)],
)
def test_explicit_fractional_calendar_offset_uses_original_arithmetic(offset):
    dates = pd.date_range("2024-01-31", periods=4, freq=offset)
    result = add_time_idx_col(pd.DataFrame({"ds": dates}), freq=offset)
    assert result["time_idx"].tolist() == [0, 1, 2, 3]


@pytest.mark.parametrize(
    "offset,hours",
    [
        (pd.DateOffset(days=0.5), 12),
        (pd.DateOffset(days=1.5), 36),
        (pd.DateOffset(weeks=0.5), 84),
        (pd.DateOffset(days=1.5, hours=1.5), 37.5),
    ],
)
def test_explicit_fractional_days_preserve_wall_clock_duration(offset, hours):
    start = pd.DatetimeIndex(["2024-01-01 00:00", "2024-01-01 12:34"])
    second = start + offset
    third = second + offset
    assert (second - start == pd.Timedelta(hours=hours)).all()
    for dates in zip(start, second, third):
        result = add_time_idx_col(pd.DataFrame({"ds": dates}), freq=offset)
        assert result["time_idx"].tolist() == [0, 1, 2]
        off_grid = [dates[0], dates[0] + pd.Timedelta(hours=int(hours) - 1)]
        with pytest.raises(ValueError, match="do not align"):
            add_time_idx_col(pd.DataFrame({"ds": off_grid}), freq=offset)


@pytest.mark.parametrize(
    "offset",
    [
        pd.DateOffset(days=1, weekday=0),
        pd.DateOffset(days=1, hour=9),
        pd.DateOffset(hours=1, minute=0),
        pd.DateOffset(days=1, normalize=True),
        pd.offsets.BusinessDay(offset=pd.Timedelta(minutes=30)),
        pd.offsets.BusinessDay(offset=pd.Timedelta(hours=1)),
        pd.offsets.BusinessDay(offset=pd.Timedelta(days=1)),
    ],
)
def test_explicit_offsets_preserve_repeated_pandas_arithmetic(offset):
    start = pd.Timestamp("2024-01-01 12:34")
    dates = [start]
    for _ in range(5):
        dates.append(dates[-1] + offset)
    frame = pd.DataFrame({"ds": [dates[2], pd.NaT, dates[0], dates[5], dates[2], dates[1]]})
    result = add_time_idx_col(frame, freq=offset)
    assert result["time_idx"].tolist() == [2, pd.NA, 0, 5, 2, 1]

    off_grid = pd.DataFrame({"ds": [start, dates[1] + pd.Timedelta(minutes=1)]})
    with pytest.raises(ValueError, match="do not align"):
        add_time_idx_col(off_grid, freq=offset)


def test_explicit_offset_rejects_invalid_replacements_and_anchors():
    monday = pd.Timestamp("2024-01-01")
    with pytest.raises(ValueError, match="do not align"):
        frame = pd.DataFrame({"ds": [monday, monday + pd.Timedelta(days=1)]})
        add_time_idx_col(frame, freq=pd.DateOffset(days=1, weekday=0))
    with pytest.raises(ValueError, match="do not align"):
        add_time_idx_col(frame, freq=pd.DateOffset(days=1.5))
    with pytest.raises(ValueError, match="positive indexing interval"):
        add_time_idx_col(pd.DataFrame({"ds": [monday]}), freq=pd.DateOffset(hours=1, normalize=True))
    with pytest.raises(ValueError, match="do not align"):
        add_time_idx_col(pd.DataFrame({"ds": [pd.Timestamp("2024-01-06")]}), freq="B+1h")


def test_explicit_generic_hour_offset_preserves_dst_instants():
    dates = pd.date_range("2021-11-07 00:00", periods=5, freq="h", tz="America/New_York")
    result = add_time_idx_col(pd.DataFrame({"ds": dates}), freq=pd.DateOffset(hours=1))
    assert result["time_idx"].tolist() == [0, 1, 2, 3, 4]


def test_explicit_generic_day_and_hour_offset_preserves_time():
    offset = pd.DateOffset(days=1, hours=2)
    dates = pd.date_range("2024-01-01 12:34:00", periods=4, freq=offset)
    result = add_time_idx_col(pd.DataFrame({"ds": dates}), freq=offset)
    assert result["time_idx"].tolist() == [0, 1, 2, 3]


@pytest.mark.parametrize("offset", [pd.DateOffset(months=1), pd.DateOffset(months=1, hours=2)])
def test_explicit_generic_month_offset_preserves_time_of_day(offset):
    dates = pd.date_range("2024-01-31 12:34:00", periods=5, freq=offset)
    result = add_time_idx_col(pd.DataFrame({"ds": dates}), freq=offset)
    assert result["time_idx"].tolist() == [0, 1, 2, 3, 4]


def test_explicit_generic_month_offset_rejects_off_grid_and_colliding_times():
    offset = pd.DateOffset(months=1)
    jittered = pd.DatetimeIndex(["2024-01-31 00:00:00", "2024-02-29 12:00:00", "2024-04-29 00:00:00"])
    with pytest.raises(ValueError, match="do not align"):
        add_time_idx_col(pd.DataFrame({"ds": jittered}), freq=offset)

    colliding = pd.DatetimeIndex(["2024-01-31 00:00:00", "2024-01-31 00:30:00"])
    with pytest.raises(ValueError, match="do not align"):
        add_time_idx_col(pd.DataFrame({"ds": colliding}), freq=offset)

    off_grid = pd.DatetimeIndex(["2024-01-31", "2024-02-28"])
    with pytest.raises(ValueError, match="do not align"):
        add_time_idx_col(pd.DataFrame({"ds": off_grid}), freq=offset)


@pytest.mark.parametrize("offset", [pd.offsets.BusinessHour(), pd.offsets.CustomBusinessHour()])
def test_explicit_business_hour_preserves_intraday_grid(offset):
    dates = pd.date_range("2024-01-01 09:00", periods=10, freq=offset)
    result = add_time_idx_col(pd.DataFrame({"ds": dates}), freq=offset)
    assert result["time_idx"].tolist() == list(range(len(dates)))


@pytest.mark.parametrize("offset_type", [pd.offsets.BusinessHour, pd.offsets.CustomBusinessHour])
def test_explicit_normalized_overnight_business_hour_rejects_nonadvancing_offset(offset_type):
    offset = offset_type(start="17:00", end="09:00", normalize=True)
    anchor = pd.Timestamp("2024-01-02")
    for dates in ([anchor], [anchor, pd.Timestamp("2024-01-03")]):
        with pytest.raises(ValueError, match="positive indexing interval"):
            add_time_idx_col(pd.DataFrame({"ds": dates}), freq=offset)


@pytest.mark.parametrize("offset_type", [pd.offsets.BusinessHour, pd.offsets.CustomBusinessHour])
def test_explicit_normalized_overnight_business_hour_advances_sequentially(offset_type):
    offset = offset_type(n=24, start="17:00", end="09:00", normalize=True)
    dates = [pd.Timestamp("2024-01-02", tz="America/New_York")]
    for _ in range(3):
        dates.append(dates[-1] + offset)
    for frame, expected in ((dates, [0, 1, 2, 3]), (dates[::2], [0, 2])):
        result = add_time_idx_col(pd.DataFrame({"ds": frame}), freq=offset)
        assert result["time_idx"].tolist() == expected


@pytest.mark.parametrize("start", ["2024-01-31", "2024-01-30", "2023-01-31"])
def test_explicit_generic_month_offset_uses_sequential_stepping(start):
    offset = pd.DateOffset(months=1)
    dates = pd.date_range(start, periods=6, freq=offset)
    result = add_time_idx_col(pd.DataFrame({"ds": dates}), freq=offset)
    assert result["time_idx"].tolist() == [0, 1, 2, 3, 4, 5]

    frame = pd.DataFrame({"ds": list(dates) * 2, "group": ["a"] * 6 + ["b"] * 6}).sample(frac=1, random_state=0)
    panel = add_time_idx_col(frame, freq=offset)
    assert panel.groupby("ds")["time_idx"].nunique().eq(1).all()
    assert panel.groupby("ds")["time_idx"].first().tolist() == [0, 1, 2, 3, 4, 5]


@pytest.mark.parametrize("multiplier", [1, 2, 3])
def test_explicit_generic_month_offset_respects_multiplier(multiplier):
    offset = pd.DateOffset(months=1) * multiplier
    dates = pd.date_range("2024-01-31", periods=6, freq=offset)
    result = add_time_idx_col(pd.DataFrame({"ds": dates}), freq=offset)
    assert result["time_idx"].tolist() == [0, 1, 2, 3, 4, 5]

    sparse = dates[[0, 2, 5]]
    sparse_result = add_time_idx_col(pd.DataFrame({"ds": sparse}), freq=offset)
    assert sparse_result["time_idx"].tolist() == [0, 2, 5]


def test_explicit_generic_month_offset_handles_sparse_gaps():
    offset = pd.DateOffset(months=1)
    dates = pd.date_range("2024-01-31", periods=5, freq=offset)
    sparse = dates.delete(1)
    result = add_time_idx_col(pd.DataFrame({"ds": sparse}), freq=offset)
    assert result["time_idx"].tolist() == [0, 2, 3, 4]


def test_explicit_generic_year_offset_clamps_leap_day():
    offset = pd.DateOffset(years=1)
    dates = pd.date_range("2024-02-29", periods=5, freq=offset)
    result = add_time_idx_col(pd.DataFrame({"ds": dates}), freq=offset)
    assert result["time_idx"].tolist() == [0, 1, 2, 3, 4]
    assert dates[1] == pd.Timestamp("2025-02-28")
    assert dates[4] == pd.Timestamp("2028-02-28")


def test_explicit_generic_combined_month_and_day_offset_is_sequential():
    offset = pd.DateOffset(months=1, days=1)
    dates = pd.date_range("2024-01-30", periods=8, freq=offset)
    result = add_time_idx_col(pd.DataFrame({"ds": dates}), freq=offset)
    assert result["time_idx"].tolist() == list(range(len(dates)))


@pytest.mark.parametrize("year", [2023, 2024])
@pytest.mark.parametrize(
    "frequency",
    [
        pd.offsets.MonthEnd().freqstr,
        pd.offsets.MonthEnd(),
        pd.offsets.BMonthEnd(),
        pd.offsets.QuarterEnd(),
        pd.offsets.SemiMonthEnd(),
        pd.DateOffset(months=1),
    ],
)
def test_explicit_monthly_offsets_cover_month_length_edges(year, frequency):
    offset = pd.tseries.frequencies.to_offset(frequency)
    for month in range(1, 13):
        start = pd.Timestamp(year=year, month=month, day=calendar.monthrange(year, month)[1])
        dates = pd.date_range(start, periods=13, freq=offset)
        result = add_time_idx_col(pd.DataFrame({"ds": dates}), freq=offset)
        assert result["time_idx"].tolist() == list(range(len(dates)))


@pytest.mark.parametrize("year", [2023, 2024])
def test_inferred_month_end_time_idx_covers_month_length_edges(year):
    dates = pd.date_range(f"{year}-01-31", periods=12, freq=pd.offsets.MonthEnd())
    result = add_time_idx_col(pd.DataFrame({"ds": dates}))
    assert result["time_idx"].tolist() == list(range(12))


def test_explicit_generic_month_offset_handles_wide_span(monkeypatch):
    offset = pd.DateOffset(months=1)
    dates = pd.date_range("1700-01-31", periods=4801, freq=offset)
    sparse = pd.DatetimeIndex([dates[0], dates[-1]])
    real_date_range = pd.date_range

    def recording_date_range(*args, **kwargs):
        assert "end" not in kwargs
        assert int(kwargs.get("periods", 0)) <= 2
        return real_date_range(*args, **kwargs)

    monkeypatch.setattr(pd, "date_range", recording_date_range)
    result = add_time_idx_col(pd.DataFrame({"ds": sparse}), freq=offset)
    assert result["time_idx"].tolist() == [0, 4800]


def test_explicit_anchored_month_offset_handles_sparse_wide_span(monkeypatch):
    offset = pd.offsets.MonthEnd()
    dates = pd.date_range("1700-01-31", periods=4801, freq=offset)
    sparse = pd.DatetimeIndex([dates[0], dates[-1]])
    real_date_range = pd.date_range

    def recording_date_range(*args, **kwargs):
        assert "end" not in kwargs
        assert int(kwargs.get("periods", 0)) <= 2
        return real_date_range(*args, **kwargs)

    monkeypatch.setattr(pd, "date_range", recording_date_range)
    result = add_time_idx_col(pd.DataFrame({"ds": sparse}), freq=offset)
    assert result["time_idx"].tolist() == [0, 4800]
