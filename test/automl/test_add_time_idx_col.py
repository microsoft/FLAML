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


def test_explicit_month_start_frequency_validates_alignment_and_collisions():
    with pytest.raises(ValueError, match="do not align"):
        add_time_idx_col(pd.DataFrame({"ds": pd.to_datetime(["2024-01-05", "2024-01-06"])}), freq="MS")
    colliding = pd.DatetimeIndex([pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-01 12:00")])
    with pytest.raises(ValueError, match="do not align"):
        add_time_idx_col(pd.DataFrame({"ds": colliding}), freq="MS")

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


def test_explicit_nanosecond_frequency_uses_bounded_indexing(monkeypatch):
    timestamps = pd.DatetimeIndex([pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-01 01:00")])
    real_date_range = pd.date_range

    def recording_date_range(*args, **kwargs):
        if "end" in kwargs or len(args) > 1:
            raise AssertionError("explicit frequency materialized a dense grid")
        assert int(kwargs.get("periods", 0)) <= len(timestamps)
        return real_date_range(*args, **kwargs)

    monkeypatch.setattr(pd, "date_range", recording_date_range)
    result = add_time_idx_col(pd.DataFrame({"ds": timestamps}), freq="ns")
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
