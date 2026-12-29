"""Offline energy data for the multivariate forecasting tests."""

import numpy as np
import pandas as pd


def daily_energy_data(df):
    df = df.assign(timeStamp=pd.to_datetime(df["timeStamp"]).dt.floor("D"))
    daily = df.groupby("timeStamp", as_index=False).mean(numeric_only=True)
    daily[["temp", "precip"]] = daily[["temp", "precip"]].ffill()
    return daily.dropna(subset=["demand"])


def load_multi_dataset():
    """Provide multiple seasons for training and the 180-day holdout."""
    rng = np.random.default_rng(42)
    timestamps = pd.date_range("2019-01-01", periods=3 * 365 * 2, freq="12h")
    days = np.arange(len(timestamps)) / 2
    temp = 15 - 10 * np.cos(2 * np.pi * days / 365) + rng.normal(0, 3, len(timestamps))
    precip = rng.exponential(size=len(timestamps))
    demand = 100 + 2 * np.abs(temp - 18) + precip + rng.normal(size=len(timestamps))
    return daily_energy_data(pd.DataFrame({"timeStamp": timestamps, "demand": demand, "temp": temp, "precip": precip}))
