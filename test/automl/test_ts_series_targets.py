import numpy as np
import pandas as pd
import pytest

from flaml import AutoML
from flaml.automl.time_series.ts_data import TimeSeriesDataset, normalize_ts_data


@pytest.mark.parametrize("name", [None, "other_name", "sales"])
@pytest.mark.parametrize("index_kind", ["default", "offset", "datetime"])
@pytest.mark.parametrize("target_names", ["sales", ["sales"]])
def test_series_targets_use_requested_name_without_mutating_inputs(name, index_kind, target_names):
    features = pd.DataFrame({"ds": pd.date_range("2024-01-01", periods=4)})
    if index_kind == "offset":
        features.index += 100
    elif index_kind == "datetime":
        features.index = features.ds
    target = pd.Series([1.0, 2.0, 3.0, 4.0], name=name, index=[10, 11, 12, 13])
    original_features = features.copy(deep=True)
    original_target = target.copy(deep=True)

    combined = TimeSeriesDataset.to_dataframe(features, target, target_names, "ds")

    expected = features.copy()
    expected["sales"] = target.to_numpy()
    pd.testing.assert_frame_equal(combined, expected)
    pd.testing.assert_frame_equal(features, original_features)
    pd.testing.assert_series_equal(target, original_target)
    dataset = TimeSeriesDataset(combined, "ds", "sales")
    assert dataset.y_train.tolist() == target.tolist()
    assert dataset.X_train.columns.tolist() == ["ds"]


@pytest.mark.parametrize("name", [None, "sales"])
@pytest.mark.parametrize("entry_point", ["to_dataframe", "normalize_ts_data"])
def test_series_target_requires_explicit_target_names(name, entry_point):
    features = pd.DataFrame({"ds": pd.date_range("2024-01-01", periods=4)})
    target = pd.Series([1.0, 2.0, 3.0, 4.0], name=name)
    original_features = features.copy(deep=True)
    original_target = target.copy(deep=True)

    with pytest.raises(ValueError, match="target_names must be provided"):
        if entry_point == "to_dataframe":
            TimeSeriesDataset.to_dataframe(features, target, None, "ds")
        else:
            normalize_ts_data(features, None, "ds", target)

    pd.testing.assert_frame_equal(features, original_features)
    pd.testing.assert_series_equal(target, original_target)


@pytest.mark.parametrize("target_names", ["sales", ["sales"]])
def test_array_targets_use_requested_name(target_names):
    features = pd.DataFrame({"ds": pd.date_range("2024-01-01", periods=4)})
    target = np.arange(4, dtype=float)

    combined = TimeSeriesDataset.to_dataframe(features, target, target_names, "ds")

    expected = features.copy()
    expected["sales"] = target
    pd.testing.assert_frame_equal(combined, expected)


@pytest.mark.parametrize("separate_target", [False, True])
def test_normalization_allows_existing_target_columns_without_target_names(separate_target):
    features = pd.DataFrame({"ds": pd.date_range("2024-01-01", periods=4)})
    target = pd.DataFrame({"sales": np.arange(4, dtype=float)})
    expected = features.join(target)

    if separate_target:
        combined = normalize_ts_data(features, None, "ds", target)
    else:
        combined = normalize_ts_data(expected.copy(), None, "ds")

    pd.testing.assert_frame_equal(combined, expected)


def _fit_forecast(target):
    pytest.importorskip("statsmodels")
    train = pd.DataFrame({"ds": pd.date_range("2024-01-01", periods=20), "sales": np.arange(20, dtype=float)})
    features = pd.DataFrame({"ds": pd.date_range("2024-01-21", periods=3)})
    automl = AutoML()
    automl.fit(
        dataframe=train,
        label="sales",
        X_val=features,
        y_val=target,
        task="ts_forecast",
        period=3,
        estimator_list=["naive"],
        metric="mae",
        max_iter=2,
        time_budget=10,
        retrain_full=False,
        mlflow_logging=False,
        verbose=0,
    )

    return automl.predict(features), automl.best_loss


@pytest.fixture(scope="module")
def forecast_reference():
    predictions, loss = _fit_forecast(np.array([100.0, 110.0, 120.0]))
    assert np.isfinite(loss)
    # The naive forecast repeats the final training value, 19. These validation
    # labels give MAE 91, unlike the internal training-tail holdout.
    np.testing.assert_allclose(predictions, [19.0, 19.0, 19.0])
    assert loss == pytest.approx(91.0)
    return predictions, loss


@pytest.mark.parametrize("name", [None, "other_name", "sales"])
def test_automl_forecast_accepts_validation_series_name(name, forecast_reference):
    target = pd.Series([100.0, 110.0, 120.0], name=name)
    original_target = target.copy(deep=True)
    predictions, loss = _fit_forecast(target)

    np.testing.assert_allclose(predictions, forecast_reference[0])
    assert loss == pytest.approx(forecast_reference[1])
    pd.testing.assert_series_equal(target, original_target)
