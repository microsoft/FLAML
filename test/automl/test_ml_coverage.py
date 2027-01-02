"""Tests to improve coverage for flaml/automl/ml.py."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import precision_recall_curve, roc_curve

from flaml.automl.ml import (
    default_cv_score_agg_func,
    get_y_pred,
    is_in_sklearn_metric_name_set,
    is_min_metric,
    metric_loss_score,
    multi_class_curves,
    sklearn_metric_loss_score,
    to_numpy,
)


class TestImportFallbacks:
    """Cover import fallback branches (lines 31-37)."""

    def test_sklearn_metrics_available(self):
        """Lines 31-32: sklearn metrics imported."""
        from sklearn.metrics import accuracy_score

        assert callable(accuracy_score)

    def test_featurization_import(self):
        """Lines 34-37: Featurization import attempted."""
        from flaml.automl import ml as _mod

        # Featurization may or may not be available
        assert hasattr(_mod, "Featurization")


class TestIsInSklearnMetricNameSet:
    def test_standard_metrics(self):
        """Line 192: is_in_sklearn_metric_name_set."""
        assert is_in_sklearn_metric_name_set("accuracy")
        assert is_in_sklearn_metric_name_set("r2")
        assert is_in_sklearn_metric_name_set("ndcg")
        assert is_in_sklearn_metric_name_set("ndcg@5")
        assert not is_in_sklearn_metric_name_set("unknown_metric")


class TestIsMinMetric:
    def test_min_metrics(self):
        assert is_min_metric("rmse")
        assert is_min_metric("mae")
        assert is_min_metric("log_loss")
        assert not is_min_metric("accuracy")


class TestSklearnMetricLossScore:
    """Cover various branches in sklearn_metric_loss_score (lines 282-296)."""

    def test_ndcg_with_k(self):
        """Cover lines 282-294: ndcg@k with groups."""
        y_true = [3, 2, 1, 0, 3, 2]
        y_pred = [3.1, 2.1, 0.9, 0.1, 2.9, 2.0]
        groups = [0, 0, 0, 1, 1, 1]
        score = sklearn_metric_loss_score("ndcg@3", y_true, y_pred, groups=groups)
        assert isinstance(score, float)

    def test_ndcg_without_k(self):
        """Cover line 296: ndcg without @k."""
        y_true = [3, 2, 1, 0]
        y_pred = [3.0, 2.0, 1.0, 0.0]
        score = sklearn_metric_loss_score("ndcg", y_true, y_pred)
        assert isinstance(score, float)

    def test_accuracy(self):
        y_true = [0, 1, 1, 0]
        y_pred = [0, 1, 1, 0]
        score = sklearn_metric_loss_score("accuracy", y_true, y_pred)
        assert score == 0.0  # perfect => 1 - 1 = 0

    def test_r2(self):
        y_true = [1.0, 2.0, 3.0]
        y_pred = [1.0, 2.0, 3.0]
        score = sklearn_metric_loss_score("r2", y_true, y_pred)
        assert score == pytest.approx(0.0, abs=1e-10)

    def test_rmse(self):
        y_true = [1.0, 2.0, 3.0]
        y_pred = [1.0, 2.0, 3.0]
        score = sklearn_metric_loss_score("rmse", y_true, y_pred)
        assert score == 0.0

    def test_mae(self):
        y_true = [1.0, 2.0, 3.0]
        y_pred = [1.5, 2.5, 3.5]
        score = sklearn_metric_loss_score("mae", y_true, y_pred)
        assert score == pytest.approx(0.5)

    def test_log_loss(self):
        y_true = [0, 1, 0, 1]
        y_pred = [[0.9, 0.1], [0.1, 0.9], [0.8, 0.2], [0.2, 0.8]]
        score = sklearn_metric_loss_score("log_loss", y_pred, y_true, labels=[0, 1])
        assert score > 0

    def test_f1(self):
        y_true = [0, 1, 1, 0]
        y_pred = [0, 1, 0, 0]
        score = sklearn_metric_loss_score("f1", y_true, y_pred)
        assert 0 <= score <= 1

    def test_micro_f1(self):
        y_true = [0, 1, 2, 0]
        y_pred = [0, 1, 2, 0]
        score = sklearn_metric_loss_score("micro_f1", y_true, y_pred)
        assert score == 0.0

    def test_macro_f1(self):
        y_true = [0, 1, 2, 0]
        y_pred = [0, 1, 2, 0]
        score = sklearn_metric_loss_score("macro_f1", y_true, y_pred)
        assert score == 0.0

    def test_mape(self):
        y_true = [1.0, 2.0, 3.0]
        y_pred = [1.1, 2.2, 3.3]
        score = sklearn_metric_loss_score("mape", y_true, y_pred)
        assert score > 0

    def test_mse(self):
        y_true = [1.0, 2.0, 3.0]
        y_pred = [1.0, 2.0, 3.0]
        score = sklearn_metric_loss_score("mse", y_true, y_pred)
        assert score == 0.0

    def test_ap(self):
        y_true = [0, 1, 1, 0]
        y_pred = [0.1, 0.9, 0.8, 0.2]
        score = sklearn_metric_loss_score("ap", y_pred, y_true)
        assert 0 <= score <= 1

    def test_roc_auc_ovr(self):
        """Cover roc_auc_ovr branch."""
        y_true = [0, 1, 2, 0, 1, 2]
        y_pred = np.array(
            [
                [0.8, 0.1, 0.1],
                [0.1, 0.8, 0.1],
                [0.1, 0.1, 0.8],
                [0.7, 0.2, 0.1],
                [0.2, 0.7, 0.1],
                [0.1, 0.2, 0.7],
            ]
        )
        score = sklearn_metric_loss_score("roc_auc_ovr", y_pred, y_true)
        assert isinstance(score, float)

    def test_roc_auc_ovo(self):
        """Cover roc_auc_ovo branch."""
        y_true = [0, 1, 2, 0, 1, 2]
        y_pred = np.array(
            [
                [0.8, 0.1, 0.1],
                [0.1, 0.8, 0.1],
                [0.1, 0.1, 0.8],
                [0.7, 0.2, 0.1],
                [0.2, 0.7, 0.1],
                [0.1, 0.2, 0.7],
            ]
        )
        score = sklearn_metric_loss_score("roc_auc_ovo", y_pred, y_true)
        assert isinstance(score, float)

    @pytest.mark.parametrize("metric", ["roc_auc_ovr", "roc_auc_ovo", "roc_auc_ovr_weighted", "roc_auc_ovo_weighted"])
    def test_multiclass_roc_auc_with_two_classes(self, metric):
        """The scores of both classes give the same loss as roc_auc with the scores of the second class."""
        y_true = np.array([0, 1, 0, 1, 1])
        proba = np.array([0.2, 0.9, 0.6, 0.4, 0.7])
        expected = sklearn_metric_loss_score("roc_auc", proba, y_true)
        assert 0 < expected < 1
        assert sklearn_metric_loss_score(metric, np.column_stack([1 - proba, proba]), y_true) == pytest.approx(expected)

    @pytest.mark.parametrize("metric", ["roc_auc", "roc_auc_ovr", "roc_auc_ovo"])
    def test_roc_auc_with_two_labels(self, metric):
        """Multilabel targets have a column of scores for each label."""
        y_true = np.array([[1, 0], [0, 1], [1, 1], [0, 0]])
        y_pred = np.array([[0.9, 0.2], [0.3, 0.4], [0.2, 0.8], [0.1, 0.6]])
        assert sklearn_metric_loss_score(metric, y_pred, y_true) == pytest.approx(0.25)

    def test_binary_ap_with_two_probability_columns(self):
        y_true = np.array([0, 1, 0, 1])
        scores = np.array([0.2, 0.9, 0.6, 0.4])
        proba = np.column_stack([1 - scores, scores])
        expected = metric_loss_score("ap", scores, y_true)
        assert metric_loss_score("ap", proba, y_true) == pytest.approx(expected)

    def test_ap_with_two_labels(self):
        y_true = np.array([[1, 0], [0, 1], [1, 1], [0, 0]])
        y_pred = np.array([[0.9, 0.2], [0.3, 0.4], [0.2, 0.8], [0.1, 0.6]])
        expected = np.mean([metric_loss_score("ap", y_pred[:, i], y_true[:, i]) for i in range(2)])
        assert metric_loss_score("ap", y_pred, y_true) == pytest.approx(expected)

    def test_roc_auc_value_error(self):
        """Cover roc_auc branch (line 242): roc_auc with valid input."""
        y_true = [0, 1, 0, 1]
        y_pred = [0.1, 0.9, 0.2, 0.8]
        score = sklearn_metric_loss_score("roc_auc", y_pred, y_true)
        assert 0 <= score <= 1


class TestMetricLossScore:
    """Cover metric_loss_score for huggingface fallback (lines 141-188)."""

    def test_unknown_metric_without_hf_has_actionable_error(self, monkeypatch):
        import sys

        y_true = [0, 1]
        y_pred = [0, 1]
        monkeypatch.setitem(sys.modules, "datasets", None)
        with pytest.raises(ValueError, match=r"\[hf\] is not installed"):
            metric_loss_score("totally_fake_metric_xyz_12345", y_true, y_pred)

    def test_unknown_metric_with_hf_is_an_exact_unknown_name(self, monkeypatch):
        import sys
        from types import ModuleType

        monkeypatch.setitem(sys.modules, "datasets", ModuleType("datasets"))
        with pytest.raises(KeyError, match="totally_fake_metric_xyz_12345"):
            metric_loss_score("totally_fake_metric_xyz_12345", [0, 1], [0, 1])


@pytest.mark.parametrize("curve_func", [roc_curve, precision_recall_curve])
def test_multi_class_curves_dataframe(curve_func):
    labels = pd.Series(["b", "a", "c", "b"])
    probabilities = pd.DataFrame(
        [[0.2, 0.7, 0.1], [0.4, 0.5, 0.1], [0.1, 0.2, 0.7], [0.5, 0.2, 0.3]], columns=["a", "b", "c"]
    )

    x, y = multi_class_curves(labels, probabilities, curve_func)

    for i, label in enumerate(probabilities.columns):
        expected_x, expected_y, _ = curve_func(labels == label, probabilities[label])
        np.testing.assert_allclose(x[i], expected_x)
        np.testing.assert_allclose(y[i], expected_y)


@pytest.mark.parametrize("curve_func", [roc_curve, precision_recall_curve])
@pytest.mark.parametrize("as_dataframe", [True, False])
def test_multi_class_curves_binary(curve_func, as_dataframe):
    labels = np.array(["b", "a", "b", "a", "a"])
    probabilities = np.array([[0.1, 0.9], [0.8, 0.2], [0.6, 0.4], [0.3, 0.7], [0.7, 0.3]])
    inputs = pd.DataFrame(probabilities, columns=["a", "b"]) if as_dataframe else probabilities

    x, y = multi_class_curves(labels, inputs, curve_func)

    for i, label in enumerate(["a", "b"]):
        expected_x, expected_y, _ = curve_func(labels == label, probabilities[:, i])
        np.testing.assert_allclose(x[i], expected_x)
        np.testing.assert_allclose(y[i], expected_y)


@pytest.mark.parametrize("curve_func", [roc_curve, precision_recall_curve])
def test_multi_class_curves_binary_one_hot(curve_func):
    labels = np.eye(2, dtype=int)[[0, 1, 1, 0, 1]]
    probabilities = labels * 0.8 + 0.1

    x, y = multi_class_curves(labels, probabilities, curve_func)

    for i in range(2):
        expected_x, expected_y, _ = curve_func(labels[:, i], probabilities[:, i])
        np.testing.assert_allclose(x[i], expected_x)
        np.testing.assert_allclose(y[i], expected_y)


@pytest.mark.parametrize("as_dataframe", [True, False])
@pytest.mark.parametrize("n_columns", [2, 4])
def test_multi_class_curves_mismatched_columns(as_dataframe, n_columns):
    labels = pd.Series(list("acdacd"))  # Class b is absent from the validation set.
    probabilities = np.eye(4)[[0, 2, 3, 0, 2, 3], :n_columns]
    if as_dataframe:
        probabilities = pd.DataFrame(probabilities, columns=list("abcd")[:n_columns])

    with pytest.raises(ValueError, match=rf"y_pred_proba has {n_columns} columns, but y_true has 3 classes"):
        multi_class_curves(labels, probabilities, roc_curve)


def test_multi_class_curves_requires_probability_matrix():
    with pytest.raises(ValueError, match="y_pred_proba must be a 2D array"):
        multi_class_curves(np.array([0, 1, 2]), np.array([0.4, 0.3, 0.3]), roc_curve)


class TestToNumpy:
    """Cover to_numpy (lines 325-331)."""

    def test_series_input(self):
        """Lines 326-327: Series branch."""
        s = pd.Series([1, 2, 3])
        result = to_numpy(s)
        assert result.shape == (3, 1)

    def test_dataframe_input(self):
        """Lines 326-327: DataFrame branch."""
        df = pd.DataFrame({"a": [1, 2]})
        result = to_numpy(df)
        assert result.shape == (2, 1)

    def test_list_input(self):
        result = to_numpy([2, 3])
        np.testing.assert_array_equal(result, [[2], [3]])

    def test_array_input(self):
        values = np.array([0.25, -1.5], dtype=np.float32)
        result = to_numpy(values)
        np.testing.assert_array_equal(result, values[:, None])
        assert result.dtype == values.dtype


class TestDefaultCvScoreAggFunc:
    """Cover default_cv_score_agg_func (lines 600-615)."""

    def test_dict_metrics(self):
        """Lines 606-607: dict aggregation."""
        val_losses = [0.2, 0.3, 0.5]
        log_metrics = [{"acc": 0.8}, {"acc": 0.7}, {"acc": 0.5}]
        loss, metrics = default_cv_score_agg_func(val_losses, log_metrics)
        assert loss == pytest.approx(1.0 / 3.0)
        assert "acc" in metrics

    def test_scalar_metrics(self):
        """Lines 608-609: scalar aggregation."""
        val_losses = [0.2, 0.4]
        log_metrics = [0.8, 0.6]
        loss, metrics = default_cv_score_agg_func(val_losses, log_metrics)
        assert loss == pytest.approx(0.3)
        assert metrics == pytest.approx(0.7)

    @pytest.mark.parametrize("missing", [{}, {"m": None}, {"m": np.ma.masked}, {"m": np.array([None], dtype=object)}])
    @pytest.mark.parametrize("position", [0, 1, None])
    def test_metric_without_a_value_in_a_fold(self, missing, position):
        """Such a metric has no average, but the other ones do."""
        folds = [{"acc": 0.5, **(missing if position in (i, None) else {"m": 1.0})} for i in range(2)]
        _, metrics = default_cv_score_agg_func([0.5, 0.5], folds)
        assert metrics.pop("m", None) is None
        assert metrics == {"acc": 0.5}
        # it stays visible as missing, so that a constraint can't read another value instead
        if missing:
            assert "m" in default_cv_score_agg_func([0.5], [missing])[1]

    def test_none_metrics(self):
        """Lines 604-605: first fold initializes."""
        val_losses = [0.5]
        log_metrics = [{"acc": 0.5}]
        loss, metrics = default_cv_score_agg_func(val_losses, log_metrics)
        assert loss == 0.5

    def test_empty_metric_returns_none(self):
        """Line 610: metrics_to_log is falsy."""
        val_losses = [0.5]
        log_metrics = [None]
        loss, metrics = default_cv_score_agg_func(val_losses, log_metrics)
        assert metrics is None


class TestGetYPred:
    """Cover get_y_pred (lines 300-322)."""

    def test_predict_branch(self):
        """Lines 316-317: default predict branch."""
        from unittest.mock import MagicMock

        from flaml.automl.task.factory import task_factory

        estimator = MagicMock()
        estimator.predict.return_value = np.array([0, 1, 0])
        task = task_factory("classification")
        result = get_y_pred(estimator, np.zeros((3, 2)), "accuracy", task)
        np.testing.assert_array_equal(result, [0, 1, 0])

    def test_roc_auc_binary_branch(self):
        """Lines 301-306: roc_auc binary predict_proba."""
        from unittest.mock import MagicMock

        from flaml.automl.task.factory import task_factory

        estimator = MagicMock()
        estimator.predict_proba.return_value = np.array([[0.2, 0.8], [0.6, 0.4], [0.3, 0.7]])
        task = task_factory("binary")
        result = get_y_pred(estimator, np.zeros((3, 2)), "roc_auc", task)
        np.testing.assert_array_almost_equal(result, [0.8, 0.4, 0.7])

    def test_log_loss_branch(self):
        """Lines 307-315: log_loss predict_proba."""
        from unittest.mock import MagicMock

        from flaml.automl.task.factory import task_factory

        estimator = MagicMock()
        proba = np.array([[0.2, 0.8], [0.6, 0.4]])
        estimator.predict_proba.return_value = proba
        task = task_factory("multiclass")
        result = get_y_pred(estimator, np.zeros((2, 2)), "log_loss", task)
        np.testing.assert_array_equal(result, proba)

    def test_predict_returns_series(self):
        """Lines 319-320: result is pandas Series."""
        from unittest.mock import MagicMock

        from flaml.automl.task.factory import task_factory

        estimator = MagicMock()
        estimator.predict.return_value = pd.Series([0, 1, 0])
        task = task_factory("classification")
        result = get_y_pred(estimator, np.zeros((3, 2)), "accuracy", task)
        assert isinstance(result, np.ndarray)


@pytest.mark.parametrize("eval_method", ["holdout", "cv"])
@pytest.mark.parametrize("metric", ["roc_auc_ovr", "roc_auc_ovo"])
def test_automl_trains_with_multiclass_roc_auc_on_two_classes(metric, eval_method):
    from flaml import AutoML

    rng = np.random.RandomState(0)
    X = rng.rand(100, 2)
    y = (X[:, 0] + 0.3 * rng.rand(100) > 0.6).astype(int)
    automl = AutoML()
    automl.fit(
        X,
        y,
        task="classification",
        metric=metric,
        eval_method=eval_method,
        n_splits=3,
        estimator_list=["lgbm"],
        max_iter=2,
        n_jobs=1,
        verbose=0,
    )
    assert automl.best_loss < 0.5
    assert automl.predict_proba(X).shape == (100, 2)
