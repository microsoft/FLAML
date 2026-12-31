import sys
from types import ModuleType
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from rouge_score.scoring import AggregateScore, Score

from flaml.automl.ml import is_min_metric, metric_loss_score


@pytest.fixture
def metric_modules(monkeypatch):
    datasets_module = ModuleType("datasets")
    evaluate_module = ModuleType("evaluate")
    monkeypatch.setitem(sys.modules, "datasets", datasets_module)
    monkeypatch.setitem(sys.modules, "evaluate", evaluate_module)
    return datasets_module, evaluate_module


@pytest.mark.parametrize("metric_name", ["rouge1", "rouge2"])
@pytest.mark.parametrize("score", [0.0, 0.25, 1.0])
@pytest.mark.parametrize("score_format", ["float", "numpy_float", "aggregate"])
@pytest.mark.parametrize("loader", ["evaluate", "datasets"])
def test_rouge_loss_supports_current_and_legacy_scores(
    monkeypatch, metric_modules, metric_name, score, score_format, loader
):
    if score_format == "aggregate":
        value = Score(precision=score, recall=score, fmeasure=score)
        result = AggregateScore(low=value, mid=value, high=value)
    elif score_format == "numpy_float":
        result = np.float64(score)
    else:
        result = score

    metric = Mock()
    metric.compute.return_value = {metric_name: result}
    load = Mock(return_value=metric)
    datasets_module, evaluate_module = metric_modules
    if loader == "evaluate":
        evaluate_module.load = load
    else:
        monkeypatch.setitem(sys.modules, "evaluate", None)
        datasets_module.load_metric = load

    predictions = ["a short summary"]
    references = ["a reference summary"]
    loss = metric_loss_score(metric_name, predictions, references)

    assert loss == pytest.approx(1 - score)
    load.assert_called_once_with("rouge", trust_remote_code=True)
    metric.compute.assert_called_once_with(predictions=predictions, references=references)


def test_non_rouge_metric_keeps_its_loss_direction(metric_modules):
    _, evaluate_module = metric_modules
    metric = Mock()
    metric.compute.return_value = {"wer": 0.25}
    evaluate_module.load = Mock(return_value=metric)

    assert metric_loss_score("wer", ["a prediction"], ["a reference"]) == pytest.approx(0.25)


# rounded results of evaluate for "the cat sat on the mat today" and the reference "the cat sat on a mat today",
# except for rouge, whose scores are made up so that each key differs
@pytest.mark.parametrize(
    "metric_name, result, expected",
    [
        ("wer", 1 / 7, 1 / 7),
        ("cer", 3 / 26, 3 / 26),
        ("ter", {"score": 100 / 7, "num_edits": 1, "ref_length": 7.0}, 1 / 7),
        ("chrf", {"score": 77.09, "char_order": 6, "word_order": 0, "beta": 2}, 1 - 0.7709),
        ("sacrebleu", {"score": 48.89, "bp": 1.0, "sys_len": 7, "ref_len": 7}, 1 - 0.4889),
        ("bleu", {"bleu": 0.4889, "brevity_penalty": 1.0}, 1 - 0.4889),
        ("rouge", {"rouge1": 0.9, "rouge2": 0.5, "rougeL": 0.7, "rougeLsum": 0.6}, 0.1),
    ],
)
def test_huggingface_result_formats(metric_modules, metric_name, result, expected):
    _, evaluate_module = metric_modules
    metric = Mock()
    metric.compute.return_value = result
    evaluate_module.load = Mock(return_value=metric)

    assert metric_loss_score(metric_name, ["a prediction"], ["a reference"]) == pytest.approx(expected)


@pytest.mark.parametrize(
    "metric_name, result, predictions, references",
    [
        ("pearsonr", {"pearsonr": 0.8}, np.array([1.0, 2.0, 4.0]), [1.0, 2.0, 3.0]),
        ("spearmanr", {"spearmanr": 0.8}, np.array([1.0, 2.0, 4.0]), [1.0, 2.0, 3.0]),
        ("rouge1", {"rouge1": 0.8}, ["first", "second", "fourth"], ["first", "second", "third"]),
        ("chrf", {"score": 80}, ["first", "second", "fourth"], ["first", "second", "third"]),
    ],
)
def test_huggingface_metrics_accept_series_labels(metric_modules, metric_name, result, predictions, references):
    _, evaluate_module = metric_modules
    metric = Mock()
    metric.compute.return_value = result
    evaluate_module.load = Mock(return_value=metric)
    y_true = pd.Series(references, index=[7, 3, 9])
    y_pred = pd.Series(predictions, index=y_true.index) if metric_name == "chrf" else predictions

    assert metric_loss_score(metric_name, y_pred, y_true) == pytest.approx(0.2)
    # evaluate reads the first reference with references[0], which is a label lookup for a Series
    actual_references = metric.compute.call_args.kwargs["references"]
    assert isinstance(actual_references, list)
    assert actual_references == references
    if metric_name == "chrf":
        actual_predictions = metric.compute.call_args.kwargs["predictions"]
        assert isinstance(actual_predictions, list)
        assert actual_predictions == predictions
    else:
        assert metric.compute.call_args.kwargs["predictions"] is predictions


def test_seqeval_accepts_series_predictions_and_labels(metric_modules):
    _, evaluate_module = metric_modules
    metric = Mock()
    metric.compute.return_value = {"overall_f1": 0.75}
    evaluate_module.load = Mock(return_value=metric)

    predictions = [["B-PER", "O"], ["O", "B-LOC"]]
    y_pred = pd.Series(predictions, index=[81, 80])
    y_true = pd.Series([[1, 0], [2, 0]], index=y_pred.index)
    labels = ["O", "B-PER", "B-LOC"]

    assert metric_loss_score("seqeval:overall_f1", y_pred, y_true, labels=labels) == pytest.approx(0.25)
    actual = metric.compute.call_args.kwargs
    assert isinstance(actual["predictions"], list)
    assert isinstance(actual["references"], list)
    metric.compute.assert_called_once_with(predictions=predictions, references=[["B-PER", "O"], ["B-LOC", "O"]])


@pytest.mark.parametrize("metric_name, is_min", [("wer", True), ("cer", True), ("ter", True), ("chrf", False)])
def test_huggingface_metric_direction(metric_name, is_min):
    assert is_min_metric(metric_name) == is_min


def test_missing_huggingface_dependency_keeps_helpful_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "datasets", None)

    with pytest.raises(ValueError, match=r"\[hf\] is not installed"):
        metric_loss_score("rouge1", ["a prediction"], ["a reference"])


def test_missing_metric_keeps_helpful_error(monkeypatch, metric_modules):
    datasets_module, _ = metric_modules
    monkeypatch.setitem(sys.modules, "evaluate", None)
    datasets_module.load_metric = Mock(side_effect=FileNotFoundError)

    with pytest.raises(ValueError, match="neither an sklearn metric nor a huggingface metric"):
        metric_loss_score("rouge1", ["a prediction"], ["a reference"])
