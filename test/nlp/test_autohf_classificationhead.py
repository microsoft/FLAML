"""Offline classification-head compatibility using tiny locally created checkpoints."""

from test.nlp.utils import create_local_checkpoint

import pytest

transformers = pytest.importorskip("transformers")
torch = pytest.importorskip("torch")


@pytest.mark.parametrize("source_labels", [1, 2, 3])
@pytest.mark.parametrize("target_labels", [1, 2, 3])
def test_switch_classification_head_with_local_checkpoint(tmp_path, source_labels, target_labels):
    from flaml.automl.nlp.huggingface.utils import load_model
    from flaml.automl.task.task import SEQCLASSIFICATION, SEQREGRESSION

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            create_local_checkpoint(tmp_path, source_labels)
            task = SEQREGRESSION if target_labels == 1 else SEQCLASSIFICATION
            model = load_model(str(tmp_path), task=task, num_labels=target_labels)
            labels = torch.tensor([0.1, 0.2]) if target_labels == 1 else torch.tensor([0, 1])
            output = model(
                input_ids=torch.tensor([[2, 5, 6, 3], [2, 7, 8, 3]]),
                attention_mask=torch.ones((2, 4), dtype=torch.long),
                labels=labels,
            )
            assert model.config.num_labels == target_labels
            assert output.logits.shape == (2, target_labels)
            assert torch.isfinite(output.logits).all()
            assert torch.isfinite(output.loss)
            output.loss.backward()
            assert model.classifier.weight.grad is not None
            assert torch.isfinite(model.classifier.weight.grad).all()
    finally:
        torch.set_num_threads(previous_threads)


@pytest.mark.parametrize("task,num_labels", [("seq-classification", 2), ("seq-regression", 1)])
def test_offline_automl_fit_and_predict_with_local_checkpoint(tmp_path, task, num_labels):
    import numpy as np
    import pandas as pd

    from flaml import AutoML

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        checkpoint = tmp_path / "checkpoint"
        checkpoint.mkdir()
        create_local_checkpoint(checkpoint, 3)
        X = pd.DataFrame({"text": ["hello world", "good example", "bad example", "hello example"] * 3})
        y = np.array([0, 1, 0, 1] * 3) if num_labels == 2 else np.linspace(0.0, 1.0, len(X))
        automl = AutoML(
            estimator_list=["transformer"],
            max_iter=2,
            time_budget=30,
            n_jobs=1,
            verbose=0,
            mlflow_logging=False,
            retrain_full=False,
            featurization="off",
            custom_hp={
                "transformer": {
                    "global_max_steps": {"domain": 2, "init_value": 2},
                    "num_train_epochs": {"domain": 1, "init_value": 1},
                    "per_device_train_batch_size": {"domain": 4, "init_value": 4},
                }
            },
        )
        automl.fit(
            X.iloc[:8],
            y[:8],
            X_val=X.iloc[8:],
            y_val=y[8:],
            task=task,
            metric="accuracy" if num_labels == 2 else "r2",
            fit_kwargs_by_estimator={
                "transformer": {
                    "model_path": str(checkpoint),
                    "output_dir": str(tmp_path / "training"),
                    "fp16": False,
                    "max_seq_length": 16,
                    "report_to": [],
                    "disable_tqdm": True,
                    "logging_steps": 1,
                    "eval_steps": 1,
                    "save_steps": 1,
                }
            },
            gpu_per_trial=0,
        )
        assert automl.model is not None
        predictions = np.asarray(automl.predict(X.iloc[8:]))
        assert predictions.shape == (4,)
        assert np.isfinite(predictions).all()
        assert automl.model.estimator["model"].config.num_labels == num_labels
        if num_labels == 2:
            assert set(predictions) <= {0, 1}
    finally:
        torch.set_num_threads(previous_threads)


@pytest.mark.parametrize("index", [[2, 1, 0], [5, 6, 7], [0, 0, 1]])
@pytest.mark.parametrize("task", ["seq-regression", "seq-classification", "summarization", "token-classification"])
def test_texts_and_targets_are_matched_by_position(tmp_path, task, index):
    from types import SimpleNamespace

    import pandas as pd
    from transformers import BertTokenizerFast

    from flaml.automl.model import TransformersEstimator
    from flaml.automl.task.factory import task_factory

    create_local_checkpoint(tmp_path, 1)
    tokenizer = BertTokenizerFast.from_pretrained(tmp_path, model_input_names=["input_ids", "attention_mask"])
    if task == "token-classification":
        X = pd.DataFrame({"tokens": [["hello"], ["good", "world"], ["bad", "world", "example"]]})
        y = pd.Series([[0], [0, 1], [0, 1, 1]], name="target")
    else:
        X = pd.DataFrame({"text": ["hello", "good world", "bad world example"]}, dtype="string")
        targets = {
            "seq-regression": [0.1, 0.2, 0.3],
            "seq-classification": [0, 1, 2],
            "summarization": ["hello", "good", "bad"],
        }
        y = pd.Series(targets[task], name="target")

    class Estimator(TransformersEstimator):
        def __init__(self):
            self._task = task_factory(task)
            self._kwargs = {}
            self._training_args = SimpleNamespace(
                max_seq_length=16, pad_to_max_length=False, label_all_tokens=False, label_list=["O", "B-PER"]
            )

    Estimator.tokenizer = tokenizer
    expected = Estimator()._preprocess_data(X, y)[0].to_list()
    assert len(expected) == 3

    # The same rows, but the index of the targets or of both is different
    y_reindexed = y.set_axis(index)
    assert Estimator()._preprocess_data(X, y_reindexed)[0].to_list() == expected
    dataset, processed_X, processed_y = Estimator()._preprocess_data(X.set_axis(index), y_reindexed)
    assert dataset.to_list() == expected
    assert processed_X.index.to_list() == processed_y.index.to_list() == index

    if task == "seq-classification":  # AutoML encodes the labels, so the targets are an array without an index
        dataset, processed_X, processed_y = Estimator()._preprocess_data(X.set_axis(index), y.to_numpy())
        assert dataset.to_list() == expected
        assert processed_X.index.to_list() == processed_y.index.to_list() == index
    assert y_reindexed.index.to_list() == index


def test_offline_automl_validation_targets_with_another_index(tmp_path):
    import pandas as pd

    from flaml import AutoML

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        checkpoint = tmp_path / "checkpoint"
        checkpoint.mkdir()
        create_local_checkpoint(checkpoint, 1)
        X = pd.DataFrame({"text": ["hello world", "good example", "bad example", "hello example"] * 3})
        y = pd.Series([0.0, 0.3, 0.6, 1.0] * 3, name="target")
        seen = []

        def metric(X_test, y_test, estimator, labels, X_train, y_train, *args, **kwargs):
            seen.append((list(y_test), list(X_test.index), list(y_test.index)))
            return 0.0, {"loss": 0.0}

        automl = AutoML()
        automl.fit(
            X.iloc[:8],
            y.iloc[:8],
            X_val=X.iloc[8:],
            y_val=y.iloc[8:].set_axis([3, 2, 1, 0]),
            task="seq-regression",
            metric=metric,
            estimator_list=["transformer"],
            max_iter=2,
            time_budget=30,
            n_jobs=1,
            verbose=0,
            mlflow_logging=False,
            retrain_full=False,
            featurization="off",
            custom_hp={
                "transformer": {
                    "global_max_steps": {"domain": 2, "init_value": 2},
                    "num_train_epochs": {"domain": 1, "init_value": 1},
                    "per_device_train_batch_size": {"domain": 4, "init_value": 4},
                }
            },
            fit_kwargs_by_estimator={
                "transformer": {
                    "model_path": str(checkpoint),
                    "output_dir": str(tmp_path / "training"),
                    "fp16": False,
                    "max_seq_length": 16,
                    "report_to": [],
                    "disable_tqdm": True,
                    "logging_steps": 1,
                    "eval_steps": 1,
                    "save_steps": 1,
                }
            },
            gpu_per_trial=0,
        )
        assert automl.model is not None
        # The metric is called during training and once more after it
        assert len(seen) > 1
        assert all(call == ([0.0, 0.3, 0.6, 1.0], [8, 9, 10, 11], [3, 2, 1, 0]) for call in seen)
    finally:
        torch.set_num_threads(previous_threads)
