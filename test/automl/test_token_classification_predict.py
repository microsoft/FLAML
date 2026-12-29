"""Regression coverage for token-classification predictions via AutoML."""

from unittest.mock import Mock

import pandas as pd
import pytest

from flaml import AutoML
from flaml.automl.data import DataTransformer
from flaml.automl.task.factory import task_factory


@pytest.mark.parametrize("integer_labels", [False, True])
@pytest.mark.parametrize("predictions", [[["B-PER", "O"], ["O"]], [["B-PER", "O"], ["O", "B-PER"]]])
def test_predict_preserves_token_labels(integer_labels, predictions):
    # TransformersEstimator.predict already maps each token to its label name,
    # whether training targets were names or integer ids plus a label list.
    X = pd.DataFrame({"tokens": [["john", "lives"], ["hello"]]}, index=[7, 3])
    if len(predictions[1]) == 2:
        X.at[3, "tokens"] = ["hello", "john"]
    labels = {"B-PER": 0, "O": 1}
    targets = [[labels[label] for label in row] for row in predictions] if integer_labels else predictions
    y = pd.Series(targets, index=X.index)
    automl = AutoML()
    automl.preserve_checkpoint = True
    automl._state.task = task_factory("token-classification")
    automl._transformer = DataTransformer()
    automl._transformer.fit_transform(X, y, automl._state.task)
    automl._label_transformer = automl._transformer.label_transformer
    automl._trained_estimator = Mock()
    automl._trained_estimator.autofe = None
    automl._trained_estimator._flaml_preprocessor = None
    automl._trained_estimator.predict.return_value = predictions

    result = automl.predict(X, per_device_eval_batch_size=2)

    assert result == predictions
    args, kwargs = automl.model.predict.call_args
    pd.testing.assert_frame_equal(args[0], X)
    assert kwargs == {"per_device_eval_batch_size": 2}


@pytest.mark.parametrize("integer_labels", [False, True])
def test_offline_token_classification_fit_and_predict(tmp_path, integer_labels):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("datasets")
    pytest.importorskip("accelerate")
    from test.nlp.utils import create_local_checkpoint

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    create_local_checkpoint(checkpoint, 2)

    X = pd.DataFrame({"tokens": [["hello", "world"], ["good"], ["bad", "example"], ["hello"]] * 3})
    labels = ["B-PER", "O"]
    target_ids = [[0, 1], [1], [1, 0], [0]] * 3
    y = pd.Series(target_ids if integer_labels else [[labels[i] for i in row] for row in target_ids])
    fit_kwargs = {
        "model_path": str(checkpoint),
        "output_dir": str(tmp_path / "training"),
        "fp16": False,
        "report_to": [],
        "disable_tqdm": True,
        "logging_steps": 1,
        "eval_steps": 1,
        "save_steps": 1,
    }
    if integer_labels:
        fit_kwargs["label_list"] = labels

    # This smoke test exercises prediction, not model selection. A local
    # constant metric avoids fetching the seqeval metric script from the hub.
    def metric(**kwargs):
        return 0.0, {}

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        automl = AutoML(
            estimator_list=["transformer"],
            max_iter=1,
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
            y.iloc[:8],
            X_val=X.iloc[8:],
            y_val=y.iloc[8:],
            task="token-classification",
            metric=metric,
            fit_kwargs_by_estimator={"transformer": fit_kwargs},
            gpu_per_trial=0,
        )
        X_test = X.iloc[8:].set_axis([9, 3, 7, 5])
        result = automl.predict(X_test)
        assert result == automl.model.predict(automl.preprocess(X_test))
        assert [len(row) for row in result] == [2, 1, 2, 1]
        assert all(label in labels for row in result for label in row)
    finally:
        torch.set_num_threads(previous_threads)
