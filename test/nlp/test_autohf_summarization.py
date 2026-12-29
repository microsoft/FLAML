import os
import shutil
import sys

import pandas as pd
import pytest
import requests
from utils import create_local_summarization_checkpoint, get_automl_settings, get_toy_data_summarization


@pytest.mark.skipif(
    sys.platform in ["darwin", "win32"] or sys.version < "3.7",
    reason="do not run on mac os, windows or py3.6",
)
def test_summarization():
    # TODO: manual test for how effective postprocess_seq2seq_prediction_label is
    from flaml import AutoML

    X_train, y_train, X_val, y_val, X_test = get_toy_data_summarization()

    automl = AutoML()
    automl_settings = get_automl_settings()

    automl_settings["task"] = "summarization"
    automl_settings["metric"] = "rouge1"
    automl_settings["time_budget"] = 2 * automl_settings["time_budget"]
    automl_settings["fit_kwargs_by_estimator"]["transformer"]["model_path"] = "google/flan-t5-small"

    try:
        automl.fit(X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val, **automl_settings)
    except requests.exceptions.HTTPError:
        return

    automl_settings.pop("max_iter", None)
    automl_settings.pop("use_ray", None)
    automl_settings.pop("estimator_list", None)

    automl.retrain_from_log(X_train=X_train, y_train=y_train, train_full=True, record_id=0, **automl_settings)
    automl.predict(X_test)

    if os.path.exists("test/data/output/"):
        try:
            shutil.rmtree("test/data/output/")
        except PermissionError:
            print("PermissionError when deleting test/data/output/")


@pytest.mark.skipif(
    sys.platform in ["darwin", "win32"],
    reason="do not run on mac os or windows",
)
def test_summarization_with_documents_of_different_lengths(tmp_path, monkeypatch):
    nltk = pytest.importorskip("nltk")

    from flaml import AutoML

    def constant_loss(X_test, y_test, estimator, labels, X_train, y_train, *args, **kwargs):
        return 0.5, {}

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(nltk, "sent_tokenize", lambda text: [text])  # the real one downloads data
    create_local_summarization_checkpoint(tmp_path / "checkpoint")

    X_train = pd.DataFrame({"document": ["a long text about cats", "a text about dogs", "a long long text about cats"]})
    y_train = pd.Series(["long cats", "dogs", "long long cats"], name="summary")
    automl_settings = get_automl_settings()
    automl_settings.update(task="summarization", metric=constant_loss, max_iter=2)
    automl_settings["fit_kwargs_by_estimator"] = {
        "transformer": {"model_path": str(tmp_path / "checkpoint"), "output_dir": "output", "fp16": False}
    }

    automl = AutoML()
    automl.fit(X_train=X_train, y_train=y_train, X_val=X_train, y_val=y_train, **automl_settings)
    assert automl.predict(X_train) == ["cats", "cats", "cats"]


if __name__ == "__main__":
    test_summarization()
