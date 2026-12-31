import os
import platform
import sys

import pytest

from flaml import AutoML, tune

try:
    import transformers

    _transformers_installed = True
except ImportError:
    _transformers_installed = False


@pytest.mark.skipif(
    sys.platform == "darwin"
    or not _transformers_installed
    or (sys.platform == "win32" and platform.machine() == "ARM64"),
    reason="do not run on mac os, transformers not installed, or win-arm64 machine (datasets not available)",
)
def test_custom_hp_nlp(tmp_path, monkeypatch):
    from test.nlp.utils import create_local_checkpoint, get_automl_settings, get_toy_data_seqclassification

    X_train, y_train, X_val, y_val, X_test = get_toy_data_seqclassification()
    # FLAML includes the model name in trial directories; avoid Windows drive letters.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    create_local_checkpoint(checkpoint, 2)

    automl = AutoML()

    automl_settings = get_automl_settings()
    automl_settings["custom_hp"] = {
        "transformer": {
            "model_path": {"domain": tune.choice([checkpoint.name])},
            "num_train_epochs": {"domain": 3},
        }
    }
    automl_settings["fit_kwargs_by_estimator"] = {
        "transformer": {
            "output_dir": "training",
            "fp16": False,
        }
    }
    automl.fit(X_train=X_train, y_train=y_train, **automl_settings)
    assert automl.best_config["model_path"] == checkpoint.name
    assert "CUDA_VISIBLE_DEVICES" not in os.environ  # an empty value would hide every GPU after fit


@pytest.mark.skipif(
    sys.platform == "darwin"
    or not _transformers_installed
    or (sys.platform == "win32" and platform.machine() == "ARM64"),
    reason="do not run on mac os, transformers not installed, or win-arm64 machine (datasets not available)",
)
@pytest.mark.parametrize("visible", [None, "0,1"])
def test_failed_training_restores_visible_gpus(tmp_path, monkeypatch, visible):
    from test.nlp.utils import create_local_checkpoint, get_automl_settings, get_toy_data_seqclassification

    X_train, y_train, _, _, _ = get_toy_data_seqclassification()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    if visible is not None:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    create_local_checkpoint(checkpoint, 2)

    def fail(self, *args, **kwargs):
        raise RuntimeError("training failed")

    monkeypatch.setattr(transformers.Trainer, "train", fail)
    automl_settings = get_automl_settings()
    automl_settings["custom_hp"] = {"transformer": {"model_path": {"domain": tune.choice([checkpoint.name])}}}
    automl_settings["fit_kwargs_by_estimator"] = {"transformer": {"output_dir": "training", "fp16": False}}
    with pytest.raises(RuntimeError, match="training failed"):
        AutoML().fit(X_train=X_train, y_train=y_train, **automl_settings)
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == visible


def test_custom_hp():
    from sklearn.datasets import load_iris

    X_train, y_train = load_iris(return_X_y=True)
    automl = AutoML()
    custom_hp = {
        "xgboost": {
            "n_estimators": {
                "domain": tune.lograndint(lower=1, upper=100),
                "low_cost_init_value": 1,
            },
        },
        "rf": {
            "max_leaves": {
                "domain": None,  # disable search
            },
        },
        "lgbm": {
            "subsample": {
                "domain": tune.uniform(lower=0.1, upper=1.0),
                "init_value": 1.0,
            },
            "subsample_freq": {
                "domain": 1,  # subsample_freq must > 0 to enable subsample
            },
        },
    }
    automl.fit(X_train, y_train, custom_hp=custom_hp, time_budget=2)
    print(automl.best_config_per_estimator)


def test_lgbm_objective():
    """Test that objective parameter can be set via custom_hp for LGBMEstimator"""
    import numpy as np

    # Create a simple regression dataset
    np.random.seed(42)
    X_train = np.random.rand(100, 5)
    y_train = np.random.rand(100) * 100  # Scale to avoid division issues with MAPE

    automl = AutoML()
    settings = {
        "time_budget": 3,
        "metric": "mape",
        "task": "regression",
        "estimator_list": ["lgbm"],
        "verbose": 0,
        "custom_hp": {"lgbm": {"objective": {"domain": "mape"}}},  # Fixed value, not tuned
    }

    automl.fit(X_train, y_train, **settings)

    # Verify that objective was set correctly
    assert "objective" in automl.best_config, "objective should be in best_config"
    assert automl.best_config["objective"] == "mape", "objective should be 'mape'"

    # Verify the model has the correct objective
    if hasattr(automl.model, "estimator") and hasattr(automl.model.estimator, "get_params"):
        model_params = automl.model.estimator.get_params()
        assert model_params.get("objective") == "mape", "Model should use 'mape' objective"

    print("Test passed: objective parameter works correctly with LGBMEstimator")


if __name__ == "__main__":
    test_custom_hp()
    test_lgbm_objective()
