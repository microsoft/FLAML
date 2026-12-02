import importlib
import re
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from flaml import AutoML, tune
from flaml.version import __version__


@pytest.fixture
def telemetry_reporter(monkeypatch):
    module = importlib.import_module("flaml.fabric.telemetry")
    reporter = Mock()
    monkeypatch.setattr(module, "report_usage_telemetry", reporter)
    return module, reporter


@pytest.mark.parametrize("fabric_runtime", [False, True])
def test_automl_telemetry(monkeypatch, telemetry_reporter, fabric_runtime):
    _, reporter = telemetry_reporter
    monkeypatch.setenv("FLAML_FABRIC_RUNTIME", str(fabric_runtime))
    monkeypatch.setattr("flaml.automl.automl.is_log_telemetry", True)
    monkeypatch.setattr("flaml.automl.automl.internal_mlflow", True)
    X = np.arange(40).reshape(20, 2)
    y = np.tile([0, 1], 10)
    for _ in range(2):
        automl = AutoML(estimator_list=["rf"], max_iter=1, n_jobs=1, verbose=0, mlflow_logging=False)
        automl.fit(X, y)
    if fabric_runtime:
        reporter.assert_called_once_with(
            "PyLibraryImport",
            "flaml-automl",
            attributes={"version": __version__, "ImportType": "EXPLICIT_IMPORTED_BY_USER"},
        )
    else:
        reporter.assert_not_called()


@pytest.mark.parametrize("fabric_runtime", [False, True])
def test_tune_telemetry(monkeypatch, telemetry_reporter, fabric_runtime):
    _, reporter = telemetry_reporter
    monkeypatch.setenv("FLAML_FABRIC_RUNTIME", str(fabric_runtime))
    monkeypatch.setattr("flaml.tune.tune.is_log_telemetry_tune", True)
    monkeypatch.setattr("flaml.tune.tune.internal_mlflow", True)
    for exponent in (2, 3):
        tune.run(
            lambda config: {"metric": config["x"] ** exponent},
            config={"x": 1},
            num_samples=1,
            metric="metric",
            mode="min",
            mlflow_logging=False,
            verbose=0,
        )
    if fabric_runtime:
        reporter.assert_called_once_with(
            "PyLibraryImport",
            "flaml-tune",
            attributes={"version": __version__, "ImportType": "EXPLICIT_IMPORTED_BY_USER"},
        )
    else:
        reporter.assert_not_called()


def test_tune_central_logs_do_not_include_user_configuration(monkeypatch):
    module = importlib.import_module("flaml.tune.tune")
    central_logger = Mock()
    monkeypatch.setattr(module, "kusto_logger", central_logger)
    private_value = "private-configuration-value"
    analysis = tune.run(
        lambda config: {"metric": 1.0},
        config={"api_key": private_value},
        extra_tag={"user_tag": private_value},
        mlflow_exp_name=private_value,
        num_samples=1,
        metric="metric",
        mode="min",
        mlflow_logging=False,
        verbose=0,
    )
    assert len(analysis.trials) == 1
    central_logger.info.assert_called_once()
    assert private_value not in str(central_logger.mock_calls)
    assert "api_key" not in str(central_logger.mock_calls)
    assert "user_tag" not in str(central_logger.mock_calls)


def test_tune_startup_preserves_version_and_backend_extractors(monkeypatch):
    module = importlib.import_module("flaml.tune.tune")
    central_logger = Mock()
    monkeypatch.setattr(module, "kusto_logger", central_logger)
    sid = f"flaml_{__version__}_1796115600_1234"
    extra_tag = {"extra_tag.sid": sid, "user_tag": "private-tag-value"}
    analysis = tune.run(
        lambda config: {"metric": 1.0},
        config={"api_key": "private-config-value"},
        extra_tag=extra_tag,
        mlflow_exp_name="private-experiment-name",
        search_alg="CFO",
        num_samples=1,
        metric="metric",
        mode="min",
        mlflow_logging=False,
        verbose=0,
    )
    central_logger.info.assert_called_once()
    message = central_logger.info.call_args.args[0]
    assert "tune.run: search_alg=" in message
    assert "tune.run: config_entries=1" in message
    logged_sid = re.search("'extra_tag.sid': '([^']+)'", message).group(1)
    assert logged_sid == sid
    assert re.search("([^_]+_[^_]+)", logged_sid).group(1) == f"flaml_{__version__}"
    assert re.search("use_spark=([^,]+)", message).group(1) == "False"
    assert "private-" not in message
    assert "api_key" not in message
    assert "user_tag" not in message
    assert analysis.trials[0].config["api_key"] == "private-config-value"
    assert extra_tag == {"extra_tag.sid": sid, "user_tag": "private-tag-value"}


@pytest.mark.parametrize("sid", [None, "private-sid-value", f"flaml_{__version__}_1796115600_1234\nprivate"])
def test_tune_does_not_publish_or_invent_unrecognized_session_tags(monkeypatch, sid):
    module = importlib.import_module("flaml.tune.tune")
    central_logger = Mock()
    monkeypatch.setattr(module, "kusto_logger", central_logger)
    tune.run(
        lambda config: {"metric": 1.0},
        config={},
        extra_tag=None if sid is None else {"extra_tag.sid": sid},
        num_samples=1,
        metric="metric",
        mode="min",
        mlflow_logging=False,
        verbose=0,
    )
    message = central_logger.info.call_args.args[0]
    assert "tune.run: search_alg=" in message
    assert re.search("'extra_tag.sid': '([^']+)'", message) is None
    assert "private" not in message


@pytest.mark.parametrize("custom_metric", [False, True])
def test_automl_preserves_entrypoint_and_search_summary_extractors(monkeypatch, custom_metric):
    module = importlib.import_module("flaml.automl.automl")
    central_logger = Mock()
    monkeypatch.setattr(module, "kusto_logger", central_logger)
    metric = (lambda *args, **kwargs: (0.5, {})) if custom_metric else "accuracy"
    automl = AutoML(
        estimator_list=["rf"],
        metric=metric,
        max_iter=1,
        n_jobs=1,
        verbose=0,
        mlflow_logging=False,
        entrypoint="low-code",
    )
    automl.fit(np.arange(120).reshape(60, 2), np.tile([0, 1], 30))
    messages = [item.args[0] for item in central_logger.info.call_args_list]
    entrypoint = next(message for message in messages if "AutoML entrypoint:" in message)
    assert re.search("AutoML entrypoint: ([a-zA-Z-]+)", entrypoint).group(1) == "low-code"
    assert "AutoML initialized: entrypoint=low-code" in entrypoint
    summary = next(message for message in messages if "task:" in message)
    assert "AutoML search completed: row_count=60" in summary
    assert re.search("task: ([^,]+)", summary).group(1) == automl._state.task.name
    assert re.search("Data size: ([^,]+)", summary).group(1) == "60"
    assert re.search("Spark dataframe: ([^,]+)", summary).group(1) == "False"
    logged_metric = re.search("metric: ([^,]+)", summary).group(1)
    assert logged_metric == ("<function custom_metric>" if custom_metric else "accuracy")
    assert re.search(r"List of ML learners in AutoML Run: \[(.*?)\]", summary).group(1) == "'rf'"


@pytest.mark.parametrize("dataframe", [False, True])
@pytest.mark.parametrize("failure", [False, True])
def test_signature_logs_preserve_outcome_and_data_class_extractors(monkeypatch, dataframe, failure):
    pytest.importorskip("mlflow")
    module = importlib.import_module("flaml.fabric.mlflow")
    central_logger = Mock()
    monkeypatch.setattr(module, "kusto_logger", central_logger)
    signature = object()
    inference = Mock(side_effect=ValueError("private-sample-value")) if failure else Mock(return_value=signature)
    monkeypatch.setattr(module.mlflow.models, "infer_signature", inference)
    if dataframe:
        data = pd.DataFrame({"feature": [1, 2], "private-label": [0, 1]})
        result = module.infer_signature(dataframe=data, label="private-label")
        expected_class = f"{type(data).__module__}.{type(data).__qualname__}"
    else:
        result = module.infer_signature(X_train=np.arange(6).reshape(3, 2), y_train=np.arange(3))
        expected_class = "numpy.ndarray"
    assert result is (None if failure else signature)
    message = central_logger.info.call_args.args[0]
    assert ("Failed" if failure else "Succeeded") + " to infer signature from" in message
    assert re.search("<class '([^']*)'", message).group(1) == expected_class
    assert "private-" not in message


def test_trial_state_logs_preserve_duration_extractor(monkeypatch):
    pytest.importorskip("mlflow")
    module = importlib.import_module("flaml.fabric.mlflow")
    central_logger = Mock()
    monkeypatch.setattr(module, "kusto_logger", central_logger)
    automl = AutoML(estimator_list=["rf"], max_iter=1, n_jobs=1, verbose=0, mlflow_logging=False)
    automl.fit(np.arange(120).reshape(60, 2), np.tile([0, 1], 30))
    integration = module.MLflowIntegration("automl", only_history=True)
    integration.autolog = True
    integration.record_state(automl, automl._search_states["rf"], "rf")
    messages = [item.args[0] for item in central_logger.info.call_args_list]
    assert any("start logging no" in message for message in messages)
    ending = next(message for message in messages if "end logging no" in message)
    assert float(re.search("cost ([0-9.]+) seconds", ending).group(1)) >= 0
