import importlib
import re
from concurrent.futures import Future
from types import SimpleNamespace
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


@pytest.mark.parametrize(
    "collection,task",
    [
        ("futures", "iter_7_log_info_to_run"),
        ("futures", "iter_7_log_automl_configurations"),
        ("futures", f"run_{'1' * 32}_requirements_updated"),
        ("futures", "log_automl_copy_mlflow_run"),
        ("futures", "log_automl_log_automl_configurations"),
        ("futures_log_model", "record_state-model_rf"),
        ("futures", "private-task-value"),
        ("futures_log_model", "record_state-model_private-learner"),
    ],
)
def test_future_failure_logs_preserve_task_kind_and_severity(monkeypatch, collection, task):
    module = importlib.import_module("flaml.automl.automl")
    central_logger = Mock()
    monkeypatch.setattr(module, "kusto_logger", central_logger)
    automl = AutoML(mlflow_logging=False)
    failed = Future()
    failed.set_exception(ValueError("private-error-payload"))
    integration = SimpleNamespace(futures={}, futures_log_model={})
    getattr(integration, collection)[failed] = task
    automl.mlflow_integration = integration
    automl.wait_futures()
    automl.wait_futures()
    central_logger.warning.assert_called_once()
    message = central_logger.warning.call_args.args[0]
    legacy_kind = "record_state" if collection == "futures" else "log_model"
    current_marker = "Trial-state logging failed" if collection == "futures" else "Model artifact logging failed"
    assert re.search(rf"Exception for {legacy_kind} task ([^:]+): ValueError", message)
    assert current_marker in message
    if "private" not in task:
        assert f"task {task}:" in message
    assert "private" not in message
    assert integration.futures == integration.futures_log_model == {}


@pytest.mark.parametrize("task", ["record_state-model_rf", "record_state-model_private-learner"])
def test_early_model_future_collection_keeps_legacy_failure_marker(monkeypatch, task):
    pytest.importorskip("mlflow")
    module = importlib.import_module("flaml.fabric.mlflow")
    central_logger = Mock()
    monkeypatch.setattr(module, "kusto_logger", central_logger)
    integration = module.MLflowIntegration.__new__(module.MLflowIntegration)
    failed = Future()
    failed.set_exception(ValueError("private-error-payload"))
    integration.futures_log_model = {failed: task}
    integration.wait_model_futures()
    integration.wait_model_futures()
    central_logger.warning.assert_called_once()
    message = central_logger.warning.call_args.args[0]
    assert re.search(r"Exception for log_model task ([^:]+): ValueError", message)
    assert "Model artifact logging failed: ValueError" in message
    assert "private" not in message
    assert integration.futures_log_model == {}


@pytest.mark.parametrize("pipeline", [False, True])
@pytest.mark.parametrize("private_names", [False, True])
def test_run_mismatch_logs_preserve_legacy_fields_without_caller_payloads(monkeypatch, pipeline, private_names):
    pytest.importorskip("mlflow")
    module = importlib.import_module("flaml.fabric.mlflow")
    central_logger = Mock()
    monkeypatch.setattr(module, "kusto_logger", central_logger)
    integration = module.MLflowIntegration.__new__(module.MLflowIntegration)
    integration._do_log_model = True
    integration.parent_run_id = "0" * 32
    run_id = "private-target-run" if private_names else "1" * 32
    active_id = "private-active-run" if private_names else "2" * 32
    estimator = "private-learner" if private_names else "rf"
    flavor = "private-flavor" if private_names else "sklearn"
    pipeline_name = "private-pipeline" if private_names else "model"
    monkeypatch.setattr(module.mlflow, "active_run", lambda: SimpleNamespace(info=SimpleNamespace(run_id=active_id)))
    start = Mock(side_effect=AssertionError("Mismatched artifacts must not be logged"))
    monkeypatch.setattr(module.mlflow, "start_run", start)
    if pipeline:
        result = integration._log_pipeline(object(), flavor, pipeline_name, None, run_id, estimator)
        expected = "Error: Should _log_pipeline "
        current_marker = "Pipeline logging run-context mismatch"
    else:
        result = integration.log_model(object(), estimator, run_id=run_id)
        expected = "Error: Should log_model "
        current_marker = "Model logging run-context mismatch"
    assert result.startswith(expected)
    start.assert_not_called()
    central_logger.error.assert_called_once()
    message = central_logger.error.call_args.args[0]
    match = re.search(r"^Error: Should (.+) to run_id ([^,]+), but logged to run_id ([^;]+)", message)
    assert match
    assert current_marker in message
    assert "private" not in message
    if not private_names:
        assert match.group(2) == run_id
        assert match.group(3) == active_id
        assert ("_log_pipeline sklearn:model:rf model" if pipeline else "log_model rf") == match.group(1)


@pytest.mark.parametrize("artifact_name", ["model", "private-artifact-name"])
def test_artifact_failure_logs_preserve_legacy_marker_and_warning(monkeypatch, artifact_name):
    pytest.importorskip("mlflow")
    module = importlib.import_module("flaml.fabric.mlflow")
    central_logger = Mock()
    monkeypatch.setattr(module, "kusto_logger", central_logger)
    integration = module.MLflowIntegration.__new__(module.MLflowIntegration)
    integration._do_log_model = True
    integration.mlflow_client = SimpleNamespace(log_artifact=Mock(side_effect=ValueError("private-error-payload")))
    assert integration._pickle_and_log_artifact({"value": 1}, artifact_name, run_id="1" * 32) is False
    central_logger.warning.assert_called_once()
    message = central_logger.warning.call_args.args[0]
    assert re.search(r"^Failed to pickle and log ([^,]+), error: ValueError", message)
    assert "Artifact serialization/logging failed: ValueError" in message
    if artifact_name == "model":
        assert message.startswith("Failed to pickle and log model,")
    assert "private" not in message
