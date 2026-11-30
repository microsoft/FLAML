import subprocess
import sys
from pathlib import Path
from test._artifact_paths import TEST_DATA_HOME, artifact_path

import pytest


def test_artifact_paths_are_owned_by_module_and_process():
    first = artifact_path(__file__, "automl.pkl")
    other_module = str(Path(__file__).with_name("another_test.py"))
    second = artifact_path(other_module, "automl.pkl")
    assert first != second
    assert artifact_path(__file__, "automl.pkl") == first
    assert not Path(first).is_relative_to(Path(__file__).resolve().parents[1])
    child = subprocess.check_output(
        [
            sys.executable,
            "-c",
            "from test._artifact_paths import artifact_path; import sys; print(artifact_path(sys.argv[1], 'automl.pkl'))",
            __file__,
        ],
        text=True,
    ).strip()
    assert child != first


def test_artifact_path_rejects_escape():
    with pytest.raises(ValueError, match="owning module"):
        artifact_path(__file__, "../escape.pkl")


def test_shared_nlp_settings_allocate_distinct_logs():
    import ast

    path = Path(__file__).resolve().parent / "nlp" / "utils.py"
    source = ast.parse(path.read_text(encoding="utf-8"))
    definition = next(
        node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == "get_automl_settings"
    )
    namespace = {"__file__": str(path)}
    exec(compile(ast.Module(body=[definition], type_ignores=[]), str(path), "exec"), namespace)
    first = namespace["get_automl_settings"]()["log_file_name"]
    second = namespace["get_automl_settings"]()["log_file_name"]
    assert first != second
    assert Path(first).parent == Path(second).parent


@pytest.mark.parametrize(
    "module",
    [
        "default/test_defaults.py",
        "automl/test_training_log.py",
        "automl/test_python_log.py",
        "automl/test_score.py",
        "automl/test_regression.py",
        "spark/test_exceptions.py",
    ],
)
def test_housing_inputs_use_the_checked_in_cache_from_another_directory(tmp_path, monkeypatch, module):
    import ast

    from sklearn.datasets import fetch_california_housing

    path = Path(__file__).resolve().parent / module
    tree = ast.parse(path.read_text(encoding="utf-8"))
    imports = [node for node in tree.body if isinstance(node, ast.ImportFrom) and node.module == "test._artifact_paths"]
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "fetch_california_housing"
    ]
    assert calls

    def offline_housing(**kwargs):
        assert kwargs.get("download_if_missing", True) is False
        return fetch_california_housing(**kwargs)

    namespace = {"__file__": str(path), "as_frame": True, "fetch_california_housing": offline_housing}
    exec(compile(ast.Module(body=imports, type_ignores=[]), str(path), "exec"), namespace)
    monkeypatch.chdir(tmp_path)
    for call in calls:
        features, labels = eval(compile(ast.Expression(body=call), str(path), "eval"), namespace)
        assert len(features) == len(labels) > 0


def _spark_notebook_data_cell():
    import json

    path = Path(__file__).resolve().parents[1] / "notebook" / "integrate_spark.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    source = next(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code" and "load_openml_dataset" in "".join(cell["source"])
    )
    return compile(source, str(path), "exec")


@pytest.mark.parametrize("fixture_present", [True, False])
def test_spark_notebook_fixture_never_falls_back_to_downloads(tmp_path, monkeypatch, fixture_present):
    from sklearn import datasets

    from flaml.automl import data

    data_home = TEST_DATA_HOME if fixture_present else str(tmp_path / "missing-cache")
    fetch_housing = datasets.fetch_california_housing

    def offline_housing(**kwargs):
        assert kwargs.get("download_if_missing", True) is False
        assert Path(kwargs["data_home"]) == Path(data_home)
        return fetch_housing(**kwargs)

    def unexpected_download(*args, **kwargs):
        pytest.fail("The offline notebook must not request OpenML data")

    monkeypatch.setattr(datasets, "fetch_california_housing", offline_housing)
    monkeypatch.setattr(data, "load_openml_dataset", unexpected_download)
    monkeypatch.setenv("FLAML_TEST_DATA_HOME", str(data_home))
    monkeypatch.chdir(tmp_path)
    namespace = {}
    if not fixture_present:
        with pytest.raises(OSError, match="Data not found"):
            exec(_spark_notebook_data_cell(), namespace)
    else:
        exec(_spark_notebook_data_cell(), namespace)
        assert len(namespace["X_train"]) == len(namespace["y_train"]) > 0
        assert len(namespace["X_test"]) == len(namespace["y_test"]) > 0
        assert namespace["X_train"].columns.equals(namespace["X_test"].columns)


@pytest.mark.parametrize("live_flag", [None, "0", "1"])
@pytest.mark.parametrize("failure_kind", ["tls", "malformed-response"])
def test_spark_notebook_only_falls_back_outside_live_mode(tmp_path, monkeypatch, live_flag, failure_kind):
    from types import ModuleType
    from unittest.mock import Mock

    import numpy as np
    from requests.exceptions import SSLError
    from sklearn import datasets

    from flaml.automl import data

    minio = ModuleType("minio")
    minio.__path__ = []
    minio.error = ModuleType("minio.error")
    minio.error.ServerError = type("ServerError", (Exception,), {})
    monkeypatch.setitem(sys.modules, "minio", minio)
    monkeypatch.setitem(sys.modules, "minio.error", minio.error)
    monkeypatch.delenv("FLAML_TEST_DATA_HOME", raising=False)
    if live_flag is None:
        monkeypatch.delenv("FLAML_RUN_OPENML_LIVE", raising=False)
    else:
        monkeypatch.setenv("FLAML_RUN_OPENML_LIVE", live_flag)
    monkeypatch.chdir(tmp_path)
    error = (
        SSLError("certificate hostname mismatch")
        if failure_kind == "tls"
        else ValueError("malformed OpenML dataset response")
    )
    load_openml = Mock(side_effect=error)
    features, labels = np.arange(40).reshape(20, 2), np.arange(20)
    fetch_housing = Mock(return_value=(features, labels))
    monkeypatch.setattr(data, "load_openml_dataset", load_openml)
    monkeypatch.setattr(datasets, "fetch_california_housing", fetch_housing)
    namespace = {}
    if live_flag == "1":
        with pytest.raises(type(error)) as raised:
            exec(_spark_notebook_data_cell(), namespace)
        assert raised.value is error
        fetch_housing.assert_not_called()
    else:
        exec(_spark_notebook_data_cell(), namespace)
        fetch_housing.assert_called_once_with(return_X_y=True)
        assert len(namespace["X_train"]) == len(namespace["y_train"]) > 0
        assert len(namespace["X_test"]) == len(namespace["y_test"]) > 0
        assert len(namespace["X_train"]) + len(namespace["X_test"]) == len(features)
    load_openml.assert_called_once_with(dataset_id=537, data_dir="./")


def _spark_performance_module(monkeypatch):
    import importlib.util

    import flaml.tune.spark.utils as utils

    monkeypatch.setattr(utils, "check_spark", lambda: (False, ImportError("No JVM needed for this regression")))
    monkeypatch.setenv("FLAML_MAX_CONCURRENT", "2")
    path = Path(__file__).resolve().parent / "spark" / "test_performance.py"
    spec = importlib.util.spec_from_file_location("offline_spark_performance", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("dataset_format", ["dataframe", "array"])
def test_spark_parallel_training_receives_local_data(tmp_path, monkeypatch, dataset_format):
    import numpy as np
    import pandas as pd

    import flaml
    from flaml.automl import data

    module = _spark_performance_module(monkeypatch)
    calls = []

    class FitReached(Exception):
        pass

    class Learner:
        def fit(self, **kwargs):
            calls.append(kwargs)
            raise FitReached()

    def unexpected_download(*args, **kwargs):
        pytest.fail("The default parallel-training test must not request OpenML data")

    monkeypatch.setattr(data, "load_openml_dataset", unexpected_download)
    monkeypatch.setattr(flaml, "AutoML", Learner)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FitReached):
        module.run_automl(dataset_format=dataset_format)
    assert len(calls) == 1
    settings = calls[0]
    assert settings["use_spark"] is True
    assert settings["n_concurrent_trials"] > 1
    assert isinstance(settings["X_train"], np.ndarray if dataset_format == "array" else pd.DataFrame)
    assert len(settings["X_train"]) == len(settings["y_train"]) > 0


def test_spark_parallel_training_cannot_pass_without_a_model(monkeypatch):
    from test.automl.test_notebook_example import _load_notebook_fixture
    from types import SimpleNamespace

    import flaml
    from flaml.automl import data

    module = _spark_performance_module(monkeypatch)
    learner = SimpleNamespace(fit=lambda **kwargs: None, best_estimator=None, best_config={}, best_loss=1.0)
    monkeypatch.setattr(data, "load_openml_dataset", lambda **kwargs: _load_notebook_fixture())
    monkeypatch.setattr(flaml, "AutoML", lambda: learner)
    with pytest.raises(AssertionError, match="must train a model"):
        module.run_automl()


def test_live_spark_parallel_training_propagates_tls_errors(monkeypatch):
    from requests.exceptions import SSLError

    from flaml.automl import data

    module = _spark_performance_module(monkeypatch)

    def certificate_failure(*args, **kwargs):
        raise SSLError("certificate hostname mismatch")

    monkeypatch.setattr(data, "load_openml_dataset", certificate_failure)
    with pytest.raises(SSLError, match="certificate hostname mismatch"):
        module.run_automl(live=True)
