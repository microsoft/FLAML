"""Unit coverage for Spark test configuration without importing FLAML or starting a JVM."""

import importlib.util
import sys
import unittest
from pathlib import Path
from test import conftest
from test._artifact_paths import TEST_DATA_HOME
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

TEST_ROOT = Path(__file__).resolve().parent
COMMON_JARS = [
    "com.microsoft.azure:synapseml_2.12:1.0.14",
    "org.apache.hadoop:hadoop-azure:3.3.5",
    "com.microsoft.azure:azure-storage:8.6.6",
]


def _load_spark_test(name):
    spec = importlib.util.spec_from_file_location(Path(name).stem, TEST_ROOT / "spark" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def spark_dependencies(monkeypatch):
    """Replace optional imports, including the learner broadcast that writes a module."""
    builder = Mock()
    builder.appName.return_value = builder
    builder.master.return_value = builder
    builder.config.return_value = builder
    mlflow = SimpleNamespace(__version__="2.22.1")
    utils = SimpleNamespace(_spark_major_minor_version=(3, 5), check_spark=Mock(return_value=(True, None)))
    automl = Mock()
    learner = Mock()
    datasets = SimpleNamespace(load_wine=Mock(return_value=(object(), object())))
    modules = {
        "flaml": SimpleNamespace(__path__=[], AutoML=automl),
        "flaml.automl": SimpleNamespace(__path__=[]),
        "flaml.automl.spark": SimpleNamespace(
            disable_spark_ansi_mode=Mock(return_value=(None, None, False)), restore_spark_ansi_mode=Mock()
        ),
        "flaml.tune": SimpleNamespace(__path__=[]),
        "flaml.tune.spark": SimpleNamespace(__path__=[]),
        "flaml.tune.spark.utils": utils,
        "flaml.tune.spark.mylearner": SimpleNamespace(MyRegularizedGreedyForest=learner),
        "mlflow": mlflow,
        "pyspark": SimpleNamespace(sql=SimpleNamespace(SparkSession=SimpleNamespace(builder=builder))),
        "sklearn": SimpleNamespace(__path__=[]),
        "sklearn.datasets": datasets,
        "test": SimpleNamespace(__path__=[]),
        "test.conftest": conftest,
        "test.spark": SimpleNamespace(__path__=[]),
        "test.spark.custom_mylearner": SimpleNamespace(__all__=[]),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.chdir(TEST_ROOT.parent)
    monkeypatch.delenv("FLAML_TEST_MAVEN_REPOSITORIES", raising=False)
    monkeypatch.setenv("FLAML_MAX_CONCURRENT", "2")
    return SimpleNamespace(
        builder=builder, mlflow=mlflow, utils=utils, automl=automl, learner=learner, datasets=datasets
    )


@pytest.mark.parametrize(
    "mlflow_version,spark_version,mlflow_artifact",
    [
        ("2.8.2", (3, 5), "mlflow-spark"),
        ("2.9.0", (3, 5), "mlflow-spark_2.12"),
        ("2.10.0", (3, 5), "mlflow-spark_2.12"),
        ("2.22.1", (3, 5), "mlflow-spark_2.12"),
        ("2.8.2", (4, 0), "mlflow-spark"),
        ("2.9.1", (4, 0), "mlflow-spark_2.13"),
        ("2.22.1", (4, 0), "mlflow-spark_2.13"),
        ("2.8.2", (4, 1), "mlflow-spark"),
        ("2.22.1", (4, 1), "mlflow-spark_2.13"),
    ],
)
def test_spark_jars_preserve_common_coordinates(spark_dependencies, mlflow_version, spark_version, mlflow_artifact):
    spark_dependencies.mlflow.__version__ = mlflow_version
    spark_dependencies.utils._spark_major_minor_version = spark_version
    module = _load_spark_test("_init_spark")

    assert module._spark_jars_packages().split(",") == COMMON_JARS + [f"org.mlflow:{mlflow_artifact}:{mlflow_version}"]
    spark_dependencies.builder.getOrCreate.assert_not_called()
    spark_dependencies.utils.check_spark.assert_not_called()


@pytest.mark.parametrize("repositories", [None, "", "https://example.invalid/maven"])
def test_init_spark_session_configures_jars_and_preserves_options(monkeypatch, spark_dependencies, repositories):
    if repositories is not None:
        monkeypatch.setenv("FLAML_TEST_MAVEN_REPOSITORIES", repositories)
    module = _load_spark_test("_init_spark")

    spark = module.init_spark_session(app_name="jar-test", master="local[1]")

    builder = spark_dependencies.builder
    assert spark is builder.getOrCreate.return_value
    builder.appName.assert_called_once_with("jar-test")
    builder.master.assert_called_once_with("local[1]")
    assert builder.config.call_args_list == [
        call("spark.jars.packages", ",".join(COMMON_JARS + ["org.mlflow:mlflow-spark_2.12:2.22.1"])),
        call("spark.jars.repositories", repositories or "https://mmlspark.azureedge.net/maven"),
        call("spark.sql.debug.maxToStringFields", "100"),
        call("spark.driver.extraJavaOptions", "-Xss1m"),
        call("spark.executor.extraJavaOptions", "-Xss1m"),
    ]
    builder.getOrCreate.assert_called_once_with()
    spark.sparkContext._conf.set.assert_called_once_with(
        "spark.mlflow.pysparkml.autolog.logModelAllowlistFile",
        "https://mmlspark.blob.core.windows.net/publicwasb/log_model_allowlist.txt",
    )


@pytest.mark.parametrize("entrypoint", ["init_spark_session", "setup_spark_for_tests"])
@pytest.mark.parametrize(
    "configured_master,explicit_master,expected_master",
    [
        (None, None, "local[2]"),
        ("spark://master:7077", None, "spark://master:7077"),
        ("spark://master:7077", "local[1]", "local[1]"),
    ],
)
def test_spark_setup_honors_cluster_without_changing_local_defaults(
    monkeypatch, spark_dependencies, entrypoint, configured_master, explicit_master, expected_master
):
    module = _load_spark_test("_init_spark")
    environment = {"FLAML_TEST_SPARK_MASTER": configured_master} if configured_master else {}
    monkeypatch.setattr(module, "os", SimpleNamespace(name="posix", environ=environment))
    monkeypatch.setattr(module, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(module, "atexit", SimpleNamespace(register=Mock()))

    kwargs = {"master": explicit_master} if explicit_master else {}
    getattr(module, entrypoint)(**kwargs)

    spark_dependencies.builder.master.assert_called_once_with(expected_master)


@pytest.mark.parametrize(
    "master,hosts",
    [
        ("local[2]", ["worker-1", "worker-2"]),
        ("spark://master:7077", ["worker-1", "worker-1"]),
        ("spark://master:7077", ["driver", "worker-2"]),
    ],
)
def test_container_guard_rejects_local_or_incomplete_execution(monkeypatch, master, hosts):
    module = _load_spark_test(Path("containers") / "run_tests")
    spark = Mock()
    spark.sparkContext.master = master
    spark.sparkContext.parallelize.return_value.barrier.return_value.mapPartitions.return_value.collect.return_value = [
        (index, host) for index, host in enumerate(hosts)
    ]
    monkeypatch.setattr(module, "_wait_for_workers", Mock())

    with pytest.raises(RuntimeError, match="Container tests require master|Expected execution on"):
        module.verify_cluster(spark, "spark://master:7077", 2)
    if master.startswith("local"):
        spark.sparkContext.parallelize.assert_not_called()


@pytest.mark.parametrize("master,workers", [("", "0"), ("spark://master:7077", "1")])
def test_container_runner_requires_an_explicit_multiworker_cluster(monkeypatch, master, workers):
    module = _load_spark_test(Path("containers") / "run_tests")
    monkeypatch.setenv("FLAML_TEST_SPARK_MASTER", master)
    monkeypatch.setenv("FLAML_TEST_SPARK_WORKERS", workers)
    with pytest.raises(RuntimeError, match="Container tests require"):
        module.main()


@pytest.mark.parametrize("measured_context", ["spark-worker:worker-1:123", "driver"])
def test_container_coverage_gate_requires_actual_worker_context(tmp_path, measured_context):
    import coverage

    from flaml.tune.spark.utils import get_broadcast_data

    module = _load_spark_test(Path("containers") / "run_tests")
    filename = str(tmp_path / "worker.coverage")
    data = coverage.CoverageData(basename=filename)
    data.set_context(measured_context)
    data.add_lines({"flaml/tune/spark/utils.py": [get_broadcast_data.__code__.co_firstlineno + 1]})
    data.write()
    results = [
        (
            0,
            "worker-1",
            (3, 11),
            "3.5.1",
            "2.8.0",
            {"file": filename, "context": "spark-worker:worker-1:123", "pid": 123},
        )
    ]
    if measured_context == "driver":
        with pytest.raises(RuntimeError, match="executed FLAML code"):
            module._verify_worker_coverage(results)
    else:
        module._verify_worker_coverage(results)


def test_container_coverage_gate_rejects_missing_shards(tmp_path):
    module = _load_spark_test(Path("containers") / "run_tests")
    with pytest.raises(RuntimeError, match="coverage shard"):
        module._verify_worker_coverage(
            [
                (
                    0,
                    "worker",
                    (3, 11),
                    "3.5.1",
                    "2.8.0",
                    {"file": str(tmp_path / "missing"), "context": "spark-worker:worker:1", "pid": 1},
                )
            ]
        )


def test_executor_guard_flushes_real_flaml_coverage(tmp_path):
    import subprocess
    import textwrap

    code = textwrap.dedent(
        f"""
        import sys
        from types import ModuleType, SimpleNamespace
        import coverage
        import flaml
        from test.spark.containers.run_tests import _executor_identity, _verify_worker_coverage

        fake = ModuleType("pyspark")
        fake.__version__ = "test-runtime"
        fake.TaskContext = SimpleNamespace(get=lambda: object())
        sys.modules["pyspark"] = fake
        collector = coverage.Coverage(
            source=["flaml"], branch=True, data_file={str(tmp_path / "worker.coverage")!r}, data_suffix=True
        )
        collector.start()
        try:
            result = _executor_identity(7)
            assert result[0] == 7
            _verify_worker_coverage([result])
        finally:
            collector.stop()
            collector.save()
        print("worker-coverage-verified")
    """
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "worker-coverage-verified" in result.stdout


@pytest.mark.parametrize("invalid", ["spark-runtime", "joblib-host", "joblib-runtime"])
def test_container_guard_rejects_runtime_or_joblib_mismatch(monkeypatch, invalid):
    from contextlib import nullcontext

    import flaml

    module = _load_spark_test(Path("containers") / "run_tests")
    runtime = (sys.version_info[:2], "3.5.1", flaml.__version__)
    results = [(index, f"worker-{index}", *runtime) for index in range(2)]
    joblib_results = list(results)
    if invalid == "spark-runtime":
        results[0] = (0, "worker-0", (0, 0), *runtime[1:])
    elif invalid == "joblib-host":
        joblib_results[0] = (0, "driver", *runtime)
    else:
        joblib_results[0] = (0, "worker-0", (0, 0), *runtime[1:])
    spark = Mock()
    spark.sparkContext.master = "spark://master:7077"
    spark.sparkContext.parallelize.return_value.barrier.return_value.mapPartitions.return_value.collect.return_value = (
        results
    )
    monkeypatch.setattr(module, "_wait_for_workers", Mock())
    monkeypatch.setattr(module, "_verify_worker_coverage", Mock())
    monkeypatch.setitem(sys.modules, "pyspark", SimpleNamespace(__version__="3.5.1"))
    monkeypatch.setitem(sys.modules, "joblibspark", SimpleNamespace(register_spark=lambda: None))
    monkeypatch.setitem(
        sys.modules,
        "joblib",
        SimpleNamespace(
            Parallel=lambda **kwargs: lambda jobs: joblib_results,
            delayed=lambda function: lambda value: (function, value),
            parallel_backend=lambda name: nullcontext(),
        ),
    )
    with pytest.raises(RuntimeError, match="runtime mismatch|Joblib did not execute"):
        module.verify_cluster(spark, "spark://master:7077", 2)


@pytest.mark.parametrize("hosts", [("worker-a", "worker-b"), ("worker-a", "worker-a")])
def test_container_registration_wait_requires_distinct_alive_workers(monkeypatch, hosts):
    import io
    import json

    module = _load_spark_test(Path("containers") / "run_tests")
    payload = json.dumps({"workers": [{"state": "ALIVE", "host": host} for host in hosts]}).encode()
    request = Mock(side_effect=lambda *args, **kwargs: io.BytesIO(payload))
    clock = SimpleNamespace(monotonic=Mock(side_effect=[0, 1, 121]), sleep=Mock())
    monkeypatch.setattr(module, "urlopen", request)
    monkeypatch.setattr(module, "time", clock)
    if len(set(hosts)) == 1:
        with pytest.raises(RuntimeError, match="distinct registered Spark workers"):
            module._wait_for_workers(2)
        clock.sleep.assert_called_once_with(1)
    else:
        module._wait_for_workers(2)
        clock.sleep.assert_not_called()
    request.assert_called_once_with("http://master:8080/json/", timeout=5)


@pytest.mark.parametrize("python_version", [(3, 10), (3, 11), (3, 12), (3, 13), (3, 14), (3, 15)])
@pytest.mark.parametrize("has_catboost", [False, True])
def test_ensemble_is_not_skipped_on_supported_python(monkeypatch, spark_dependencies, python_version, has_catboost):
    monkeypatch.setitem(sys.modules, "sklearn.ensemble", SimpleNamespace(StackingClassifier=SimpleNamespace))
    monkeypatch.setitem(sys.modules, "rgf.sklearn", SimpleNamespace(RGFClassifier=SimpleNamespace))
    automl = spark_dependencies.automl.return_value
    automl.model = SimpleNamespace(final_estimator_=SimpleNamespace(estimator=SimpleNamespace()))
    automl.predict.return_value = [0, 1, 2]
    spark_dependencies.datasets.load_wine.return_value = ([1, 2, 3], [0, 1, 2])
    monkeypatch.setattr(conftest, "CatBoostClassifier", Mock() if has_catboost else None)
    with monkeypatch.context() as version_patch:
        version_patch.setattr(sys, "version_info", (*python_version, 0, "final", 0))
        module = _load_spark_test("test_ensemble")

    result = unittest.TestResult()
    module.TestEnsemble("test_ensemble").run(result)

    assert result.testsRun == 1
    assert not result.errors
    assert not result.failures
    assert not result.skipped
    spark_dependencies.automl.assert_called_once_with()
    automl.add_learner.assert_called_once_with(learner_name="RGF", learner_class=spark_dependencies.learner)
    automl.fit.assert_called_once()
    settings = automl.fit.call_args.kwargs
    assert settings["X_train"] is spark_dependencies.datasets.load_wine.return_value[0]
    assert settings["y_train"] is spark_dependencies.datasets.load_wine.return_value[1]
    assert settings["use_spark"] is True
    assert settings["n_concurrent_trials"] == 2
    assert settings["estimator_list"] == (["rf", "xgboost", "catboost"] if has_catboost else ["rf", "xgboost"])
    assert settings["max_iter"] == len(settings["estimator_list"])
    assert set(settings["starting_points"]) == set(settings["estimator_list"])
    assert settings["ensemble"] == {
        "final_estimator": spark_dependencies.learner.return_value,
        "passthrough": False,
        "n_jobs": 1,
    }


@pytest.mark.parametrize("missing_dependency", ["spark", "custom_learner", "repository_root"])
def test_ensemble_still_skips_missing_prerequisites(monkeypatch, spark_dependencies, missing_dependency):
    if missing_dependency == "spark":
        spark_dependencies.utils.check_spark.return_value = (False, ImportError("PySpark is not installed"))
    elif missing_dependency == "custom_learner":
        monkeypatch.setitem(sys.modules, "flaml.tune.spark.mylearner", None)
    else:
        monkeypatch.chdir(TEST_ROOT)
    module = _load_spark_test("test_ensemble")

    result = unittest.TestResult()
    module.TestEnsemble("test_ensemble").run(result)

    assert result.testsRun == 1
    assert not result.errors
    assert not result.failures
    assert len(result.skipped) == 1
    spark_dependencies.automl.assert_not_called()


@pytest.mark.parametrize(
    "outcome", ["passed", "skipped", "missing", "missing_case", "deselected", "teardown_skip", "retry", "retry_skip"]
)
def test_required_spark_tests_reject_incomplete_selection(outcome):
    module = _load_spark_test(Path("containers") / "run_tests")
    guard = module.RequiredSparkTests(
        ["test_dtype.py", "test_utils.py::test_cancel[0]", "test_utils.py::test_cancel[1]"]
    )
    session = Mock(exitstatus=0)
    session.items = [SimpleNamespace(nodeid="test_dtype.py::test_cast")]
    if outcome != "missing":
        session.items.extend(SimpleNamespace(nodeid=f"test_utils.py::test_cancel[{i}]") for i in range(2))
    if outcome == "deselected":
        guard.pytest_deselected([session.items.pop()])
    if outcome == "missing_case":
        session.items.pop()
    guard.pytest_collection_finish(session)
    for item in session.items:
        case = outcome if item.nodeid.endswith("[1]") else "passed"
        phases = [("setup", True), ("call", case != "skipped"), ("teardown", case not in ("teardown_skip", "retry"))]
        if case == "retry":
            phases.extend([("setup", True), ("call", True), ("teardown", True)])
        elif case == "retry_skip":
            phases.extend([("setup", False), ("teardown", True)])
        for when, passed in phases:
            guard.pytest_runtest_logreport(SimpleNamespace(nodeid=item.nodeid, when=when, passed=passed))
    guard.pytest_sessionfinish(session, 0)
    assert session.exitstatus == (0 if outcome in ("passed", "retry") else pytest.ExitCode.TESTS_FAILED)


@pytest.mark.parametrize("outcome", ["passed", "failed", "rerun"])
def test_container_logs_failures_before_session_finish(outcome):
    module = _load_spark_test(Path("containers") / "run_tests")
    guard = module.ClusterTests("spark://master:7077", 2)
    terminal = Mock()
    guard.terminal = terminal
    report = SimpleNamespace(
        outcome=outcome,
        nodeid="test/spark/test_notebook.py::test_automl_lightgbm_test",
        when="call",
        longreprtext="CellExecutionError: fixture download failed",
    )

    guard.pytest_runtest_logreport(report)

    if outcome == "passed":
        terminal.write_line.assert_not_called()
    else:
        output = terminal.write_line.call_args.args[0]
        assert report.nodeid in output
        assert report.longreprtext in output


@pytest.mark.parametrize("live", [False, True])
@pytest.mark.parametrize("execution_fails", [False, True])
def test_notebook_isolates_writes_and_retains_execution_diagnostics(
    tmp_path, monkeypatch, spark_dependencies, live, execution_fails
):
    import os

    import nbformat

    module = _load_spark_test("test_notebook")
    monkeypatch.setenv("FLAML_TEST_DATA_HOME", "inherited-invalid-cache")
    monkeypatch.setenv("FLAML_TEST_SPARK_DIAGNOSTICS", str(tmp_path))
    notebook_path = TEST_ROOT.parent / "notebook" / "integrate_spark.ipynb"
    original = nbformat.read(notebook_path, as_version=4)
    workdirs = []

    class Kernel:
        def __init__(self, **kwargs):
            pass

        def preprocess(self, notebook, resources):
            directory = Path(resources["metadata"]["path"])
            assert directory.is_dir()
            assert not directory.is_relative_to(TEST_ROOT.parent)
            workdirs.append(directory)
            exec(notebook.cells[0].source, {})
            if live:
                assert "FLAML_TEST_DATA_HOME" not in os.environ
            else:
                assert Path(os.environ["FLAML_TEST_DATA_HOME"]) == Path(TEST_DATA_HOME)
            assert [cell.source for cell in notebook.cells[1:]] == [cell.source for cell in original.cells]
            publication_directory = Path(spark_dependencies.utils.__file__).parent
            assert publication_directory.is_relative_to(directory)
            (publication_directory / "mylearner.py").write_text("value = 1\n", encoding="utf-8")
            notebook.metadata["kernel_reached"] = True
            if execution_fails:
                raise RuntimeError("notebook execution failed")

    monkeypatch.setattr(module, "ExecutePreprocessor", Kernel)
    if execution_fails:
        with pytest.raises(RuntimeError, match="notebook execution failed"):
            module.run_notebook("integrate_spark.ipynb", data_home=None if live else TEST_DATA_HOME)
    else:
        module.run_notebook("integrate_spark.ipynb", data_home=None if live else TEST_DATA_HOME)

    reports = list(tmp_path.glob("*.ipynb"))
    assert len(reports) == 1
    assert nbformat.read(reports[0], as_version=4).metadata["kernel_reached"]
    assert len(workdirs) == 1
    assert not workdirs[0].exists()
