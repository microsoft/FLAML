"""Run the Spark suite only after proving execution on separate containers."""

import json
import os
import socket
import sys
import time
from urllib.request import urlopen

import pytest


def _wait_for_workers(count):
    deadline = time.monotonic() + 120
    workers = []
    error = None
    while time.monotonic() < deadline:
        try:
            with urlopen("http://master:8080/json/", timeout=5) as response:
                workers = [worker for worker in json.load(response)["workers"] if worker["state"] == "ALIVE"]
            error = None
            if len(workers) == count and len({worker["host"] for worker in workers}) == count:
                return
        except (OSError, ValueError) as exc:
            error = str(exc)
        time.sleep(1)
    raise RuntimeError(f"Expected {count} distinct registered Spark workers; found {workers}; last error: {error}")


def _executor_identity(value):
    import os
    import socket
    import sys

    import coverage
    import pyspark
    from pyspark import TaskContext

    import flaml
    from flaml.tune.spark.utils import get_broadcast_data

    if TaskContext.get() is None:
        raise RuntimeError("Spark work ran outside an executor task")
    collector = coverage.Coverage.current()
    if collector is None:
        raise RuntimeError("Spark executor coverage instrumentation is not active")
    host, pid = socket.gethostname(), os.getpid()
    context = f"spark-worker:{host}:{pid}"
    collector.switch_context(context)
    value = get_broadcast_data(value)
    collector.save()
    proof = {"file": collector.get_data().data_filename(), "context": context, "pid": pid}
    return value, host, sys.version_info[:2], pyspark.__version__, flaml.__version__, proof


def _barrier_identity(values):
    from pyspark import BarrierTaskContext

    BarrierTaskContext.get().barrier()
    return [_executor_identity(sum(values))]


def _verify_worker_coverage(results):
    import inspect

    import coverage

    from flaml.tune.spark.utils import get_broadcast_data

    source_lines, start = inspect.getsourcelines(get_broadcast_data)
    expected_lines = set(range(start, start + len(source_lines)))
    for result in results:
        if len(result) != 6 or not isinstance(result[5], dict):
            raise RuntimeError("Missing Spark worker coverage evidence")
        proof = result[5]
        expected_context = f"spark-worker:{result[1]}:{proof.get('pid')}"
        if proof.get("context") != expected_context or not os.path.isfile(proof.get("file", "")):
            raise RuntimeError("Missing or mismatched Spark worker coverage shard")
        data = coverage.CoverageData(basename=proof["file"])
        data.read()
        data.set_query_context(expected_context)
        measured = [
            path for path in data.measured_files() if path.replace("\\", "/").endswith("flaml/tune/spark/utils.py")
        ]
        if not any(set(data.lines(path) or ()) & expected_lines for path in measured):
            raise RuntimeError("Spark worker coverage does not contain executed FLAML code")


def verify_cluster(spark, master, worker_count):
    context = spark.sparkContext
    if not master.startswith("spark://") or context.master != master:
        raise RuntimeError(f"Container tests require master {master!r}, not {context.master!r}")
    _wait_for_workers(worker_count)
    results = (
        context.parallelize(range(worker_count), worker_count).barrier().mapPartitions(_barrier_identity).collect()
    )
    hosts = {result[1] for result in results}
    if len(hosts) != worker_count or hosts.intersection({socket.gethostname(), "master", "driver"}):
        raise RuntimeError(f"Expected execution on {worker_count} worker containers, got {results}")

    import pyspark
    from joblib import Parallel, delayed, parallel_backend
    from joblibspark import register_spark

    import flaml

    expected_runtime = (sys.version_info[:2], pyspark.__version__, flaml.__version__)
    if any(result[2:5] != expected_runtime for result in results):
        raise RuntimeError(f"Driver/executor runtime mismatch: expected {expected_runtime}, got {results}")
    _verify_worker_coverage(results)

    register_spark()
    with parallel_backend("spark"):
        joblib_results = Parallel(n_jobs=worker_count, batch_size=1)(
            delayed(_executor_identity)(value) for value in range(worker_count)
        )
    if (
        [result[0] for result in joblib_results] != list(range(worker_count))
        or not {result[1] for result in joblib_results}.issubset(hosts)
        or any(result[2:5] != expected_runtime for result in joblib_results)
    ):
        raise RuntimeError(f"Joblib did not execute on the verified Spark workers: {joblib_results}")
    _verify_worker_coverage(joblib_results)
    return {"spark": results, "joblib": joblib_results}


class RequiredSparkTests:
    """Require every selected compatibility test, including each parameter case, to pass."""

    def __init__(self, paths):
        self.paths = paths
        self.pending = set()
        self.passed = set()

    def pytest_collection_finish(self, session):
        self.pending.update(item.nodeid for item in session.items)

    def pytest_deselected(self, items):
        self.pending.update(item.nodeid for item in items)

    def pytest_runtest_logreport(self, report):
        if report.when == "setup" or not report.passed:
            self.passed.discard(report.nodeid)
        elif report.when == "call":
            self.passed.add(report.nodeid)

    def pytest_sessionfinish(self, session, exitstatus):
        if exitstatus != 0:
            return
        covered = set(self.passed)
        covered.update(node.split("::", 1)[0] for node in self.passed)
        missing = (set(self.paths) - covered) | (self.pending - self.passed)
        if missing:
            session.config.pluginmanager.get_plugin("terminalreporter").write_line(
                "Required Spark tests did not pass: " + ", ".join(sorted(missing))
            )
            session.exitstatus = pytest.ExitCode.TESTS_FAILED


class ClusterTests:
    def __init__(self, master, worker_count):
        self.master = master
        self.worker_count = worker_count
        self.spark = None
        self.terminal = None

    def pytest_sessionstart(self, session):
        from test.spark._init_spark import init_spark_session

        self.terminal = session.config.pluginmanager.get_plugin("terminalreporter")
        self.spark = init_spark_session("flaml-container-tests")
        evidence = verify_cluster(self.spark, self.master, self.worker_count)
        self.terminal.write_line("Container executor proof: " + json.dumps(evidence))

    def pytest_runtest_logreport(self, report):
        if self.terminal is not None and report.outcome in ("failed", "rerun"):
            self.terminal.write_line(f"\n{report.nodeid} [{report.when}]:\n{report.longreprtext}")

    def pytest_sessionfinish(self, session, exitstatus):
        if exitstatus == 0:
            results = (
                self.spark.sparkContext.parallelize(range(self.worker_count), self.worker_count)
                .barrier()
                .mapPartitions(_barrier_identity)
                .collect()
            )
            _verify_worker_coverage(results)
            session.config.pluginmanager.get_plugin("terminalreporter").write_line(
                "Final worker coverage proof: " + json.dumps(results)
            )


def main():
    master = os.environ.get("FLAML_TEST_SPARK_MASTER", "")
    worker_count = int(os.environ.get("FLAML_TEST_SPARK_WORKERS", "0"))
    if not master.startswith("spark://") or worker_count < 2:
        raise RuntimeError("Container tests require FLAML_TEST_SPARK_MASTER and at least two FLAML_TEST_SPARK_WORKERS")
    guard = ClusterTests(master, worker_count)
    plugins = [guard]
    paths = ["test/"]
    if not sys.argv[1:] and sys.version_info[:2] == (3, 15):
        paths = [
            "test/spark/test_ensemble.py::TestEnsemble::test_ensemble",
            "test/spark/test_multiclass.py::TestMultiClass::test_custom_learner",
            "test/spark/test_tune.py::test_tune_spark",
            "test/spark/test_utils.py::test_overtime_monitor_requires_a_real_spark_cancellation[False]",
            "test/spark/test_utils.py::test_overtime_monitor_requires_a_real_spark_cancellation[True]",
            "test/spark/test_utils.py::test_requested_cancellation_does_not_hide_a_real_spark_worker_failure[False]",
            "test/spark/test_utils.py::test_requested_cancellation_does_not_hide_a_real_spark_worker_failure[True]",
            "test/spark/test_utils.py::test_automl_spark_data_entry_preserves_ansi_options",
            "test/spark/test_utils.py::test_concat_scopes_ansi_compatibility[left]",
            "test/spark/test_utils.py::test_concat_scopes_ansi_compatibility[right]",
            "test/spark/test_utils.py::test_concat_scopes_ansi_compatibility[both]",
            "test/spark/test_dtype_contracts.py",
        ]
        plugins.append(RequiredSparkTests(paths))
    try:
        return pytest.main(
            sys.argv[1:]
            or [
                *paths,
                "--ignore=test/nlp",
                "--reruns",
                "2",
                "--reruns-delay",
                "10",
                "--junitxml=/coverage/pytest.xml",
                "-v",
                "-m",
                "spark",
            ],
            plugins=plugins,
        )
    finally:
        if guard.spark is not None:
            guard.spark.stop()
            guard.spark.sparkContext._gateway.shutdown_callback_server()


if __name__ == "__main__":
    raise SystemExit(main())
