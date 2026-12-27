import io
import logging
import os
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from test._artifact_paths import TEST_DATA_HOME, artifact_path
from threading import Event
from types import SimpleNamespace

import pytest
from sklearn.datasets import fetch_california_housing, load_iris

from flaml import AutoML, tune
from flaml.tune.space import unflatten_hierarchical


@pytest.mark.parametrize("verbose", [0, 3, 4, 5])
def test_automl_module_verbosity(verbose, caplog):
    X, y = load_iris(return_X_y=True)
    AutoML().fit(
        X_train=X,
        y_train=y,
        task="classification",
        estimator_list=["rf"],
        eval_method="holdout",
        max_iter=1,
        n_jobs=1,
        verbose=verbose,
    )
    records = {(r.name, r.levelno) for r in caplog.records}
    assert (("flaml.automl.automl", logging.INFO) in records) == (verbose >= 3)
    assert (("flaml.automl.model", logging.DEBUG) in records) == (verbose >= 4)


@pytest.mark.parametrize("verbose", [0, 2, 3])
def test_tune_module_verbosity(verbose, caplog):
    tune.run(
        lambda config: {"score": config["x"]},
        config={"x": tune.randint(1, 5)},
        metric="score",
        mode="max",
        num_samples=1,
        verbose=verbose,
    )
    records = {(r.name, r.levelno) for r in caplog.records}
    assert (("flaml.tune.searcher.blendsearch", logging.INFO) in records) == (verbose > 0)
    assert (("flaml.tune.tune", logging.DEBUG) in records) == (verbose == 3)


def test_automl_restores_logger_after_invalid_metric():
    package_logger = logging.getLogger("flaml.automl")
    level, handlers = package_logger.level, package_logger.handlers
    X, y = load_iris(return_X_y=True)
    with pytest.raises(ValueError, match="only supports binary classification"):
        AutoML().fit(X_train=X, y_train=y, task="classification", metric="roc_auc", verbose=4)
    assert package_logger.level == level
    assert package_logger.handlers is handlers


def test_tune_restores_logger_after_invalid_ray_argument():
    package_logger = logging.getLogger("flaml.tune")
    level, handlers = package_logger.level, package_logger.handlers
    with pytest.raises(AssertionError, match="ray_args"):
        tune.run(lambda config: 1, use_ray=False, checkpoint_at_end=True)
    assert package_logger.level == level
    assert package_logger.handlers is handlers


@pytest.mark.parametrize("worker", [False, True])
def test_nested_tune_logs_reach_caller_and_current_run_handlers(tmp_path, monkeypatch, worker):
    package_logger = logging.getLogger("flaml.tune")
    child = logging.getLogger("flaml.tune.objective")
    stream = io.StringIO()
    caller_log, outer_log, inner_log = (tmp_path / name for name in ("caller.log", "outer.log", "inner.log"))

    def inner(config):
        child.info("inner objective")
        return 1

    def nested_search():
        tune.run(inner, config={}, num_samples=1, log_file_name=str(inner_log))

    def outer(config):
        if worker:
            with ThreadPoolExecutor(max_workers=1) as pool:
                pool.submit(nested_search).result()
        else:
            nested_search()
        child.info("outer objective")
        return 1

    with closing(logging.FileHandler(caller_log)) as handler:
        handlers = [handler, logging.StreamHandler(stream)]
        monkeypatch.setattr(package_logger, "handlers", handlers)
        tune.run(outer, config={}, num_samples=1, log_file_name=str(outer_log))
        assert package_logger.handlers is handlers
        assert handler.stream is not None
    for text in (caller_log.read_text(), stream.getvalue()):
        assert text.count("inner objective") == text.count("outer objective") == 1
    assert "inner objective" in inner_log.read_text()
    assert "outer objective" in outer_log.read_text()
    assert "inner objective" not in outer_log.read_text()


@pytest.mark.parametrize("verbose", [0, None])
def test_ray_setup_respects_quiet_verbosity(caplog, monkeypatch, verbose, tmp_path):
    caplog.set_level(logging.INFO, logger="flaml.tune")
    monkeypatch.setitem(sys.modules, "ray", None)
    with pytest.raises(ImportError, match="Failed to import ray tune"):
        tune.run(lambda config: 1, config={}, search_alg="CFO", verbose=verbose, use_ray=True, local_dir=str(tmp_path))
    assert any("Using search algorithm" in message for message in caplog.messages) == (verbose is None)


def test_automl_progress_reaches_configured_logger(monkeypatch):
    from flaml.automl.logger import init_logger, logger

    stream = io.StringIO()
    monkeypatch.setattr(logger, "handlers", [logging.StreamHandler(stream)])
    monkeypatch.setattr(logger, "propagate", False)
    assert init_logger() is logger
    X, y = load_iris(return_X_y=True)
    AutoML().fit(X, y, task="classification", estimator_list=["rf"], max_iter=1, n_jobs=1, verbose=3)
    assert "task = classification" in stream.getvalue()


def test_overlapping_fits_restore_logger_in_completion_order(monkeypatch):
    logger = logging.getLogger("flaml.automl")
    handlers = []
    monkeypatch.setattr(logger, "handlers", handlers)
    monkeypatch.setattr(logger, "propagate", False)
    monkeypatch.setattr(logger, "level", logging.WARNING)
    X, y = load_iris(return_X_y=True)

    def fit(verbose, ready, finish):
        def stop(*args, **kwargs):
            ready.set()
            assert finish.wait(timeout=10)
            raise RuntimeError("stop before training")

        model = AutoML()
        model._validate_resampler = stop
        with pytest.raises(RuntimeError, match="stop before training"):
            model.fit(X, y, task="classification", verbose=verbose)

    first, second, finish_first, finish_second = Event(), Event(), Event(), Event()
    with ThreadPoolExecutor(max_workers=2) as pool:
        try:
            debug = pool.submit(fit, 4, first, finish_first)
            assert first.wait(timeout=10)
            quiet = pool.submit(fit, 0, second, finish_second)
            assert second.wait(timeout=10)
            finish_first.set()
            debug.result()
            assert logger.level == logging.CRITICAL
        finally:
            finish_first.set()
            finish_second.set()
        quiet.result()
    assert logger.handlers is handlers
    assert logger.level == logging.WARNING


def test_overlapping_fits_restore_after_interleaved_setup(monkeypatch):
    import flaml.automl.automl as automl

    logger = logging.getLogger("flaml.automl")
    handlers = []
    monkeypatch.setattr(logger, "level", logging.WARNING)
    monkeypatch.setattr(logger, "handlers", handlers)
    monkeypatch.setattr(logger, "propagate", False)
    entered, both_started, debug_ready, quiet_done = Event(), Event(), Event(), Event()
    task_factory = automl.task_factory

    def setup(task, *args):
        # Both fits enter before either has applied its verbosity.
        if task == "classification":
            entered.set()
            assert both_started.wait(timeout=10)
        else:
            both_started.set()
            assert debug_ready.wait(timeout=10)
        return task_factory(task, *args)

    def fit(task, verbose):
        def stop(*args, **kwargs):
            if verbose == 4:
                debug_ready.set()
                assert quiet_done.wait(timeout=10)
                assert logger.level == logging.DEBUG
                assert logger.handlers
            raise RuntimeError("stop before training")

        model = AutoML()
        model._validate_resampler = stop
        with pytest.raises(RuntimeError, match="stop before training"):
            model.fit([[0], [1]], [0, 1], task=task, verbose=verbose, mlflow_logging=False)

    monkeypatch.setattr(automl, "task_factory", setup)
    with ThreadPoolExecutor(max_workers=1) as pool:
        debug = pool.submit(fit, "classification", 4)
        assert entered.wait(timeout=10)
        try:
            fit("regression", 0)
        finally:
            quiet_done.set()
        debug.result()
    assert logger.level == logging.WARNING
    assert logger.handlers is handlers


def test_tune_detaches_log_before_close(tmp_path, monkeypatch):
    logger = logging.getLogger("flaml.tune")
    path = tmp_path / "run.log"
    close = logging.FileHandler.close
    reopened = []

    def close_and_log(handler):
        close(handler)
        if handler.baseFilename == str(path):
            logger.info("during close")
            reopened.append(handler.stream is not None)
            close(handler)

    monkeypatch.setattr(logging.FileHandler, "close", close_and_log)
    tune.run(lambda config: 1, config={}, num_samples=1, log_file_name=str(path), mlflow_logging=False)
    assert reopened == [False]
    assert "during close" not in path.read_text()


def test_tune_keeps_finished_run_log_closed_after_nested_scope(tmp_path, monkeypatch):
    from flaml.tune.logger import _configure_logging, _logging_scope, logger

    path = tmp_path / "first.log"
    stream = io.StringIO()
    handlers = [logging.StreamHandler(stream)]
    monkeypatch.setattr(logger, "handlers", handlers)
    ready, finish = Event(), Event()

    def objective(config):
        logger.warning("first run")
        ready.set()
        assert finish.wait(timeout=10)
        return 1

    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(
            tune.run, objective, config={}, num_samples=1, log_file_name=str(path), mlflow_logging=False
        )
        try:
            assert ready.wait(timeout=10)
            owned = next(h for h in logger.handlers if isinstance(h, logging.FileHandler))
            # AutoML changes only the level before its nested Tune run swaps the handlers.
            with _logging_scope(logger):
                with _configure_logging():
                    logger.setLevel(logging.WARNING)
                with _logging_scope(logger):
                    with _configure_logging():
                        logger.handlers = handlers.copy()
                    finish.set()
                    first.result()
                    assert owned.stream is None
                    contents = path.read_bytes()
                logger.warning("after first run ended")
                assert owned.stream is None
                assert path.read_bytes() == contents
                assert owned not in logger.handlers
        finally:
            finish.set()
    assert b"first run" in contents
    assert "after first run ended" in stream.getvalue()
    assert logger.handlers is handlers


def test_quiet_fit_silences_searcher_setup_in_outer_run(tmp_path):
    X, y = load_iris(return_X_y=True)
    path = tmp_path / "outer.log"

    def objective(config):
        child = logging.getLogger("flaml.tune.objective")
        child.info("starting fit")
        AutoML().fit(X, y, task="regression", estimator_list=["enet"], max_iter=2, n_jobs=1, verbose=0)
        child.info("back in outer run")
        return 1

    tune.run(objective, config={}, num_samples=1, log_file_name=str(path), verbose=2)
    output = path.read_text().split("starting fit")[1]
    assert "No low-cost partial config" not in output
    assert "back in outer run" in output


def test_failed_fit_keeps_quiet_verbosity_through_cleanup(caplog):
    package_logger = logging.getLogger("flaml.automl")
    caplog.set_level(logging.WARNING, logger=package_logger.name)

    def fail(*args, **kwargs):
        instance.mlflow_integration = SimpleNamespace(resume_mlflow=cleanup)
        raise RuntimeError("training failed")

    def cleanup():
        logging.getLogger("flaml.automl.cleanup").warning("during cleanup")

    instance = AutoML()
    instance.wait_futures = cleanup
    instance._validate_resampler = fail
    with pytest.raises(RuntimeError, match="training failed"):
        instance.fit([[0], [1]], [0, 1], task="classification", verbose=0, mlflow_logging=False)
    assert "during cleanup" not in caplog.messages
    assert package_logger.level == logging.WARNING


class TestLogging(unittest.TestCase):
    def test_logging_level(self):
        from flaml import logger, logger_formatter

        with tempfile.TemporaryDirectory() as d:
            training_log = os.path.join(d, "training.log")

            # Configure logging for the FLAML logger
            # and add a handler that outputs to a buffer.
            logger.setLevel(logging.INFO)
            buf = io.StringIO()
            ch = logging.StreamHandler(buf)
            ch.setFormatter(logger_formatter)
            logger.addHandler(ch)

            # Run a simple job.
            automl = AutoML()
            automl_settings = {
                "time_budget": 1,
                "metric": "rmse",
                "task": "regression",
                "log_file_name": training_log,
                "log_training_metric": True,
                "n_jobs": 1,
                "model_history": True,
                "keep_search_state": True,
                "learner_selector": "roundrobin",
            }
            X_train, y_train = fetch_california_housing(
                return_X_y=True, data_home=TEST_DATA_HOME, download_if_missing=False
            )
            n = len(y_train) >> 1
            print(automl.model, automl.classes_, automl.predict(X_train))
            automl.fit(
                X_train=X_train[:n], y_train=y_train[:n], X_val=X_train[n:], y_val=y_train[n:], **automl_settings
            )
            logger.info(automl.search_space)
            logger.info(automl.low_cost_partial_config)
            logger.info(automl.points_to_evaluate)
            logger.info(automl.cat_hp_cost)
            import optuna as ot

            study = ot.create_study()
            from flaml.tune.space import add_cost_to_space, define_by_run_func

            sample = define_by_run_func(study.ask(), automl.search_space)
            logger.info(sample)
            logger.info(unflatten_hierarchical(sample, automl.search_space))
            add_cost_to_space(automl.search_space, automl.low_cost_partial_config, automl.cat_hp_cost)
            logger.info(automl.search_space["ml"].categories)
            if automl.best_config:
                config = automl.best_config.copy()
                config["learner"] = automl.best_estimator
                automl.trainable({"ml": config})
            from functools import partial

            from flaml import BlendSearch, tune
            from flaml.automl import size

            low_cost_partial_config = automl.low_cost_partial_config
            search_alg = BlendSearch(
                metric="val_loss",
                mode="min",
                space=automl.search_space,
                low_cost_partial_config=low_cost_partial_config,
                points_to_evaluate=automl.points_to_evaluate,
                cat_hp_cost=automl.cat_hp_cost,
                resource_attr=automl.resource_attr,
                min_resource=automl.min_resource,
                max_resource=automl.max_resource,
                config_constraints=[
                    (
                        partial(size, automl._state.learner_classes),
                        "<=",
                        automl._mem_thres,
                    )
                ],
                metric_constraints=automl.metric_constraints,
            )
            analysis = tune.run(
                automl.trainable,
                search_alg=search_alg,  # verbose=2,
                time_budget_s=1,
                num_samples=-1,
            )
            print(min(trial.last_result["val_loss"] for trial in analysis.trials))
            config = analysis.trials[-1].last_result["config"]["ml"]
            automl._state._train_with_config(config.pop("learner"), config)
            for _ in range(3):
                print(
                    search_alg._ls.complete_config(
                        low_cost_partial_config,
                        search_alg._ls_bound_min,
                        search_alg._ls_bound_max,
                    )
                )
            # Check if the log buffer is populated.
            self.assertTrue(len(buf.getvalue()) > 0)

        import pickle

        with open(artifact_path(__file__, "automl.pkl"), "wb") as f:
            pickle.dump(automl, f, pickle.HIGHEST_PROTOCOL)
        print(automl.__version__)
        pred1 = automl.predict(X_train)
        with open(artifact_path(__file__, "automl.pkl"), "rb") as f:
            automl = pickle.load(f)
        pred2 = automl.predict(X_train)
        delta = pred1 - pred2
        assert max(delta) == 0 and min(delta) == 0
        automl.save_best_config("test/housing.json")
