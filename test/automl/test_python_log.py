import io
import logging
import os
import sys
import tempfile
import unittest
from contextlib import closing
from test._artifact_paths import TEST_DATA_HOME, artifact_path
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


def test_nested_tune_logs_reach_caller_and_current_run_handlers(tmp_path, monkeypatch):
    package_logger = logging.getLogger("flaml.tune")
    child = logging.getLogger("flaml.tune.objective")
    stream = io.StringIO()
    caller_log, outer_log, inner_log = (tmp_path / name for name in ("caller.log", "outer.log", "inner.log"))

    def inner(config):
        child.info("inner objective")
        return 1

    def outer(config):
        tune.run(inner, config={}, num_samples=1, log_file_name=str(inner_log))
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


def test_ray_setup_respects_quiet_verbosity(caplog, monkeypatch):
    caplog.set_level(logging.INFO, logger="flaml.tune")
    monkeypatch.setitem(sys.modules, "ray", None)
    with pytest.raises(ImportError, match="Failed to import ray tune"):
        tune.run(lambda config: 1, config={}, search_alg="CFO", verbose=0, use_ray=True)
    assert not any("Using search algorithm" in message for message in caplog.messages)


def test_failed_fit_keeps_quiet_verbosity_through_cleanup(caplog):
    from flaml.automl.automl import _restore_mlflow_after_fit

    package_logger = logging.getLogger("flaml.automl")
    caplog.set_level(logging.WARNING, logger=package_logger.name)

    def fail(instance):
        package_logger.setLevel(logging.CRITICAL)
        raise RuntimeError("training failed")

    def cleanup():
        logging.getLogger("flaml.automl.cleanup").warning("during cleanup")

    instance = SimpleNamespace(wait_futures=cleanup, mlflow_integration=SimpleNamespace(resume_mlflow=cleanup))
    with pytest.raises(RuntimeError, match="training failed"):
        _restore_mlflow_after_fit(fail)(instance)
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
