import os
from typing import Any, Dict, List, Union

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score, r2_score

try:
    from catboost import CatBoostClassifier, CatBoostRegressor, Pool
except ModuleNotFoundError as exc:  # pragma: no cover
    if exc.name != "catboost":
        raise
    CatBoostClassifier = None
    CatBoostRegressor = None
    Pool = None


def available_estimators(*names):
    """Keep mixed estimator tests runnable when CatBoost has no compatible wheel."""
    return [name for name in names if name != "catboost" or CatBoostClassifier is not None]


@pytest.fixture
def fabric_runtime(monkeypatch):
    """Enable Fabric defaults only for tests that explicitly exercise them."""
    monkeypatch.setenv("FLAML_FABRIC_RUNTIME", "true")


def pytest_configure(config):
    # Isolate MLflow tracking per xdist worker (and per process) so that
    # parallel workers don't race on writes to the same ``mlruns/<exp>/<run>/meta.yaml``
    # file. Concurrent writers can leave the file half-written, which then
    # surfaces as ``yaml.parser.ParserError: while parsing a block mapping``
    # in every subsequent test that talks to MLflow on the same worker.
    #
    # ``pytest_configure`` runs in the main pytest process AND in every
    # xdist worker. The main process runs first and exports
    # ``MLFLOW_TRACKING_URI``; workers then inherit that value. Without
    # the override below, all workers would share the main process's
    # tracking dir and race on writes. We therefore force-override the
    # URI in xdist workers when the inherited value is one we previously
    # set ourselves (the exact URI is recorded in a private environment marker); a URI set
    # externally by the user is left untouched.
    worker_id = os.environ.get("PYTEST_XDIST_WORKER")
    existing_uri = os.environ.get("MLFLOW_TRACKING_URI", "")
    inherited_from_main = bool(worker_id) and existing_uri == os.environ.get("FLAML_TEST_MLFLOW_TRACKING_URI")
    if not existing_uri or inherited_from_main:
        import tempfile
        from pathlib import Path

        tag = worker_id or "main"
        owned = tempfile.TemporaryDirectory(prefix=f"flaml_mlruns_{tag}_")
        config.add_cleanup(owned.cleanup)
        # FileStore bootstraps experiment zero only when this child does not exist.
        tracking_dir = os.path.join(owned.name, "tracking")
        # ``file:`` URIs need POSIX-style forward slashes even on Windows;
        # ``Path.as_uri()`` handles the platform-specific prefix correctly.
        os.environ["MLFLOW_TRACKING_URI"] = Path(tracking_dir).as_uri()
        os.environ["FLAML_TEST_MLFLOW_TRACKING_URI"] = os.environ["MLFLOW_TRACKING_URI"]


@pytest.fixture(autouse=True)
def _end_mlflow_runs_between_tests():
    """Ensure no MLflow run leaks between tests.

    A leaked active run causes ``MLflowIntegration.__init__`` (in
    ``flaml/fabric/mlflow.py``) to adopt that run's id as
    ``parent_run_id``, which then triggers
    ``MlflowException: Changing param values is not allowed`` when a
    later test logs ``n_estimators`` (or any other already-logged param)
    to that same parent run. Cleaning up both before and after each test
    keeps cross-test state from leaking in either direction.
    """
    try:
        import mlflow
    except ModuleNotFoundError as exc:
        if exc.name is None or exc.name.split(".")[0] != "mlflow":
            raise
        yield
        return

    while mlflow.active_run() is not None:
        mlflow.end_run()
    yield
    while mlflow.active_run() is not None:
        mlflow.end_run()


def _is_catboost_model_type(model_type: type) -> bool:
    if CatBoostClassifier is not None and CatBoostRegressor is not None:
        return model_type is CatBoostClassifier or model_type is CatBoostRegressor
    return getattr(model_type, "__module__", "").startswith("catboost")


def evaluate_cv_folds_with_underlying_model(X_train_all, y_train_all, kf, model: Any, task: str) -> List[float]:
    """Mimic the FLAML CV process to calculate the metrics across each fold.

    :param X_train_all: X training data
    :param y_train_all: y training data
    :param kf: The splitter object to use to generate the folds
    :param model: The estimator to fit to the data during the CV process
    :param task: classification or regression
    :return: An array containing the metrics
    """
    rng = np.random.RandomState(2020)
    all_fold_metrics: List[float] = []
    for train_index, val_index in kf.split(X_train_all, y_train_all):
        X_train_split, y_train_split = X_train_all, y_train_all
        train_index = rng.permutation(train_index)
        X_train = X_train_split.iloc[train_index]
        X_val = X_train_split.iloc[val_index]
        y_train, y_val = y_train_split[train_index], y_train_split[val_index]
        model_type = type(model)
        if not _is_catboost_model_type(model_type):
            model.fit(X_train, y_train)
        else:
            if Pool is None:
                pytest.skip("catboost is not installed")
            use_best_model = True
            n = max(int(len(y_train) * 0.9), len(y_train) - 1000) if use_best_model else len(y_train)
            X_tr, y_tr = (X_train)[:n], y_train[:n]
            eval_set = Pool(data=X_train[n:], label=y_train[n:], cat_features=[]) if use_best_model else None
            model.fit(X_tr, y_tr, eval_set=eval_set, use_best_model=True)
        y_pred_classes = model.predict(X_val)
        if task == "classification":
            reproduced_metric = 1 - f1_score(y_val, y_pred_classes)
        else:
            reproduced_metric = 1 - r2_score(y_val, y_pred_classes)
        all_fold_metrics.append(float(reproduced_metric))
    return all_fold_metrics
