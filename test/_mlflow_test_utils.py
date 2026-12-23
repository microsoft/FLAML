"""Process-local MLflow isolation for backend regression fixtures."""

import copy
import os
from contextlib import contextmanager


@contextmanager
def isolated_mlflow_state(mlflow, monkeypatch, *, clear_autologging=False):
    from mlflow.tracking import fluent
    from mlflow.tracking._tracking_service import utils
    from mlflow.utils.autologging_utils import AUTOLOGGING_INTEGRATIONS

    uri, experiment = utils._tracking_uri, fluent._active_experiment_id
    environment = {
        name: os.environ.get(name)
        for name in ("MLFLOW_TRACKING_URI", "MLFLOW_EXPERIMENT_ID", "MLFLOW_EXPERIMENT_NAME", "MLFLOW_RUN_ID")
    }
    registry = copy.deepcopy(AUTOLOGGING_INTEGRATIONS)
    stack = fluent._active_run_stack
    previous_stack = stack.get() if callable(getattr(stack, "get", None)) else stack
    borrowed = {run.info.run_id for run in previous_stack}
    last = fluent._last_active_run_id
    previous_last = last.get() if callable(getattr(last, "get", None)) else last
    monkeypatch.setattr(utils, "_tracking_uri", uri)
    monkeypatch.setattr(fluent, "_active_experiment_id", None)
    for name, value in environment.items():
        monkeypatch.setenv(name, value or "")
        if value is None:
            os.environ.pop(name, None)
    os.environ.pop("MLFLOW_RUN_ID", None)
    if callable(getattr(stack, "set", None)):
        stack.set([])
    else:
        monkeypatch.setattr(fluent, "_active_run_stack", [])
    if callable(getattr(last, "set", None)):
        last.set(None)
    else:
        monkeypatch.setattr(fluent, "_last_active_run_id", None)
    if clear_autologging:
        AUTOLOGGING_INTEGRATIONS.clear()
    primary = None
    try:
        yield
    except BaseException as error:
        primary = error
        raise
    finally:
        cleanup_error = None
        try:
            while mlflow.active_run() is not None and mlflow.active_run().info.run_id not in borrowed:
                active = mlflow.active_run()
                try:
                    mlflow.end_run()
                except BaseException as error:
                    cleanup_error = cleanup_error or error
                finally:
                    current = fluent._active_run_stack
                    runs = current.get() if callable(getattr(current, "get", None)) else current
                    if runs and runs[-1] is active:
                        runs.pop()
        finally:
            utils._tracking_uri = uri
            fluent._active_experiment_id = experiment
            for name, value in environment.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
            AUTOLOGGING_INTEGRATIONS.clear()
            AUTOLOGGING_INTEGRATIONS.update(registry)
            if callable(getattr(stack, "set", None)):
                stack.set(previous_stack)
            else:
                fluent._active_run_stack = previous_stack
            if callable(getattr(last, "set", None)):
                last.set(previous_last)
            else:
                fluent._last_active_run_id = previous_last
        if cleanup_error is not None and primary is None:
            raise cleanup_error
