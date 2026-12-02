import atexit
import functools
import inspect
import json
import logging
import math
import ntpath
import os
import pickle
import random
import socket
import sys
import tempfile
import time
import warnings
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import closing, contextmanager, nullcontext
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import MutableMapping
from urllib.parse import parse_qs, unquote, urlsplit
from uuid import uuid4

import mlflow
import pandas as pd
from mlflow.entities import Metric, Param, RunTag
from mlflow.exceptions import MlflowException
from mlflow.utils.autologging_utils import AUTOLOGGING_INTEGRATIONS, autologging_is_disabled
from packaging.requirements import Requirement
from packaging.version import Version
from scipy.sparse import issparse
from sklearn import tree

try:
    from pyspark.ml import PipelineModel as SparkPipelineModel
except ImportError:

    class SparkPipelineModel:
        pass


# from mlflow.store.tracking import SEARCH_MAX_RESULTS_THRESHOLD
from sklearn.pipeline import Pipeline

from flaml.automl.logger import logger
from flaml.automl.pipeline import make_automl_pipeline
from flaml.automl.spark import DataFrame, Series, psDataFrame, psSeries
from flaml.fabric import is_fabric_runtime
from flaml.fabric.logger import (
    _safe_log_learner,
    _safe_log_run_id,
    _safe_log_task,
    _safe_log_type,
    _safe_log_value,
    init_kusto_logger,
)
from flaml.version import __version__

from .lowcode import AUTOML_DISPLAY_CONFIGURATIONS

kusto_logger = init_kusto_logger("flaml.mlflow")

SEARCH_MAX_RESULTS = 5000  # Each train should not have more than 5000 trials
IS_RENAME_CHILD_RUN = os.environ.get("FLAML_IS_RENAME_CHILD_RUN", "false").lower() == "true"
REMOVE_REQUIREMENT_LIST = [
    "synapseml-cognitive",
    "synapseml-core",
    "synapseml-deep-learning",
    "synapseml-internal",
    "synapseml-mlflow",
    "synapseml-opencv",
    "synapseml-vw",
    "synapseml-lightgbm",
    "synapseml-utils",
    "nni",
    "optuna",
]
OPTIONAL_REMOVE_REQUIREMENT_LIST = ["pytorch-lightning", "transformers"]

os.environ["MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR"] = os.environ.get("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")

MLFLOW_NUM_WORKERS = int(os.environ.get("FLAML_MLFLOW_NUM_WORKERS", os.cpu_count() * 4 if os.cpu_count() else 2))
executor = ThreadPoolExecutor(max_workers=MLFLOW_NUM_WORKERS)
atexit.register(lambda: executor.shutdown(wait=True))

IS_CLEAN_LOGS = os.environ.get("FLAML_IS_CLEAN_LOGS", "1")
if IS_CLEAN_LOGS == "1":
    logging.getLogger("synapse.ml").setLevel(logging.CRITICAL)
    logging.getLogger("mlflow.utils").setLevel(logging.CRITICAL)
    logging.getLogger("mlflow.utils.environment").setLevel(logging.CRITICAL)
    logging.getLogger("mlflow.models.model").setLevel(logging.CRITICAL)


def convert_requirement(requirement_list: list[str]):
    ret = (
        [Requirement(s.strip().lower()) for s in requirement_list]
        if Version(mlflow.__version__) <= Version("2.17.0")
        else requirement_list
    )
    return ret


def time_it(func_or_code=None):
    """
    Decorator or function that measures execution time.

    Can be used in three ways:
    1. As a decorator with no arguments: @time_it
    2. As a decorator with arguments: @time_it()
    3. As a function call with a string of code to execute and time: time_it("some_code()")

    Args:
        func_or_code (callable or str, optional): Either a function to decorate or
            a string of code to execute and time.

    Returns:
        callable or None: Returns a decorated function if used as a decorator,
            or None if used to execute a string of code.
    """

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            start_time = time.time()
            result = func(*args, **kwargs)
            end_time = time.time()
            kusto_logger.info(f"Execution of {func.__name__} took {end_time - start_time:.4f} seconds")
            logger.debug(f"Execution of {func.__name__} took {end_time - start_time:.4f} seconds")
            return result

        return wrapper

    if callable(func_or_code):
        return decorator(func_or_code)
    elif func_or_code is None:
        return decorator
    else:
        start_time = time.time()
        exec(func_or_code)
        end_time = time.time()
        logger.debug(f"Execution\n```\n{func_or_code}\n```\ntook {end_time - start_time:.4f} seconds")


def flatten_dict(d: MutableMapping, sep: str = ".") -> MutableMapping:
    if len(d) == 0:
        return d
    [flat_dict] = pd.json_normalize(d, sep=sep).to_dict(orient="records")
    keys = list(flat_dict.keys())
    for key in keys:
        if not isinstance(flat_dict[key], (int, float)) or isinstance(flat_dict[key], bool):
            flat_dict.pop(key)
    return flat_dict


def is_autolog_enabled():
    return not all(autologging_is_disabled(k) for k in AUTOLOGGING_INTEGRATIONS.keys())


def get_mlflow_log_latency(model_history=False, delete_run=True):
    try:
        FLAML_MLFLOW_LOG_LATENCY = float(os.getenv("FLAML_MLFLOW_LOG_LATENCY", 0))
    except ValueError:
        FLAML_MLFLOW_LOG_LATENCY = 0
    if FLAML_MLFLOW_LOG_LATENCY >= 0.1:
        return FLAML_MLFLOW_LOG_LATENCY
    st = time.time()
    with mlflow.start_run(nested=True, run_name="get_mlflow_log_latency") as run:
        if model_history:
            sk_model = tree.DecisionTreeClassifier()
            mlflow.sklearn.log_model(sk_model, "model")
            with tempfile.TemporaryDirectory() as tmpdir:
                pickle_fpath = os.path.join(tmpdir, f"tmp_{int(time.time() * 1000)}")
                with open(pickle_fpath, "wb") as f:
                    pickle.dump(sk_model, f)
                mlflow.log_artifact(pickle_fpath, "sk_model")
        mlflow.set_tag("synapseml.ui.visible", "false")  # not shown inline in fabric
    if delete_run:
        mlflow.delete_run(run.info.run_id)
    et = time.time()
    return 3 * (et - st)


def infer_signature(X_train=None, y_train=None, dataframe=None, label=None):
    if X_train is not None:
        if issparse(X_train):
            X_train = X_train.tocsr()
        elif isinstance(X_train, psDataFrame):
            X_train = X_train.to_spark(index_col="tmp_index_col")
            y_train = None
        try:
            signature = mlflow.models.infer_signature(X_train, y_train)
            kusto_logger.info(
                f"Succeeded to infer signature from X_train {_safe_log_type(X_train)} "
                f"and y_train {_safe_log_type(y_train)}, Signature inferred from feature/target inputs"
            )
            return signature
        except (TypeError, MlflowException, Exception) as e:
            logger.debug(
                f"Failed to infer signature from X_train {type(X_train)} and y_train {type(y_train)}, error: {e}"
            )
            kusto_logger.info(
                f"Failed to infer signature from X_train {_safe_log_type(X_train)} "
                f"and y_train {_safe_log_type(y_train)}, error: {type(e).__name__}, "
                f"Feature/target signature inference failed: {type(e).__name__}"
            )
    else:
        if dataframe is not None and label is not None:
            X = dataframe.drop(columns=label)
            y = dataframe[label]
            if isinstance(dataframe, psDataFrame):
                X = X.to_spark(index_col="tmp_index_col")
                y = None
            try:
                signature = mlflow.models.infer_signature(X, y)
                kusto_logger.info(
                    f"Succeeded to infer signature from dataframe {_safe_log_type(dataframe)} and label [redacted], "
                    "Signature inferred from dataframe input"
                )
                return signature
            except (TypeError, MlflowException, Exception) as e:
                logger.debug(
                    f"Failed to infer signature from dataframe {type(dataframe)} and label {label}, error: {e}"
                )
                kusto_logger.info(
                    f"Failed to infer signature from dataframe {_safe_log_type(dataframe)} "
                    f"and label [redacted], error: {type(e).__name__}, "
                    f"Dataframe signature inference failed: {type(e).__name__}"
                )


def update_and_install_requirements(
    run_id=None,
    model_name=None,
    model_version=None,
    remove_list=None,
    artifact_path="model",
    dst_path=None,
    install_with_ipython=False,
):
    if not (run_id or (model_name and model_version)):
        raise ValueError(
            "Please provide `run_id` or both `model_name` and `model_version`. If all three are provided, `run_id` will be used."
        )

    if install_with_ipython:
        from IPython import get_ipython

    if not remove_list:
        remove_list = [
            "synapseml-cognitive",
            "synapseml-core",
            "synapseml-deep-learning",
            "synapseml-internal",
            "synapseml-mlflow",
            "synapseml-opencv",
            "synapseml-vw",
            "synapseml-lightgbm",
            "synapseml-utils",
            "flaml",  # flaml is needed for AutoML models, should be pre-installed in the runtime
            "pyspark",  # fabric internal pyspark should be pre-installed in the runtime
        ]

    # Download model artifacts
    client = mlflow.MlflowClient()
    if not run_id:
        run_id = client.get_model_version(model_name, model_version).run_id
    if not dst_path:
        dst_path = os.path.join(tempfile.gettempdir(), "model_artifacts")
    os.makedirs(dst_path, exist_ok=True)
    client.download_artifacts(run_id, artifact_path, dst_path)
    requirements_path = os.path.join(dst_path, artifact_path, "requirements.txt")
    with open(requirements_path) as f:
        reqs = f.read().splitlines()
        old_reqs = [Requirement(req) for req in reqs if req]
        old_reqs_dict = {req.name: str(req) for req in old_reqs}
        for req in remove_list:
            req = Requirement(req)
            if req.name in old_reqs_dict:
                old_reqs_dict.pop(req.name, None)
        new_reqs_list = list(old_reqs_dict.values())

    with open(requirements_path, "w") as f:
        f.write("\n".join(new_reqs_list))

    if install_with_ipython:
        get_ipython().run_line_magic("pip", f"install -r {requirements_path} -q")
    else:
        logger.info(f"You can run `pip install -r {requirements_path}` to install dependencies.")
    return requirements_path


def _apply_autolog_configurations(configurations):
    from mlflow.utils.autologging_utils import AUTOLOGGING_INTEGRATIONS as registry

    for name, options in list(registry.items()):
        if name != "mlflow" and options and not options.get("disable", False):
            MLflowIntegration._set_flavor_autolog(name, {**options, "disable": True})
    registry.clear()
    global_options = configurations.get("mlflow", {})
    if global_options:
        mlflow.autolog(**{key: value for key, value in global_options.items() if key != "globally_configured"})
    else:
        mlflow.autolog(disable=True, silent=True)
    for name, options in configurations.items():
        if name != "mlflow" and options and not options.get("globally_configured", False):
            # Failed optional global integrations can leave an unmarked, already-applied configuration.
            if options.get("disable", False) or registry.get(name) == options:
                registry[name] = options.copy()
            else:
                MLflowIntegration._set_flavor_autolog(name, options)


def _validate_ray_tracking_uri(uri):
    if uri == "databricks":
        return
    parsed = urlsplit(uri)
    scheme = parsed.scheme
    query = parse_qs(parsed.query)
    sqlite_uri = parsed.path.startswith("/file:") and any(
        value.lower() in {"1", "true", "t", "yes", "y", "on"} for value in query.get("uri", [])
    )
    in_memory = scheme.split("+", 1)[0] == "sqlite" and (
        parsed.path in ("", "/", "/:memory:")
        or sqlite_uri
        and (
            unquote(urlsplit(parsed.path[1:]).path) in ("", ":memory:")
            or "memory" in query.get("mode", [])
            or "memdb" in query.get("vfs", [])
        )
    )
    if not scheme or scheme == "file" or ntpath.splitdrive(uri)[0] or in_memory:
        raise ValueError(
            "Native Ray MLflow logging requires transactional tracking, such as SQLite or a tracking server. "
            "Use a persistent local SQLite database or a tracking server, not FileStore or a private temporary database. "
            "Configure mlflow.set_tracking_uri(...) or set mlflow_logging=False."
        )


def _sqlite_uri_enabled(url):
    from sqlalchemy.util import asbool

    # Match the dialect's coercion, including tuples produced by repeated uri keys.
    return asbool(url.query.get("uri", False))


def _worker_tracking_uri(uri):
    if urlsplit(uri).scheme.split("+", 1)[0] != "sqlite":
        return uri
    from sqlalchemy.engine import make_url

    url = make_url(uri)
    filename = url.database
    if not filename or filename == ":memory:":
        return uri
    sqlite_uri = _sqlite_uri_enabled(url)
    if sqlite_uri and filename.startswith("file:"):
        file_uri = urlsplit(filename)
        path = unquote(file_uri.path)
        if not path or path == ":memory:" or url.query.get("mode") == "memory" or url.query.get("vfs") == "memdb":
            return uri
        windows_drive_uri = os.name == "nt" and path.startswith("/") and ntpath.isabs(path[1:])
        if file_uri.netloc or os.path.isabs(path) or windows_drive_uri:
            return uri
        absolute = urlsplit(Path(os.path.abspath(path)).as_uri())
        filename = absolute._replace(fragment=file_uri.fragment).geturl()
    elif os.path.isabs(filename):
        return uri
    else:
        filename = os.path.abspath(filename)
    return url.set(database=filename).render_as_string(hide_password=False)


def _driver_tracking_uri(uri):
    scheme = urlsplit(uri).scheme
    if uri != "databricks" and (not scheme or scheme == "file" or ntpath.splitdrive(uri)[0]):
        from mlflow.utils.file_utils import local_file_uri_to_path

        path = local_file_uri_to_path(uri)
        if os.path.isabs(path):
            return uri
        store = mlflow.MlflowClient(tracking_uri=uri)._tracking_client.store
        root = getattr(store, "root_directory", None)
        if root is None:
            raise ValueError("Cannot resolve the driver's file store; configure an absolute tracking URI.")
        return Path(root).absolute().as_uri()
    resolved = _worker_tracking_uri(uri)
    if resolved == uri:
        return uri
    from sqlalchemy.engine import make_url

    # MLflow caches relative URI stores independently of subsequent directory changes.
    try:
        engine = mlflow.MlflowClient(tracking_uri=uri)._tracking_client.store.engine
    except AttributeError as error:
        raise ValueError("Cannot resolve the driver's SQLite store; configure an absolute tracking URI.") from error
    if not callable(getattr(engine, "connect", None)):
        raise ValueError("Cannot resolve the driver's SQLite store; configure an absolute tracking URI.")
    with engine.connect() as connection:
        filename = next(
            (row[2] for row in connection.exec_driver_sql("PRAGMA database_list") if row[1] == "main"), None
        )
    if not filename or not os.path.isabs(filename):
        raise ValueError("Cannot identify a persistent driver SQLite file; configure an absolute tracking URI.")
    url = make_url(uri)
    sqlite_uri = _sqlite_uri_enabled(url)
    if sqlite_uri and url.database.startswith("file:"):
        original = urlsplit(url.database)
        filename = urlsplit(Path(filename).as_uri())._replace(fragment=original.fragment).geturl()
    return url.set(database=filename).render_as_string(hide_password=False)


def _trial_terminal_status(primary, outcome):
    if outcome["failed"]:
        return "FAILED"
    if primary is None:
        return "FINISHED"
    # Ray closes suspended generators when its result consumer stops a trial.
    if isinstance(primary, GeneratorExit) and outcome.get("yielded", False):
        return "FINISHED"
    if isinstance(primary, (SystemExit, StopIteration)):
        from flaml.tune import tune

        context = tune._trial_run_context.get()
        if isinstance(primary, SystemExit):
            if context is not None and context.get("backend") == "ray" and primary.code in (None, 0):
                return "FINISHED"
        else:
            running = getattr(tune._runner, "running_trial", None)
            if (
                context is not None
                and context.get("backend") == "local"
                and context["trial_id"] == getattr(running, "trial_id", None)
                and getattr(running, "status", None) == "TERMINATED"
            ):
                return "FINISHED"
    return "FAILED"


@contextmanager
def _isolated_worker_mlflow_state(outcome):
    from mlflow.tracking import fluent
    from mlflow.tracking._tracking_service import utils as tracking_utils

    stack = fluent._active_run_stack
    get_stack = stack.get if callable(getattr(stack, "get", None)) else lambda: stack

    def set_stack(value):
        if callable(getattr(stack, "set", None)):
            stack.set(value)
        else:
            stack[:] = value

    previous_stack = list(get_stack())
    last = getattr(fluent, "_last_active_run_id", None)
    previous_last = last.get() if callable(getattr(last, "get", None)) else last
    previous_uri = getattr(tracking_utils, "_tracking_uri", mlflow.get_tracking_uri())
    previous_experiment = fluent._active_experiment_id
    previous_registry = {name: options.copy() for name, options in AUTOLOGGING_INTEGRATIONS.items()}
    environment = {
        name: os.environ.get(name)
        for name in ("MLFLOW_TRACKING_URI", "MLFLOW_EXPERIMENT_ID", "MLFLOW_EXPERIMENT_NAME", "MLFLOW_RUN_ID")
    }

    def restore_environment():
        for name, value in environment.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

    set_stack([])
    if callable(getattr(last, "set", None)):
        last.set(None)
    else:
        fluent._last_active_run_id = None
    os.environ.pop("MLFLOW_RUN_ID", None)
    primary = None
    try:
        yield
    except BaseException as error:
        primary = error
        raise
    finally:
        errors = []
        status = _trial_terminal_status(primary, outcome)
        try:
            while get_stack():
                active = get_stack()[-1]
                try:
                    mlflow.end_run(status=status)
                except BaseException as error:
                    errors.append(error)
                    logger.exception("Failed to end a trial-created worker run.")
                finally:
                    if get_stack() and get_stack()[-1] is active:
                        get_stack().pop()
        finally:
            try:
                try:
                    mlflow.set_tracking_uri(previous_uri)
                except BaseException as error:
                    errors.append(error)
                    logger.exception("MLflow worker tracking restoration failed.")
                restore_environment()
                try:
                    _apply_autolog_configurations(previous_registry)
                except BaseException as error:
                    errors.append(error)
                    logger.exception("MLflow worker configuration restoration failed.")
            finally:
                tracking_utils._tracking_uri = previous_uri
                AUTOLOGGING_INTEGRATIONS.clear()
                AUTOLOGGING_INTEGRATIONS.update(previous_registry)
                fluent._active_experiment_id = previous_experiment
                restore_environment()
                set_stack(previous_stack)
                if callable(getattr(last, "set", None)):
                    last.set(previous_last)
                else:
                    fluent._last_active_run_id = previous_last
        if errors and primary is None:
            raise errors[0]


def _mlflow_wrapper(evaluation_func, mlflow_exp_id, mlflow_config=None, extra_tags=None, autolog=False):
    driver = (socket.gethostname(), os.getpid())
    configurations = {name: options.copy() for name, options in AUTOLOGGING_INTEGRATIONS.items()}
    parent = mlflow.active_run()
    parent_run_id = parent.info.run_id if parent is not None else None
    driver_tracking_uri = _driver_tracking_uri(mlflow.get_tracking_uri())

    @contextmanager
    def trial_run(tags, outcome):
        from mlflow.tracking import fluent

        client = mlflow.MlflowClient()
        if parent_run_id is not None:
            tags["mlflow.parentRunId"] = parent_run_id
        tags.setdefault("mlflow.runName", f"flaml_trial_{uuid4().hex}")
        created = client.create_run(experiment_id=mlflow_exp_id, tags=tags)
        stack = fluent._active_run_stack
        get_stack = stack.get if callable(getattr(stack, "get", None)) else lambda: stack
        caller_runs = {run.info.run_id for run in get_stack()}
        primary = None
        try:
            active = mlflow.start_run(run_id=created.info.run_id, nested=True)
            if tags.get("flaml.trial_id") is not None:
                from flaml.tune.tune import _trial_run_context

                attempt = _trial_run_context.get()
                if attempt is not None and attempt["trial_id"] == tags["flaml.trial_id"]:
                    attempt["run_id"] = created.info.run_id
            yield active
        except BaseException as error:
            primary = error
            raise
        finally:
            status = _trial_terminal_status(primary, outcome)
            errors = []
            ended_owned = False
            while get_stack() and get_stack()[-1].info.run_id not in caller_runs:
                active = get_stack()[-1]
                try:
                    fluent.end_run(status=status)
                    ended_owned |= active.info.run_id == created.info.run_id
                except BaseException as error:
                    errors.append(error)
                    logger.exception("Failed to terminate a trial-created MLflow run.")
                finally:
                    if get_stack() and get_stack()[-1] is active:
                        get_stack().pop()
            if not ended_owned and (status == "FAILED" or errors):
                try:
                    fallback_status = "FAILED" if status == "FAILED" or primary is None else "FINISHED"
                    if fallback_status == "FAILED" or client.get_run(created.info.run_id).info.status == "RUNNING":
                        client.set_terminated(created.info.run_id, status=fallback_status)
                except BaseException as error:
                    errors.append(error)
                    logger.exception("Failed to finalize the owned MLflow trial run.")
            if errors and primary is None:
                raise errors[0]

    @contextmanager
    def evaluation_context(trial_id):
        import mlflow

        remote = (socket.gethostname(), os.getpid()) != driver
        outcome = {"failed": False}
        with _isolated_worker_mlflow_state(outcome) if remote else nullcontext():
            if mlflow_config is not None:
                try:
                    from synapse.ml.mlflow import set_mlflow_env_config

                    set_mlflow_env_config(mlflow_config)
                except Exception:
                    pass
            if remote:
                mlflow.set_tracking_uri(driver_tracking_uri)
                if mlflow_exp_id is not None:
                    mlflow.set_experiment(experiment_id=mlflow_exp_id)
                _apply_autolog_configurations(configurations)
            tags = dict(extra_tags or {})
            if trial_id is not None:
                tags["flaml.trial_id"] = str(trial_id)
            run = trial_run(tags, outcome) if autolog else nullcontext()
            with run:
                yield outcome

    @functools.wraps(evaluation_func)
    def wrapped(*args, _flaml_trial_id=None, **kwargs):
        with evaluation_context(_flaml_trial_id) as outcome:
            result = evaluation_func(*args, **kwargs)
            if inspect.isgenerator(result):
                result.close()
                raise TypeError("Use a generator function, not a callable returning a generator.")
            outcome["failed"] = isinstance(result, dict) and not result
            return result

    @functools.wraps(evaluation_func)
    def generator(*args, _flaml_trial_id=None, **kwargs):
        with evaluation_context(_flaml_trial_id) as outcome, closing(evaluation_func(*args, **kwargs)) as iterator:
            for result in iterator:
                outcome["failed"] = isinstance(result, dict) and not result or inspect.isgenerator(result)
                outcome["yielded"] = True
                yield result

    return generator if inspect.isgeneratorfunction(evaluation_func) else wrapped


def _get_notebook_name():
    try:
        import re

        from synapse.ml.mlflow import get_mlflow_env_config
        from synapse.ml.mlflow.shared_platform_utils import get_artifact

        notebook_id = get_mlflow_env_config(False).artifact_id
        current_notebook = get_artifact(notebook_id)
        notebook_name = re.sub("\\W+", "-", current_notebook.displayName).strip()

        return notebook_name
    except Exception as e:
        logger.debug(f"Failed to get notebook name: {e}")
        return None


def safe_json_dumps(obj):
    def default(o):
        return str(o)

    return json.dumps(obj, default=default)


class MLflowIntegration:
    def __init__(self, experiment_type="automl", mlflow_exp_name=None, extra_tag=None, *, only_history=False):
        fabric_runtime = is_fabric_runtime()
        self._tag_prefix = "synapseml.flaml" if fabric_runtime else "flaml"
        self.driver_mlflow_env_config = None
        self._on_internal = False
        self._notebook_name = None
        if fabric_runtime and not only_history:
            try:
                from synapse.ml.mlflow import get_mlflow_env_config
            except ModuleNotFoundError as exc:
                if exc.name is not None and exc.name.split(".")[0] != "synapse":
                    raise
                logger.debug("Fabric MLflow configuration is unavailable: %s", exc)
            else:
                self.driver_mlflow_env_config = get_mlflow_env_config()
                self._on_internal = True
                self._notebook_name = _get_notebook_name()

        self.autolog = False
        self.manual_log = False
        self.parent_run_id = None
        self.parent_run_name = None
        self.log_type = "null"
        self.resume_params = {}
        self.resume_flavor_params = {}
        self.train_func = None
        self.best_iteration = None
        self.best_trial_id = None
        self.best_run_id = None
        self.child_counter = 0
        self.infos = []
        self._recorded_trials = []
        self._native_ray = False
        self._unresolved_native_trials = {}
        self._pending_native_runs = {}
        self._pending_native_results = {}
        self.manual_run_ids = []
        self.manual_run_ids_by_trial = {}
        self.manual_run_ids_by_iteration = {}
        self._adopted_run_ids = set()
        self._adoption_slots = {}
        self.has_summary = False
        self.has_model = False
        self.only_history = only_history
        self._do_log_model = True
        self.futures = {}
        self.futures_log_model = {}

        self.extra_tag = (
            extra_tag
            if extra_tag is not None
            else {"extra_tag.sid": f"flaml_{__version__}_{int(time.time())}_{random.randint(1001, 9999)}"}
        )
        self.extra_tag = {**self.extra_tag, "flaml.owner_id": uuid4().hex}
        self.start_time = time.time()
        self.experiment_type = experiment_type
        self.mlflow_client = None
        self.experiment_id = None
        self.experiment_name = mlflow_exp_name
        if self.only_history:
            return
        self.mlflow_client = mlflow.tracking.MlflowClient()
        parent_run_info = mlflow.active_run().info if mlflow.active_run() is not None else None
        if parent_run_info:
            self.experiment_id = parent_run_info.experiment_id
            self.parent_run_id = parent_run_info.run_id
            # attribute run_name is not available before mlflow 2.0.1
            self.parent_run_name = parent_run_info.run_name if hasattr(parent_run_info, "run_name") else "flaml_run"
            if self.parent_run_name == "":
                self.parent_run_name = mlflow.active_run().data.tags["mlflow.runName"]
        else:
            if mlflow_exp_name is None:
                if mlflow.tracking.fluent._active_experiment_id is None:
                    mlflow_exp_name = self._notebook_name if self._notebook_name else "flaml_default_experiment"
                    mlflow.set_experiment(experiment_name=mlflow_exp_name)
            else:
                mlflow.set_experiment(experiment_name=mlflow_exp_name)
            self.experiment_id = mlflow.tracking.fluent._active_experiment_id
        self.experiment_name = mlflow.get_experiment(self.experiment_id).name
        self.update_autolog_state()

    def _tag(self, name):
        # Older serialized integrations do not have a tag-prefix attribute.
        prefix = getattr(self, "_tag_prefix", "synapseml.flaml" if getattr(self, "_on_internal", False) else "flaml")
        return f"{prefix}.{name}"

    @staticmethod
    def _set_flavor_autolog(name, config):
        # MLflow stores this bookkeeping field alongside actual autolog() arguments.
        parameters = {key: value for key, value in config.items() if key != "globally_configured"}
        import_module(f"mlflow.{name}").autolog(**parameters)
        AUTOLOGGING_INTEGRATIONS[name].update(config)

    def set_mlflow_config(self):
        if self.driver_mlflow_env_config is not None:
            try:
                from synapse.ml.mlflow import set_mlflow_env_config

                set_mlflow_env_config(self.driver_mlflow_env_config)
            except Exception:
                pass

    def wrap_evaluation_function(self, evaluation_function):
        if self.only_history:
            return evaluation_function
        wrapped_evaluation_function = _mlflow_wrapper(
            evaluation_function, self.experiment_id, self.driver_mlflow_env_config, self.extra_tag, self.autolog
        )
        return wrapped_evaluation_function

    def set_best_iter(self, result, metric=None):
        # result: AutoML or ExperimentAnalysis
        try:
            self.best_iteration = result.best_iteration
        except (AttributeError, ValueError):
            self.best_iteration = None
        try:
            best_trial = getattr(result, "best_trial", None)
        except (AttributeError, ValueError):
            best_trial = None
        if getattr(best_trial, "status", None) == "ERROR":
            from flaml.tune.analysis import ExperimentAnalysis

            eligible = ExperimentAnalysis()
            eligible.trials = [
                trial for trial in getattr(result, "trials", []) if getattr(trial, "status", None) != "ERROR"
            ]
            eligible.default_metric = metric or getattr(result, "default_metric", None)
            eligible.default_mode = getattr(result, "default_mode", None)
            best_trial = (
                eligible.get_best_trial()
                if eligible.default_metric and eligible.default_mode in ("min", "max")
                else None
            )
            self.best_iteration = next(
                (index for index, trial in enumerate(eligible.trials) if trial is best_trial), None
            )
        recorded_index = next(
            (index for index, trial in enumerate(getattr(self, "_recorded_trials", ())) if trial is best_trial), None
        )
        if recorded_index is not None:
            self.best_iteration = recorded_index
        self._best_trial = best_trial
        trial_id = getattr(best_trial, "trial_id", None)
        self.best_trial_id = str(trial_id) if isinstance(trial_id, (str, int)) else None

    def update_autolog_state(
        self,
    ):
        # Currently we disable autologging for better control in AutoML
        _autolog = is_autolog_enabled()
        mlflow_autolog = AUTOLOGGING_INTEGRATIONS.get("mlflow", {})
        self._do_log_model = mlflow_autolog.get("log_models", True) and all(
            config.get("log_models", True)
            for config in AUTOLOGGING_INTEGRATIONS.values()
            if not config.get("disable", False)
        )
        if self.experiment_type == "automl":
            self.autolog = False
            self.manual_log = mlflow.active_run() is not None or _autolog
            self.log_type = "manual"
            if _autolog:
                logger.debug("Disabling autologging")
                self.resume_params = mlflow_autolog.copy()
                # Empty entries only mark imported flavors; global configurations restore lazily.
                self.resume_flavor_params = {
                    name: config.copy()
                    for name, config in AUTOLOGGING_INTEGRATIONS.items()
                    if name != "mlflow" and config and not config.get("globally_configured", False)
                }
                if self.resume_params:
                    mlflow.autolog(disable=True, silent=True, log_models=self._do_log_model)
                else:
                    for name, config in self.resume_flavor_params.items():
                        self._set_flavor_autolog(name, {**config, "disable": True})
                self.log_type = "r_autolog"  # 'r' for replace autolog with manual log

        elif self.experiment_type == "tune":
            self.autolog = _autolog
            self.manual_log = not self.autolog and mlflow.active_run() is not None

            if self.autolog:
                self.log_type = "autolog"

            if self.manual_log:
                self.log_type = "manual"
        else:
            raise ValueError(f"Unknown experiment type: {self.experiment_type}")

    def copy_mlflow_run(self, src_id, target_id, components=["param", "metric", "tag"]):
        src_run = self.mlflow_client.get_run(src_id)
        if "param" in components:
            for param_name, param_value in src_run.data.params.items():
                try:
                    self.mlflow_client.log_param(target_id, param_name, param_value)
                except mlflow.exceptions.MlflowException:
                    pass

        timestamp = int(time.time() * 1000)

        if "metric" in components:
            _metrics = [Metric(key, value, timestamp, 0) for key, value in src_run.data.metrics.items()]
        else:
            _metrics = []

        if "tag" in components:
            _tags = [
                RunTag(key, str(value))
                for key, value in src_run.data.tags.items()
                if (key.startswith("flaml") or key.startswith("synapseml"))
                and key
                not in {"flaml.owner_id", "flaml.trial_id", "flaml.initial_run_name", "flaml.initial_system_tags"}
            ]
        else:
            _tags = []
        self.mlflow_client.log_batch(run_id=target_id, metrics=_metrics, params=[], tags=_tags)
        return f"Successfully copy_mlflow_run run_id {src_id} to run_id {target_id}"

    def _record_native_trial(self, trial, status, metric=None):
        from flaml.tune.trial import _copy_result
        from flaml.tune.tune import _MLFLOW_RUN_ID, _reported_trial_metrics

        trial_id = getattr(trial, "trial_id", None)
        if (
            not self.autolog
            or not self.extra_tag.get("flaml.owner_id")
            or not isinstance(trial_id, (str, int))
            or status not in {"ERROR", "TERMINATED"}
        ):
            return
        trial_id = str(trial_id)
        run_id = (trial.last_result or {}).get(_MLFLOW_RUN_ID)
        if isinstance(run_id, str) and run_id:
            self.__dict__.setdefault("_pending_native_runs", {})[run_id] = (trial_id, status)
        elif run_id is None:
            self.__dict__.setdefault("_unresolved_native_trials", {})[trial_id] = status
        pending = self.__dict__.setdefault("_pending_native_results", {})
        if status == "ERROR":
            pending.pop(trial_id, None)
        elif trial.last_result and (run_id is None or isinstance(run_id, str) and run_id):
            snapshot = SimpleNamespace(
                trial_id=trial_id,
                status=status,
                config=_copy_result(trial.config),
                last_result=_copy_result(_reported_trial_metrics(trial.last_result, metric)),
            )
            pending[trial_id] = (snapshot, metric, run_id)

    def _finalize_native_trial(self, trial, run_id, *, run=None):
        status = getattr(trial, "status", None)
        trial_id = getattr(trial, "trial_id", None)
        owner = self.extra_tag.get("flaml.owner_id")
        if (
            not self.autolog
            or not owner
            or not isinstance(trial_id, (str, int))
            or status not in {"ERROR", "TERMINATED"}
        ):
            return
        trial_id = str(trial_id)
        unresolved = self.__dict__.setdefault("_unresolved_native_trials", {})
        if not isinstance(run_id, str) or not run_id:
            if run_id is None:
                unresolved[trial_id] = status
            return
        if run is None:
            try:
                run = self.mlflow_client.get_run(run_id)
            except MlflowException as error:
                if error.error_code != "RESOURCE_DOES_NOT_EXIST":
                    raise
                logger.warning("Native trial run %s is unavailable; skipping finalization.", run_id)
                return
        if (
            run.info.run_id != run_id
            or run.info.experiment_id != str(self.experiment_id)
            or run.info.lifecycle_stage != "active"
            or run.data.tags.get("flaml.owner_id") != owner
            or run.data.tags.get("flaml.trial_id") != trial_id
        ):
            logger.warning("Native trial run %s does not match ownership; leaving it unchanged.", run_id)
            return
        # Ray can stop an actor before its worker thread finalizes the owned run.
        if run.info.status == "RUNNING":
            self.mlflow_client.set_terminated(run_id, "FAILED" if status == "ERROR" else "FINISHED")
        unresolved.pop(trial_id, None)
        getattr(self, "_pending_native_runs", {}).pop(run_id, None)

    def record_trial(self, result, trial, metric, *, run_id=None):
        if getattr(trial, "status", None) == "ERROR":
            return
        if run_id is not None and (not isinstance(run_id, str) or not run_id):
            raise ValueError("The accepted MLflow run ID must be a nonempty string.")
        if isinstance(result, dict):
            metrics = flatten_dict(result)
            metric_name = str(list(metrics.keys()))
        else:
            metrics = flatten_dict({metric: result})
            metric_name = metric

        if "ml" in trial.config.keys():
            params = trial.config["ml"]
        else:
            params = trial.config

        info = {
            "metrics": metrics,
            "params": params,
            "tags": {
                self._tag("best_run"): False,
                self._tag("iteration_number"): self.child_counter,
                self._tag("version"): __version__,
                self._tag("meric"): metric_name,
                self._tag("run_source"): "flaml-tune",
                self._tag("log_type"): self.log_type,
            },
            "submetrics": {
                "values": [],
            },
        }
        trial_id = getattr(trial, "trial_id", None)
        if isinstance(trial_id, (str, int)):
            info["trial_id"] = str(trial_id)
            info["tags"]["flaml.trial_id"] = str(trial_id)
        if run_id is not None:
            info["run_id"] = run_id

        self.infos.append(info)
        self._recorded_trials.append(trial)
        getattr(self, "_pending_native_results", {}).pop(str(trial_id), None)

        if not self.autolog and not self.manual_log:
            return

        if self.manual_log:
            with mlflow.start_run(
                nested=True, run_name=f"{self.parent_run_name}_child_{self.child_counter}"
            ) as child_run:
                self._log_info_to_run(info, child_run.info.run_id, log_params=True)
                self.manual_run_ids.append(child_run.info.run_id)
                if "trial_id" in info:
                    self.manual_run_ids_by_trial[info["trial_id"]] = child_run.info.run_id
        self.child_counter += 1

    def log_tune(self, analysis, metric):
        self.set_best_iter(analysis, metric)
        if self.autolog:
            if self.parent_run_id is not None:
                self.mlflow_client.log_metric(self.parent_run_id, "num_child_runs", len(self.infos))
            self.adopt_children(analysis)

        if self.manual_log:
            best_mlflow_run_id = (
                self.manual_run_ids_by_trial.get(self.best_trial_id)
                if self.best_trial_id is not None
                else (
                    self.manual_run_ids[self.best_iteration]
                    if self.best_iteration is not None and self.best_iteration < len(self.manual_run_ids)
                    else None
                )
            )
            if best_mlflow_run_id is None:
                return
            info = (
                next((item for item in self.infos if item.get("trial_id") == self.best_trial_id), None)
                if self.best_trial_id is not None
                else (
                    self.infos[self.best_iteration]
                    if self.best_iteration is not None and self.best_iteration < len(self.infos)
                    else None
                )
            )
            if info is not None:
                config, metrics = info["params"], info["metrics"]
            else:
                config = self._best_trial.config if self._best_trial is not None else analysis.best_config
                config = config["ml"] if "ml" in config else config
                metrics = flatten_dict(
                    self._best_trial.last_result if self._best_trial is not None else analysis.best_result
                )
            mlflow.log_params(config)
            if metric in metrics:
                mlflow.log_metric("best_" + metric, metrics[metric])
            best_mlflow_run_name = self.mlflow_client.get_run(best_mlflow_run_id).info.run_name
            analysis.best_run_id = best_mlflow_run_id
            analysis.best_run_name = best_mlflow_run_name
            self.mlflow_client.set_tag(best_mlflow_run_id, self._tag("best_run"), True)
            self.best_run_id = best_mlflow_run_id
            if not self.has_summary:
                self.copy_mlflow_run(best_mlflow_run_id, self.parent_run_id)
                self.has_summary = True

    @contextmanager
    def _artifact_run(self, run_id):
        active = mlflow.active_run()
        owned = active is None or (run_id is not None and active.info.run_id != run_id)
        if owned:
            active = mlflow.start_run(run_id=run_id, nested=active is not None)
        try:
            yield active.info.run_id
        finally:
            if owned:
                mlflow.end_run()

    def log_model(self, model, estimator, signature=None, run_id=None):
        if not self._do_log_model:
            return
        logger.debug(f"logging model {estimator}")
        ret_message = f"Successfully log_model {estimator} to run_id {run_id}"
        optional_remove_list = (
            [] if estimator in ["transformer", "transformer_ms", "tcn", "tft"] else OPTIONAL_REMOVE_REQUIREMENT_LIST
        )
        run = mlflow.active_run()
        if run and run_id is not None and run.info.run_id not in {self.parent_run_id, run_id}:
            ret_message = (
                f"Error: Should log_model {estimator} to run_id {run_id}, but logged to run_id {run.info.run_id}"
            )
            logger.error(ret_message)
            kusto_logger.error(
                f"Error: Should log_model {_safe_log_learner(estimator)} to run_id {_safe_log_run_id(run_id)}, "
                f"but logged to run_id {_safe_log_run_id(run.info.run_id)}; Model logging run-context mismatch"
            )
            return ret_message
        with self._artifact_run(run_id) as run_id:
            if estimator.endswith("_spark"):
                mlflow.spark.log_model(model, "model", signature=signature)
            elif estimator in ["lgbm"]:
                mlflow.lightgbm.log_model(model, estimator, signature=signature)
            elif estimator in ["transformer", "transformer_ms"]:
                mlflow.transformers.log_model(model, estimator, signature=signature)
            elif estimator in ["arima", "sarimax", "holt-winters", "snaive", "naive", "savg", "avg", "ets"]:
                mlflow.statsmodels.log_model(model, estimator, signature=signature)
            elif estimator in ["tcn", "tft"]:
                mlflow.pytorch.log_model(model, estimator, signature=signature)
            elif estimator in ["prophet"]:
                mlflow.prophet.log_model(model, estimator, signature=signature)
            elif estimator in ["orbit"]:
                logger.warning(f"Unsupported model: {estimator}. No model logged.")
                return ret_message
            else:
                mlflow.sklearn.log_model(model, estimator, signature=signature)
            future = executor.submit(
                lambda: mlflow.models.model.update_model_requirements(
                    model_uri=f"runs:/{run_id}/{'model' if estimator.endswith('_spark') else estimator}",
                    operation="remove",
                    requirement_list=convert_requirement(REMOVE_REQUIREMENT_LIST + optional_remove_list),
                )
            )
            self.futures[future] = f"run_{run_id}_requirements_updated"
        return ret_message

    def _pickle_and_log_artifact(self, obj, artifact_name, pickle_fname="temp_.pkl", run_id=None):
        if not self._do_log_model:
            return True
        with tempfile.TemporaryDirectory() as tmpdir:
            pickle_fpath = os.path.join(tmpdir, pickle_fname)
            try:
                with open(pickle_fpath, "wb") as f:
                    pickle.dump(obj, f)
                self.mlflow_client.log_artifact(run_id, pickle_fpath, artifact_name)
                return True
            except Exception as e:
                logger.debug(f"Failed to pickle and log {artifact_name}, error: {e}")
                kusto_logger.warning(
                    f"Failed to pickle and log "
                    f"{_safe_log_value(artifact_name, ('model', 'feature_transformer', 'label_transformer', 'automl'))}, "
                    f"error: {type(e).__name__}; Artifact serialization/logging failed: {type(e).__name__}"
                )
                return False

    def _log_pipeline(self, pipeline, flavor_name, pipeline_name, signature, run_id, estimator=None):
        if not self._do_log_model:
            return
        logger.debug(f"logging pipeline {flavor_name}:{pipeline_name}:{estimator}")
        ret_message = f"Successfully _log_pipeline {flavor_name}:{pipeline_name}:{estimator} to run_id {run_id}"
        optional_remove_list = (
            [] if estimator in ["transformer", "transformer_ms", "tcn", "tft"] else OPTIONAL_REMOVE_REQUIREMENT_LIST
        )
        run = mlflow.active_run()
        if run and run_id is not None and run.info.run_id not in {self.parent_run_id, run_id}:
            ret_message = f"Error: Should _log_pipeline {flavor_name}:{pipeline_name}:{estimator} model to run_id {run_id}, but logged to run_id {run.info.run_id}"
            logger.error(ret_message)
            kusto_logger.error(
                f"Error: Should _log_pipeline {_safe_log_value(flavor_name, ('sklearn', 'spark'))}:"
                f"{_safe_log_value(pipeline_name, ('model',))}:{_safe_log_learner(estimator)} "
                f"model to run_id {_safe_log_run_id(run_id)}, but logged to run_id {_safe_log_run_id(run.info.run_id)}; "
                "Pipeline logging run-context mismatch"
            )
            return ret_message
        with self._artifact_run(run_id) as run_id:
            if flavor_name == "sklearn":
                mlflow.sklearn.log_model(pipeline, pipeline_name, signature=signature)
            elif flavor_name == "spark":
                mlflow.spark.log_model(pipeline, pipeline_name, signature=signature)
            else:
                logger.warning(f"Unsupported pipeline flavor: {flavor_name}. No model logged.")
                return ret_message
            future = executor.submit(
                lambda: mlflow.models.model.update_model_requirements(
                    model_uri=f"runs:/{run_id}/{pipeline_name}",
                    operation="remove",
                    requirement_list=convert_requirement(REMOVE_REQUIREMENT_LIST + optional_remove_list),
                )
            )
            self.futures[future] = f"run_{run_id}_requirements_updated"
        return ret_message

    def pickle_and_log_automl_artifacts(self, automl, model, estimator, signature=None, run_id=None):
        """log automl artifacts to mlflow
        load back with `automl = mlflow.pyfunc.load_model(model_run_id_or_uri)`, then do prediction with `automl.predict(X)`
        """
        if not self._do_log_model:
            return
        logger.debug(f"logging automl estimator {estimator}")
        # self._pickle_and_log_artifact(
        #     automl.feature_transformer, "feature_transformer", "feature_transformer.pkl", run_id
        # )
        # self._pickle_and_log_artifact(automl.label_transformer, "label_transformer", "label_transformer.pkl", run_id)
        # # Test test_mlflow 1 and 4 will get error: TypeError: cannot pickle '_io.TextIOWrapper' object
        # ret = self._pickle_and_log_artifact(automl, "automl", "automl.pkl", run_id)
        # if ret:
        #     kusto_logger.info("Succeeded to pickle and log automl instance.")
        # else:
        #     self._pickle_and_log_artifact(None, "automl", "automl.pkl", run_id)
        if estimator.endswith("_spark"):
            # spark pipeline is not supported yet
            return
        pipeline = make_automl_pipeline(automl, model)
        result = self._log_pipeline(pipeline, "sklearn", "model", signature, run_id, estimator)
        if isinstance(result, str) and result.startswith("Error:"):
            return result
        return f"Successfully pickle_and_log_automl_artifacts {estimator} to run_id {run_id}"

    def wait_model_futures(self):
        futures = tuple(self.futures_log_model)
        wait(futures)
        for future in futures:
            task = self.futures_log_model.pop(future)
            try:
                logger.debug("Result for log_model task %s: %s", task, future.result())
            except Exception as exc:
                logger.warning("Exception for log_model task %s: %s", task, exc)
                kusto_logger.warning(
                    f"Exception for log_model task {_safe_log_task(task)}: {type(exc).__name__}; "
                    f"Model artifact logging failed: {type(exc).__name__}"
                )

    @time_it
    def record_state(self, automl, search_state, estimator, is_log_model=True):
        _st = time.time()
        kusto_logger.info(
            f"start logging no {automl._track_iter} automl state {_safe_log_learner(estimator)} at timestamp {_st}, "
            f"Trial-state logging started: iteration={automl._track_iter}, timestamp={_st}"
        )
        automl_metric_name = (
            automl._state.metric if isinstance(automl._state.metric, str) else automl._state.error_metric
        )
        if automl._state.error_metric.startswith("1-"):
            automl_metric_value = 1 - search_state.val_loss
        elif automl._state.error_metric.startswith("-"):
            automl_metric_value = -search_state.val_loss
        else:
            automl_metric_value = search_state.val_loss

        if "ml" in search_state.config:
            config = search_state.config["ml"]
        else:
            config = search_state.config

        self.automl_user_configurations = safe_json_dumps(automl._automl_user_configurations)
        self.automl_display_configurations = safe_json_dumps(
            {
                k: automl._automl_user_configurations[k] if k in automl._automl_user_configurations else None
                for k in AUTOML_DISPLAY_CONFIGURATIONS
            }
        )

        info = {
            "metrics": {
                "iter_counter": automl._track_iter,
                "trial_time": search_state.trial_time,
                "wall_clock_time": automl._state.time_from_start,
                "validation_loss": search_state.val_loss,
                "best_validation_loss": search_state.best_loss,
                automl_metric_name: automl_metric_value,
            },
            "tags": {
                self._tag("best_run"): False,
                self._tag("estimator_name"): estimator,
                self._tag("estimator_class"): search_state.learner_class.__name__,
                self._tag("iteration_number"): automl._track_iter,
                self._tag("version"): __version__,
                self._tag("learner"): estimator,
                self._tag("sample_size"): search_state.sample_size,
                self._tag("meric"): automl_metric_name,
                self._tag("run_source"): "flaml-automl",
                self._tag("log_type"): self.log_type,
                self._tag("automl_user_configurations"): self.automl_user_configurations,
                self._tag("automl_display_configurations"): self.automl_display_configurations,
            },
            "params": {
                "sample_size": search_state.sample_size,
                "learner": estimator,
                **config,
            },
            "submetrics": {
                "iter_counter": automl._iter_per_learner[estimator],
                "values": [],
            },
        }

        if (search_state.metric_for_logging is not None) and (
            "intermediate_results" in search_state.metric_for_logging
        ):
            info["submetrics"]["values"] = search_state.metric_for_logging["intermediate_results"]

        self.infos.append(info)

        if not self.autolog and not self.manual_log:
            return
        if self.manual_log:
            if self.parent_run_name is not None:
                run_name = f"{self.parent_run_name}_child_{self.child_counter}"
            else:
                run_name = None
            _t1 = time.time()
            self.wait_model_futures()
            _t2 = time.time() - _t1
            logger.debug(f"wait futures_log_model in record_state took {_t2} seconds")
            kusto_logger.info(f"wait futures_log_model in record_state took {_t2} seconds")
            with mlflow.start_run(nested=True, run_name=run_name) as child_run:
                future = executor.submit(lambda: self._log_info_to_run(info, child_run.info.run_id, log_params=True))
                self.futures[future] = f"iter_{automl._track_iter}_log_info_to_run"
                future = executor.submit(lambda: self._log_automl_configurations(child_run.info.run_id))
                self.futures[future] = f"iter_{automl._track_iter}_log_automl_configurations"
                trial_model = (
                    search_state.trial_model if "trial_model" in vars(search_state) else search_state.trained_estimator
                )
                if (
                    automl._state.model_history
                    and is_log_model
                    and self._do_log_model
                    and trial_model is not None
                    and math.isfinite(search_state.val_loss)
                ):
                    run_id = child_run.info.run_id
                    signature = (
                        automl.estimator_signature if estimator.endswith("_spark") else automl.pipeline_signature
                    )
                    cleanup = trial_model is not search_state.trained_estimator

                    def log_trial_model(model=trial_model, run_id=run_id, signature=signature, cleanup=cleanup):
                        try:
                            if estimator.endswith("_spark"):
                                return self.log_model(model._model, estimator, signature, run_id)
                            return self.pickle_and_log_automl_artifacts(automl, model, estimator, signature, run_id)
                        finally:
                            if cleanup:
                                model.cleanup()

                    # Keep fluent run lifecycle on the owning thread; client-only writes remain asynchronous.
                    future = Future()
                    try:
                        future.set_result(log_trial_model())
                    except Exception as exc:
                        future.set_exception(exc)
                    self.futures_log_model[future] = f"record_state-model_{estimator}"
                    if hasattr(search_state, "trial_model"):
                        search_state.trial_model = None
                self.manual_run_ids.append(child_run.info.run_id)
                self.__dict__.setdefault("manual_run_ids_by_iteration", {})[automl._track_iter] = child_run.info.run_id
            self.child_counter += 1
        elapsed = time.time() - _st
        kusto_logger.info(
            f"end logging no {automl._track_iter} automl state {_safe_log_learner(estimator)}, "
            f"cost {elapsed:.6f} seconds, Trial-state logging finished: iteration={automl._track_iter}, elapsed={elapsed}"
        )
        return f"Successfully record_state iteration {automl._track_iter}"

    @time_it
    def log_automl(self, automl):
        self.set_best_iter(automl)
        if self.autolog:
            if self.parent_run_id is not None:
                metrics = {
                    "best_validation_loss": automl._state.best_loss,
                    "best_iteration": automl._best_iteration,
                    "num_child_runs": len(self.infos),
                }
                self.mlflow_client.log_batch(
                    run_id=self.parent_run_id,
                    metrics=[Metric(key, value, int(time.time() * 1000), 0) for key, value in metrics.items()],
                    params=[],
                    tags=[],
                )

            self.adopt_children(automl)

        if self.manual_log:
            by_iteration = getattr(self, "manual_run_ids_by_iteration", None)
            iteration = automl._best_iteration
            if by_iteration:
                best_mlflow_run_id = by_iteration.get(iteration)
            else:
                best_mlflow_run_id = (
                    self.manual_run_ids[iteration]
                    if isinstance(iteration, int) and 0 <= iteration < len(self.manual_run_ids)
                    else None
                )
            if best_mlflow_run_id is None:
                logger.warning("Cannot associate the best AutoML iteration with a recorded run.")
                return
            # A late trial-metadata write must not reset the winning run's tag.
            wait(tuple(self.futures))
            best_run_name = self.mlflow_client.get_run(best_mlflow_run_id).info.run_name
            automl.best_run_id = best_mlflow_run_id
            automl.best_run_name = best_run_name
            self.mlflow_client.set_tag(best_mlflow_run_id, self._tag("best_run"), True)
            self.best_run_id = best_mlflow_run_id
            if self.parent_run_id is not None:
                conf = automl._config_history[automl._best_iteration][1].copy()
                if "ml" in conf.keys():
                    conf = conf["ml"]
                params_arr = [
                    Param(key, str(value)) for key, value in {**conf, "best_learner": automl._best_estimator}.items()
                ]
                self.mlflow_client.log_batch(run_id=self.parent_run_id, metrics=[], params=params_arr, tags=[])
                if not self.has_summary:
                    logger.info(f"logging best model {automl.best_estimator}")
                    future = executor.submit(lambda: self.copy_mlflow_run(best_mlflow_run_id, self.parent_run_id))
                    self.futures[future] = "log_automl_copy_mlflow_run"
                    future = executor.submit(lambda: self._log_automl_configurations(self.parent_run_id))
                    self.futures[future] = "log_automl_log_automl_configurations"
                    self.has_summary = True
                    _t1 = time.time()
                    self.wait_model_futures()
                    _t2 = time.time() - _t1
                    logger.debug(f"wait futures_log_model in log_automl took {_t2} seconds")
                    kusto_logger.info(f"wait futures_log_model in log_automl took {_t2} seconds")

    def log_final_model(self, automl):
        model = automl.model
        if (
            self.only_history
            or not self._do_log_model
            or self.parent_run_id is None
            or self.has_model
            or model is None
            or getattr(model, "_model", model) is None
        ):
            return
        if automl.best_estimator.endswith("_spark"):
            result = self.log_model(
                model.model, automl.best_estimator, getattr(automl, "estimator_signature", None), self.parent_run_id
            )
        else:
            result = self.pickle_and_log_automl_artifacts(
                automl, model, automl.best_estimator, getattr(automl, "pipeline_signature", None), self.parent_run_id
            )
        if isinstance(result, str) and result.startswith("Error:"):
            raise RuntimeError(result)
        self.has_model = True

    def resume_mlflow(self):
        # The module can be cleared before __del__ runs during interpreter shutdown.
        _mlflow = globals().get("mlflow")
        if sys.is_finalizing() or _mlflow is None or not hasattr(_mlflow, "autolog"):
            return
        resume_params = getattr(self, "resume_params", {})
        if resume_params:
            _mlflow.autolog(**resume_params)
            self.resume_params = {}
        flavor_params = getattr(self, "resume_flavor_params", {})
        for name, config in list(flavor_params.items()):
            self._set_flavor_autolog(name, config)
            del flavor_params[name]

    def _log_automl_configurations(self, run_id):
        self.mlflow_client.log_text(
            run_id=run_id,
            text=self.automl_user_configurations,
            artifact_file="automl_configurations/automl_user_configurations.json",
        )
        self.mlflow_client.log_text(
            run_id=run_id,
            text=self.automl_display_configurations,
            artifact_file="automl_configurations/automl_display_configurations.json",
        )
        return f"Successfully _log_automl_configurations to run_id {run_id}"

    def _log_info_to_run(self, info, run_id, log_params=False):
        _metrics = [Metric(key, value, int(time.time() * 1000), 0) for key, value in info["metrics"].items()]
        _tags = [
            RunTag(key, str(value)[:5000]) for key, value in info["tags"].items()
        ]  # AML will raise error if value length > 5000
        _params = [
            Param(key, str(value))
            for key, value in info["params"].items()
            if log_params or key in ["sample_size", "learner"]
        ]
        self.mlflow_client.log_batch(run_id=run_id, metrics=_metrics, params=_params, tags=_tags)

        if len(info["submetrics"]["values"]) > 0:
            for each_entry in info["submetrics"]["values"]:
                run = self.mlflow_client.create_run(
                    experiment_id=self.experiment_id, tags={"mlflow.parentRunId": run_id}
                )
                status = "FAILED"
                try:
                    values = {**each_entry, "iter_counter": info["submetrics"]["iter_counter"]}
                    _metrics = [Metric(key, value, int(time.time() * 1000), 0) for key, value in values.items()]
                    self.mlflow_client.log_batch(run_id=run.info.run_id, metrics=_metrics, params=[], tags=[])
                    status = "FINISHED"
                finally:
                    self.mlflow_client.set_terminated(run.info.run_id, status)
            del info["submetrics"]["values"]
        return f"Successfully _log_info_to_run to run_id {run_id}"

    def _search_owned_runs(self, owner):
        query = {
            "experiment_ids": [self.experiment_id],
            "order_by": ["attributes.start_time DESC"],
            "filter_string": f"tags.`flaml.owner_id` = '{owner}'",
        }
        runs = mlflow.search_runs(**query, max_results=SEARCH_MAX_RESULTS, output_format="list")
        if len(runs) < SEARCH_MAX_RESULTS:
            return runs
        runs, tokens, token = [], set(), None
        while True:
            page = self.mlflow_client.search_runs(**query, max_results=min(SEARCH_MAX_RESULTS, 1000), page_token=token)
            runs.extend(page)
            token = getattr(page, "token", None)
            if token is None:
                return runs
            if not isinstance(token, (str, bytes)) or token in tokens:
                raise RuntimeError("MLflow run search returned an invalid or repeated page token.")
            if not token:
                return runs
            tokens.add(token)

    def _runs_for_adoption(self, owner):
        if (
            self.experiment_type != "tune"
            or not self.infos
            or getattr(self, "_unresolved_native_trials", None)
            or not all(info.get("run_id") and info.get("trial_id") for info in self.infos)
        ):
            return self._search_owned_runs(owner)
        runs = []
        for info in self.infos:
            try:
                run = self.mlflow_client.get_run(info["run_id"])
            except MlflowException as error:
                if error.error_code != "RESOURCE_DOES_NOT_EXIST":
                    raise
                logger.warning("Accepted MLflow run %s is unavailable; skipping association.", info["run_id"])
                continue
            if (
                run.info.run_id == info["run_id"]
                and run.info.experiment_id == str(self.experiment_id)
                and run.info.lifecycle_stage == "active"
                and run.data.tags.get("flaml.owner_id") == owner
                and run.data.tags.get("flaml.trial_id") == info["trial_id"]
            ):
                runs.append(run)
            else:
                logger.warning("Accepted MLflow run %s does not match trial ownership; skipping it.", info["run_id"])
        return sorted(runs, key=lambda run: run.info.start_time, reverse=True)

    def adopt_children(self, result=None):
        """
        Set autologging child runs to nested by fetching them after all child runs are completed.
        Note that this may cause disorder when concurrently starting multiple AutoML processes
        with the same experiment name if the MLflow version is less than or equal to "2.5.0".
        """
        if self.autolog:
            owner = self.extra_tag.get("flaml.owner_id")
            if not owner:
                logger.warning("Skipping MLflow child adoption without an ownership marker.")
                return
            for trial, metric, run_id in list(getattr(self, "_pending_native_results", {}).values()):
                self.record_trial(trial.last_result, trial, metric, run_id=run_id)
            pending = getattr(self, "_pending_native_runs", {})
            for run_id, (trial_id, status) in list(pending.items()):
                self._finalize_native_trial(SimpleNamespace(trial_id=trial_id, status=status), run_id)
                pending.pop(run_id, None)
            best_iteration = self.best_iteration
            if best_iteration is None and getattr(self, "best_trial_id", None) is None:
                logger.warning("best_iteration is None, cannot identify best run")
            raw_autolog_child_runs = self._runs_for_adoption(owner)
            self.child_counter = 0
            num_infos = len(self.infos)
            trial_infos = {
                info["trial_id"]: (index, info)
                for index, info in enumerate(self.infos)
                if self.experiment_type == "tune" and "trial_id" in info
            }
            adopted = getattr(self, "_adopted_run_ids", None)
            if adopted is None:
                self._adopted_run_ids = adopted = set()
            slots = self.__dict__.setdefault("_adoption_slots", {})

            owned_runs = [
                run
                for run in raw_autolog_child_runs
                if run.data.tags.get("flaml.owner_id") == owner
                and run.info.run_id != self.parent_run_id
                and run.info.experiment_id == str(self.experiment_id)
                and run.info.lifecycle_stage == "active"
            ]
            trial_run_ids = {}
            for run in owned_runs:
                trial_id = run.data.tags.get("flaml.trial_id")
                if trial_id is not None:
                    trial_run_ids.setdefault(trial_id, set()).add(run.info.run_id)
            for trial_id, status in list(getattr(self, "_unresolved_native_trials", {}).items()):
                if trial_id in trial_infos:
                    continue
                run_ids = trial_run_ids.get(trial_id, set())
                if len(run_ids) == 1:
                    self._finalize_native_trial(SimpleNamespace(trial_id=trial_id, status=status), next(iter(run_ids)))
                elif run_ids:
                    logger.warning("Cannot identify the accepted attempt for trial %s; retaining its runs.", trial_id)

            # From latest to earliest, skip duplicate cross-validation runs during adoption.
            _exist_child_run_params = []  # for deduplication of cross-validation child runs
            _to_keep_autolog_child_runs = []
            for autolog_child_run in owned_runs:
                if getattr(autolog_child_run.info, "status", None) in {"FAILED", "KILLED"}:
                    continue
                if autolog_child_run.data.tags.get(
                    "flaml.trial_id"
                ) is None and autolog_child_run.info.start_time < int(self.start_time * 1000):
                    continue
                _current_child_run_params = autolog_child_run.data.params.copy()
                # remove n_estimators as some models will train with small n_estimators to estimate time budget
                if self.experiment_type == "automl":
                    _current_child_run_params.pop("n_estimators", None)
                if self.experiment_type == "automl" and _current_child_run_params in _exist_child_run_params:
                    # Deduplicate adoption, not stored runs: metadata can change after a read.
                    continue
                else:
                    _exist_child_run_params.append(_current_child_run_params)
                    _to_keep_autolog_child_runs.append(autolog_child_run)

            # From earliest to latest, set tags and child_counter
            autolog_child_runs = _to_keep_autolog_child_runs[::-1]
            ambiguous_trials = {
                trial_id
                for trial_id, run_ids in trial_run_ids.items()
                if trial_id in trial_infos and len(run_ids) > 1 and not trial_infos[trial_id][1].get("run_id")
            }
            for trial_id in ambiguous_trials:
                logger.warning("Cannot identify the accepted attempt for trial %s; retaining its runs.", trial_id)
            for position, autolog_child_run in enumerate(autolog_child_runs):
                child_run_id = autolog_child_run.info.run_id
                info_index = position
                matched = None
                use_trial_identity = bool(trial_infos) or (
                    self.experiment_type == "tune" and autolog_child_run.data.tags.get("flaml.trial_id") is not None
                )
                if use_trial_identity:
                    matched = trial_infos.get(autolog_child_run.data.tags.get("flaml.trial_id"))
                    if matched is not None:
                        info_index = matched[0]
                        accepted_run = matched[1].get("run_id")
                        if (
                            autolog_child_run.data.tags["flaml.trial_id"] in ambiguous_trials
                            or accepted_run is not None
                            and child_run_id != accepted_run
                        ):
                            continue

                if use_trial_identity and matched is None:
                    continue
                if not use_trial_identity:
                    info_index = slots.setdefault(child_run_id, len(slots))

                try:
                    child_run = self.mlflow_client.get_run(child_run_id)
                except MlflowException as error:
                    if error.error_code != "RESOURCE_DOES_NOT_EXIST":
                        raise
                    logger.warning("MLflow child run %s is unavailable; skipping adoption.", child_run_id)
                    continue
                if (
                    child_run.info.run_id != child_run_id
                    or child_run.info.experiment_id != str(self.experiment_id)
                    or child_run.info.lifecycle_stage != "active"
                    or child_run.data.tags.get("flaml.owner_id") != owner
                    or child_run.data.tags.get("flaml.trial_id") != autolog_child_run.data.tags.get("flaml.trial_id")
                ):
                    logger.warning("MLflow child run %s changed ownership; skipping adoption.", child_run_id)
                    continue
                if child_run.info.status in {"FAILED", "KILLED"}:
                    continue
                child_run_parent_id = child_run.data.tags.get("mlflow.parentRunId")
                renamed_run_name = None
                if all(
                    [
                        child_run_id != self.parent_run_id,
                        child_run_parent_id is None or child_run_parent_id == self.parent_run_id,
                    ]
                ):
                    if self.parent_run_id is not None and child_run_id not in adopted:
                        self.mlflow_client.set_tag(
                            child_run_id,
                            "mlflow.parentRunId",
                            self.parent_run_id,
                        )
                        if IS_RENAME_CHILD_RUN:
                            renamed_run_name = f"{self.parent_run_name}_child_{info_index}"
                            self.mlflow_client.set_tag(
                                child_run_id,
                                "mlflow.runName",
                                renamed_run_name,
                            )
                        self.mlflow_client.set_tag(child_run_id, self._tag("child_counter"), info_index)

                    # Merge autolog child run and corresponding FLAML trial info (if available).
                    # In nested scenarios (e.g., Tune -> AutoML -> MLflow autolog), MLflow can create
                    # more child runs than the number of FLAML trials recorded in self.infos.
                    # TODO: need more tests in nested scenarios.
                    flaml_info = None
                    if info_index < num_infos:
                        flaml_info = self.infos[info_index]
                        if self.experiment_type == "tune" and getattr(self, "_native_ray", False):
                            self._finalize_native_trial(self._recorded_trials[info_index], child_run_id, run=child_run)
                        if child_run_id not in adopted:
                            if self.experiment_type == "tune":
                                missing_params = {
                                    key: value
                                    for key, value in flaml_info["params"].items()
                                    if key not in child_run.data.params
                                }
                                self._log_info_to_run(
                                    {**flaml_info, "params": missing_params}, child_run_id, log_params=True
                                )
                            else:
                                self._log_info_to_run(flaml_info, child_run_id, log_params=False)
                            adopted.add(child_run_id)

                        if self.experiment_type == "automl":
                            if "learner" not in child_run.data.params:
                                self.mlflow_client.log_param(child_run_id, "learner", flaml_info["params"]["learner"])
                            if "sample_size" not in child_run.data.params:
                                self.mlflow_client.log_param(
                                    child_run_id, "sample_size", flaml_info["params"]["sample_size"]
                                )
                    else:
                        logger.debug(
                            "No corresponding FLAML info for MLflow child run %s (child_counter=%s, infos=%s); skipping merge.",
                            child_run_id,
                            self.child_counter,
                            num_infos,
                        )

                    best_trial_id = getattr(self, "best_trial_id", None)
                    is_best = (
                        flaml_info is not None and flaml_info.get("trial_id") == best_trial_id
                        if best_trial_id is not None
                        else info_index == best_iteration
                    )
                    if flaml_info is not None and is_best:
                        self.mlflow_client.set_tag(child_run_id, self._tag("best_run"), True)
                        if result is not None:
                            result.best_run_id = child_run_id
                            result.best_run_name = (
                                renamed_run_name if renamed_run_name is not None else child_run.info.run_name
                            )
                            self.best_run_id = child_run_id
                        if self.parent_run_id is not None and not self.has_summary:
                            self.copy_mlflow_run(child_run_id, self.parent_run_id)
                            self.has_summary = True
                    self.child_counter += 1

    def retrain(self, train_func, config):
        """retrain with given config, added for logging the best config and model to parent run.
        No more needed after v2.0.2post2 as we no longer log best config and model to parent run.
        """
        if self.autolog:
            self.set_mlflow_config()
            self.has_summary = True
            with mlflow.start_run(run_id=self.parent_run_id):
                train_func(config)

    def __del__(self):
        # mlflow.end_run()  # this will end the parent run when re-fit an AutoML instance. Bug 2922020: Inconsistent Run Creation Output
        self.resume_mlflow()


def register_automl_pipeline(automl, model_name=None, signature=None, artifact_path="model"):
    """Log and register the current fitted pipeline, not a potentially metrics-only trial."""
    pipeline = automl.automl_pipeline
    if pipeline is None:
        logger.warning("pipeline not found, cannot register it")
        return
    if model_name is None:
        model_name = (getattr(automl, "_mlflow_exp_name", None) or "flaml") + "_pipeline"
    with mlflow.start_run(nested=True, run_name=f"{model_name}_registration"):
        model_info = mlflow.sklearn.log_model(
            pipeline,
            artifact_path,
            signature=getattr(automl, "pipeline_signature", None) if signature is None else signature,
        )
    return mlflow.register_model(model_info.model_uri, model_name)
