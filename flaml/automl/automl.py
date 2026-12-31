# !
#  * Copyright (c) FLAML authors. All rights reserved.
#  * Licensed under the MIT License. See LICENSE file in the
#  * project root for license information.
from __future__ import annotations

import inspect
import logging
import os
import random
import sys
import time
import weakref
from concurrent.futures import as_completed
from functools import partial, wraps
from typing import Callable, List, Optional, Union

import numpy as np

from flaml import tune
from flaml.automl.ensemble import CaruanaSelection, caruana_options, check_caruana_metric
from flaml.automl.gpu import with_gpu_request
from flaml.automl.logger import logger, logger_formatter
from flaml.automl.ml import (
    _align_class_probabilities,
    _is_probability_output,
    _restrict_to_sole_class,
    _validate_resampler,
    huggingface_metric_to_mode,
    is_max_huggingface_metric,
    sklearn_metric_name_set,
    spark_metric_name_dict,
    train_estimator,
)
from flaml.automl.pipeline import make_automl_feature_transformer, make_automl_pipeline
from flaml.automl.spark import DataFrame, Series, pd, psDataFrame, psSeries
from flaml.automl.spark.utils import len_labels
from flaml.automl.state import (
    AutoMLState,
    SearchState,
    _fixed_grid_variants,
    _fixed_point_key,
    _loss_order,
    satisfies_metric_constraints,
)
from flaml.automl.task.factory import task_factory

# TODO check to see when we can remove these
from flaml.automl.task.task import CLASSIFICATION, Task
from flaml.automl.time_series import TimeSeriesDataset
from flaml.automl.training_log import _encode_record, training_log_reader, training_log_writer
from flaml.config import (
    CV_HOLDOUT_THRESHOLD,
    MEM_THRES,
    MIN_SAMPLE_TRAIN,
    N_SPLITS,
    RANDOM_SEED,
    SAMPLE_MULTIPLY_FACTOR,
    SMALL_LARGE_THRES,
    SPLIT_RATIO,
)
from flaml.default import suggest_learner
from flaml.fabric import is_fabric_runtime
from flaml.fabric.logger import init_kusto_logger
from flaml.fabric.telemetry import log_telemetry
from flaml.tune._objectives import (
    _as_python_number,
    _is_skip,
    _is_valid_score,
    _metric_constraint_violations,
    _real_kind,
    _scalar,
    _to_exact,
    _to_float,
)
from flaml.tune.searcher.suggestion import Searcher
from flaml.tune.spark.utils import check_spark, get_broadcast_data
from flaml.version import __version__ as flaml_version

ERROR = (
    DataFrame is None and ImportError("please install flaml[automl] option to use the flaml.automl package.") or None
)

try:
    from sklearn.base import BaseEstimator
    from sklearn.pipeline import Pipeline
except ImportError:
    BaseEstimator = object
    ERROR = ERROR or ImportError("please install flaml[automl] option to use the flaml.automl package.")

try:
    import mlflow
except ImportError:
    mlflow = None

try:
    from flaml.fabric.mlflow import MLflowIntegration, get_mlflow_log_latency, infer_signature, is_autolog_enabled

    internal_mlflow = True
except ImportError:
    internal_mlflow = False

is_log_telemetry = True
kusto_logger = init_kusto_logger("flaml.automl")

try:
    from ray import __version__ as ray_version

    assert ray_version >= "1.10.0"
    ray_available = True
except (ImportError, AssertionError):
    ray_available = False


_AUTOML_SETTING_KEYS = frozenset(
    {
        "metric",
        "task",
        "n_jobs",
        "log_file_name",
        "estimator_list",
        "time_budget",
        "max_iter",
        "sample",
        "ensemble",
        "eval_method",
        "split_ratio",
        "n_splits",
        "log_type",
        "model_history",
        "log_training_metric",
        "mem_thres",
        "pred_time_limit",
        "train_time_limit",
        "verbose",
        "retrain_full",
        "split_type",
        "hpo_method",
        "starting_points",
        "seed",
        "n_concurrent_trials",
        "keep_search_state",
        "preserve_checkpoint",
        "early_stop",
        "force_cancel",
        "mlflow_exp_name",
        "featurization",
        "append_log",
        "auto_augment",
        "min_sample_size",
        "use_ray",
        "use_spark",
        "free_mem_ratio",
        "metric_constraints",
        "custom_hp",
        "skip_transform",
        "fit_kwargs_by_estimator",
        "mlflow_logging",
        "cv_score_agg_func",
        "automl_mode",
        "entrypoint",
    }
)


def _format_loss(loss):
    """Format a loss of any real type for the log; Fraction has no "e" format before Python 3.12."""
    try:
        return f"{float(loss):.4e}"
    except (TypeError, ValueError, OverflowError):
        return str(loss)


def _get_ray_n_cpus(ray):
    """The number of free CPUs in the Ray cluster, or the CPUs of its largest node if none is free."""
    if ray.is_initialized():
        # Ray leaves out a resource that is fully in use. A trial has to fit on one node once CPUs are free again
        n_cpus = ray.available_resources().get("CPU") or max(
            (node["Resources"].get("CPU", 0) for node in ray.nodes() if node["Alive"]), default=0
        )
        if n_cpus:
            return n_cpus
    return os.cpu_count()


def _restore_mlflow_after_fit(fit):
    @wraps(fit)
    def wrapped(self, *args, **kwargs):
        succeeded = False
        try:
            result = fit(self, *args, **kwargs)
            succeeded = True
            return result
        finally:
            integration = getattr(self, "mlflow_integration", None)
            if integration is not None:
                if not succeeded:
                    drain = getattr(self, "wait_futures", None)
                    if callable(drain):
                        try:
                            drain()
                        except Exception:
                            logger.exception("Artifact draining also failed while handling an AutoML.fit error.")
                try:
                    integration.resume_mlflow()
                except Exception:
                    if succeeded:
                        raise
                    logger.exception("MLflow autolog restoration also failed while handling an AutoML.fit error.")

    return wrapped


def _select_training_log_record(log_file_name, record_id, time_budget, train_best):
    best = None
    duration = 0
    saw_record = False
    with training_log_reader(log_file_name) as reader:
        if record_id >= 0:
            return reader.get_record(record_id), duration
        for record in reader.records():
            if record.wall_clock_time > time_budget:
                break
            saw_record = True
            duration = record.wall_clock_time
            if not np.isfinite(record.validation_loss):
                continue
            if (
                best is None
                or not train_best
                or record.is_better_than(best.validation_loss, best.sample_size, best.metric_constraints_satisfied)
            ):
                best = record
    if saw_record and best is None:
        raise ValueError("No finite validation-loss record is eligible for retraining.")
    return best, duration


class _FixedSparkSearch(Searcher):
    """Dispatch a finite set of complete configs without sampling replacements."""

    allow_partial_batch = True

    def __init__(self, points):
        super().__init__(metric="val_loss", mode="min")
        self._points = iter(points)
        self.exhausted = False
        self._running = set()

    def suggest(self, trial_id):
        for point in self._points:
            if point is not None:
                self._running.add(trial_id)
                return point
            if self._running:
                # A filtered candidate must not delay dispatch of an eligible sibling.
                return None
        self.exhausted = True
        return None

    def on_trial_complete(self, trial_id, result=None, error=False):
        self._running.discard(trial_id)


def _learner_size(learner_class, config, resampling):
    if resampling and "FLAML_sample_size" in config:
        from flaml.automl.model import RandomForestEstimator

        if isinstance(learner_class, type) and issubclass(learner_class, RandomForestEstimator):
            # Keep the original row count for custom hooks, but only mark the sizing copy.
            config = dict(config, FLAML_resampling=True)
    return learner_class.size(config)


def size(learner_classes: dict, config: dict, *, resampling=False) -> float:
    """Size function.

    Returns:
        The mem size in bytes for a config.
    """
    config = config.get("ml", config).copy()
    config.pop("_choice_", None)
    estimator = config["learner"]
    learner_class = learner_classes.get(estimator)
    return _learner_size(learner_class, config, resampling)


def _model_ref(model):
    """Return a callable that yields ``model``, holding it weakly when possible."""
    if model is None:
        return None
    try:
        return weakref.ref(model)
    except TypeError:
        return lambda: model


def _keep_installed_preprocessing(fit):
    """Restore the installed model's task and preprocessing if a fit fails before replacing it."""

    @wraps(fit)
    def wrapper(self, *args, **kwargs):
        # Hold the installed model weakly so search can still free it once it is discarded.
        installed = _model_ref(getattr(self, "_trained_estimator", None))
        names = ("_transformer", "_label_transformer", "_classes", "_estimator_type")
        preprocessing = [getattr(self, name, None) for name in names]
        state = getattr(self, "_state", None)
        task = getattr(state, "task", None)
        # Validation assigns preprocessing settings on a caller-supplied Task in place.
        # The installed estimator can share that Task, so preserve the original attributes.
        task_attrs = vars(task).copy() if installed is not None and isinstance(task, Task) else None
        try:
            return fit(self, *args, **kwargs)
        except BaseException:
            model = installed() if installed is not None else None
            if model is not None and getattr(self, "_trained_estimator", None) is model:
                for name, value in zip(names, preprocessing):
                    setattr(self, name, value)
                if state is not None:
                    if task_attrs is not None and getattr(state, "task", None) is task:
                        vars(task).clear()
                        vars(task).update(task_attrs)
                    state.task = task
            raise

    return wrapper


# metrics that sklearn only computes for binary targets
BINARY_ONLY_METRICS = ("roc_auc", "roc_auc_weighted", "ap", "f1")


def _keep_own_gpu_request(merged: dict, own: dict):
    """A learner's own ``gpu_per_trial``, including 0, is more specific than the global one."""
    if "gpu_per_trial" in own:
        merged["gpu_per_trial"] = own["gpu_per_trial"]


class AutoML(BaseEstimator):
    """The AutoML class.
    Example:

    ```python
    automl = AutoML()
    automl_settings = {
        "time_budget": 60,
        "metric": 'accuracy',
        "task": 'classification',
        "log_file_name": 'mylog.log',
    }
    automl.fit(X_train = X_train, y_train = y_train, **automl_settings)
    ```

    """

    __version__ = flaml_version

    def __init__(self, **settings):
        """Constructor.

        Many settings in fit() can be passed to the constructor too.
        If an argument in fit() is provided, it will override the setting passed to the constructor.
        If an argument in fit() is not provided but provided in the constructor, the value passed to the constructor will be used.

        Args:
            metric: A string of the metric name or a function,
                e.g., 'accuracy', 'roc_auc', 'roc_auc_ovr', 'roc_auc_ovo', 'roc_auc_weighted',
                'roc_auc_ovo_weighted', 'roc_auc_ovr_weighted', 'f1', 'micro_f1', 'macro_f1',
                'log_loss', 'mae', 'mse', 'r2', 'mape'. Default is 'auto'.
                For a full list of supported built-in metrics, please refer to
                https://microsoft.github.io/FLAML/docs/Use-Cases/Task-Oriented-AutoML#optimization-metric
                If passing a customized metric function, the function needs to
                have the following input arguments:

        ```python
        def custom_metric(
            X_test, y_test, estimator, labels,
            X_train, y_train, weight_test=None, weight_train=None,
            config=None, groups_test=None, groups_train=None,
        ):
            return metric_to_minimize, metrics_to_log
        ```
                which returns a float number as the minimization objective,
                and a dictionary as the metrics to log. E.g.,

        ```python
        def custom_metric(
            X_val, y_val, estimator, labels,
            X_train, y_train, weight_val=None, weight_train=None,
            *args,
        ):
            from sklearn.metrics import log_loss
            import time

            start = time.time()
            y_pred = estimator.predict_proba(X_val)
            pred_time = (time.time() - start) / len(X_val)
            val_loss = log_loss(y_val, y_pred, labels=labels, sample_weight=weight_val)
            y_pred = estimator.predict_proba(X_train)
            train_loss = log_loss(y_train, y_pred, labels=labels, sample_weight=weight_train)
            alpha = 0.5
            return val_loss * (1 + alpha) - alpha * train_loss, {
                "val_loss": val_loss,
                "train_loss": train_loss,
                "pred_time": pred_time,
            }
        ```
                **Note:** When passing a custom metric function, pass the function itself
                (e.g., `metric=custom_metric`), not the result of calling it
                (e.g., `metric=custom_metric(...)`). FLAML will call your function
                internally during the training process.
            task: A string of the task type, e.g.,
                'classification', 'regression', 'ts_forecast', 'rank',
                'seq-classification', 'seq-regression', 'summarization',
                or an instance of the Task class.
            n_jobs: An integer of the number of threads for training | default=-1.
                Use all available resources when n_jobs == -1.
            log_file_name: A string of the log file name | default="". To disable logging,
                set it to be an empty string "".
            estimator_list: A list of strings for estimator names, or 'auto'.
                e.g., ```['lgbm', 'xgboost', 'xgb_limitdepth', 'catboost', 'rf', 'extra_tree']```.
            time_budget: A float number of the time budget in seconds.
                Use -1 if no time limit.
            max_iter: An integer of the maximal number of iterations.
            sample: A boolean of whether to sample the training data during
                search.
            ensemble: bool, str or dict | default=False. The boolean `False`
                returns the individual search winner. The boolean `True` builds
                a stack when at least two learners are available. A stacking
                dict accepts 'passthrough', 'final_estimator' and 'n_jobs'.
                A custom final estimator uses its supplied hyperparameters.
                In a sequential internal holdout, omitting it with
                retrain_full=False passes the fitted search winner to the
                stacker. With retrain_full=True, scikit-learn supplies
                LogisticRegression for classification or RidgeCV for regression.
                The lowercase string `"caruana"` learns voting weights from
                held-out predictions of local tabular classification or
                regression trials. The equivalent dict is `{"method": "caruana"}`. Use
                `{"method": "caruana", "max_candidates": 50, "iterations": 15}`
                to change the candidate limit and selection count. Requires
                sequential trials, a supported built-in metric, and retrain_full=True.
                Selection and final fits can take additional time after search.
                See the [ensemble guide](/docs/Use-Cases/Task-Oriented-AutoML#ensemble).
            eval_method: A string of resampling strategy, one of
                ['auto', 'cv', 'holdout'].
            split_ratio: A float of the valiation data percentage for holdout.
            n_splits: An integer of the number of folds for cross - validation.
            log_type: Specifies which logs to save. One of ['better', 'all']. Default is 'better'.
                - 'better': Logs configs and models (if `model_history` is True) only when the loss improves,
                  to `log_file_name` and MLflow, respectively.
                - 'all': Logs all configs and models (if `model_history` is True), regardless of performance.
                Note: Configs are always logged to MLflow if MLflow logging is enabled.
            model_history: A boolean of whether to keep the best
                model per estimator. Defaults to False outside Fabric and True in Fabric.
                An explicit value overrides the runtime default. Make sure memory is large enough if True.
            log_training_metric: A boolean of whether to log the training
                metric for each model.
            mem_thres: A float of the memory size constraint in bytes.
            pred_time_limit: A float of the prediction latency constraint in seconds.
                It refers to the average prediction time per row in validation data.
            train_time_limit: None or a float of the training time constraint in seconds for each trial.
                Only valid for sequential search.
            verbose: int, default=3 | Controls the verbosity, higher means more
                messages.
                verbose=0: logger level = CRITICAL
                verbose=1: logger level = ERROR
                verbose=2: logger level = WARNING
                verbose=3: logger level = INFO
                verbose=4: logger level = DEBUG
                verbose>5: logger level = NOTSET
            retrain_full: bool or str, default=True | whether to retrain the
                selected model on the full training data when using holdout.
                True - retrain only after search finishes; False - no retraining;
                'budget' - do best effort to retrain without violating the time
                budget.
            split_type: str or splitter object, default="auto" | the data split type.
                * A valid splitter object is an instance of a derived class of scikit-learn
                [KFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.KFold.html#sklearn.model_selection.KFold)
                and have ``split`` and ``get_n_splits`` methods with the same signatures.
                Set eval_method to "cv" to use the splitter object.
                * Valid str options depend on different tasks.
                For classification tasks, valid choices are
                    ["auto", 'stratified', 'uniform', 'time', 'group']. "auto" -> stratified.
                For regression tasks, valid choices are ["auto", 'uniform', 'time', 'group'].
                    "auto" -> uniform.
                For time series forecast tasks, must be "auto" or 'time'.
                For ranking task, must be "auto" or 'group'.
            hpo_method: str, default="auto" | The hyperparameter
                optimization method. By default, CFO is used for sequential
                search and BlendSearch is used for parallel search.
                No need to set when using flaml's default search space or using
                a simple customized search space. When set to 'bs', BlendSearch
                is used. BlendSearch can be tried when the search space is
                complex, for example, containing multiple disjoint, discontinuous
                subspaces. When set to 'random', random search is used.
                For one Spark learner with only fixed values or finite grids,
                all methods try distinct eligible starts before the remaining grid
                combinations and stop at exhaustion or the trial budget.
            starting_points: A dictionary or a str to specify the starting hyperparameter
                config for the estimators | default="static".
                If str:
                    - if "data", use data-dependent defaults;
                    - if "data:path" use data-dependent defaults which are stored at path;
                    - if "static", use data-independent defaults.
                If dict, keys are the name of the estimators, and values are the starting
                hyperparameter configurations for the corresponding estimators.
                The value can be a single hyperparameter configuration dict or a list
                of hyperparameter configuration dicts.
                In the following code example, we get starting_points from the
                `automl` object and use them in the `new_automl` object.
                e.g.,

        ```python
        from flaml import AutoML
        automl = AutoML()
        X_train, y_train = load_iris(return_X_y=True)
        automl.fit(X_train, y_train)
        starting_points = automl.best_config_per_estimator

        new_automl = AutoML()
        new_automl.fit(X_train, y_train, starting_points=starting_points)
        ```

            seed: int or None, default=None | The random seed for hpo.
            n_concurrent_trials: [In preview] int, default=1 | The number of
                concurrent trials. When n_concurrent_trials > 1, flaml performs
                [parallel tuning](/docs/Use-Cases/Task-Oriented-AutoML#parallel-tuning)
                and installation of ray or spark is required: `pip install flaml[ray]`
                or `pip install flaml[spark]`. Please check
                [here](https://spark.apache.org/docs/latest/api/python/getting_started/install.html)
                for more details about installing Spark.
            keep_search_state: boolean, default=False | Whether to keep data needed
                for model search after fit(). By default the state is deleted for
                space saving.
            preserve_checkpoint: boolean, default=True | Whether to preserve the saved checkpoint
                on disk when deleting automl. By default the checkpoint is preserved.
            early_stop: boolean, default=False | Whether to stop early if the
                search is considered to converge.
            force_cancel: boolean, default=False | Whether to forcibly cancel Spark jobs if the
                search time exceeded the time budget.
            mlflow_exp_name: str, default=None | The name of the mlflow experiment. This should be specified if
                enable mlflow autologging on Spark. Otherwise it will log all the results into the experiment of the
                same name as the basename of main entry file.
            featurization: str, default="off" | Apply tunable feature engineering to the input data.
                Set "auto" to let FLAML automatically tune the feature engineering pipeline, `null` is in the option lists.
                Set "force" to require a feature engineering method for each stage; `null` is not an option.
                Set "off" to disable featurization. An explicit value overrides FLAML_FEATURIZATION.
                Will support a custom config dict in the future.
            append_log: boolean, default=False | Whether to append records to an existing
                log file with continuing record IDs. False overwrites the file.
                Appending logs does not resume the previous search. Independent fits
                writing concurrently to the same file can mix or corrupt records,
                produce duplicate IDs, or overwrite each other's logs. Use a distinct
                log_file_name for each concurrent fit; it can be passed separately to
                each fit() call, including repeated calls on one AutoML instance.
            auto_augment: boolean, default=True | Whether to automatically
                augment rare classes.
            resampler: object, default=None | An imbalanced-learn-compatible resampler
                to apply to training partitions. It must be cloneable via
                `sklearn.base.clone` and expose `fit_resample(X, y) -> (X, y)`.
            min_sample_size: int, default=MIN_SAMPLE_TRAIN | the minimal sample
                size when sample=True.
            use_ray: boolean or dict.
                If boolean: default=False | Whether to use ray to run the training
                in separate processes. This can be used to prevent OOM for large
                datasets, but will incur more overhead in time.
                If dict: the dict contains the keywords arguments to be passed to
                [ray.tune.run](https://docs.ray.io/en/latest/tune/api_docs/execution.html).
            use_spark: boolean, default=False | Whether to use spark to run the training
                in parallel spark jobs. This can be used to accelerate training on large models
                and large datasets, but will incur more overhead in time and thus slow down
                training in some cases. GPU training is not supported yet when use_spark is True.
                For Spark clusters, by default, we will launch one trial per executor. However,
                sometimes we want to launch more trials than the number of executors (e.g., local mode).
                In this case, we can set the environment variable `FLAML_MAX_CONCURRENT` to override
                the detected `num_executors`. The final number of concurrent trials will be the minimum
                of `n_concurrent_trials` and `num_executors`.
            free_mem_ratio: float between 0 and 1, default=0. The free memory ratio to keep during training.
            metric_constraints: list, default=[] | The list of metric constraints.
                Each element in this list is a 3-tuple, which shall be expressed
                in the following format: the first element of the 3-tuple is the name of the
                metric, the second element is the inequality sign chosen from ">=" and "<=",
                and the third element is the constraint value. E.g., `('val_loss', '<=', 0.1)`.
                With "skip" as a fourth element, e.g., `('gpu_memory', '<=', 8, 'skip')`, the constraint
                isn't checked for a trial that has no value or NaN for the metric. Otherwise, such a
                trial doesn't satisfy the constraint.
                Note that the metrics in metric_constraints need to be reported via
                the metrics_to_log dictionary returned by a customized metric function.
                The customized metric function shall be provided via the `metric` key word
                argument of the fit() function or the automl constructor.
                Find an example in the 4th constraint type in this [doc](/docs/Use-Cases/Task-Oriented-AutoML#constraint).
                If `pred_time_limit` is provided as one of keyword arguments to fit() function or
                the automl constructor, flaml will automatically (and under the hood)
                add it as an additional element in the metric_constraints. Essentially 'pred_time_limit'
                specifies a constraint about the prediction latency constraint in seconds.
            custom_hp: dict, default=None | The custom search space specified by user.
                It is a nested dict with keys being the estimator names, and values being dicts
                per estimator search space. In the per estimator search space dict,
                the keys are the hyperparameter names, and values are dicts of info ("domain",
                "init_value", and "low_cost_init_value") about the search space associated with
                the hyperparameter (i.e., per hyperparameter search space dict). When custom_hp
                is provided, the built-in search space which is also a nested dict of per estimator
                search space dict, will be updated with custom_hp. Note that during this nested dict update,
                the per hyperparameter search space dicts will be replaced (instead of updated) by the ones
                provided in custom_hp. Note that the value for "domain" can either be a constant
                or a sample.Domain object.
                e.g.,

        ```python
        custom_hp = {
             "transformer_ms": {
                 "model_path": {
                     "domain": "albert-base-v2",
                 },
                 "learning_rate": {
                     "domain": tune.choice([1e-4, 1e-5]),
                 }
             }
         }
        ```
            skip_transform: boolean, default=False | Whether to pre-process data prior to modeling.
            allow_label_overlap: boolean, default=True | For classification tasks with holdout evaluation,
                whether to allow label overlap between train and validation sets. When True (default),
                uses a fast strategy that adds the first instance of missing labels to the set that is
                missing them, which may create some overlap. When False, uses a precise but slower
                strategy that intelligently re-splits instances to avoid overlap when possible.
                Only affects classification tasks with holdout evaluation method.
            fit_kwargs_by_estimator: dict, default=None | The user specified keywords arguments, grouped by estimator name.
                e.g.,

        ```python
        fit_kwargs_by_estimator = {
            "transformer": {
                "output_dir": "test/data/output/",
                "fp16": False,
            }
        }
        ```
            mlflow_logging: boolean, default=True | Enable the optional MLflow integration.
                Outside Fabric, logging additionally requires an active run or autologging.
                False disables the integration, including Fabric history collection.
            entrypoint: str, default="code-first" | Invocation origin, either "code-first" or "low-code".

        """
        global is_log_telemetry
        if is_log_telemetry and is_fabric_runtime():
            log_telemetry(activity_name="flaml-automl")
            is_log_telemetry = False
        if ERROR:
            raise ERROR
        self._track_iter = 0
        self._state = AutoMLState()
        self._state.learner_classes = {}
        self._settings = settings
        self._split_overrides = settings.keys() & {"split_ratio", "n_splits", "auto_augment", "allow_label_overlap"}
        self._automl_user_configurations = settings.copy()
        if "fit_kwargs_by_estimator" in self._automl_user_configurations:
            self._automl_user_configurations["fit_kwargs_by_estimator"] = {
                name: sorted(values) if isinstance(values, dict) else []
                for name, values in (settings["fit_kwargs_by_estimator"] or {}).items()
            }
        self._settings.pop("automl_user_configurations", None)
        self._setting_keys = _AUTOML_SETTING_KEYS
        entrypoint = self._settings.setdefault("entrypoint", "code-first")
        if not isinstance(entrypoint, str) or entrypoint not in {"code-first", "low-code"}:
            raise ValueError("entrypoint must be 'code-first' or 'low-code'.")
        kusto_logger.info(f"AutoML entrypoint: {entrypoint}, AutoML initialized: entrypoint={entrypoint}")
        # no budget by default
        settings["time_budget"] = settings.get("time_budget", -1)
        settings["task"] = settings.get("task", "classification")
        settings["n_jobs"] = settings.get("n_jobs", -1)
        settings["eval_method"] = settings.get("eval_method", "auto")
        settings["split_ratio"] = settings.get("split_ratio", SPLIT_RATIO)
        settings["n_splits"] = settings.get("n_splits", N_SPLITS)
        settings["auto_augment"] = settings.get("auto_augment", True)
        settings["allow_label_overlap"] = settings.get("allow_label_overlap", True)
        settings["metric"] = settings.get("metric", "auto")
        # Validate that custom metric is callable if not a string
        self._validate_metric_parameter(settings["metric"], allow_auto=True)
        settings["estimator_list"] = settings.get("estimator_list", "auto")
        settings["log_file_name"] = settings.get("log_file_name", "")
        settings["max_iter"] = settings.get("max_iter")  # no budget by default
        settings["sample"] = settings.get("sample", True)
        settings["ensemble"] = settings.get("ensemble", False)
        settings["log_type"] = settings.get("log_type", "better")
        settings["model_history"] = settings.get("model_history", is_fabric_runtime())
        settings["log_training_metric"] = settings.get("log_training_metric", False)
        settings["mem_thres"] = settings.get("mem_thres", MEM_THRES)
        settings["pred_time_limit"] = settings.get("pred_time_limit", np.inf)
        settings["train_time_limit"] = settings.get("train_time_limit", None)
        settings["verbose"] = settings.get("verbose", 3)
        settings["retrain_full"] = settings.get("retrain_full", True)
        settings["split_type"] = settings.get("split_type", "auto")
        settings["hpo_method"] = settings.get("hpo_method", "auto")
        settings["learner_selector"] = settings.get("learner_selector", "sample")
        settings["starting_points"] = settings.get("starting_points", "static")
        settings["n_concurrent_trials"] = settings.get("n_concurrent_trials", 1)
        settings["keep_search_state"] = settings.get("keep_search_state", False)
        settings["preserve_checkpoint"] = settings.get("preserve_checkpoint", True)
        settings["early_stop"] = settings.get("early_stop", False)
        settings["force_cancel"] = settings.get("force_cancel", False)
        settings["mlflow_exp_name"] = settings.get("mlflow_exp_name", None)
        settings["featurization"] = settings.get("featurization", os.environ.get("FLAML_FEATURIZATION", "off"))
        settings["append_log"] = settings.get("append_log", False)
        settings["min_sample_size"] = settings.get("min_sample_size", MIN_SAMPLE_TRAIN)
        settings["use_ray"] = settings.get("use_ray", False)
        settings["use_spark"] = settings.get("use_spark", False)
        if settings["use_ray"] is not False and settings["use_spark"] is not False:
            raise ValueError("use_ray and use_spark cannot be both True.")
        settings["free_mem_ratio"] = settings.get("free_mem_ratio", 0)
        settings["metric_constraints"] = settings.get("metric_constraints", [])
        settings["cv_score_agg_func"] = settings.get("cv_score_agg_func", None)
        settings["fit_kwargs_by_estimator"] = settings.get("fit_kwargs_by_estimator", {})
        settings["custom_hp"] = settings.get("custom_hp", {})
        settings["skip_transform"] = settings.get("skip_transform", False)
        settings["mlflow_logging"] = settings.get("mlflow_logging", True)
        settings["resampler"] = settings.get("resampler")

        self._estimator_type = "classifier" if settings["task"] in CLASSIFICATION else "regressor"
        self.best_run_id = None

    def __getstate__(self):
        """Customize pickling to avoid serializing runtime-only objects.

        MLflow's sklearn flavor serializes estimators via (cloud)pickle. During
        AutoML fitting we may attach an internal mlflow integration instance
        which holds `concurrent.futures.Future` objects and executors containing
        thread locks, which are not picklable.
        """

        state = self.__dict__.copy()
        # Keep mlflow_integration for post-load visualization (e.g., infos), but
        # strip non-picklable runtime-only members (thread futures, clients).
        mlflow_integration = state.get("mlflow_integration", None)
        if mlflow_integration is not None:
            import copy

            mi = copy.copy(mlflow_integration)
            # These are runtime-only and often contain locks / threads.
            if hasattr(mi, "futures"):
                mi.futures = {}
            if hasattr(mi, "futures_log_model"):
                mi.futures_log_model = {}
            if hasattr(mi, "train_func"):
                mi.train_func = None
            if hasattr(mi, "mlflow_client"):
                mi.mlflow_client = None
            state["mlflow_integration"] = mi
        # MLflow signature objects may hold references to Spark/pandas-on-Spark
        # inputs and can indirectly capture SparkContext, which is not picklable.
        state.pop("estimator_signature", None)
        state.pop("pipeline_signature", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._settings = getattr(self, "_settings", {})
        self._setting_keys = _AUTOML_SETTING_KEYS
        self._settings.setdefault("featurization", "off")
        self._settings.setdefault("fit_kwargs_by_estimator", {})
        self._settings.setdefault("custom_hp", {})
        self._settings.setdefault("allow_label_overlap", True)
        # Ensure mlflow_integration runtime members exist post-unpickle.
        mi = getattr(self, "mlflow_integration", None)
        if mi is not None:
            if not hasattr(mi, "futures") or mi.futures is None:
                mi.futures = {}
            if not hasattr(mi, "futures_log_model") or mi.futures_log_model is None:
                mi.futures_log_model = {}
            if not hasattr(mi, "train_func"):
                mi.train_func = None
            if not getattr(mi, "only_history", False) and (
                not hasattr(mi, "mlflow_client") or mi.mlflow_client is None
            ):
                try:
                    import mlflow as _mlflow

                    mi.mlflow_client = _mlflow.tracking.MlflowClient()
                except Exception:
                    mi.mlflow_client = None

    @staticmethod
    def _validate_metric_parameter(metric, allow_auto=True):
        """Validate that the metric parameter is either a string or a callable function.

        Args:
            metric: The metric parameter to validate.
            allow_auto: Whether to allow "auto" as a valid string value.

        Raises:
            ValueError: If metric is not a string or callable function.
        """
        if allow_auto and metric == "auto":
            return
        if not isinstance(metric, str) and not callable(metric):
            raise ValueError(
                f"The 'metric' parameter must be either a string or a callable function, "
                f"but got {type(metric).__name__}. "
                f"If you defined a custom_metric function, make sure to pass the function itself "
                f"(e.g., metric=custom_metric) and not the result of calling it "
                f"(e.g., metric=custom_metric(...))."
            )

    @staticmethod
    def _validate_resampler(resampler, groups, ensemble, fit_kwargs, fit_kwargs_by_estimator, *, task=None):
        return _validate_resampler(resampler, groups, ensemble, fit_kwargs, fit_kwargs_by_estimator, task=task)

    def get_params(self, deep: bool = False) -> dict:
        return self._settings.copy()

    @property
    def config_history(self) -> dict:
        """A dictionary of iter->(estimator, config, time),
        storing the best estimator, config, and the time when the best
        model is updated each time.
        """
        return self._config_history

    @property
    def model(self):
        """An object with `predict()` and `predict_proba()` method (for
        classification), storing the best trained model.
        """
        return self.__dict__.get("_trained_estimator")

    def best_model_for_estimator(self, estimator_name: str):
        """Return the best model found for a particular estimator.

        Args:
            estimator_name: a str of the estimator's name.

        Returns:
            An object storing the best model for estimator_name.
            If `model_history` was set to False during fit(), then the returned model
            is untrained unless estimator_name is the best estimator.
            If `model_history` was set to True, then the returned model is trained.
        """
        state = self._search_states.get(estimator_name)
        if state and estimator_name == self._best_estimator:
            return self.model
        return state and getattr(state, "trained_estimator", None)

    @property
    def best_estimator(self):
        """A string indicating the best estimator found."""
        return self._best_estimator

    @property
    def best_iteration(self):
        """An integer of the iteration number where the best
        config is found."""
        return self._best_iteration

    @property
    def best_config(self):
        """A dictionary of the best configuration.

        The returned config dictionary can be used to:
        1. Pass as `starting_points` to a new AutoML run.
        2. Initialize the corresponding FLAML estimator directly.
        3. Initialize the original model (e.g., LightGBM, XGBoost) after converting
           FLAML-specific parameters.

        Note:
            The config contains FLAML's search space parameters, which may differ from
            the original model's parameters. For example, FLAML uses `log_max_bin` for
            LightGBM instead of `max_bin`. Use the FLAML estimator's `config2params()`
            method to convert to the original model's parameters.

        Example:

        ```python
        from flaml import AutoML
        from flaml.automl.model import LGBMEstimator
        from lightgbm import LGBMClassifier
        from sklearn.datasets import load_iris

        X, y = load_iris(return_X_y=True)

        # Train with AutoML
        automl = AutoML()
        automl.fit(X, y, task="classification", time_budget=10)

        # Get the best config
        best_config = automl.best_config
        print("Best config:", best_config)
        # Example output: {'n_estimators': 4, 'num_leaves': 4, 'min_child_samples': 20,
        #                  'learning_rate': 0.1, 'log_max_bin': 8, ...}

        # Option 1: Use FLAML estimator directly (handles parameter conversion internally)
        flaml_estimator = LGBMEstimator(task="classification", **best_config)
        flaml_estimator.fit(X, y)

        # Option 2: Convert to original model parameters using config2params()
        # This converts FLAML-specific params (e.g., log_max_bin -> max_bin)
        original_params = flaml_estimator.params  # or use flaml_estimator.config2params(best_config)
        print("Original model params:", original_params)
        # Example output: {'n_estimators': 4, 'num_leaves': 4, 'min_child_samples': 20,
        #                  'learning_rate': 0.1, 'max_bin': 255, ...}  # log_max_bin converted to max_bin

        # Now use with original LightGBM
        lgbm_model = LGBMClassifier(**original_params)
        lgbm_model.fit(X, y)
        ```
        """
        state = self._search_states.get(self._best_estimator)
        config = state and getattr(state, "best_config", None)
        return config and AutoMLState.sanitize(config)

    @property
    def best_config_per_estimator(self):
        """A dictionary of all estimators' best configuration.

        Returns a dictionary where keys are estimator names (e.g., 'lgbm', 'xgboost')
        and values are the best hyperparameter configurations found for each estimator.
        The config may include `FLAML_sample_size` which indicates the sample size used
        during training.

        This is useful for:
        1. Passing as `starting_points` to a new AutoML run for warm-starting.
        2. Comparing the best configurations across different estimators.
        3. Initializing the original models after converting FLAML-specific parameters.

        Note:
            The configs contain FLAML's search space parameters, which may differ from
            the original models' parameters. Use each estimator's `config2params()` method
            to convert to the original model's parameters.

        Example:

        ```python
        from flaml import AutoML
        from flaml.automl.model import LGBMEstimator, XGBoostEstimator
        from lightgbm import LGBMClassifier
        from xgboost import XGBClassifier
        from sklearn.datasets import load_iris

        X, y = load_iris(return_X_y=True)

        # Train with AutoML
        automl = AutoML()
        automl.fit(X, y, task="classification", time_budget=30,
                   estimator_list=['lgbm', 'xgboost'])

        # Get best configs for all estimators
        configs = automl.best_config_per_estimator
        print(configs)
        # Example output: {'lgbm': {'n_estimators': 4, 'num_leaves': 4, 'log_max_bin': 8, ...},
        #                  'xgboost': {'n_estimators': 4, 'max_leaves': 4, ...}}

        # Use as starting points for a new AutoML run (warm start)
        new_automl = AutoML()
        new_automl.fit(X, y, task="classification", time_budget=30,
                       starting_points=configs)

        # Or convert to original model parameters for direct use
        if configs.get('lgbm'):
            lgbm_config = configs['lgbm'].copy()
            lgbm_config.pop('FLAML_sample_size', None)  # Remove FLAML internal param
            flaml_lgbm = LGBMEstimator(task="classification", **lgbm_config)
            original_lgbm_params = flaml_lgbm.params  # Converted params (log_max_bin -> max_bin), or use flaml_lgbm.config2params(lgbm_config)
            lgbm_model = LGBMClassifier(**original_lgbm_params)
            lgbm_model.fit(X, y)

        if configs.get('xgboost'):
            xgb_config = configs['xgboost'].copy()
            xgb_config.pop('FLAML_sample_size', None)  # Remove FLAML internal param
            flaml_xgb = XGBoostEstimator(task="classification", **xgb_config)
            original_xgb_params = flaml_xgb.params  # Converted params
            xgb_model = XGBClassifier(**original_xgb_params)
            xgb_model.fit(X, y)
        ```
        """
        result = {}
        for e, e_search_state in self._search_states.items():
            if e_search_state.best_config:
                config = e_search_state.best_config.get("ml", e_search_state.best_config).copy()
                # Remove internal keys that are not needed for starting_points, but keep FLAML_sample_size
                config.pop("learner", None)
                config.pop("_choice_", None)
                result[e] = config
            else:
                result[e] = None
        return result

    @property
    def best_loss_per_estimator(self):
        """A dictionary of all estimators' best loss."""
        return {e: e_search_state.best_loss for e, e_search_state in self._search_states.items()}

    @property
    def best_loss(self):
        """A float of the best loss found."""
        return self._state.best_loss

    @property
    def best_result(self):
        """Result dictionary for model trained with the best config."""
        state = self._search_states.get(self._best_estimator)
        return state and getattr(state, "best_result", None)

    @property
    def metrics_for_best_config(self):
        """Returns a float of the best loss, and a dictionary of the auxiliary metrics to log
        associated with the best config. These two objects correspond to the returned
        objects by the customized metric function for the config with the best loss."""
        state = self._search_states.get(self._best_estimator)
        return self._state.best_loss, state and getattr(state, "best_result", {}).get("metric_for_logging")

    @property
    def best_config_train_time(self):
        """A float of the seconds taken by training the best config."""
        return getattr(self._search_states[self._best_estimator], "best_config_train_time", None)

    def save_best_config(self, filename):
        best = {
            "class": self.best_estimator,
            "hyperparameters": self.best_config,
        }
        encoded = _encode_record(best)
        os.makedirs(os.path.dirname(filename) or ".", exist_ok=True)
        with open(filename, "w") as f:
            f.write(encoded)

    @property
    def supported_metrics(self):
        """
        Returns a tuple of supported metrics for the task.

            Returns:
                    metrics (Tuple): sklearn metrics from sklearn package;
                                    huggingface metrics from datasets package;
                                    spark metrics from pyspark package

        """

        return sklearn_metric_name_set, huggingface_metric_to_mode.keys(), spark_metric_name_dict

    @property
    def feature_transformer(self):
        """Returns AutoML Transformer"""
        data_precessor = getattr(self, "_transformer", None)
        if data_precessor is False:
            data_precessor = None
        estimator = getattr(self, "_trained_estimator", None)
        autofe = estimator and getattr(estimator, "autofe", None)
        if autofe is not None or getattr(estimator, "_flaml_preprocessor", None) is not None:
            return make_automl_feature_transformer(self, estimator)
        return data_precessor

    @property
    def label_transformer(self):
        """Returns AutoML label transformer"""
        preprocessor = getattr(self.model, "_flaml_preprocessor", None)
        if preprocessor is not None and getattr(preprocessor, "task_", None) is not None:
            if preprocessor.task_.is_ts_forecast():
                return getattr(preprocessor.transformer_, "label_transformer", None)
        return getattr(self, "_label_transformer", None)

    @property
    def classes_(self):
        """Class labels from the label transformer or estimator.

        For local tabular classification, includes the full training class set,
        including for sparse or untransformed inputs.
        """
        attr = self.label_transformer
        if attr:
            return attr.classes_
        classes = getattr(self, "_classes", None)
        if classes is not None:
            return classes
        attr = getattr(self, "_trained_estimator", None)
        if attr:
            return attr.classes_
        return None

    @property
    def n_features_in_(self):
        return self._trained_estimator.n_features_in_

    @property
    def feature_names_in_(self):
        attr = getattr(self, "_trained_estimator", None)
        attr = attr and getattr(attr, "feature_names_in_", None)
        if attr is not None:
            return attr
        autofe = getattr(getattr(self, "_trained_estimator", None), "autofe", None)
        if autofe is not None:
            return autofe.get_feature_names_out()
        return getattr(self, "_feature_names_in_", None)

    @property
    def feature_importances_(self):
        attr = getattr(self, "_trained_estimator", None)
        attr = attr and getattr(attr, "feature_importances_", None)
        return attr

    @property
    def time_to_find_best_model(self) -> float:
        """Time taken to find best model in seconds."""
        return self.__dict__.get("_time_taken_best_iter")

    def score(
        self,
        X: DataFrame | psDataFrame,
        y: Series | psSeries,
        **kwargs,
    ):
        estimator = getattr(self, "_trained_estimator", None)
        if estimator is None:
            logger.warning("No estimator is trained. Please run fit with enough budget.")
            return None
        X = self.preprocess(X)
        autofe = getattr(estimator, "autofe", None)
        if autofe is not None:
            X = autofe.transform(X, getattr(estimator, "time_col", None))

        if self.label_transformer:
            y = self.label_transformer.transform(y)
        return estimator.score(X, y, **kwargs)

    def predict(
        self,
        X: np.ndarray | DataFrame | list[str] | list[list[str]] | psDataFrame,
        **pred_kwargs,
    ):
        """Predict label from features.

        Args:
            X: A numpy array or pandas dataframe or pyspark.pandas dataframe
            of featurized instances, shape n * m,
                or for time series forcast tasks:
                    a pandas dataframe with the first column containing
                    timestamp values (datetime type) or an integer n for
                    the predict steps (only valid when the estimator is
                    arima or sarimax). Other columns in the dataframe
                    are assumed to be exogenous variables (categorical
                    or numeric).
            **pred_kwargs: Other key word arguments to pass to predict() function of
                the searched learners, such as per_device_eval_batch_size.

        ```python
        multivariate_X_test = DataFrame({
            'timeStamp': pd.date_range(start='1/1/2022', end='1/07/2022'),
            'categorical_col': ['yes', 'yes', 'no', 'no', 'yes', 'no', 'yes'],
            'continuous_col': [105, 107, 120, 118, 110, 112, 115]
        })
        model.predict(multivariate_X_test)
        ```

        Returns:
            A array-like of shape n * 1: each element is a predicted
            label for an instance. For token classification, a list of
            predicted token labels for each input sequence.
        """
        estimator = getattr(self, "_trained_estimator", None)
        if estimator is None:
            logger.warning("No estimator is trained. Please run fit with enough budget.")
            return None
        original_X = X
        X = self.preprocess(X)
        autofe = getattr(estimator, "autofe", None)
        if autofe is not None:
            time_col = getattr(estimator, "time_col", None)
            X = autofe.transform(X, time_col)
        y_pred = _restrict_to_sole_class(estimator.predict(X, **pred_kwargs), estimator, pred_kwargs)
        restore_index = getattr(type(estimator), "_restore_prediction_index", None)
        if callable(restore_index):
            y_pred = restore_index(estimator, original_X, y_pred)

        # Token-classification predictions already contain decoded labels for each sequence.
        if self._state.task.is_token_classification():
            return y_pred

        if isinstance(y_pred, np.ndarray) and y_pred.ndim > 1 and isinstance(y_pred, np.ndarray):
            y_pred = y_pred.flatten()
        if self.label_transformer:
            return self.label_transformer.inverse_transform(Series(y_pred.astype(int)))
        else:
            return y_pred

    def predict_proba(self, X, **pred_kwargs):
        """Predict the probability of each class from features, only works for
        classification problems.

        Args:
            X: A numpy array of featurized instances, shape n * m.
            **pred_kwargs: Other key word arguments to pass to predict_proba() function of
                the searched learners, such as per_device_eval_batch_size.

        Returns:
            For local tabular classification, a numpy array of shape n * c,
            where c is the number of classes. Each element at
            (i, j) is the probability for instance i to be in class `classes_[j]`.
            For tabular classification, classes absent from a retained sampled model
            receive zero probability, including with sparse inputs or disabled
            preprocessing. A single-class LightGBM, XGBoost, or HistGB sample is
            normalized over its observed class; non-finite backend rows remain
            non-finite. These aligned probabilities can therefore differ from the
            raw output of `automl.model.predict_proba(automl.preprocess(X))`.
            Raw scores from a callable LightGBM objective, requested raw scores,
            leaf indices and feature contributions are returned unchanged.
            Spark outputs are returned unchanged in their backend format.
        """
        estimator = getattr(self, "_trained_estimator", None)
        if estimator is None:
            logger.warning("No estimator is trained. Please run fit with enough budget.")
            return None
        X = self.preprocess(X)
        autofe = getattr(estimator, "autofe", None)
        if autofe is not None:
            time_col = getattr(estimator, "time_col", None)
            X = autofe.transform(X, time_col)
        proba = self._trained_estimator.predict_proba(X, **pred_kwargs)
        if isinstance(proba, (psDataFrame, psSeries)):
            return proba
        # A failed task change can leave the previous classifier installed.
        # Keep its retained native class axis aligned until the model is replaced.
        if (
            self._state.task.name in ("classification", "binary", "multiclass")
            or getattr(self, "_classes", None) is not None
        ) and _is_probability_output(estimator, pred_kwargs):
            # Match the estimator's encoded or native labels to the full class set.
            # Raw scores, leaf indices and feature contributions are not probabilities.
            labels = np.arange(len(self.classes_)) if self._label_transformer else self.classes_
            proba = _align_class_probabilities(proba, estimator, labels)
        return proba

    def preprocess(
        self,
        X: np.ndarray | DataFrame | list[str] | list[list[str]] | psDataFrame,
    ):
        """Preprocess data using task-level preprocessing.

        This method applies task-level preprocessing transformations to the input data,
        including handling of data types, sparse matrices, and feature transformations
        that were learned during the fit phase. This should be called before any
        estimator-level preprocessing.

        Args:
            X: A numpy array or pandas dataframe or pyspark.pandas dataframe
                of featurized instances, shape n * m,
                or for time series forecast tasks:
                    a pandas dataframe with the first column containing
                    timestamp values (datetime type) or an integer n for
                    the predict steps (only valid when the estimator is
                    arima or sarimax). Other columns in the dataframe
                    are assumed to be exogenous variables (categorical
                    or numeric).

        Returns:
            Preprocessed data in the same format as input (numpy array, DataFrame, etc.).

        Raises:
            AttributeError: If the model has not been fitted yet.

        Example:
            ```python
            automl = AutoML()
            automl.fit(X_train, y_train, task="classification")

            # Apply task-level preprocessing to new data
            X_test_preprocessed = automl.preprocess(X_test)

            # Required when calling a single ensemble component directly, since
            # `automl.model.estimators_[i]` was fitted on already-preprocessed
            # data and cannot consume raw input (see issue #1136):
            automl_ensemble = AutoML()
            automl_ensemble.fit(X_train, y_train, task="classification", ensemble=True)
            X_test_preprocessed = automl_ensemble.preprocess(X_test)
            component_pred = automl_ensemble.model.estimators_[0].predict(X_test_preprocessed)
            ```
        """
        if not hasattr(self, "_state") or self._state is None:
            raise AttributeError("AutoML instance has not been fitted yet. Please call fit() first.")
        if not hasattr(self, "_transformer"):
            raise AttributeError("Transformer not initialized. Please call fit() first.")

        preprocessor = getattr(self.model, "_flaml_preprocessor", None)
        if preprocessor is not None:
            return preprocessor.transform(X)
        if getattr(self._state.task, "_preprocess_for_autofe", False):
            raise AttributeError("AutoFE preprocessing requires a fitted model. Please complete fit() first.")
        return self._state.task.preprocess(X, self._transformer)

    def add_learner(self, learner_name, learner_class):
        """Add a customized learner.

        Args:
            learner_name: A string of the learner's name.
            learner_class: A subclass of flaml.automl.model.BaseEstimator.
        """
        self._state.learner_classes[learner_name] = learner_class
        self._task_learners = self._task_learners - {learner_name}

    # names of the learners whose class was chosen for the task, not added by the user
    _task_learners = frozenset()

    def _choose_learner_class(self, learner_name):
        """Choose the class of a learner for the current task, unless the user added one.

        The same name, such as "rf", is another class in a forecast task.
        """
        if learner_name not in self._state.learner_classes or learner_name in self._task_learners:
            self._state.learner_classes[learner_name] = self._state.task.estimator_class_from_str(learner_name)
            self._task_learners = self._task_learners | {learner_name}

    def get_estimator_from_log(self, log_file_name: str, record_id: int, task: str | Task):
        """Get the estimator from log file.

        Args:
            log_file_name: A string of the log file name.
            record_id: An integer of the record ID in the file,
                0 corresponds to the first trial.
            task: A string of the task type,
                'binary', 'multiclass', 'regression', 'ts_forecast', 'rank',
                or an instance of the Task class.

        Returns:
            An unfitted estimator for the given configuration, or a scikit-learn
            pipeline containing AutoFE when the record includes ``fe.*`` settings.
            Training logs do not store fitted task-level preprocessing.
        """

        with training_log_reader(log_file_name) as reader:
            record = reader.get_record(record_id)
            estimator = record.learner
            config = AutoMLState.sanitize(record.config)

        if isinstance(task, str):
            task = task_factory(task)

        estimator, _ = train_estimator(
            X_train=None,
            y_train=None,
            config_dic=config,
            task=task,
            estimator_name=estimator,
            estimator_class=(None if estimator in self._task_learners else self._state.learner_classes.get(estimator)),
            eval_metric="train_time",
        )
        return estimator

    @_keep_installed_preprocessing
    def retrain_from_log(
        self,
        log_file_name,
        X_train=None,
        y_train=None,
        dataframe=None,
        label=None,
        time_budget=np.inf,
        task: str | Task | None = None,
        eval_method=None,
        split_ratio=None,
        n_splits=None,
        split_type=None,
        groups=None,
        n_jobs=-1,
        # gpu_per_trial=0,
        train_best=True,
        train_full=False,
        record_id=-1,
        auto_augment=None,
        custom_hp=None,
        skip_transform=None,
        preserve_checkpoint=None,
        fit_kwargs_by_estimator=None,
        *,
        resampler=None,
        allow_label_overlap=None,
        **fit_kwargs,
    ):
        """Retrain from log file.

        This function is intended to retrain the logged configurations.
        NOTE: In some rare case, the last config is early stopped to meet time_budget and it's the best config.
        But the logged config's ITER_HP (e.g., n_estimators) is not reduced.

        Args:
            log_file_name: A string of the log file name.
            X_train: A numpy array or dataframe of training data in shape n*m.
                For time series forecast tasks, the first column of X_train must be the timestamp column (datetime type). Other columns in the dataframe are assumed to be exogenous variables (categorical or numeric).
            y_train: A numpy array or series of labels in shape n*1.
            dataframe: A dataframe of training data including label column.
                For time series forecast tasks, dataframe must be specified and should
                have at least two columns: timestamp and label, where the first
                column is the timestamp column (datetime type). Other columns
                in the dataframe are assumed to be exogenous variables
                (categorical or numeric).
            label: A str of the label column name, e.g., 'label';
                Note: If X_train and y_train are provided,
                dataframe and label are ignored;
                If not, dataframe and label must be provided.
            time_budget: A float number of the time budget in seconds.
            task: A string of the task type, e.g.,
                'classification', 'regression', 'ts_forecast', 'rank',
                'seq-classification', 'seq-regression', 'summarization',
                or an instance of Task class.
            eval_method: A string of resampling strategy, one of
                ['auto', 'cv', 'holdout'].
            split_ratio: A float of the validation data percentage for holdout.
            n_splits: An integer of the number of folds for cross-validation.
            split_type: str or splitter object, default="auto" | the data split type.
                * A valid splitter object is an instance of a derived class of scikit-learn
                [KFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.KFold.html#sklearn.model_selection.KFold)
                and have ``split`` and ``get_n_splits`` methods with the same signatures.
                Set eval_method to "cv" to use the splitter object.
                * Valid str options depend on different tasks.
                For classification tasks, valid choices are
                    ["auto", 'stratified', 'uniform', 'time', 'group']. "auto" -> stratified.
                For regression tasks, valid choices are ["auto", 'uniform', 'time', 'group'].
                    "auto" -> uniform.
                For time series forecast tasks, must be "auto" or 'time'.
                For ranking task, must be "auto" or 'group'.
            groups: None or array-like | Group labels (with matching length to
                y_train) or groups counts (with sum equal to length of y_train)
                for training data.
            n_jobs: An integer of the number of threads for training | default=-1.
                Use all available resources when n_jobs == -1.
            train_best: A boolean of whether to train the best config in the
                time budget, preferring trials that satisfied the original metric
                constraints when recorded, then lower validation loss. If false,
                train the last config in the budget.
            train_full: A boolean of whether to train on the full data. If true,
                eval_method and sample_size in the log file will be ignored.
            record_id: the ID of the training log record from which the model will
                be retrained. By default `record_id = -1` which means this will be
                ignored. `record_id = 0` corresponds to the first trial, and
                when `record_id >= 0`, `time_budget` will be ignored.
            auto_augment: Whether to augment rare classes. Defaults to the logged
                split setting when replaying a fixed Spark search.
            allow_label_overlap: Whether to allow overlap when recovering missing
                labels. An explicit value overrides the logged split setting.
            resampler: object, default=None | An imbalanced-learn-compatible resampler
                to apply before retraining. It must be cloneable via `sklearn.base.clone`
                and expose `fit_resample(X, y) -> (X, y)`.
            custom_hp: dict, default=None | The custom search space specified by user
                Each key is the estimator name, each value is a dict of the custom search space for that estimator. Notice the
                domain of the custom search space can either be a value or a sample.Domain object.

        ```python
        custom_hp = {
            "transformer_ms": {
                "model_path": {
                    "domain": "albert-base-v2",
                },
                "learning_rate": {
                    "domain": tune.choice([1e-4, 1e-5]),
                }
            }
        }
        ```
            fit_kwargs_by_estimator: dict, default=None | The user specified keywords arguments, grouped by estimator name.
                e.g.,

        ```python
        fit_kwargs_by_estimator = {
            "transformer": {
                "output_dir": "test/data/output/",
                "fp16": False,
            }
        }
        ```

            **fit_kwargs: Other key word arguments to pass to fit() function of
                the searched learners, such as sample_weight. Below are a few examples of
                estimator-specific parameters:
                    period: int | forecast horizon for all time series forecast tasks.
                        This is the number of time steps ahead to forecast (e.g., period=12 means
                        forecasting 12 steps into the future). This represents the forecast horizon
                        used during model training. Note: during prediction, the output length
                        equals the length of X_test. FLAML automatically handles feature
                        engineering for you - sklearn-based models (lgbm, rf, xgboost, etc.) will have
                        lagged features created automatically, while time series native models (prophet,
                        arima, sarimax) use their built-in forecasting capabilities. You do NOT need
                        to manually create lagged features of the target variable.
                    gpu_per_trial: float, default = 0 | A float of the number of gpus per trial.
                        If not set, XGBoost trains on CPU and TemporalFusionTransformer keeps
                        Lightning's default, which uses a GPU if there is one; 0 selects the CPU.
                        FLAML consumes it for its own estimators and never forwards it to the
                        underlying library. It enables GPU training in XGBoostEstimator and
                        XGBoostSklearnEstimator (including xgb_limitdepth) when a usable CUDA GPU is
                        available; otherwise, or if XGBoost cannot train on it, a warning is logged and
                        training runs on CPU. A `device` or `tree_method` you set yourself is kept (a
                        legacy `gpu_id` is used as the device). TransformersEstimator and
                        TemporalFusionTransformerEstimator read it directly (the latter rounds a
                        fractional request up to whole devices; 0 selects the CPU). Other FLAML
                        estimators ignore it. A custom learner that overrides `fit` receives it
                        unchanged and must pass it on to `BaseEstimator.fit` or configure the GPU
                        itself; overriding only `BaseEstimator.gpu_params` has no effect unless
                        `BaseEstimator.fit` runs. With Ray, a request that no GPU node can host is
                        dropped with a warning on this machine or a local cluster, and the trials run
                        on CPU. A cluster that is only connected to (possibly remote or autoscaling)
                        keeps the request, with a warning. The `ensemble` stage keeps the request.
                    group_ids: list of strings of column names identifying a time series, only
                        used by TemporalFusionTransformerEstimator, required for
                        'ts_forecast_panel' task. `group_ids` is a parameter for TimeSeriesDataSet object
                        from PyTorchForecasting.
                        For other parameters to describe your dataset, refer to
                        [TimeSeriesDataSet PyTorchForecasting](https://pytorch-forecasting.readthedocs.io/en/stable/api/pytorch_forecasting.data.timeseries.TimeSeriesDataSet.html).
                        To specify your variables, use `static_categoricals`, `static_reals`,
                        `time_varying_known_categoricals`, `time_varying_known_reals`,
                        `time_varying_unknown_categoricals`, `time_varying_unknown_reals`,
                        `variable_groups`. To provide more information on your data, use
                        `max_encoder_length`, `min_encoder_length`, `lags`.
                    log_dir: str, default = "lightning_logs" | Folder into which to log results
                        for tensorboard, only used by TemporalFusionTransformerEstimator.
                    max_epochs: int, default = 20 | Maximum number of epochs to run training,
                        only used by TemporalFusionTransformerEstimator.
                    batch_size: int, default = 64 | Batch size for training model, only
                        used by TemporalFusionTransformerEstimator and TCNEstimator.
        """
        best, training_duration = _select_training_log_record(log_file_name, record_id, time_budget, train_best)
        for name in ("estimator_signature", "pipeline_signature"):
            self.__dict__.pop(name, None)
        task = task or self._settings.get("task")
        if isinstance(task, str):
            task = task_factory(task)

        recorded = getattr(best, "training_info", {}) if not train_full and not task.is_ts_forecast() else {}

        def split_setting(name, override):
            if override is not None:
                return override
            if name in getattr(self, "_split_overrides", ()):
                return self._settings[name]
            return recorded.get(name, self._settings.get(name))

        eval_method = eval_method or self._settings.get("eval_method")
        if eval_method == "auto":
            eval_method = recorded.get("eval_method", eval_method)
        rebuild_holdout = split_ratio is not None or "split_ratio" in getattr(self, "_split_overrides", ())
        split_ratio = split_setting("split_ratio", split_ratio)
        n_splits = split_setting("n_splits", n_splits)
        split_type = split_type or self._settings.get("split_type")
        if split_type == "auto":
            split_type = recorded.get("split_type", split_type)
        auto_augment = split_setting("auto_augment", auto_augment)
        resampler = self._settings.get("resampler") if resampler is None else resampler
        if resampler is not None:
            auto_augment = False
        self._state.task = task
        self._estimator_type = "classifier" if task.is_classification() else "regressor"

        # None must not replace a sample_weight given per estimator when the two are merged below
        if fit_kwargs.get("sample_weight") is None:
            fit_kwargs.pop("sample_weight", None)
        self._state.fit_kwargs = fit_kwargs
        self._state.custom_hp = custom_hp or self._settings.get("custom_hp")
        self._skip_transform = self._settings.get("skip_transform") if skip_transform is None else skip_transform
        self._state.fit_kwargs_by_estimator = fit_kwargs_by_estimator or self._settings.get("fit_kwargs_by_estimator")
        fit_kwargs, self._state.fit_kwargs_by_estimator = self._validate_resampler(
            resampler, groups, False, fit_kwargs, self._state.fit_kwargs_by_estimator, task=task
        )
        self._state.fit_kwargs = fit_kwargs
        # a copy: the merged settings stored below must not leak into the caller's dictionary or a later call
        self._state.fit_kwargs_by_estimator = dict(self._state.fit_kwargs_by_estimator)
        task._resampler = resampler
        self.preserve_checkpoint = (
            self._settings.get("preserve_checkpoint") if preserve_checkpoint is None else preserve_checkpoint
        )
        logger.info(f"log file name {log_file_name}")

        if best is None:
            logger.warning(f"No estimator found within time_budget={time_budget}")
            from .model import BaseEstimator as Estimator

            self._trained_estimator = Estimator()
            self._classes = None
            return training_duration
        best_estimator = best.learner
        best_config = best.config
        self._featurization = (
            "auto" if any(name.startswith("fe.") for name in AutoMLState.sanitize(best_config)) else "off"
        )
        self._choose_learner_class(best_estimator)
        self._state._requested_estimators = [best_estimator]
        task.validate_data(self, self._state, X_train, y_train, dataframe, label, groups=groups)
        sample_size = len(self._y_train_all) if train_full else best.sample_size

        this_estimator_kwargs = self._state.fit_kwargs_by_estimator.get(best_estimator)
        if this_estimator_kwargs:
            this_estimator_kwargs = (
                this_estimator_kwargs.copy()
            )  # make another shallow copy of the value (a dict obj), so user's fit_kwargs_by_estimator won't be updated
            this_estimator_kwargs.update(self._state.fit_kwargs)
            _keep_own_gpu_request(this_estimator_kwargs, self._state.fit_kwargs_by_estimator[best_estimator])
            self._state.fit_kwargs_by_estimator[best_estimator] = this_estimator_kwargs
        else:
            self._state.fit_kwargs_by_estimator[best_estimator] = self._state.fit_kwargs

        logger.info(f"estimator = {best_estimator}, config = {best_config}, #training instances = {sample_size}")
        # Partially copied from fit() function
        # Initilize some attributes required for retrain_from_log
        self._split_type = task.decide_split_type(
            split_type,
            self._y_train_all,
            self._state.fit_kwargs,
            self._state.groups,
        )
        self.modelcount = 0
        self._auto_augment = auto_augment
        self._allow_label_overlap = split_setting("allow_label_overlap", allow_label_overlap)
        training_info = getattr(best, "training_info", None)
        explicit_validation = (
            isinstance(self._state.X_val, TimeSeriesDataset)
            and self._state.X_val.test_data is not None
            and not self._state.X_val.test_data.empty
        )
        if task.is_ts_forecast() and (
            train_full or training_info is not None and eval_method in ("auto", training_info.get("eval_method"))
        ):
            dataset = self._state.X_train_all
            frame = dataset.train_data
            if (
                not train_full
                and task.is_ts_forecastpanel()
                and training_info.get("group_sorted", not explicit_validation)
            ):
                frame = frame.sort_values(self._state.fit_kwargs["group_ids"] + [dataset.time_col, dataset.time_idx])
            if not train_full:
                if "time_idx_cutoff" in training_info:
                    frame = frame.loc[frame[dataset.time_idx] <= training_info["time_idx_cutoff"]]
                else:
                    frame = frame.iloc[: training_info["training_size"]]
                if len(frame) != training_info["training_size"]:
                    raise ValueError("The supplied forecast data cannot reconstruct the recorded training boundary.")
                end_time = training_info.get("training_end_time")
                if end_time is not None and pd.Timestamp(frame[dataset.time_col].iloc[-1]).isoformat() != end_time:
                    raise ValueError("The supplied forecast data cannot reconstruct the recorded training boundary.")
            self._state.X_train = TimeSeriesDataset(
                frame.copy(), dataset.time_col, dataset.target_names, time_idx=dataset.time_idx
            )
            self._state.X_val = self._state.X_train
            self._state.data_size = frame.shape
            self._state.data_size_full = len(dataset.train_data)
            self._state.kf = None
            self._state.holdout_labels = None
            self._state.native_classes = None
        else:
            if task.is_ts_forecast() and eval_method == "auto" and not explicit_validation:
                eval_method = "holdout" if best.sample_size < len(self._y_train_all) else "cv"
            eval_method = self._decide_eval_method(eval_method, time_budget)
            if recorded.get("explicit_validation") and eval_method == "holdout" and not rebuild_holdout:
                self._prepare_data(eval_method, split_ratio, n_splits, replay_explicit_validation=True)
            else:
                self._prepare_data(eval_method, split_ratio, n_splits)
            if recorded and sample_size is not None and sample_size > self._state.data_size[0]:
                raise ValueError(
                    f"Logged sample size {sample_size} exceeds the rebuilt training partition "
                    f"({self._state.data_size[0]} rows). Use the recorded split or set train_full=True."
                )
        self._state.time_budget = -1
        self._state.free_mem_ratio = 0
        self._state.n_jobs = n_jobs
        import os

        self._state.resources_per_trial = (
            {
                "cpu": max(1, os.cpu_count() >> 1),
                "gpu": fit_kwargs.get("gpu_per_trial", 0),
            }
            if self._state.n_jobs < 0
            else {"cpu": self._state.n_jobs, "gpu": fit_kwargs.get("gpu_per_trial", 0)}
        )
        self._trained_estimator = self._state._train_with_config(
            best_estimator,
            best_config,
            sample_size=sample_size,
        )[0]
        self._classes = self._state.native_classes
        logger.info("retrain from log succeeded")
        return training_duration

    def _decide_eval_method(self, eval_method, time_budget):
        if not isinstance(self._split_type, str):
            assert eval_method in [
                "auto",
                "cv",
            ], "eval_method must be 'auto' or 'cv' for custom data splitter."
            assert self._state.X_val is None, "custom splitter and custom validation data can't be used together."
            return "cv"
        if self._state.X_val is not None and (
            not isinstance(self._state.X_val, TimeSeriesDataset) or len(self._state.X_val.test_data) > 0
        ):
            assert eval_method in [
                "auto",
                "holdout",
            ], "eval_method must be 'auto' or 'holdout' for custom validation data."
            return "holdout"
        if eval_method != "auto":
            assert eval_method in [
                "holdout",
                "cv",
            ], "eval_method must be 'holdout', 'cv' or 'auto'."
            return eval_method
        if self._state.task.is_ts_forecastpanel():
            return "holdout"
        nrow, dim = self._nrow, self._ndim
        if (
            time_budget < 0
            or nrow * dim / 0.9 < SMALL_LARGE_THRES * (time_budget / 3600)
            and nrow < CV_HOLDOUT_THRESHOLD
        ):
            # time allows or sampling can be used and cv is necessary
            return "cv"
        else:
            return "holdout"

    @property
    def search_space(self) -> dict:
        """Search space.

        Must be called after fit(...)
        (use max_iter=0 and retrain_final=False to prevent actual fitting).

        Returns:
            A dict of the search space.
        """
        estimator_list = self.estimator_list
        if len(estimator_list) == 1:
            estimator = estimator_list[0]
            space = self._search_states[estimator].search_space.copy()
            space["learner"] = estimator
            return space
        choices = []
        for estimator in estimator_list:
            space = self._search_states[estimator].search_space.copy()
            space["learner"] = estimator
            choices.append(space)
        return {"ml": tune.choice(choices)}

    @property
    def low_cost_partial_config(self) -> dict:
        """Low cost partial config.

        Returns:
            A dict.
            (a) if there is only one estimator in estimator_list, each key is a
            hyperparameter name.
            (b) otherwise, it is a nested dict with 'ml' as the key, and
            a list of the low_cost_partial_configs as the value, corresponding
            to each learner's low_cost_partial_config; the estimator index as
            an integer corresponding to the cheapest learner is appended to the
            list at the end.
        """
        if len(self.estimator_list) == 1:
            estimator = self.estimator_list[0]
            c = self._search_states[estimator].low_cost_partial_config
            return c
        else:
            configs = []
            for estimator in self.estimator_list:
                c = self._search_states[estimator].low_cost_partial_config
                configs.append(c)
            configs.append(
                np.argmin(
                    [
                        self._state.learner_classes.get(estimator).cost_relative2lgbm()
                        for estimator in self.estimator_list
                    ]
                )
            )
            config = {"ml": configs}
        return config

    @property
    def cat_hp_cost(self) -> dict:
        """Categorical hyperparameter cost

        Returns:
            A dict.
            (a) if there is only one estimator in estimator_list, each key is a
            hyperparameter name.
            (b) otherwise, it is a nested dict with 'ml' as the key, and
            a list of the cat_hp_cost's as the value, corresponding
            to each learner's cat_hp_cost; the cost relative to lgbm for each
            learner (as a list itself) is appended to the list at the end.
        """
        if len(self.estimator_list) == 1:
            estimator = self.estimator_list[0]
            c = self._search_states[estimator].cat_hp_cost
            return c
        else:
            configs = []
            for estimator in self.estimator_list:
                c = self._search_states[estimator].cat_hp_cost
                configs.append(c)
            configs.append(
                [self._state.learner_classes.get(estimator).cost_relative2lgbm() for estimator in self.estimator_list]
            )
            config = {"ml": configs}
        return config

    @property
    def points_to_evaluate(self) -> dict:
        """Initial points to evaluate.

        Returns:
            A list of dicts. Each dict is the initial point for each learner.
        """
        points = []
        for estimator in self.estimator_list:
            configs = self._search_states[estimator].init_config
            for config in configs:
                config["learner"] = estimator
                if len(self.estimator_list) > 1:
                    points.append({"ml": config})
                else:
                    points.append(config)
        return points

    @property
    def resource_attr(self) -> str | None:
        """Attribute of the resource dimension.

        Returns:
            A string for the sample size attribute
            (the resource attribute in AutoML) or None.
        """
        return "FLAML_sample_size" if self._sample else None

    @property
    def min_resource(self) -> float | None:
        """Attribute for pruning.

        Returns:
            A float for the minimal sample size or None.
        """
        return self._min_sample_size if self._sample else None

    @property
    def max_resource(self) -> float | None:
        """Attribute for pruning.

        Returns:
            A float for the maximal sample size or None.
        """
        return self._state.data_size[0] if self._sample else None

    def pickle(self, output_file_name):
        """Serialize the AutoML instance to a pickle file.

        Notes:
            When the trained estimator(s) are Spark-based, they may hold references
            to SparkContext/SparkSession via Spark ML objects. Such objects are not
            safely picklable and can cause pickling/broadcast errors.

            This method externalizes Spark ML models into an adjacent artifact
            directory and stores only lightweight metadata in the pickle.
        """

        import os
        import pickle
        import re

        def _safe_name(name: str) -> str:
            return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)

        def _iter_trained_estimators():
            trained = getattr(self, "_trained_estimator", None)
            if trained is not None:
                yield "_trained_estimator", trained
            for est_name in getattr(self, "estimator_list", []) or []:
                ss = getattr(self, "_search_states", {}).get(est_name)
                te = ss and getattr(ss, "trained_estimator", None)
                if te is not None:
                    yield f"_search_states.{est_name}.trained_estimator", te

        def _scrub_pyspark_refs(root_obj):
            """Best-effort removal of pyspark objects prior to pickling.

            SparkContext/SparkSession and Spark DataFrame objects are not picklable.
            This function finds such objects within common containers and instance
            attributes and replaces them with None, returning a restore mapping.
            """

            try:
                import pyspark
                from pyspark.broadcast import Broadcast
                from pyspark.sql import DataFrame as SparkDataFrame
                from pyspark.sql import SparkSession

                try:
                    import pyspark.pandas as ps

                    psDataFrameType = getattr(ps, "DataFrame", None)
                    psSeriesType = getattr(ps, "Series", None)
                except Exception:
                    psDataFrameType = None
                    psSeriesType = None

                bad_types = [
                    pyspark.SparkContext,
                    SparkSession,
                    SparkDataFrame,
                    Broadcast,
                ]
                if psDataFrameType is not None:
                    bad_types.append(psDataFrameType)
                if psSeriesType is not None:
                    bad_types.append(psSeriesType)
                bad_types = tuple(t for t in bad_types if t is not None)
            except Exception:
                return {}

            restore = {}
            visited = set()

            def _mark(parent, key, value, path):
                restore[(id(parent), key)] = (parent, key, value)
                try:
                    if isinstance(parent, dict):
                        parent[key] = None
                    elif isinstance(parent, list):
                        parent[key] = None
                    elif isinstance(parent, tuple):
                        # tuples are immutable; we can't modify in-place
                        pass
                    else:
                        setattr(parent, key, None)
                except Exception:
                    # Best-effort.
                    pass

            def _walk(obj, depth, parent=None, key=None, path="self"):
                if obj is None:
                    return
                oid = id(obj)
                if oid in visited:
                    return
                visited.add(oid)

                if isinstance(obj, bad_types):
                    if parent is not None:
                        _mark(parent, key, obj, path)
                    return
                if depth <= 0:
                    return

                if isinstance(obj, dict):
                    for k, v in list(obj.items()):
                        _walk(v, depth - 1, parent=obj, key=k, path=f"{path}[{k!r}]")
                    return
                if isinstance(obj, list):
                    for i, v in enumerate(list(obj)):
                        _walk(v, depth - 1, parent=obj, key=i, path=f"{path}[{i}]")
                    return
                if isinstance(obj, tuple):
                    # Can't scrub inside tuples safely; but still inspect for diagnostics.
                    for i, v in enumerate(obj):
                        _walk(v, depth - 1, parent=None, key=None, path=f"{path}[{i}]")
                    return
                if isinstance(obj, set):
                    for v in list(obj):
                        _walk(v, depth - 1, parent=None, key=None, path=f"{path}{{...}}")
                    return

                d = getattr(obj, "__dict__", None)
                if isinstance(d, dict):
                    for attr, v in list(d.items()):
                        _walk(v, depth - 1, parent=obj, key=attr, path=f"{path}.{attr}")

            _walk(root_obj, depth=6)
            return restore

        # Temporarily remove non-picklable pieces (e.g., SparkContext-backed objects)
        # and externalize spark models.
        estimator_to_training_function = {}
        spark_restore = []
        artifact_dir = None
        state_restore = {}
        automl_restore = {}
        scrub_restore = {}

        try:
            # Signatures are only used for MLflow logging; they are not required
            # for inference and can capture SparkContext via pyspark objects.
            for attr in ("estimator_signature", "pipeline_signature"):
                if hasattr(self, attr):
                    automl_restore[attr] = getattr(self, attr)
                    setattr(self, attr, None)

            for estimator in self.estimator_list:
                search_state = self._search_states[estimator]
                if hasattr(search_state, "training_function"):
                    estimator_to_training_function[estimator] = search_state.training_function
                    del search_state.training_function

            # AutoMLState may keep Spark / pandas-on-Spark dataframes which are not picklable.
            # They are not required for inference, so strip them for serialization.
            state = getattr(self, "_state", None)
            if state is not None:
                for attr in (
                    "X_train",
                    "y_train",
                    "X_train_all",
                    "y_train_all",
                    "X_val",
                    "y_val",
                    "weight_val",
                    "groups_val",
                    "sample_weight_all",
                    "estimator_weights",
                    "groups",
                    "groups_all",
                    "kf",
                ):
                    if hasattr(state, attr):
                        state_restore[attr] = getattr(state, attr)
                        setattr(state, attr, None)

            for key, est in _iter_trained_estimators():
                if getattr(est, "estimator_baseclass", None) != "spark":
                    continue

                # Drop training data reference (Spark DataFrame / pandas-on-Spark).
                old_df_train = getattr(est, "df_train", None)
                old_model = getattr(est, "_model", None)

                model_meta = None
                if old_model is not None:
                    if artifact_dir is None:
                        artifact_dir = output_file_name + ".flaml_artifacts"
                        os.makedirs(artifact_dir, exist_ok=True)
                        # store relative dirname so the pickle+folder can be moved together
                        self._flaml_pickle_artifacts_dirname = os.path.basename(artifact_dir)

                    model_dir = os.path.join(artifact_dir, _safe_name(key))
                    # Spark ML models are saved as directories.
                    try:
                        writer = old_model.write()
                        writer.overwrite().save(model_dir)
                    except Exception as e:
                        raise RuntimeError(
                            "Failed to externalize Spark model for pickling. "
                            "Please ensure the Spark ML model supports write().overwrite().save(path)."
                        ) from e

                    model_meta = {
                        "path": os.path.relpath(model_dir, os.path.dirname(output_file_name) or "."),
                        "class": old_model.__class__.__module__ + "." + old_model.__class__.__name__,
                    }
                    # Replace in-memory Spark model with metadata only.
                    est._model = None
                    est._flaml_spark_model_meta = model_meta

                est.df_train = None
                spark_restore.append((est, old_model, old_df_train, model_meta))

            with open(output_file_name, "wb") as f:
                try:
                    pickle.dump(self, f, pickle.HIGHEST_PROTOCOL)
                except Exception:
                    # Some pyspark objects can still be captured indirectly.
                    scrub_restore = _scrub_pyspark_refs(self)
                    if scrub_restore:
                        f.seek(0)
                        f.truncate()
                        pickle.dump(self, f, pickle.HIGHEST_PROTOCOL)
                    else:
                        raise
        finally:
            # Restore training_function and Spark models so current object remains usable.
            for estimator, tf in estimator_to_training_function.items():
                self._search_states[estimator].training_function = tf

            for attr, val in automl_restore.items():
                setattr(self, attr, val)

            state = getattr(self, "_state", None)
            if state is not None and state_restore:
                for attr, val in state_restore.items():
                    setattr(state, attr, val)

            for est, old_model, old_df_train, model_meta in spark_restore:
                est._model = old_model
                est.df_train = old_df_train
                if model_meta is not None and hasattr(est, "_flaml_spark_model_meta"):
                    delattr(est, "_flaml_spark_model_meta")

            if scrub_restore:
                for _, (parent, key, value) in scrub_restore.items():
                    try:
                        if isinstance(parent, dict):
                            parent[key] = value
                        elif isinstance(parent, list):
                            parent[key] = value
                        else:
                            setattr(parent, key, value)
                    except Exception:
                        pass

    @classmethod
    def load_pickle(cls, input_file_name: str, load_spark_models: bool = True):
        """Load an AutoML instance saved by :meth:`pickle`.

        Args:
            input_file_name: Path to the pickle file created by :meth:`pickle`.
            load_spark_models: Whether to load externalized Spark ML models back
                into the estimator objects. If False, Spark estimators will remain
                without their underlying Spark model and cannot be used for predict.

        Returns:
            The deserialized AutoML instance.
        """
        import importlib
        import os
        import pickle

        with open(input_file_name, "rb") as f:
            automl = pickle.load(f)

        # Recreate per-estimator training_function if it was removed for pickling.
        try:
            for est_name, ss in getattr(automl, "_search_states", {}).items():
                if not hasattr(ss, "training_function"):
                    ss.training_function = partial(
                        AutoMLState._compute_with_config_base,
                        state=automl._state,
                        estimator=est_name,
                    )
        except Exception:
            # Best-effort; training_function is only needed for re-searching.
            pass

        if not load_spark_models:
            return automl

        base_dir = os.path.dirname(input_file_name) or "."

        def _iter_trained_estimators_loaded():
            trained = getattr(automl, "_trained_estimator", None)
            if trained is not None:
                yield trained
            for ss in getattr(automl, "_search_states", {}).values():
                te = ss and getattr(ss, "trained_estimator", None)
                if te is not None:
                    yield te

        for est in _iter_trained_estimators_loaded():
            meta = getattr(est, "_flaml_spark_model_meta", None)
            if not meta:
                continue
            model_path = meta.get("path")
            model_class = meta.get("class")
            if not model_path or not model_class:
                continue

            abs_model_path = os.path.join(base_dir, model_path)

            module_name, _, class_name = model_class.rpartition(".")
            try:
                module = importlib.import_module(module_name)
                model_cls = getattr(module, class_name)
            except Exception as e:
                raise RuntimeError(f"Failed to import Spark model class '{model_class}'") from e

            # Most Spark ML models support either Class.load(path) or Class.read().load(path).
            if hasattr(model_cls, "load"):
                est._model = model_cls.load(abs_model_path)
            elif hasattr(model_cls, "read"):
                est._model = model_cls.read().load(abs_model_path)
            else:
                try:
                    from pyspark.ml.pipeline import PipelineModel

                    loaded_model = PipelineModel.load(abs_model_path)
                    if not isinstance(loaded_model, model_cls):
                        raise RuntimeError(
                            f"Loaded model type '{type(loaded_model).__name__}' does not match expected type '{model_class}'."
                        )
                    est._model = loaded_model
                except Exception as e:
                    raise RuntimeError(
                        f"Spark model class '{model_class}' does not support load/read(). "
                        "Unable to restore Spark model from artifacts."
                    ) from e

        return automl

    @property
    def trainable(self) -> Callable[[dict], float | None]:
        """Training function.
        Returns:
            A function that evaluates each config and returns the loss.
        """
        self._state.time_from_start = 0
        states = self._search_states
        mem_res = self._mem_thres

        def train(config: dict, state, is_report=True):
            # handle spark broadcast variables
            state = get_broadcast_data(state)
            is_report = get_broadcast_data(is_report)
            sample_size = config.get("FLAML_sample_size")
            config = config.get("ml", config).copy()
            if sample_size:
                config["FLAML_sample_size"] = sample_size
            estimator = config["learner"]
            config.pop("_choice_", None)
            # check memory constraints before training
            resampling = getattr(state.task, "_resampler", None) is not None
            if _learner_size(states[estimator].learner_class, config, resampling) <= mem_res:
                del config["learner"]
                result = AutoMLState._compute_with_config_base(
                    config, state=state, estimator=estimator, is_report=is_report
                )
            else:
                # If search algorithm is not in flaml, it does not handle the config constraint, should also tune.report before return
                result = {
                    "pred_time": 0,
                    "wall_clock_time": None,
                    "metric_for_logging": np.inf,
                    "val_loss": np.inf,
                    "trained_estimator": None,
                }
            if is_report is True:
                tune.report(**result)
            return result

        if (self._use_ray is not False or self._use_spark) and self.mlflow_integration:
            train = self.mlflow_integration.wrap_evaluation_function(train)
        if self._use_ray is not False:
            from ray.tune import with_parameters

            return with_parameters(
                train,
                state=self._state,
            )
        elif self._use_spark:
            from flaml.tune.spark.utils import with_parameters

            return with_parameters(train, state=self._state, is_report=False)
        else:
            return partial(
                train,
                state=self._state,
            )

    @property
    def metric_constraints(self) -> list:
        """Metric constraints.

        Returns:
            A list of the metric constraints.
        """
        return self._metric_constraints

    def _prepare_data(self, eval_method, split_ratio, n_splits, **kwargs):
        # Reset on every fit, including when the same AutoML changes tasks.
        self._state.holdout_labels = None
        self._state.native_classes = None
        state = self._state
        weights = self._get_estimator_weights()
        if weights:
            # The split changes the order and the number of rows. Send the row numbers through it in place of a
            # sample_weight, to find the weights of the rows on each side.
            weight_val = state.weight_val
            state.fit_kwargs["sample_weight"] = self._sample_weight_full = np.arange(len(self._y_train_all))
        self._state.task.prepare_data(
            self._state,
            self._X_train_all,
            self._y_train_all,
            self._auto_augment,
            eval_method,
            self._split_type,
            split_ratio,
            n_splits,
            self._df,
            self._sample_weight_full,
            self._allow_label_overlap,
            **kwargs,
        )
        state.estimator_weights = None
        if weights:
            rows, rows_all, rows_val = state.fit_kwargs.pop("sample_weight"), state.sample_weight_all, state.weight_val
            split_here = rows_val is not weight_val  # else the caller gave the validation data, or this is cv
            state.estimator_weights = {
                name: (weight[rows], weight[rows_all], weight[rows_val] if split_here else weight_val)
                for name, weight in weights.items()
            }
            self._sample_weight_full = state.sample_weight_all = None
            state.weight_val = weight_val
        native_class_axis = (
            self._state.task.name in ("classification", "binary", "multiclass")
            and not self._label_transformer
            and not isinstance(self._state.y_train_all, psSeries)
        )
        if (
            (eval_method == "holdout" or native_class_axis)
            and self._state.task.is_classification()
            and not self._state.task.is_token_classification()
            and self._state.y_train_all is not None
        ):
            _, labels = len_labels(self._state.y_train_all, return_labels=True)
            # Do not retain a live pandas-on-Spark object in serialized state.
            labels = labels.to_numpy() if isinstance(labels, psSeries) else labels
            if eval_method == "holdout":
                self._state.holdout_labels = labels
            if native_class_axis:
                self._state.native_classes = labels
        self.data_size_full = self._state.data_size_full

    def _get_estimator_weights(self):
        """The sample_weight of each estimator that has its own in fit_kwargs_by_estimator.

        Empty if there is a sample_weight for all estimators, which takes precedence.
        """
        state = self._state
        if (
            self._sample_weight_full is not None
            or state.task.is_ts_forecast()
            or isinstance(self._X_train_all, (psDataFrame, psSeries))
        ):
            return {}
        requested = state._requested_estimators
        if requested == "auto":
            requested = state.task.default_estimator_list(requested)
        weights = {}
        for name, kwargs in state.fit_kwargs_by_estimator.items():
            weight = np.asarray((kwargs or {}).get("sample_weight"))
            # some weights are not per row, such as the group weights of XGBRanker, and Spark learners are not used here
            if weight.shape == (len(self._y_train_all),) and name in requested and not name.endswith("_spark"):
                weights[name] = weight
        return weights

    @_keep_installed_preprocessing
    @_restore_mlflow_after_fit
    def fit(
        self,
        X_train=None,
        y_train=None,
        dataframe=None,
        label=None,
        metric=None,
        task: str | Task | None = None,
        n_jobs=None,
        # gpu_per_trial=0,
        log_file_name=None,
        estimator_list=None,
        time_budget=None,
        max_iter=None,
        sample=None,
        ensemble=None,
        eval_method=None,
        log_type=None,
        model_history=None,
        split_ratio=None,
        n_splits=None,
        log_training_metric=None,
        mem_thres=None,
        pred_time_limit=None,
        train_time_limit=None,
        X_val=None,
        y_val=None,
        sample_weight_val=None,
        groups_val=None,
        groups=None,
        verbose=None,
        retrain_full=None,
        split_type=None,
        learner_selector=None,
        hpo_method=None,
        starting_points=None,
        seed=None,
        n_concurrent_trials=None,
        keep_search_state=None,
        preserve_checkpoint=None,
        early_stop=None,
        force_cancel=None,
        append_log=None,
        auto_augment=None,
        min_sample_size=None,
        use_ray=None,
        use_spark=None,
        free_mem_ratio=None,
        metric_constraints=None,
        custom_hp=None,
        time_col=None,
        cv_score_agg_func=None,
        skip_transform=None,
        allow_label_overlap=None,
        mlflow_logging=None,
        fit_kwargs_by_estimator=None,
        mlflow_exp_name=None,
        featurization=None,
        *,
        resampler=None,
        **fit_kwargs,
    ):
        """Find a model for a given task.

        Args:
            X_train: A numpy array or a pandas dataframe of training data in
                shape (n, m). For time series forecsat tasks, the first column of X_train
                must be the timestamp column (datetime type). Other columns in
                the dataframe are assumed to be exogenous variables (categorical or numeric).
                When using ray, X_train can be a ray.ObjectRef.
            y_train: A numpy array or a pandas series of labels in shape (n, ).
            dataframe: A dataframe of training data including label column.
                For time series forecast tasks, dataframe must be specified and must have
                at least two columns, timestamp and label, where the first
                column is the timestamp column (datetime type). Other columns in
                the dataframe are assumed to be exogenous variables (categorical or numeric).
                When using ray, dataframe can be a ray.ObjectRef.
            label: A str of the label column name for, e.g., 'label';
                Note: If X_train and y_train are provided,
                dataframe and label are ignored;
                If not, dataframe and label must be provided.
            metric: A string of the metric name or a function,
                e.g., 'accuracy', 'roc_auc', 'roc_auc_ovr', 'roc_auc_ovo', 'roc_auc_weighted',
                'roc_auc_ovo_weighted', 'roc_auc_ovr_weighted', 'f1', 'micro_f1', 'macro_f1',
                'log_loss', 'mae', 'mse', 'r2', 'mape'. Default is 'auto'.
                For a full list of supported built-in metrics, please refer to
                https://microsoft.github.io/FLAML/docs/Use-Cases/Task-Oriented-AutoML#optimization-metric
                If passing a customized metric function, the function needs to
                have the following input arguments:

        ```python
        def custom_metric(
            X_test, y_test, estimator, labels,
            X_train, y_train, weight_test=None, weight_train=None,
            config=None, groups_test=None, groups_train=None,
        ):
            return metric_to_minimize, metrics_to_log
        ```
                which returns a float number as the minimization objective,
                and a dictionary as the metrics to log. E.g.,

        ```python
        def custom_metric(
            X_val, y_val, estimator, labels,
            X_train, y_train, weight_val=None, weight_train=None,
            *args,
        ):
            from sklearn.metrics import log_loss
            import time

            start = time.time()
            y_pred = estimator.predict_proba(X_val)
            pred_time = (time.time() - start) / len(X_val)
            val_loss = log_loss(y_val, y_pred, labels=labels, sample_weight=weight_val)
            y_pred = estimator.predict_proba(X_train)
            train_loss = log_loss(y_train, y_pred, labels=labels, sample_weight=weight_train)
            alpha = 0.5
            return val_loss * (1 + alpha) - alpha * train_loss, {
                "val_loss": val_loss,
                "train_loss": train_loss,
                "pred_time": pred_time,
            }
        ```
                **Note:** When passing a custom metric function, pass the function itself
                (e.g., `metric=custom_metric`), not the result of calling it
                (e.g., `metric=custom_metric(...)`). FLAML will call your function
                internally during the training process.
            task: A string of the task type, e.g.,
                'classification', 'regression', 'ts_forecast_regression',
                'ts_forecast_classification', 'rank', 'seq-classification',
                'seq-regression', 'summarization', or an instance of Task class
            n_jobs: An integer of the number of threads for training | default=-1.
                Use all available resources when n_jobs == -1.
            log_file_name: A string of the log file name | default="". To disable logging,
                set it to be an empty string "".
            estimator_list: A list of strings for estimator names, or 'auto'.
                e.g., ```['lgbm', 'xgboost', 'xgb_limitdepth', 'catboost', 'rf', 'extra_tree']```.
            time_budget: A float number of the time budget in seconds.
                Use -1 if no time limit.
            max_iter: An integer of the maximal number of iterations.
                NOTE: when both time_budget and max_iter are unspecified,
                only one model will be trained per estimator.
            sample: A boolean of whether to sample the training data during
                search.
            ensemble: bool, str or dict | default=False. The boolean `False`
                returns the individual search winner. The boolean `True` builds
                a stack when at least two learners are available. A stacking
                dict accepts 'passthrough', 'final_estimator' and 'n_jobs'.
                A custom final estimator uses its supplied hyperparameters.
                In a sequential internal holdout, omitting it with
                retrain_full=False passes the fitted search winner to the
                stacker. With retrain_full=True, scikit-learn supplies
                LogisticRegression for classification or RidgeCV for regression.
                The lowercase string `"caruana"` learns voting weights from
                held-out predictions of local tabular classification or
                regression trials. The equivalent dict is `{"method": "caruana"}`. Use
                `{"method": "caruana", "max_candidates": 50, "iterations": 15}`
                to change the candidate limit and selection count. Requires
                sequential trials, a supported built-in metric, and retrain_full=True.
                Selection and final fits can take additional time after search.
                See the [ensemble guide](/docs/Use-Cases/Task-Oriented-AutoML#ensemble).
            eval_method: A string of resampling strategy, one of
                ['auto', 'cv', 'holdout'].
            split_ratio: A float of the valiation data percentage for holdout.
            n_splits: An integer of the number of folds for cross - validation.
            log_type: A string of the log type, one of
                ['better', 'all'].
                'better' only logs configs with better loss than previos iters
                'all' logs all the tried configs.
            model_history: A boolean of whether to keep the trained best
                model per estimator. Make sure memory is large enough if setting to True.
                Defaults to the constructor setting (False outside Fabric, True in Fabric).
                If False, best_model_for_estimator returns an untrained model for a non-best learner.
            log_training_metric: A boolean of whether to log the training
                metric for each model.
            mem_thres: A float of the memory size constraint in bytes.
            pred_time_limit: A float of the prediction latency constraint in seconds.
                It refers to the average prediction time per row in validation data.
            train_time_limit: None or a float of the training time constraint in seconds for each trial.
                Only valid for sequential search.
            X_val: None or a numpy array or a pandas dataframe of validation data.
            y_val: None or a numpy array or a pandas series of validation labels.
            sample_weight_val: None or a numpy array of the sample weight of
                validation data of the same shape as y_val.
            groups_val: None or array-like | group labels (with matching length
                to y_val) or group counts (with sum equal to length of y_val)
                for validation data. Need to be consistent with groups.
            groups: None or array-like | Group labels (with matching length to
                y_train) or groups counts (with sum equal to length of y_train)
                for training data.
            verbose: int, default=3 | Controls the verbosity, higher means more
                messages.
                verbose=0: logger level = CRITICAL
                verbose=1: logger level = ERROR
                verbose=2: logger level = WARNING
                verbose=3: logger level = INFO
                verbose=4: logger level = DEBUG
                verbose>5: logger level = NOTSET
            retrain_full: bool or str, default=True | whether to retrain the
                selected model on the full training data when using holdout.
                True - retrain only after search finishes; False - no retraining;
                'budget' - do best effort to retrain without violating the time
                budget.
            split_type: str or splitter object, default="auto" | the data split type.
                * A valid splitter object is an instance of a derived class of scikit-learn
                [KFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.KFold.html#sklearn.model_selection.KFold)
                and have ``split`` and ``get_n_splits`` methods with the same signatures.
                Set eval_method to "cv" to use the splitter object.
                * Valid str options depend on different tasks.
                For classification tasks, valid choices are
                    ["auto", 'stratified', 'uniform', 'time', 'group']. "auto" -> stratified.
                For regression tasks, valid choices are ["auto", 'uniform', 'time', 'group'].
                    "auto" -> uniform.
                For time series forecast tasks, must be "auto" or 'time'.
                For ranking task, must be "auto" or 'group'.
            hpo_method: str, default="auto" | The hyperparameter
                optimization method. By default, CFO is used for sequential
                search and BlendSearch is used for parallel search.
                No need to set when using flaml's default search space or using
                a simple customized search space. When set to 'bs', BlendSearch
                is used. BlendSearch can be tried when the search space is
                complex, for example, containing multiple disjoint, discontinuous
                subspaces. When set to 'random', random search is used.
                For one Spark learner with only fixed values or finite grids,
                all methods try distinct eligible starts before the remaining grid
                combinations and stop at exhaustion or the trial budget.
            starting_points: A dictionary or a str to specify the starting hyperparameter
                config for the estimators | default="data".
                If str:
                    - if "data", use data-dependent defaults;
                    - if "data:path" use data-dependent defaults which are stored at path;
                    - if "static", use data-independent defaults.
                If dict, keys are the name of the estimators, and values are the starting
                hyperparameter configurations for the corresponding estimators.
                The value can be a single hyperparameter configuration dict or a list
                of hyperparameter configuration dicts.
                In the following code example, we get starting_points from the
                `automl` object and use them in the `new_automl` object.
                e.g.,

        ```python
        from flaml import AutoML
        automl = AutoML()
        X_train, y_train = load_iris(return_X_y=True)
        automl.fit(X_train, y_train)
        starting_points = automl.best_config_per_estimator

        new_automl = AutoML()
        new_automl.fit(X_train, y_train, starting_points=starting_points)
        ```

            seed: int or None, default=None | The random seed for hpo.
            n_concurrent_trials: [In preview] int, default=1 | The number of
                concurrent trials. When n_concurrent_trials > 1, flaml performs
                [parallel tuning](/docs/Use-Cases/Task-Oriented-AutoML#parallel-tuning)
                and installation of ray or spark is required: `pip install flaml[ray]`
                or `pip install flaml[spark]`. Please check
                [here](https://spark.apache.org/docs/latest/api/python/getting_started/install.html)
                for more details about installing Spark.
            keep_search_state: boolean, default=False | Whether to keep data needed
                for model search after fit(). By default the state is deleted for
                space saving.
            preserve_checkpoint: boolean, default=True | Whether to preserve the saved checkpoint
                on disk when deleting automl. By default the checkpoint is preserved.
            early_stop: boolean, default=False | Whether to stop early if the
                search is considered to converge.
            force_cancel: boolean, default=False | Whether to forcibly cancel the PySpark job if overtime.
            mlflow_exp_name: str, default=None | The name of the mlflow experiment. This should be specified if
                enable mlflow autologging on Spark. Otherwise it will log all the results into the experiment of the
                same name as the basename of main entry file.
            featurization: str, default="off" | Apply tunable feature engineering to the input data.
                Set "auto" to let FLAML automatically tune the feature engineering pipeline, `null` is in the option lists.
                Set "force" to require a feature engineering method for each stage; `null` is not an option.
                Set "off" to disable featurization. An explicit value overrides FLAML_FEATURIZATION.
                Will support a custom config dict in the future.
            append_log: boolean, default=False | Whether to append records to an existing
                log file with continuing record IDs. False overwrites the file.
                Appending logs does not resume the previous search. Independent fits
                writing concurrently to the same file can mix or corrupt records,
                produce duplicate IDs, or overwrite each other's logs. Use a distinct
                log_file_name for each concurrent fit; it can be passed separately to
                each fit() call, including repeated calls on one AutoML instance.
            auto_augment: boolean, default=True | Whether to automatically
                augment rare classes.
            min_sample_size: int, default=MIN_SAMPLE_TRAIN | the minimal sample
                size when sample=True.
            use_ray: boolean or dict.
                If boolean: default=False | Whether to use ray to run the training
                in separate processes. This can be used to prevent OOM for large
                datasets, but will incur more overhead in time.
                If dict: the dict contains the keywords arguments to be passed to
                [ray.tune.run](https://docs.ray.io/en/latest/tune/api_docs/execution.html).
            use_spark: boolean, default=False | Whether to use spark to run the training
                in parallel spark jobs. This can be used to accelerate training on large models
                and large datasets, but will incur more overhead in time and thus slow down
                training in some cases.
            free_mem_ratio: float between 0 and 1, default=0. The free memory ratio to keep during training.
            metric_constraints: list, default=[] | The list of metric constraints.
                Each element in this list is a 3-tuple, which shall be expressed
                in the following format: the first element of the 3-tuple is the name of the
                metric, the second element is the inequality sign chosen from ">=" and "<=",
                and the third element is the constraint value. E.g., `('precision', '>=', 0.9)`.
                With "skip" as a fourth element, e.g., `('gpu_memory', '<=', 8, 'skip')`, the constraint
                isn't checked for a trial that has no value or NaN for the metric. Otherwise, such a
                trial doesn't satisfy the constraint.
                Note that the metrics in metric_constraints need to be reported via
                the metrics_to_log dictionary returned by a customized metric function.
                The customized metric function shall be provided via the `metric` key word argument
                of the fit() function or the automl constructor.
                Find examples in this [test](https://github.com/microsoft/FLAML/tree/main/test/automl/test_constraints.py).
                If `pred_time_limit` is provided as one of keyword arguments to fit() function or
                the automl constructor, flaml will automatically (and under the hood)
                add it as an additional element in the metric_constraints. Essentially 'pred_time_limit'
                specifies a constraint about the prediction latency constraint in seconds.
            custom_hp: dict, default=None | The custom search space specified by user
                Each key is the estimator name, each value is a dict of the custom search space for that estimator. Notice the
                domain of the custom search space can either be a value of a sample.Domain object.



        ```python
        custom_hp = {
            "transformer_ms": {
                "model_path": {
                    "domain": "albert-base-v2",
                },
                "learning_rate": {
                    "domain": tune.choice([1e-4, 1e-5]),
                }
            }
        }
        ```
            time_col: for a time series task, name of the column containing the timestamps. If not
                provided, defaults to the first column of X_train/X_val

            cv_score_agg_func: customized cross-validation scores aggregate function. Default to average metrics across folds. If specificed, this function needs to
                have the following input arguments:

                * val_loss_folds: list of floats, the loss scores of each fold;
                * log_metrics_folds: list of dicts/floats, the metrics of each fold to log.

                This function should return the final aggregate result of all folds. A float number of the minimization objective, and a dictionary as the metrics to log or None.
                    E.g.,

        ```python
        def cv_score_agg_func(val_loss_folds, log_metrics_folds):
            metric_to_minimize = sum(val_loss_folds)/len(val_loss_folds)
            metrics_to_log = None
            for single_fold in log_metrics_folds:
                if metrics_to_log is None:
                    metrics_to_log = single_fold
                elif isinstance(metrics_to_log, dict):
                    metrics_to_log = {k: metrics_to_log[k] + v for k, v in single_fold.items()}
                else:
                    metrics_to_log += single_fold
            if metrics_to_log:
                n = len(val_loss_folds)
                metrics_to_log = (
                    {k: v / n for k, v in metrics_to_log.items()}
                    if isinstance(metrics_to_log, dict)
                    else metrics_to_log / n
                )
            return metric_to_minimize, metrics_to_log
        ```

            skip_transform: boolean, default=False | Whether to pre-process data prior to modeling.
            allow_label_overlap: boolean, default=True | For classification tasks with holdout evaluation,
                whether to allow label overlap between train and validation sets. When True (default),
                uses a fast strategy that adds the first instance of missing labels to the set that is
                missing them, which may create some overlap. When False, uses a precise but slower
                strategy that intelligently re-splits instances to avoid overlap when possible.
                Only affects classification tasks with holdout evaluation method.
            mlflow_logging: boolean, default=None | Enable the optional MLflow integration.
                None uses AutoML.__init__'s setting. Outside Fabric, logging additionally
                requires an active run or autologging. False disables the integration,
                including Fabric history collection. MLflow must be installed to use it.
            fit_kwargs_by_estimator: dict, default=None | The user specified keywords arguments, grouped by estimator name.
                For TransformersEstimator, available fit_kwargs can be found from
                [TrainingArgumentsForAuto](nlp/huggingface/training_args).
                e.g.,

        ```python
        fit_kwargs_by_estimator = {
            "transformer": {
                "output_dir": "test/data/output/",
                "fp16": False,
            },
            "tft": {
                "max_encoder_length": 1,
                "min_encoder_length": 1,
                "static_categoricals": [],
                "static_reals": [],
                "time_varying_known_categoricals": [],
                "time_varying_known_reals": [],
                "time_varying_unknown_categoricals": [],
                "time_varying_unknown_reals": [],
                "variable_groups": {},
                "lags": {},
            }
        }
        ```

            resampler: object, default=None | An imbalanced-learn-compatible resampler
                (such as `imblearn.over_sampling.SMOTE`) that is cloneable via
                `sklearn.base.clone` and exposes `fit_resample(X, y) -> (X, y)`. When set,
                the resampler is cloned and applied to each cross-validation fold's training
                partition, the holdout training partition, and final or retrain data.
                Validation partitions are left at the raw class distribution, and automatic
                rare-class augmentation is disabled. Automatically generated classification
                holdout partitions are disjoint; singleton classes raise `ValueError`.
                Not compatible with non-null `sample_weight`,
                `groups`, or `ensemble`; passing these combinations raises `ValueError`.
                Off by default. See issue #1200 for the design discussion and benchmarks.
            **fit_kwargs: Other key word arguments to pass to fit() function of
                the searched learners, such as sample_weight. Below are a few examples of
                estimator-specific parameters:
                    period: int | forecast horizon for all time series forecast tasks.
                        This is the number of time steps ahead to forecast (e.g., period=12 means
                        forecasting 12 steps into the future). This represents the forecast horizon
                        used during model training. Note: during prediction, the output length
                        equals the length of X_test. FLAML automatically handles feature
                        engineering for you - sklearn-based models (lgbm, rf, xgboost, etc.) will have
                        lagged features created automatically, while time series native models (prophet,
                        arima, sarimax) use their built-in forecasting capabilities. You do NOT need
                        to manually create lagged features of the target variable.
                    gpu_per_trial: float, default = 0 | A float of the number of gpus per trial.
                        If not set, XGBoost trains on CPU and TemporalFusionTransformer keeps
                        Lightning's default, which uses a GPU if there is one; 0 selects the CPU.
                        FLAML consumes it for its own estimators and never forwards it to the
                        underlying library. It enables GPU training in XGBoostEstimator and
                        XGBoostSklearnEstimator (including xgb_limitdepth) when a usable CUDA GPU is
                        available; otherwise, or if XGBoost cannot train on it, a warning is logged and
                        training runs on CPU. A `device` or `tree_method` you set yourself is kept (a
                        legacy `gpu_id` is used as the device). TransformersEstimator and
                        TemporalFusionTransformerEstimator read it directly (the latter rounds a
                        fractional request up to whole devices; 0 selects the CPU). Other FLAML
                        estimators ignore it. A custom learner that overrides `fit` receives it
                        unchanged and must pass it on to `BaseEstimator.fit` or configure the GPU
                        itself; overriding only `BaseEstimator.gpu_params` has no effect unless
                        `BaseEstimator.fit` runs. With Ray, a request that no GPU node can host is
                        dropped with a warning on this machine or a local cluster, and the trials run
                        on CPU. A cluster that is only connected to (possibly remote or autoscaling)
                        keeps the request, with a warning. The `ensemble` stage keeps the request.
                    group_ids: list of strings of column names identifying a time series, only
                        used by TemporalFusionTransformerEstimator, required for
                        'ts_forecast_panel' task. `group_ids` is a parameter for TimeSeriesDataSet object
                        from PyTorchForecasting.
                        For other parameters to describe your dataset, refer to
                        [TimeSeriesDataSet PyTorchForecasting](https://pytorch-forecasting.readthedocs.io/en/stable/api/pytorch_forecasting.data.timeseries.TimeSeriesDataSet.html).
                        To specify your variables, use `static_categoricals`, `static_reals`,
                        `time_varying_known_categoricals`, `time_varying_known_reals`,
                        `time_varying_unknown_categoricals`, `time_varying_unknown_reals`,
                        `variable_groups`. To provide more information on your data, use
                        `max_encoder_length`, `min_encoder_length`, `lags`.
                    log_dir: str, default = "lightning_logs" | Folder into which to log results
                        for tensorboard, only used by TemporalFusionTransformerEstimator.
                    max_epochs: int, default = 20 | Maximum number of epochs to run training,
                        only used by TemporalFusionTransformerEstimator.
                    batch_size: int, default = 64 | Batch size for training model, only
                        used by TemporalFusionTransformerEstimator and TCNEstimator.
        """

        kusto_logger.info("AutoML.fit() called.")
        for name in ("estimator_signature", "pipeline_signature"):
            self.__dict__.pop(name, None)
        self._state._start_time_flag = self._start_time_flag = time.time()
        task = task or self._settings.get("task")
        if isinstance(task, str):
            task = task_factory(task, X_train, y_train)
        self._state.task = task
        self._state.task.time_col = time_col
        self._estimator_type = "classifier" if task.is_classification() else "regressor"
        time_budget = time_budget or self._settings.get("time_budget")
        n_jobs = n_jobs or self._settings.get("n_jobs")
        gpu_per_trial = fit_kwargs.get("gpu_per_trial", 0)
        eval_method = eval_method or self._settings.get("eval_method")
        split_ratio = split_ratio or self._settings.get("split_ratio")
        n_splits = n_splits or self._settings.get("n_splits")
        auto_augment = self._settings.get("auto_augment") if auto_augment is None else auto_augment
        resampler = self._settings.get("resampler") if resampler is None else resampler
        if resampler is not None:
            auto_augment = False
        allow_label_overlap = (
            self._settings.get("allow_label_overlap") if allow_label_overlap is None else allow_label_overlap
        )
        metric = self._settings.get("metric") if metric is None else metric
        estimator_list = estimator_list or self._settings.get("estimator_list")
        log_file_name = self._settings.get("log_file_name") if log_file_name is None else log_file_name
        max_iter = self._settings.get("max_iter") if max_iter is None else max_iter
        sample_is_none = sample is None
        if sample_is_none:
            sample = self._settings.get("sample")
        ensemble = self._settings.get("ensemble") if ensemble is None else ensemble
        log_type = log_type or self._settings.get("log_type")
        model_history = self._settings.get("model_history") if model_history is None else model_history
        log_training_metric = (
            self._settings.get("log_training_metric") if log_training_metric is None else log_training_metric
        )
        mem_thres = mem_thres or self._settings.get("mem_thres")
        pred_time_limit = pred_time_limit or self._settings.get("pred_time_limit")
        train_time_limit = train_time_limit or self._settings.get("train_time_limit")
        # a copy, so adding pred_time_limit below changes neither the caller's list nor the settings
        self._metric_constraints = list(metric_constraints or self._settings.get("metric_constraints") or [])
        for i, constraint in enumerate(self._metric_constraints):
            try:
                threshold = constraint[2]
                if isinstance(threshold, np.ndarray):
                    # the number that a 0-d or one-element array holds
                    threshold = _as_python_number(threshold)
                valid = (
                    len(constraint) in (3, 4)
                    and constraint[1] in ("<=", ">=")
                    and _is_skip(constraint[3:])
                    and _real_kind(_scalar(threshold)) == "number"
                )
            except (TypeError, KeyError, IndexError):
                valid = False
            if not valid:
                raise ValueError(
                    "Each metric constraint must be a (metric, sign, threshold) tuple with sign '<=' or '>=' "
                    "and a numeric threshold other than NaN, optionally with 'skip' as the fourth item, "
                    f"got {constraint!r} in metric_constraints."
                )
            self._metric_constraints[i] = (*constraint[:2], threshold, *constraint[3:])
        if np.isfinite(pred_time_limit):
            self._metric_constraints.append(("pred_time", "<=", pred_time_limit))
        verbose = self._settings.get("verbose") if verbose is None else verbose
        retrain_full = self._settings.get("retrain_full") if retrain_full is None else retrain_full
        split_type = split_type or self._settings.get("split_type")
        hpo_method = hpo_method or self._settings.get("hpo_method")
        learner_selector = learner_selector or self._settings.get("learner_selector")
        no_starting_points = starting_points is None
        if no_starting_points:
            starting_points = self._settings.get("starting_points")
        n_concurrent_trials = n_concurrent_trials or self._settings.get("n_concurrent_trials")
        keep_search_state = self._settings.get("keep_search_state") if keep_search_state is None else keep_search_state
        self.preserve_checkpoint = (
            self._settings.get("preserve_checkpoint") if preserve_checkpoint is None else preserve_checkpoint
        )
        early_stop = self._settings.get("early_stop") if early_stop is None else early_stop
        force_cancel = self._settings.get("force_cancel") if force_cancel is None else force_cancel
        mlflow_exp_name = self._settings.get("mlflow_exp_name") if mlflow_exp_name is None else mlflow_exp_name
        featurization = self._settings.get("featurization") if featurization is None else featurization
        if not isinstance(featurization, str) or featurization not in ["auto", "off", "force"]:
            raise ValueError(f"Expect featurization to be one of 'auto', 'off', 'force'; got {featurization}")
        disabled_featurization = bool(ensemble) and featurization != "off"
        if ensemble:
            featurization = "off"
        # no search budget is provided?
        no_budget = time_budget < 0 and max_iter is None and not early_stop
        append_log = self._settings.get("append_log") if append_log is None else append_log
        min_sample_size = self._settings.get("min_sample_size") if min_sample_size is None else min_sample_size
        use_ray = self._settings.get("use_ray") if use_ray is None else use_ray
        use_spark = self._settings.get("use_spark") if use_spark is None else use_spark
        voting = caruana_options(ensemble)
        if voting is not None:
            if task.name not in ("classification", "binary", "multiclass", "regression"):
                raise ValueError("Caruana voting supports tabular classification and regression.")
            if (
                use_ray is not False
                or use_spark
                or n_concurrent_trials != 1
                or isinstance(X_train, psDataFrame)
                or isinstance(dataframe, psDataFrame)
            ):
                raise ValueError("Caruana voting requires local sequential trials.")
            if retrain_full is not True:
                raise ValueError("Caruana voting requires retrain_full=True to refit the selected trials.")
            if self._metric_constraints:
                raise ValueError("Caruana voting does not support metric_constraints or pred_time_limit.")
            if not isinstance(split_type, str) or cv_score_agg_func or self._settings.get("cv_score_agg_func"):
                raise ValueError("Caruana voting requires a built-in split_type and the default CV aggregation.")
            # Keep validation rows disjoint and comparable across the whole trial library.
            sample = auto_augment = allow_label_overlap = False
        if use_spark and use_ray is not False:
            raise ValueError("use_spark and use_ray cannot be both True.")
        elif use_spark:
            spark_available, spark_error_msg = check_spark()
            if not spark_available:
                raise spark_error_msg

        old_level = logger.getEffectiveLevel()
        self.verbose = verbose
        logger.setLevel(50 - verbose * 10)
        if not logger.handlers:
            # Add the console handler.
            _ch = logging.StreamHandler(stream=sys.stdout)
            _ch.setFormatter(logger_formatter)
            logger.addHandler(_ch)
        if disabled_featurization:
            logger.warning("AutoFE is not supported with ensembles; featurization is disabled.")
        if model_history:
            logger.warning(
                "With `model_history=True`, intermediate models are retained in memory, "
                "which may significantly increase memory usage and slow down training. "
                "Consider setting `model_history=False` to optimize memory and accelerate the training process."
            )
        if not use_ray and not use_spark and n_concurrent_trials > 1:
            if ray_available:
                logger.warning(
                    "n_concurrent_trials > 1 is only supported when using Ray or Spark. "
                    "Ray installed, setting use_ray to True. If you want to use Spark, set use_spark to True."
                )
                use_ray = True
            else:
                spark_available, _ = check_spark()
                if spark_available:
                    logger.warning(
                        "n_concurrent_trials > 1 is only supported when using Ray or Spark. "
                        "Spark installed, setting use_spark to True. If you want to use Ray, set use_ray to True."
                    )
                    use_spark = True
                else:
                    logger.warning(
                        "n_concurrent_trials > 1 is only supported when using Ray or Spark. "
                        "Neither Ray nor Spark installed, setting n_concurrent_trials to 1."
                    )
                    n_concurrent_trials = 1

        self._state.n_jobs = n_jobs
        self._n_concurrent_trials = n_concurrent_trials
        self._early_stop = early_stop
        self._use_spark = use_spark
        self._force_cancel = force_cancel
        self._use_ray = use_ray
        self._featurization = featurization
        # use the following condition if we have an estimation of average_trial_time and average_trial_overhead
        # self._use_ray = use_ray or n_concurrent_trials > ( average_trial_time + average_trial_overhead) / (average_trial_time)
        if self._use_ray is not False:
            import ray

            from flaml.automl.gpu import effective_gpu_reservation

            n_cpus = _get_ray_n_cpus(ray)
            # reserving a GPU that does not exist would make Ray wait forever and block the CPU fallback
            gpu_per_trial = effective_gpu_reservation(gpu_per_trial, ray)
            if "gpu_per_trial" in fit_kwargs:
                # if the request was dropped the trials (and the estimators in them) must run on CPU too,
                # otherwise an estimator could still grab a GPU that was never reserved for it
                fit_kwargs["gpu_per_trial"] = gpu_per_trial

            self._state.resources_per_trial = (
                # when using gpu, default cpu is 1 per job; otherwise, default cpu is n_cpus / n_concurrent_trials
                (
                    {
                        "cpu": max(int((n_cpus - 2) / 2 / n_concurrent_trials), 1),
                        "gpu": gpu_per_trial,
                    }
                    if gpu_per_trial == 0
                    else {"cpu": 1, "gpu": gpu_per_trial}
                )
                if n_jobs < 0
                else {"cpu": n_jobs, "gpu": gpu_per_trial}
            )

            if isinstance(X_train, ray.ObjectRef):
                X_train = ray.get(X_train)
            elif isinstance(dataframe, ray.ObjectRef):
                dataframe = ray.get(dataframe)
        else:
            # TODO: Integrate with Spark
            self._state.resources_per_trial = {"cpu": n_jobs} if n_jobs > 0 else {"cpu": 1}
        self._state.free_mem_ratio = self._settings.get("free_mem_ratio") if free_mem_ratio is None else free_mem_ratio
        self._state.task = task
        fit_kwargs_by_estimator = fit_kwargs_by_estimator or self._settings.get("fit_kwargs_by_estimator")
        fit_kwargs, fit_kwargs_by_estimator = self._validate_resampler(
            resampler, groups, ensemble, fit_kwargs, fit_kwargs_by_estimator, task=task
        )
        if self._use_ray is not False:
            # every trial gets the same Ray reservation, so a per-estimator request cannot exceed it
            fit_kwargs_by_estimator = dict(fit_kwargs_by_estimator)
            for name, values in fit_kwargs_by_estimator.items():
                requested = (values or {}).get("gpu_per_trial")
                if requested and (requested > gpu_per_trial or (requested < 0 and gpu_per_trial >= 0)):
                    logger.warning(
                        f"gpu_per_trial={requested} for {name} exceeds the {gpu_per_trial} GPU(s) reserved per Ray "
                        f"trial; using {gpu_per_trial}. Set the top-level gpu_per_trial to reserve more."
                    )
                    fit_kwargs_by_estimator[name] = dict(values, gpu_per_trial=gpu_per_trial)
        task._resampler = resampler
        self._state.log_training_metric = log_training_metric

        self._state.fit_kwargs = fit_kwargs
        custom_hp = custom_hp or self._settings.get("custom_hp")
        self._skip_transform = self._settings.get("skip_transform") if skip_transform is None else skip_transform
        self._mlflow_logging = (
            False
            if mlflow is None
            else self._settings.get("mlflow_logging")
            if mlflow_logging is None
            else mlflow_logging
        )
        self._state.fit_kwargs_by_estimator = fit_kwargs_by_estimator.copy()  # shallow copy of fit_kwargs_by_estimator
        self._state.weight_val = sample_weight_val
        resolved_settings = locals()
        self._automl_user_configurations = {
            key: resolved_settings.get(key, value)
            for key, value in self._settings.items()
            if key in getattr(self, "_setting_keys", _AUTOML_SETTING_KEYS)
        }
        self._automl_user_configurations["fit_kwargs_by_estimator"] = {
            name: sorted(values) if isinstance(values, dict) else [] for name, values in fit_kwargs_by_estimator.items()
        }
        self._automl_user_configurations["task"] = task.name
        self._automl_user_configurations["skip_transform"] = self._skip_transform
        self._automl_user_configurations["mlflow_logging"] = self._mlflow_logging
        self._mlflow_exp_name = mlflow_exp_name
        self.mlflow_integration = None
        self.autolog_extra_tag = {
            "extra_tag.sid": f"flaml_{flaml_version}_{int(time.time())}_{random.randint(1001, 9999)}"
        }
        if internal_mlflow and self._mlflow_logging:
            logging_active = mlflow.active_run() is not None or is_autolog_enabled()
            if self._use_ray is not False and logging_active:
                from flaml.fabric.mlflow import _validate_ray_tracking_uri

                _validate_ray_tracking_uri(mlflow.get_tracking_uri())
            if is_fabric_runtime() or logging_active:
                self.mlflow_integration = MLflowIntegration(
                    "automl", mlflow_exp_name, extra_tag=self.autolog_extra_tag, only_history=not logging_active
                )
                self._mlflow_exp_name = self.mlflow_integration.experiment_name
        self._state._requested_estimators = estimator_list
        task.validate_data(
            self,
            self._state,
            X_train,
            y_train,
            dataframe,
            label,
            X_val,
            y_val,
            groups_val,
            groups,
        )
        self._search_states = {}  # key: estimator name; value: SearchState
        self._random = np.random.RandomState(RANDOM_SEED)
        seed = self._settings.get("seed", 20) if seed is None else seed
        self._seed = 20 if seed is None else seed
        self._learner_selector = learner_selector
        logger.info(f"task = {task}")
        self._split_type = self._state.task.decide_split_type(
            split_type,
            self._y_train_all,
            self._state.fit_kwargs,
            self._state.groups,
        )
        if X_val is not None:
            logger.info(f"Data split method: {self._split_type}")
        eval_method = self._decide_eval_method(eval_method, time_budget)
        self._state.eval_method = eval_method
        logger.info(f"Evaluation method: {eval_method}")
        self._state.cv_score_agg_func = cv_score_agg_func or self._settings.get("cv_score_agg_func")

        self._retrain_in_budget = retrain_full == "budget" and (eval_method == "holdout" and self._state.X_val is None)
        self._auto_augment = auto_augment
        self._allow_label_overlap = (
            self._settings.get("allow_label_overlap", True) if allow_label_overlap is None else allow_label_overlap
        )

        _sample_size_from_starting_points = {}
        if isinstance(starting_points, dict):
            for _estimator, _point_per_estimator in starting_points.items():
                if isinstance(_point_per_estimator, dict) and "FLAML_sample_size" in _point_per_estimator:
                    _sample_size_from_starting_points[_estimator] = _point_per_estimator["FLAML_sample_size"]
                elif _point_per_estimator and isinstance(_point_per_estimator, list):
                    _sample_size_set = {
                        config["FLAML_sample_size"] for config in _point_per_estimator if "FLAML_sample_size" in config
                    }
                    if _sample_size_set:
                        _sample_size_from_starting_points[_estimator] = min(_sample_size_set)
                    if len(_sample_size_set) > 1:
                        logger.warning(
                            "Using the min FLAML_sample_size of all the provided starting points for estimator {}. (Provided FLAML_sample_size are: {})".format(
                                _estimator, _sample_size_set
                            )
                        )

        if not sample and isinstance(starting_points, dict):
            assert (
                not _sample_size_from_starting_points
            ), "When subsampling is disabled, do not include FLAML_sample_size in the starting point."

        # Convert narrow NumPy integers before multiplying by the sampling factor.
        def sample_rows(rows):
            if isinstance(rows, np.integer):
                rows = int(rows)
            if use_spark and (type(rows) is not int or rows <= 0):
                raise ValueError("Spark sample sizes must be positive integers.")
            return rows

        if isinstance(min_sample_size, dict):
            min_sample_size = {key: sample_rows(rows) for key, rows in min_sample_size.items()}
        else:
            min_sample_size = sample_rows(min_sample_size)
        self._min_sample_size = {
            key: sample_rows(rows) for key, rows in _sample_size_from_starting_points.items()
        } or min_sample_size
        self._min_sample_size_input = min_sample_size
        self._explicit_validation = X_val is not None
        self._n_splits = n_splits
        if (
            voting is not None
            and task.is_classification()
            and eval_method == "holdout"
            and self._state.X_val is None
            and self._split_type in ("uniform", "stratified")
        ):
            _, counts = np.unique(self._y_train_all, return_counts=True)
            if np.any(counts < 2):
                raise ValueError(
                    "Caruana voting requires at least two rows per class for disjoint internal holdout "
                    "partitions. Provide separate validation data or more observations for the rare class."
                )
        self._prepare_data(eval_method, split_ratio, n_splits)
        if voting is not None and self._state.estimator_weights:
            raise ValueError("Caruana voting requires common sample_weight across learners.")

        # infer the signature of the input/output data
        if self.mlflow_integration is not None:
            self.estimator_signature = infer_signature(self._state.X_train, self._state.y_train)
            self.pipeline_signature = infer_signature(X_train, y_train, dataframe, label)

        # TODO pull this to task as decide_sample_size
        # Ranking and cross-validation always use all the training rows.
        self._sample = bool(sample and not task.is_rank() and eval_method != "cv")
        if self._sample and not isinstance(self._min_sample_size, dict):
            # Sample sizes given per estimator are used as they are.
            self._sample = bool(self._min_sample_size * SAMPLE_MULTIPLY_FACTOR < self._state.data_size[0])

        # Validate metric parameter before processing
        self._validate_metric_parameter(metric, allow_auto=True)

        metric = task.default_metric(metric)
        if isinstance(metric, str) and task.is_multiclass() and metric in BINARY_ONLY_METRICS:
            # these metrics raise for multiclass labels, which would make every trial's loss inf
            raise ValueError(
                f"metric='{metric}' only supports binary classification, but the labels have more than "
                "two classes. Use e.g. 'roc_auc_ovr', 'roc_auc_ovo', 'micro_f1', 'macro_f1' or 'log_loss' instead."
            )
        if voting is not None:
            check_caruana_metric(metric, task)
            if (
                eval_method == "cv"
                and self._split_type == "stratified"
                and (metric.startswith("roc_auc") or metric == "ap")
                and np.unique(self._y_train_all, return_counts=True)[1].min() < n_splits
            ):
                raise ValueError(
                    f"Caruana voting with metric='{metric}' requires at least {n_splits} rows per class for "
                    f"{n_splits}-fold stratified cross-validation. Use fewer folds if each class has at least "
                    "two rows, choose metric='log_loss', or collect more observations for the rare class."
                )
        self._state.metric = metric

        # TODO pull this to task
        def is_to_reverse_metric(metric):
            if metric.startswith("ndcg"):
                return True, f"1-{metric}"
            if metric in [
                "r2",
                "accuracy",
                "roc_auc",
                "roc_auc_ovr",
                "roc_auc_ovo",
                "roc_auc_weighted",
                "roc_auc_ovr_weighted",
                "roc_auc_ovo_weighted",
                "f1",
                "ap",
                "micro_f1",
                "macro_f1",
            ]:
                return True, f"1-{metric}"
            if is_max_huggingface_metric(metric):
                return True, f"1-{metric}"
            return False, None

        if isinstance(metric, str):
            is_reverse, reverse_metric = is_to_reverse_metric(metric)
            if is_reverse:
                error_metric = reverse_metric
            else:
                error_metric = metric
        else:
            error_metric = "customized metric"
        logger.info(f"Minimizing error metric: {error_metric}")
        self._state.error_metric = error_metric

        is_spark_dataframe = isinstance(X_train, psDataFrame) or isinstance(dataframe, psDataFrame)
        estimator_list = task.default_estimator_list(estimator_list, is_spark_dataframe)

        if is_spark_dataframe and self._use_spark:
            # For spark dataframe, use_spark must be False because spark models are trained in parallel themselves
            self._use_spark = False
            logger.warning(
                "Spark dataframes support only spark.ml type models, which will be trained "
                "with spark themselves, no need to start spark trials in flaml. "
                "`use_spark` is set to False."
            )

        # When no search budget is specified
        if no_budget:
            max_iter = len(estimator_list)
            self._learner_selector = "roundrobin"
            if sample_is_none:
                self._sample = False
            if no_starting_points:
                starting_points = "data"
            logger.warning(
                "No search budget is provided via time_budget or max_iter."
                " Training only one model per estimator."
                " Zero-shot AutoML is used for certain tasks and estimators."
                " To tune hyperparameters for each estimator,"
                " please provide budget either via time_budget or max_iter."
            )
        elif max_iter is None:
            # set to a large number
            max_iter = 1000000
        self._state.retrain_final = (
            retrain_full is True
            and eval_method == "holdout"
            and (X_val is None or self._use_ray is not False)
            or eval_method == "cv"
            and (max_iter > 0 or retrain_full is True)
            or max_iter == 1
        )
        if self.mlflow_integration is not None and all(
            [self.mlflow_integration.parent_run_id is None, not self.mlflow_integration.only_history]
        ):
            # force not retrain if no active run
            self._state.retrain_final = False
        for estimator_name in estimator_list:
            self._choose_learner_class(estimator_name)
        # set up learner search space
        if isinstance(starting_points, str) and starting_points.startswith("data"):
            from flaml.default import suggest_config

            location = starting_points[5:]
            starting_points = {}
            for estimator_name in estimator_list:
                try:
                    configs = suggest_config(
                        self._state.task,
                        self._X_train_all,
                        self._y_train_all,
                        estimator_name,
                        location,
                        k=1,
                    )
                    starting_points[estimator_name] = [x["hyperparameters"] for x in configs]
                except FileNotFoundError:
                    pass
            try:
                learner = suggest_learner(
                    self._state.task,
                    self._X_train_all,
                    self._y_train_all,
                    estimator_list=estimator_list,
                    location=location,
                )
                if learner != estimator_list[0]:
                    estimator_list.remove(learner)
                    estimator_list.insert(0, learner)
            except FileNotFoundError:
                pass

        self._state.time_budget = time_budget
        starting_points = {} if starting_points == "static" else starting_points
        for estimator_name in estimator_list:
            estimator_class = self._state.learner_classes[estimator_name]
            estimator_class.init()
            this_estimator_kwargs = self._state.fit_kwargs_by_estimator.get(estimator_name)
            if this_estimator_kwargs:
                # make another shallow copy of the value (a dict obj), so user's fit_kwargs_by_estimator won't be updated
                this_estimator_kwargs = this_estimator_kwargs.copy()
                this_estimator_kwargs.update(
                    self._state.fit_kwargs
                )  # update the shallow copy of fit_kwargs to fit_kwargs_by_estimator
                _keep_own_gpu_request(this_estimator_kwargs, self._state.fit_kwargs_by_estimator[estimator_name])
                self._state.fit_kwargs_by_estimator[
                    estimator_name
                ] = this_estimator_kwargs  # set self._state.fit_kwargs_by_estimator[estimator_name] to the update, so only self._state.fit_kwargs_by_estimator will be updated
            else:
                self._state.fit_kwargs_by_estimator[estimator_name] = self._state.fit_kwargs

            self._search_states[estimator_name] = SearchState(
                learner_class=estimator_class,
                # data_size=self._state.data_size,
                data=self._state.X_train,
                task=self._state.task,
                starting_point=starting_points.get(estimator_name),
                period=self._state.fit_kwargs.get(
                    "period"
                ),  # NOTE: this is after kwargs is updated to fit_kwargs_by_estimator
                custom_hp=custom_hp and custom_hp.get(estimator_name),
                max_iter=max_iter / len(estimator_list) if self._learner_selector == "roundrobin" else max_iter,
                budget=self._state.time_budget,
                featurization=featurization,
                estimator_name=estimator_name,
                preserve_fixed_points=self._use_spark and len(estimator_list) == 1,
            )
            self._search_states[estimator_name].metric_constraints = self._metric_constraints or ()
        logger.info(f"List of ML learners in AutoML Run: {estimator_list}")
        self.estimator_list = estimator_list
        if self._has_fixed_spark_learner():
            if max_iter == 1 and eval_method == "holdout" and retrain_full is not True:
                self._state.retrain_final = False
            if isinstance(self._min_sample_size, dict):
                fallback = MIN_SAMPLE_TRAIN if isinstance(min_sample_size, dict) else min_sample_size
                self._min_sample_size = self._min_sample_size.get(estimator_list[0], fallback)
                self._sample = (
                    sample
                    and not task.is_rank()
                    and eval_method != "cv"
                    and self._min_sample_size * SAMPLE_MULTIPLY_FACTOR < self._state.data_size[0]
                )
            if X_val is not None and retrain_full is True:
                # An explicit validation set precludes a later refit.
                self._sample = False
        self._active_estimators = estimator_list.copy()
        self._ensemble = ensemble
        if voting is not None:
            if max_iter < 2:
                raise ValueError("Caruana voting requires max_iter >= 2 for validation.")
            voting["iterations"] = min(voting["iterations"], max_iter)
        self._caruana_options = voting
        self._max_iter = max_iter
        self._mem_thres = mem_thres
        self._pred_time_limit = pred_time_limit
        self._state.train_time_limit = train_time_limit
        self._log_type = log_type
        self.split_ratio = split_ratio
        self._state.model_history = model_history
        self._hpo_method = (
            hpo_method
            if hpo_method != "auto"
            else (
                "bs"
                if n_concurrent_trials > 1
                or (self._use_ray is not False or self._use_spark)
                and len(estimator_list) > 1
                else "cfo"
            )
        )
        resolved_settings = locals()
        self._automl_user_configurations = {
            key: resolved_settings.get(key, self._settings.get(key))
            for key in getattr(self, "_setting_keys", _AUTOML_SETTING_KEYS)
            if key in resolved_settings or key in self._settings
        }
        self._automl_user_configurations.update(
            task=self._state.task.name,
            metric=self._state.metric,
            eval_method=self._state.eval_method,
            metric_constraints=self._metric_constraints,
            cv_score_agg_func=self._state.cv_score_agg_func,
            seed=self._seed,
            preserve_checkpoint=self.preserve_checkpoint,
            free_mem_ratio=self._state.free_mem_ratio,
            allow_label_overlap=self._allow_label_overlap,
            learner_selector=self._learner_selector,
            sample=self._sample,
            featurization=self._featurization,
            hpo_method=self._hpo_method,
            use_spark=self._use_spark,
            use_ray=self._use_ray,
            skip_transform=self._skip_transform,
            mlflow_logging=self._mlflow_logging,
            fit_kwargs_by_estimator={
                name: sorted(values) if isinstance(values, dict) else []
                for name, values in fit_kwargs_by_estimator.items()
            },
        )
        if log_file_name:
            with training_log_writer(log_file_name, append_log) as save_helper:
                self._training_log = save_helper
                self._search()
        else:
            self._training_log = None
            self._search()
        logged_metric = self._state.metric if isinstance(self._state.metric, str) else "<function custom_metric>"
        logged_split = self._split_type if isinstance(self._split_type, str) else "custom_split"
        logged_learners = [name if name in task.estimators else "custom_learner" for name in estimator_list]
        kusto_logger.info(
            f"task: {task}, Data size: {self.data_size_full}, Spark dataframe: {is_spark_dataframe}, "
            f"min_sample_size: {self._min_sample_size}, metric: {logged_metric}, max_iter: {max_iter}, "
            f"Data split method: {logged_split}, Split ratio: {self.split_ratio}, Evaluation method: {eval_method}, "
            f"List of ML learners in AutoML Run: {logged_learners}, "
            f"AutoML search completed: row_count={self.data_size_full}, "
            f"learner_count={len(estimator_list)}, spark_data={bool(is_spark_dataframe)}, "
            f"custom_metric={not isinstance(self._state.metric, str)}, "
            f"custom_split={not isinstance(self._split_type, str)}"
        )
        if self._best_estimator:
            logger.info("fit succeeded")
            logger.info(f"Time taken to find the best model: {self._time_taken_best_iter}")
            kusto_logger.info(f"Time taken to find the best model: {self._time_taken_best_iter}")
            if (
                self._hpo_method in ("cfo", "bs")
                and self._state.time_budget > 0
                and (self._time_taken_best_iter >= self._state.time_budget * 0.7)
                and not all(
                    state.search_alg and state.search_alg.searcher.is_ls_ever_converged
                    for state in self._search_states.values()
                )
            ):
                logger.warning(
                    "Time taken to find the best model is {:.0f}% of the "
                    "provided time budget and not all estimators' hyperparameter "
                    "search converged. Consider increasing the time budget.".format(
                        self._time_taken_best_iter / self._state.time_budget * 100
                    )
                )

        if not keep_search_state:
            # release space
            self._state.estimator_weights = None
            del self._X_train_all, self._y_train_all, self._state.kf
            del self._state.X_train, self._state.X_train_all, self._state.X_val
            del self._state.y_train, self._state.y_train_all, self._state.y_val
            del (
                self._sample_weight_full,
                self._state.fit_kwargs_by_estimator,
                self._state.fit_kwargs,
            )  # NOTE: this is after kwargs is updated to fit_kwargs_by_estimator
            del self._state.groups, self._state.groups_all, self._state.groups_val
        logger.setLevel(old_level)
        kusto_logger.info("AutoML.fit() finished.")

    def _has_fixed_spark_learner(self):
        return (
            self._use_spark
            and len(self.estimator_list) == 1
            and self._search_states[self.estimator_list[0]].fixed_spark
        )

    def _fixed_spark_fits_memory(self, config):
        resampling = getattr(self._state.task, "_resampler", None) is not None
        return size(self._state.learner_classes, config, resampling=resampling) <= self._mem_thres

    def _fixed_spark_points(self, *, direct=False):
        from itertools import chain

        from flaml.automl.model import RandomForestEstimator
        from flaml.tune.searcher.variant_generator import has_unresolved_values

        name = self.estimator_list[0]
        learner = self._state.learner_classes[name]
        starts = self._search_states[name].fixed_spark_starts
        seen = set()
        rows = self.data_size_full if direct else self.min_resource or self._state.data_size[0]
        sizes = {rows}
        if self._state.retrain_final:
            sizes.add(self.data_size_full)

        def eligible(candidate):
            variants = _fixed_grid_variants(candidate)
            while self._state.time_budget < 0 or time.time() - self._start_time_flag < self._state.time_budget:
                config = next(variants, None)
                if config is None:
                    return
                point = dict(config, learner=name, FLAML_sample_size=rows)
                normalized = point
                if isinstance(learner, type) and issubclass(learner, RandomForestEstimator) and "max_leaves" in point:
                    normalized = point.copy()
                    normalized.setdefault("max_leaf_nodes", normalized.pop("max_leaves"))
                key = _fixed_point_key(normalized)
                if key in seen:
                    yield None
                    continue
                if not all(self._fixed_spark_fits_memory(dict(point, FLAML_sample_size=n)) for n in sizes):
                    logger.warning("Rejected fixed Spark configuration exceeding mem_thres=%s", self._mem_thres)
                    yield None
                    continue
                seen.add(key)
                yield point

        # Relax defaults first, but keep every explicit choice until each start has had a turn.
        remaining = []
        for initial, explicit, candidate in starts:
            variants = eligible(explicit)
            preferred = chain(eligible(initial), variants) if initial is not explicit else variants
            for point in preferred:
                yield point
                if point is not None:
                    break
            if explicit is candidate:
                remaining.append(variants)
            elif has_unresolved_values(candidate):
                remaining.append(eligible(candidate))
        for variants in remaining:
            yield from variants

    def _check_fixed_spark_result(self, result):
        config = result["config"].copy()
        if not self._sample:
            config.pop("FLAML_sample_size", None)
        result["config"] = config
        # Rejected AutoFE trials have no custom metrics and cannot be selected.
        if not np.isfinite(result["val_loss"]):
            result["val_loss"] = np.inf
            return
        trained = result.get("trained_estimator")
        iteration = getattr(trained, "ITER_HP", None)
        if self._state.retrain_final and iteration and trained.params.get(iteration):
            refit = dict(config, FLAML_sample_size=self.data_size_full)
            refit[iteration] = trained.params[iteration]
            if not self._fixed_spark_fits_memory(refit):
                logger.warning("Rejected fixed Spark result exceeding mem_thres=%s at refit", self._mem_thres)
                result["val_loss"] = np.inf
                return
        metrics = result.get("metric_for_logging")
        for constraint in self.metric_constraints:
            name, sign, threshold, *skip = constraint
            if (
                name == "pred_time"
                and not skip
                and callable(self._state.metric)
                and (not isinstance(metrics, dict) or name not in metrics)
            ):
                result["val_loss"] = np.inf
                return
            violation = _metric_constraint_violations(result, [constraint])[0] if sign in ("<=", ">=") else None
            if violation is None:
                raise ValueError(f"Invalid or missing metric constraint: {name} {sign} {threshold}")
            if violation > 0:
                result["val_loss"] = np.inf
                return

    def _search_parallel(self):
        if self._use_ray is not False:
            try:
                from ray import __version__ as ray_version

                assert ray_version >= "1.10.0"
                if ray_version.startswith("1."):
                    from ray.tune.suggest import ConcurrencyLimiter
                else:
                    from ray.tune.search import ConcurrencyLimiter
                import ray
            except (ImportError, AssertionError):
                raise ImportError("use_ray=True requires installation of ray. " "Please run pip install flaml[ray]")
        else:
            from flaml.tune.searcher.suggestion import ConcurrencyLimiter

        space = self.search_space
        fixed_learner = self._has_fixed_spark_learner()
        num_samples = self._max_iter
        hpo_method = self._hpo_method
        if fixed_learner and hpo_method in ("cfo", "grid", "bs", "optuna", "random"):
            points = self._fixed_spark_points()
            search_alg = _FixedSparkSearch(points)
        elif hpo_method in ("cfo", "grid"):
            from flaml import CFO as SearchAlgo
        elif "bs" == hpo_method:
            from flaml import BlendSearch as SearchAlgo
        elif "random" == hpo_method:
            from flaml import RandomSearch as SearchAlgo
        elif "optuna" == hpo_method:
            if self._use_ray is not False:
                try:
                    from ray import __version__ as ray_version

                    assert ray_version >= "1.10.0"
                    if ray_version.startswith("1."):
                        from ray.tune.suggest.optuna import OptunaSearch as SearchAlgo
                    else:
                        from ray.tune.search.optuna import OptunaSearch as SearchAlgo
                except (ImportError, AssertionError):
                    from flaml.tune.searcher.suggestion import (
                        OptunaSearch as SearchAlgo,
                    )
            else:
                from flaml.tune.searcher.suggestion import OptunaSearch as SearchAlgo
        else:
            raise NotImplementedError(
                f"hpo_method={self._hpo_method} is not recognized. " "'auto', 'cfo' and 'bs' are supported."
            )
        self._state.time_from_start = time.time() - self._start_time_flag
        time_budget_s = self._state.time_budget - self._state.time_from_start if self._state.time_budget >= 0 else None
        if not fixed_learner and hpo_method != "optuna":
            min_resource = self.min_resource
            if isinstance(min_resource, dict):
                _min_resource_set = set(min_resource.values())
                min_resource_all_estimator = min(_min_resource_set)
                if len(_min_resource_set) > 1:
                    logger.warning(
                        "Using the min FLAML_sample_size of all the provided starting points as the starting sample size in the case of parallel search."
                    )
            else:
                min_resource_all_estimator = min_resource
            estimate_size = partial(
                size, self._state.learner_classes, resampling=getattr(self._state.task, "_resampler", None) is not None
            )
            search_alg = SearchAlgo(
                metric="val_loss",
                space=space,
                low_cost_partial_config=self.low_cost_partial_config,
                points_to_evaluate=self.points_to_evaluate,
                cat_hp_cost=self.cat_hp_cost,
                resource_attr=self.resource_attr,
                min_resource=min_resource_all_estimator,
                max_resource=self.max_resource,
                config_constraints=[(estimate_size, "<=", self._mem_thres)],
                metric_constraints=self.metric_constraints,
                seed=self._seed,
                time_budget_s=time_budget_s,
                num_samples=num_samples,
                allow_empty_config=True,
            )
        elif not fixed_learner:
            # if self._hpo_method is optuna, sometimes the search space and the initial config dimension do not match
            # need to remove the extra keys from the search space to be consistent with the initial config
            converted_space = SearchAlgo.convert_search_space(space)

            removed_keys = set(space.keys()).difference(converted_space.keys())
            new_points_to_evaluate = []
            for idx in range(len(self.points_to_evaluate)):
                r = self.points_to_evaluate[idx].copy()
                for each_key in removed_keys:
                    r.pop(each_key)
                new_points_to_evaluate.append(r)

            search_alg = SearchAlgo(
                metric="val_loss",
                mode="min",
                points_to_evaluate=[p for p in new_points_to_evaluate if len(p) == len(converted_space)],
            )
        search_alg = ConcurrencyLimiter(search_alg, self._n_concurrent_trials)
        resources_per_trial = self._state.resources_per_trial

        if self._use_spark:
            # use spark as parallel backend
            mlflow_log_latency = 0
            if self.mlflow_integration is not None and not self.mlflow_integration.only_history:
                mlflow_log_latency = get_mlflow_log_latency(
                    model_history=self._state.model_history and self.mlflow_integration._do_log_model
                )
            (
                logger.info(f"Estimated mlflow_log_latency: {mlflow_log_latency} seconds.")
                if mlflow_log_latency > 0
                else None
            )
            analysis = tune.run(
                self.trainable,
                search_alg=search_alg,
                config=space,
                metric="val_loss",
                mode="min",
                time_budget_s=time_budget_s,
                num_samples=num_samples,
                verbose=max(self.verbose - 2, 0),
                use_ray=False,
                use_spark=True,
                force_cancel=self._force_cancel,
                mlflow_exp_name=self._mlflow_exp_name,
                automl_info=(mlflow_log_latency, self._log_type),  # pass automl info to tune.run
                extra_tag=self.autolog_extra_tag,
                # raise_on_failed_trial=False,
                # keep_checkpoints_num=1,
                # checkpoint_score_attr="min-val_loss",
            )
        else:
            # use ray as parallel backend
            analysis = ray.tune.run(
                self.trainable,
                search_alg=search_alg,
                config=space,
                metric="val_loss",
                mode="min",
                resources_per_trial=resources_per_trial,
                time_budget_s=time_budget_s,
                num_samples=self._max_iter,
                verbose=max(self.verbose - 2, 0),
                raise_on_failed_trial=False,
                keep_checkpoints_num=1,
                checkpoint_score_attr="min-val_loss",
                **self._use_ray if isinstance(self._use_ray, dict) else {},
            )
        # logger.info([trial.last_result for trial in analysis.trials])
        trials = sorted(
            (
                trial
                for trial in analysis.trials
                if getattr(trial, "status", None) != "ERROR"
                and trial.last_result
                and trial.last_result.get("wall_clock_time") is not None
            ),
            key=lambda x: x.last_result["wall_clock_time"],
        )
        for self._track_iter, trial in enumerate(trials):
            result = trial.last_result
            better = False
            if result:
                if fixed_learner:
                    self._check_fixed_spark_result(result)
                config = result["config"]
                estimator = config.get("ml", config)["learner"]
                search_state = self._search_states[estimator]
                self._update_search_state(search_state, result, 0)
                wall_time = result.get("wall_clock_time")
                if wall_time is not None:
                    self._state.time_from_start = wall_time
                self._iter_per_learner[estimator] += 1
                if search_state.sample_size == self._state.data_size[0]:
                    if not self._fullsize_reached:
                        self._fullsize_reached = True
                if self._improves_best(search_state):
                    self._state.best_loss = search_state.best_loss
                    self._state.best_feasible = search_state.best_feasible
                    self._best_estimator = estimator
                    self._config_history[self._track_iter] = (
                        self._best_estimator,
                        config,
                        self._time_taken_best_iter,
                    )
                    self._trained_estimator = search_state.trained_estimator
                    self._best_iteration = self._track_iter
                    self._time_taken_best_iter = self._state.time_from_start
                    better = True
                    self._search_states[estimator].best_config = config
                if better or self._log_type == "all":
                    self._log_trial(search_state, estimator)
                if self.mlflow_integration:
                    self.mlflow_integration.record_state(
                        self, search_state, estimator, better or self._log_type == "all"
                    )

    def _log_trial(self, search_state, estimator):
        if self._training_log:
            training_info = None
            if isinstance(self._state.X_train, TimeSeriesDataset):
                dataset = self._state.X_train
                training_info = {
                    "eval_method": self._state.eval_method,
                    "training_size": len(dataset.train_data),
                }
                if self._state.task.is_ts_forecastpanel():
                    training_info["time_idx_cutoff"] = int(dataset.train_data[dataset.time_idx].max())
                    training_info["group_sorted"] = getattr(self._state, "_panel_group_sorted", False)
                else:
                    training_info["training_end_time"] = pd.Timestamp(
                        dataset.train_data[dataset.time_col].iloc[-1]
                    ).isoformat()
            elif self._has_fixed_spark_learner() and isinstance(self._split_type, str):
                training_info = {
                    "eval_method": self._state.eval_method,
                    "split_type": self._split_type,
                    "split_ratio": self.split_ratio,
                    "n_splits": self._n_splits,
                    "explicit_validation": self._explicit_validation,
                    "auto_augment": self._auto_augment,
                    "allow_label_overlap": self._allow_label_overlap
                    and getattr(self._state.task, "_resampler", None) is None,
                }
            self._training_log.append(
                self._iter_per_learner[estimator],
                search_state.metric_for_logging,
                search_state.trial_time,
                self._state.time_from_start,
                search_state.val_loss,
                search_state.config,
                estimator,
                search_state.sample_size,
                **({"training_info": training_info} if training_info is not None else {}),
                **(
                    {"metric_constraints_satisfied": search_state.metric_constraints_satisfied}
                    if search_state.metric_constraints
                    else {}
                ),
            )

    def _search_sequential(self, caruana=None):
        try:
            from ray import __version__ as ray_version

            assert ray_version >= "1.10.0"
            if ray_version.startswith("1."):
                from ray.tune.suggest import ConcurrencyLimiter
            else:
                from ray.tune.search import ConcurrencyLimiter
        except (ImportError, AssertionError):
            from flaml.tune.searcher.suggestion import ConcurrencyLimiter
        if self._hpo_method in ("cfo", "grid"):
            from flaml import CFO as SearchAlgo
        elif "optuna" == self._hpo_method:
            try:
                from ray import __version__ as ray_version

                assert ray_version >= "1.10.0"
                if ray_version.startswith("1."):
                    from ray.tune.suggest.optuna import OptunaSearch as SearchAlgo
                else:
                    from ray.tune.search.optuna import OptunaSearch as SearchAlgo
            except (ImportError, AssertionError):
                from flaml.tune.searcher.suggestion import OptunaSearch as SearchAlgo
        elif "bs" == self._hpo_method:
            from flaml import BlendSearch as SearchAlgo
        elif "random" == self._hpo_method:
            from flaml.tune.searcher import RandomSearch as SearchAlgo
        elif "cfocat" == self._hpo_method:
            from flaml.tune.searcher.cfo_cat import CFOCat as SearchAlgo
        else:
            raise NotImplementedError(
                f"hpo_method={self._hpo_method} is not recognized. " "'cfo' and 'bs' are supported."
            )

        est_retrain_time = next_trial_time = 0
        best_config_sig = None
        better = True  # whether we find a better model in one trial
        for self._track_iter in range(self._max_iter):
            if self._estimator_index is None:
                estimator = self._active_estimators[0]
            else:
                estimator = self._select_estimator(self._active_estimators)
                if not estimator:
                    break
            logger.info(f"iteration {self._track_iter}, current learner {estimator}")
            search_state = self._search_states[estimator]
            self._state.time_from_start = time.time() - self._start_time_flag
            time_left = self._state.time_budget - self._state.time_from_start
            budget_left = (
                time_left
                if not self._retrain_in_budget
                or better
                or (not self.best_estimator)
                or self._search_states[self.best_estimator].sample_size < self._state.data_size[0]
                else time_left - est_retrain_time
            )
            if not search_state.search_alg:
                search_state.training_function = partial(
                    AutoMLState._compute_with_config_base,
                    state=self._state,
                    estimator=estimator,
                )
                search_space = search_state.search_space
                if self._sample:
                    resource_attr = "FLAML_sample_size"
                    min_resource = (
                        self._min_sample_size[estimator]
                        if isinstance(self._min_sample_size, dict) and estimator in self._min_sample_size
                        else self._min_sample_size_input
                    )
                    max_resource = self._state.data_size[0]
                else:
                    resource_attr = min_resource = max_resource = None
                learner_class = self._state.learner_classes.get(estimator)
                if "grid" == self._hpo_method:  # for synthetic exp only
                    points_to_evaluate = []
                    space = search_space
                    keys = list(space.keys())
                    domain0, domain1 = space[keys[0]], space[keys[1]]
                    for x1 in range(domain0.lower, domain0.upper + 1):
                        for x2 in range(domain1.lower, domain1.upper + 1):
                            points_to_evaluate.append(
                                {
                                    keys[0]: x1,
                                    keys[1]: x2,
                                }
                            )
                    self._max_iter_per_learner = len(points_to_evaluate)
                    low_cost_partial_config = None
                else:
                    points_to_evaluate = search_state.init_config.copy()

                    low_cost_partial_config = search_state.low_cost_partial_config
                time_budget_s = (
                    min(budget_left, self._state.train_time_limit or np.inf) if self._state.time_budget >= 0 else None
                )
                if self._hpo_method in ("bs", "cfo", "grid", "cfocat", "random"):
                    estimate_size = learner_class.size
                    if getattr(self._state.task, "_resampler", None) is not None:
                        estimate_size = partial(_learner_size, learner_class, resampling=True)
                    algo = SearchAlgo(
                        metric="val_loss",
                        mode="min",
                        space=search_space,
                        points_to_evaluate=points_to_evaluate,
                        low_cost_partial_config=low_cost_partial_config,
                        cat_hp_cost=search_state.cat_hp_cost,
                        resource_attr=resource_attr,
                        min_resource=min_resource,
                        max_resource=max_resource,
                        config_constraints=[(estimate_size, "<=", self._mem_thres)],
                        metric_constraints=self.metric_constraints,
                        seed=self._seed,
                        allow_empty_config=True,
                        time_budget_s=time_budget_s,
                        num_samples=self._max_iter,
                    )
                else:
                    # if self._hpo_method is optuna, sometimes the search space and the initial config dimension do not match
                    # need to remove the extra keys from the search space to be consistent with the initial config
                    converted_space = SearchAlgo.convert_search_space(search_space)
                    removed_keys = set(search_space.keys()).difference(converted_space.keys())
                    new_points_to_evaluate = []
                    for idx in range(len(points_to_evaluate)):
                        r = points_to_evaluate[idx].copy()
                        for each_key in removed_keys:
                            r.pop(each_key)
                        new_points_to_evaluate.append(r)
                    points_to_evaluate = new_points_to_evaluate

                    algo = SearchAlgo(
                        metric="val_loss",
                        mode="min",
                        space=search_space,
                        points_to_evaluate=[p for p in points_to_evaluate if len(p) == len(search_space)],
                    )
                search_state.search_alg = ConcurrencyLimiter(algo, max_concurrent=1)
                # search_state.search_alg = algo
            else:
                search_space = None
                if self._hpo_method in ("bs", "cfo", "cfocat"):
                    search_state.search_alg.searcher.set_search_properties(
                        metric=None,
                        mode=None,
                        metric_target=self._state.best_loss,
                    )
            if caruana is not None:
                # A failed or cancelled trial may have evaluated only some folds.
                caruana.pending.clear()
            start_run_time = time.time()
            analysis = tune.run(
                search_state.training_function,
                search_alg=search_state.search_alg,
                time_budget_s=time_budget_s,
                verbose=max(self.verbose - 3, 0),
                use_ray=False,
                use_spark=False,
                force_cancel=self._force_cancel,
                mlflow_exp_name=self._mlflow_exp_name,
                automl_info=(0,),  # pass automl info to tune.run
                extra_tag=self.autolog_extra_tag,
            )
            time_used = time.time() - start_run_time
            better = False
            (
                logger.debug(f"result in automl: {analysis.trials}, {analysis.trials[-1].last_result}")
                if analysis.trials
                else logger.debug("result in automl: [], None")
            )
            if (
                analysis.trials
                and getattr(analysis.trials[-1], "status", None) != "ERROR"
                and analysis.trials[-1].last_result
            ):
                result = analysis.trials[-1].last_result
                self._update_search_state(search_state, result, time_used)
                if caruana is not None:
                    caruana.add_trial(estimator, AutoMLState.sanitize(search_state.config), search_state.val_loss)
                if self._estimator_index is None:
                    # update init eci estimate
                    eci_base = search_state.init_eci
                    self._eci.append(search_state.estimated_cost4improvement)
                    for e in self.estimator_list[1:]:
                        self._eci.append(self._search_states[e].init_eci / eci_base * self._eci[0])
                    self._estimator_index = 0
                    min_budget = max(10 * self._eci[0], sum(self._eci))
                    max_budget = 10000 * self._eci[0]
                    if search_state.sample_size:
                        ratio = search_state.data_size[0] / search_state.sample_size
                        min_budget *= ratio
                        max_budget *= ratio
                    logger.info(
                        f"Estimated sufficient time budget={max_budget:.0f}s."
                        f" Estimated necessary time budget={min_budget:.0f}s."
                    )
                wall_time = result.get("wall_clock_time")
                if wall_time is not None:
                    self._state.time_from_start = wall_time
                # logger.info(f"{self._search_states[estimator].sample_size}, {data_size}")
                if search_state.sample_size == self._state.data_size[0]:
                    self._iter_per_learner_fullsize[estimator] += 1
                    self._fullsize_reached = True
                self._iter_per_learner[estimator] += 1
                if self._improves_best(search_state):
                    best_config_sig = estimator + search_state.get_hist_config_sig(
                        self.data_size_full, search_state.best_config
                    )
                    self._state.best_loss = search_state.best_loss
                    self._state.best_feasible = search_state.best_feasible
                    self._best_estimator = estimator
                    est_retrain_time = (
                        search_state.est_retrain_time(self.data_size_full)
                        if (best_config_sig not in self._retrained_config)
                        else 0
                    )
                    self._config_history[self._track_iter] = (
                        estimator,
                        search_state.best_config,
                        self._state.time_from_start,
                    )
                    if self._trained_estimator:
                        retained = self._state.model_history and any(
                            state.trained_estimator is self._trained_estimator for state in self._search_states.values()
                        )
                        if not retained:
                            self._trained_estimator.cleanup()
                        del self._trained_estimator
                        self._trained_estimator = None
                    if not self._state.retrain_final:
                        self._trained_estimator = search_state.trained_estimator
                    self._best_iteration = self._track_iter
                    self._time_taken_best_iter = self._state.time_from_start
                    better = True
                    next_trial_time = search_state.time2eval_best
                if (
                    search_state.trained_estimator
                    and not self._state.model_history
                    and search_state.trained_estimator != self._trained_estimator
                ):
                    search_state.trained_estimator.cleanup()
                if better or self._log_type == "all":
                    self._log_trial(search_state, estimator)
                if self.mlflow_integration:
                    self.mlflow_integration.record_state(
                        self, search_state, estimator, better or self._log_type == "all"
                    )

                logger.info(
                    " at {:.1f}s,\testimator {}'s best error={},\tbest estimator {}'s best error={}".format(
                        self._state.time_from_start,
                        estimator,
                        _format_loss(search_state.best_loss),
                        self._best_estimator,
                        _format_loss(self._state.best_loss),
                    )
                )
                if (
                    self._hpo_method in ("cfo", "bs")
                    and all(
                        state.search_alg and state.search_alg.searcher.is_ls_ever_converged
                        for state in self._search_states.values()
                    )
                    and (self._state.time_from_start > self._warn_threshold * self._time_taken_best_iter)
                ):
                    logger.warning(
                        "All estimator hyperparameters local search has "
                        "converged at least once, and the total search time "
                        f"exceeds {self._warn_threshold} times the time taken "
                        "to find the best model."
                    )
                    if self._early_stop:
                        logger.warning("Stopping search as early_stop is set to True.")
                        break
                    self._warn_threshold *= 10
            elif analysis.trials and getattr(analysis.trials[-1], "status", None) == "ERROR":
                logger.info(f"Trial failed for learner {estimator}; continuing its remaining configurations.")
            else:
                logger.info(f"stop trying learner {estimator}")
                if self._estimator_index is not None:
                    self._active_estimators.remove(estimator)
                    self._estimator_index -= 1
                search_state.search_alg.searcher._is_ls_ever_converged = True
            if (
                self._retrain_in_budget
                and best_config_sig
                and est_retrain_time
                and not better
                and self._search_states[self._best_estimator].sample_size == self._state.data_size[0]
                and (
                    est_retrain_time
                    <= self._state.time_budget - self._state.time_from_start
                    <= est_retrain_time + next_trial_time
                )
            ):
                state = self._search_states[self._best_estimator]
                self._trained_estimator, retrain_time = self._state._train_with_config(
                    self._best_estimator,
                    state.best_config,
                    self.data_size_full,
                )
                logger.info(f"retrain {self._best_estimator} for {retrain_time:.1f}s")
                self._retrained_config[best_config_sig] = state.best_config_train_time = retrain_time
                est_retrain_time = 0
            self._state.time_from_start = time.time() - self._start_time_flag
            if self._state.time_from_start >= self._state.time_budget >= 0 or not self._active_estimators:
                break
            if self._ensemble and self._best_estimator:
                time_left = self._state.time_budget - self._state.time_from_start
                time_ensemble = self._search_states[self._best_estimator].time2eval_best
                if time_left < time_ensemble < 2 * time_left:
                    break

    def _can_refit_fixed_spark(self):
        if not self._retrain_in_budget or not self._has_fixed_spark_learner():
            return False
        config = dict(self._selected.best_config, learner=self._best_estimator, FLAML_sample_size=self.data_size_full)
        if not self._fixed_spark_fits_memory(config):
            logger.warning("Skipping budgeted Spark refit exceeding mem_thres=%s", self._mem_thres)
            return False
        return True

    def _search(self):
        caruana = None
        if self._caruana_options is not None:
            caruana = CaruanaSelection(self._state, **self._caruana_options)
        # initialize the search_states
        self._eci = []
        self._state.best_loss = float("+inf")
        self._state.best_feasible = False
        self._state.time_from_start = 0
        self._estimator_index = None
        self._best_iteration = 0
        self._time_taken_best_iter = 0
        self._config_history = {}
        self._max_iter_per_learner = 10000
        self._iter_per_learner = {e: 0 for e in self.estimator_list}
        self._iter_per_learner_fullsize = {e: 0 for e in self.estimator_list}
        self._fullsize_reached = False
        self._trained_estimator = None
        # Publish the prepared axis only once the previous model is discarded.
        # Setup errors before search must not relabel the still-installed model.
        self._classes = self._state.native_classes
        self._best_estimator = None
        self._retrained_config = {}
        self._warn_threshold = 10
        self._selected = None
        self.modelcount = 0
        if self._max_iter < 2 and self.estimator_list and self._state.retrain_final:
            # when max_iter is 1, no need to search
            if self._metric_constraints:
                logger.warning("metric_constraints are not checked when max_iter < 2, as no search is run.")
            if self._has_fixed_spark_learner():
                points = self._fixed_spark_points(direct=True)
                point = next((point for point in points if point is not None), None)
                if point is None:
                    return
                self._search_states[self.estimator_list[0]].init_config = [AutoMLState.sanitize(point)]
            self.modelcount = self._max_iter
            self._max_iter = 0
            self._best_estimator = estimator = self.estimator_list[0]
            self._selected = state = self._search_states[estimator]
            state.best_config_sample_size = self._state.data_size[0]
            state.best_config = state.init_config[0] if state.init_config else {}
            self._track_iter = 0
            self._config_history[self._track_iter] = (estimator, state.best_config, self._state.time_from_start)
            self._best_iteration = self._track_iter
            state.val_loss = getattr(state, "val_loss", float("inf"))
            state.best_loss = getattr(state, "best_loss", float("inf"))
            state.config = getattr(state, "config", state.best_config.copy())
            state.metric_for_logging = getattr(state, "metric_for_logging", None)
            state.sample_size = getattr(state, "sample_size", self._state.data_size[0])
            state.learner_class = getattr(state, "learner_class", self._state.learner_classes.get(estimator))
            if hasattr(self, "mlflow_integration") and self.mlflow_integration:
                self.mlflow_integration.record_state(
                    automl=self,
                    search_state=state,
                    estimator=estimator,
                )
        elif caruana is not None:
            self._state.metric = caruana
            try:
                self._search_sequential(caruana)
            finally:
                self._state.metric = caruana.metric
        elif self._use_ray is False and self._use_spark is False:
            self._search_sequential()
        else:
            self._search_parallel()
        if self._metric_constraints and _is_valid_score(self._state.best_loss) and not self._state.best_feasible:
            logger.warning("No trial satisfied metric_constraints; the best model is chosen among all the trials.")
        # Add a checkpoint for the current best config to the log.
        if self._training_log:
            self._training_log.checkpoint()
        self._state.time_from_start = time.time() - self._start_time_flag
        if self._best_estimator:
            if self.mlflow_integration:
                self.mlflow_integration.log_automl(self)
                if mlflow.active_run() is None:
                    if self.mlflow_integration.parent_run_id is not None and self.mlflow_integration.autolog:
                        # ensure result of retrain autolog to parent run
                        mlflow.start_run(run_id=self.mlflow_integration.parent_run_id)
            self._selected = self._search_states[self._best_estimator]
            self.modelcount = sum(search_state.total_iter for search_state in self._search_states.values())
            if self._trained_estimator:
                logger.info(f"selected model: {self._trained_estimator.model}")
            estimators = []
            if self._ensemble and caruana is None and self._state.task in ("binary", "multiclass", "regression"):
                search_states = list(x for x in self._search_states.items() if x[1].best_config)
                search_states.sort(key=lambda x: _loss_order(x[1].best_feasible, x[1].best_loss))
                estimators = [
                    (
                        x[0],
                        x[1].learner_class(
                            task=self._state.task,
                            n_jobs=self._state.n_jobs,
                            **AutoMLState.sanitize(x[1].best_config),
                        ),
                    )
                    for x in search_states[:2]
                ]
                estimators += [
                    (
                        x[0],
                        x[1].learner_class(
                            task=self._state.task,
                            n_jobs=self._state.n_jobs,
                            **AutoMLState.sanitize(x[1].best_config),
                        ),
                    )
                    for x in search_states[2:]
                    if _to_exact(x[1].best_loss) < 4 * _to_exact(self._selected.best_loss)
                ]
                logger.info([(estimator[0], estimator[1].params) for estimator in estimators])
            if caruana is not None and not caruana.candidates:
                logger.warning("No valid predictions for Caruana voting. Using the best individual model.")
            if caruana is not None and caruana.candidates:
                self._trained_estimator = caruana.fit(self._state)
            elif len(estimators) > 1:
                if self._state.task.is_classification():
                    from sklearn.ensemble import StackingClassifier as Stacker
                else:
                    from sklearn.ensemble import StackingRegressor as Stacker
                if self._use_ray is not False:
                    import ray

                    n_cpus = _get_ray_n_cpus(ray)
                elif self._use_spark:
                    from flaml.tune.spark.utils import get_n_cpus

                    n_cpus = get_n_cpus()
                else:
                    n_cpus = os.cpu_count()
                ensemble_n_jobs = (
                    -self._state.n_jobs  # maximize total parallelization degree
                    if abs(self._state.n_jobs) == 1  # 1 and -1 correspond to min/max parallelization
                    else max(1, int(n_cpus / 2 / self._state.n_jobs))
                    # the total degree of parallelization = parallelization degree per estimator * parallelization degree of ensemble
                )
                if isinstance(self._ensemble, dict):
                    # Use the fitted winner if retained. After full retraining, None selects
                    # scikit-learn's LogisticRegression for classification or RidgeCV for regression.
                    final_estimator = self._ensemble.get("final_estimator", self._trained_estimator)
                    passthrough = self._ensemble.get("passthrough", True)
                    ensemble_n_jobs = self._ensemble.get("n_jobs", ensemble_n_jobs)
                else:
                    final_estimator = self._trained_estimator
                    passthrough = True

                # sklearn's stacking clones its members and fits them without fit kwargs: carry each one's own
                # GPU request along (fit_kwargs_by_estimator wins over the global setting, as in the search)
                def gpu_request(name):
                    kwargs = self._state.fit_kwargs_by_estimator.get(name) or self._state.fit_kwargs
                    return kwargs.get("gpu_per_trial")

                estimators = [(name, with_gpu_request(est, gpu_request(name))) for name, est in estimators]
                # a user-supplied final_estimator is not one of the searched learners: it gets the global request
                final_name = self._best_estimator if final_estimator is self._trained_estimator else None
                final_estimator = with_gpu_request(final_estimator, gpu_request(final_name))
                stacker = Stacker(
                    estimators,
                    final_estimator,
                    n_jobs=ensemble_n_jobs,
                    passthrough=passthrough,
                )
                sample_weight_dict = (
                    (self._sample_weight_full is not None) and {"sample_weight": self._sample_weight_full} or {}
                )
                for e in estimators:
                    e[1].__class__.init()
                import joblib

                try:
                    logger.info("Building ensemble with tuned estimators")
                    stacker.fit(
                        self._X_train_all,
                        self._y_train_all,
                        **sample_weight_dict,  # NOTE: _search is after kwargs is updated to fit_kwargs_by_estimator
                    )
                    logger.info(f"ensemble: {stacker}")
                    self._trained_estimator = stacker
                    self._trained_estimator.model = stacker
                except ValueError as e:
                    if passthrough:
                        logger.warning(
                            "Using passthrough=False for ensemble because the data contain categorical features."
                        )
                        stacker = Stacker(
                            estimators,
                            final_estimator,
                            n_jobs=self._state.n_jobs,
                            passthrough=False,
                        )
                        stacker.fit(
                            self._X_train_all,
                            self._y_train_all,
                            **sample_weight_dict,  # NOTE: _search is after kwargs is updated to fit_kwargs_by_estimator
                        )
                        logger.info(f"ensemble: {stacker}")
                        self._trained_estimator = stacker
                        self._trained_estimator.model = stacker
                    else:
                        raise e
                except joblib.externals.loky.process_executor.TerminatedWorkerError:
                    logger.error(
                        "No enough memory to build the ensemble."
                        " Please try increasing available RAM, decreasing n_jobs for ensemble, or disabling ensemble."
                    )
            elif self._state.retrain_final or self._can_refit_fixed_spark():
                # reset time budget for retraining
                if self._max_iter > 1 and not self._retrain_in_budget:
                    self._state.time_budget = -1
                if (
                    self._state.task.is_ts_forecast()
                    or self._trained_estimator is None
                    or self._trained_estimator.model is None
                    or (
                        self._state.time_budget < 0
                        or self._state.time_budget - self._state.time_from_start
                        > self._selected.est_retrain_time(self.data_size_full)
                    )
                    and (
                        self._selected.best_config_sample_size == self._state.data_size[0]
                        or self._has_fixed_spark_learner()
                    )
                ):
                    state = self._search_states[self._best_estimator]
                    (
                        self._trained_estimator,
                        retrain_time,
                    ) = self._state._train_with_config(
                        self._best_estimator,
                        state.best_config,
                        self.data_size_full,
                        is_retrain=True,
                    )
                    logger.info(f"retrain {self._best_estimator} for {retrain_time:.1f}s")
                    state.best_config_train_time = retrain_time
                    if self._trained_estimator:
                        logger.info(f"retrained model: {self._trained_estimator.model}")
                        logger.info(f"Auto Feature Engineering pipeline: {self._trained_estimator.autofe}")
                        if self.best_run_id is not None:
                            logger.info(f"Best MLflow run name: {self.best_run_name}")
                            logger.info(f"Best MLflow run id: {self.best_run_id}")
                else:
                    logger.warning("not retraining because the time budget is too small.")
            if self.mlflow_integration is not None:
                self.mlflow_integration.log_final_model(self)
        self.wait_futures()

    def _improves_best(self, search_state) -> bool:
        """Whether the best of search_state beats the best so far: one that satisfies
        the metric constraints beats one that doesn't, then the lower loss wins."""
        return _loss_order(search_state.best_feasible, search_state.best_loss) < _loss_order(
            self._state.best_feasible, self._state.best_loss
        )

    def _update_search_state(self, search_state, result, time_used):
        integration = self.mlflow_integration
        logged_result = {key: value for key, value in (result or {}).items() if key != "trained_estimator"}
        retain_model = bool(
            result
            and integration
            and integration.manual_log
            and integration._do_log_model
            and self._state.model_history
            and _is_valid_score(result["val_loss"])
            and (
                self._log_type == "all"
                # without the model, as SearchState.update checks it: a metric named trained_estimator
                # is then looked up in metric_for_logging
                or _loss_order(
                    satisfies_metric_constraints(logged_result, search_state.metric_constraints),
                    result["val_loss"],
                )
                < _loss_order(self._state.best_feasible, self._state.best_loss)
            )
        )
        if retain_model:
            integration.wait_model_futures()
        search_state.update(result, time_used, retain_trial_model=retain_model)

    def wait_futures(self):
        if self.mlflow_integration is not None:
            logger.debug("Collecting results from submitted record_state tasks")
            t1 = time.perf_counter()
            for future in as_completed(tuple(self.mlflow_integration.futures_log_model)):
                _task = self.mlflow_integration.futures_log_model.pop(future)
                try:
                    result = future.result()
                    logger.debug(f"Result for log_model task {_task}: {result}")
                except Exception as e:
                    logger.warning(f"Exception for log_model task {_task}: {e}")
                    kusto_logger.warning(
                        f"Exception for log_model task {_task}: {type(e).__name__}; "
                        f"Model artifact logging failed: {type(e).__name__}"
                    )
            for future in as_completed(tuple(self.mlflow_integration.futures)):
                _task = self.mlflow_integration.futures.pop(future)
                try:
                    result = future.result()
                    logger.debug(f"Result for record_state task {_task}: {result}")
                except Exception as e:
                    logger.warning(f"Exception for record_state task {_task}: {e}")
                    kusto_logger.warning(
                        f"Exception for record_state task {_task}: {type(e).__name__}; "
                        f"Trial-state logging failed: {type(e).__name__}"
                    )
            t2 = time.perf_counter()
            logger.debug(f"Collecting results from tasks submitted to executors costs {t2-t1} seconds.")
        else:
            logger.debug("No futures to wait for.")

    def __del__(self):
        if (
            hasattr(self, "_trained_estimator")
            and self._trained_estimator
            and hasattr(self._trained_estimator, "cleanup")
        ):
            if self.preserve_checkpoint is False:
                self._trained_estimator.cleanup()
            del self._trained_estimator

    def _select_estimator(self, estimator_list):
        if self._learner_selector == "roundrobin":
            self._estimator_index += 1
            if self._estimator_index == len(estimator_list):
                self._estimator_index = 0
            return estimator_list[self._estimator_index]
        min_estimated_cost, selected = np.inf, None
        inv = []
        untried_exists = False
        for i, estimator in enumerate(estimator_list):
            if estimator in self._search_states and (
                self._search_states[estimator].sample_size
            ):  # sample_size=None meaning no result
                search_state = self._search_states[estimator]
                if (
                    self._state.time_budget >= 0
                    and self._search_states[estimator].time2eval_best
                    > self._state.time_budget - self._state.time_from_start
                    or self._iter_per_learner_fullsize[estimator] >= self._max_iter_per_learner
                ):
                    inv.append(0)
                    continue
                estimated_cost = search_state.estimated_cost4improvement
                if search_state.sample_size < self._state.data_size[0] and self._state.time_budget >= 0:
                    estimated_cost = min(
                        estimated_cost,
                        search_state.time2eval_best
                        * min(
                            SAMPLE_MULTIPLY_FACTOR,
                            self._state.data_size[0] / search_state.sample_size,
                        ),
                    )
                # a custom loss can be of any real type, such as Decimal, which doesn't mix with the float times
                best_loss = _to_float(search_state.best_loss)
                gap = best_loss - _to_float(self._state.best_loss)
                if gap > 0 and not self._ensemble:
                    delta_loss = (_to_float(search_state.best_loss_old) - best_loss) or best_loss
                    delta_time = (search_state.total_time_used - search_state.time_best_found_old) or 1e-10
                    speed = delta_loss / delta_time
                    # differences of very large losses overflow, and inf / inf would be a NaN weight, with which
                    # no estimator is selected and the search ends
                    if speed and np.isfinite(speed):
                        estimated_cost = max(2 * gap / speed, estimated_cost)
                estimated_cost = estimated_cost or 1e-9
                inv.append(1 / estimated_cost)
            else:
                estimated_cost = self._eci[i]
                inv.append(0)
                untried_exists = True
            if estimated_cost < min_estimated_cost:
                min_estimated_cost = estimated_cost
                selected = estimator
        if untried_exists or not selected:
            state = self._search_states.get(selected)
            if not (state and state.sample_size):
                return selected
        s = sum(inv)
        p = self._random.rand()
        q = 0
        for i in range(len(inv)):
            if inv[i]:
                q += inv[i] / s
                if p < q:
                    return estimator_list[i]

    @property
    def automl_pipeline(self):
        """Return a detached fitted pipeline, or None when the model has no AutoFE."""
        if getattr(self.model, "autofe", None) is None or getattr(self.model, "_model", None) is None:
            return None
        return make_automl_pipeline(self, self.model)
