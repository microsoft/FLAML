# !
#  * Copyright (c) FLAML authors. All rights reserved.
#  * Licensed under the MIT License. See LICENSE file in the
#  * project root for license information.
import datetime
import functools
import inspect
import os
import sys
import time
from collections import defaultdict
from contextlib import closing, contextmanager
from contextvars import ContextVar
from importlib import import_module
from numbers import Number
from typing import Callable, Dict, List, NamedTuple, Optional, Tuple, Union

import numpy as np

try:
    from ray import __version__ as ray_version

    assert ray_version >= "1.10.0"
    from ray.tune.analysis import ExperimentAnalysis as EA
except (ImportError, AssertionError):
    ray_available = False
    from .analysis import ExperimentAnalysis as EA
else:
    ray_available = True
import logging

from flaml.fabric import is_fabric_runtime
from flaml.fabric.logger import init_kusto_logger
from flaml.fabric.telemetry import log_telemetry
from flaml.tune.spark.utils import PySparkOvertimeMonitor, check_spark

from ._objectives import (
    _check_metric_constraints,
    _is_valid_score,
    _lexico_best_index,
    _metric_constraint_violations,
    _same_metric_constraints,
    _with_lexico_defaults,
)
from .analysis import ExperimentAnalysis as LocalExperimentAnalysis
from .logger import logger, logger_formatter
from .result import (
    AUTO_RESULT_KEYS,
    CONFIG_PREFIX,
    DEFAULT_EXPERIMENT_INFO_KEYS,
    DEFAULT_METRIC,
    DONE,
    RESULT_DUPLICATE,
    SHOULD_CHECKPOINT,
)
from .trial import Trial, _copy_result

try:
    import mlflow
except ImportError:
    mlflow = None

try:
    from flaml.fabric.mlflow import MLflowIntegration, is_autolog_enabled

    internal_mlflow = True
except ImportError:
    internal_mlflow = False

is_log_telemetry_tune = True
kusto_logger = init_kusto_logger("flaml.tune")
_use_ray = True
_runner = None
_verbose = 0
_running_trial = None
_training_iteration = 0
_worker_report_context = ContextVar("flaml_worker_report_context", default=None)
_trial_run_context = ContextVar("flaml_trial_run_context", default=None)
_run_context = ContextVar("flaml_tune_run_context", default=None)

INCUMBENT_RESULT = "__incumbent_result__"
_MLFLOW_RUN_ID = "__flaml_mlflow_run_id"
_MLFLOW_REPORTED_METRICS = "__flaml_mlflow_reported_metrics"
_REPORT_METADATA = frozenset(
    (
        *AUTO_RESULT_KEYS,
        *DEFAULT_EXPERIMENT_INFO_KEYS,
        DONE,
        RESULT_DUPLICATE,
        SHOULD_CHECKPOINT,
        _MLFLOW_RUN_ID,
        _MLFLOW_REPORTED_METRICS,
        "warmup_time",
    )
)


def _reported_trial_metrics(result, metric=None):
    reported = result.get(_MLFLOW_REPORTED_METRICS)
    if isinstance(reported, dict):
        # Ray owns the accepted objective, including explicitly selected framework timing metrics.
        result = {**reported, metric: result[metric]} if metric in result else reported
    return {
        key: value
        for key, value in result.items()
        if key == metric
        or key not in _REPORT_METADATA
        and not key.startswith((CONFIG_PREFIX, _MLFLOW_REPORTED_METRICS + "/"))
    }


def _with_trial_provenance(result, attempt):
    if attempt is None:
        return result
    capture_metrics = attempt.get("capture_metrics", False)
    if isinstance(result, Number) and (capture_metrics or attempt["run_id"] is not None):
        result = {DEFAULT_METRIC: result}
    if isinstance(result, dict):
        metadata = {_MLFLOW_REPORTED_METRICS: _copy_result(result)} if capture_metrics else {}
        if attempt["run_id"] is not None:
            metadata[_MLFLOW_RUN_ID] = attempt["run_id"]
        if metadata:
            result = {**result, **metadata}
    return result


class _SparkTrialResult(NamedTuple):
    trial_id: str
    result: object
    last_report: Optional[dict]
    mlflow_run_id: Optional[str] = None
    elapsed_time: Optional[float] = None
    report_elapsed_time: Optional[float] = None


@contextmanager
def _capture_trial_run(trial_id, *, capture_metrics=False, backend=None):
    context = {
        "trial_id": str(trial_id) if trial_id is not None else None,
        "run_id": None,
        "capture_metrics": capture_metrics,
        "backend": backend,
    }
    token = _trial_run_context.set(context)
    try:
        yield context
    finally:
        _trial_run_context.reset(token)


def _evaluate_spark_trial(evaluation_function, config, trial_id, evaluation_kwargs):
    reports = {"last": None, "started": time.perf_counter(), "elapsed": None}
    token = _worker_report_context.set(reports)
    try:
        with _capture_trial_run(trial_id, backend="spark") as attempt:
            result = evaluation_function(config, **evaluation_kwargs)
            return _SparkTrialResult(
                trial_id,
                _copy_result(result),
                reports["last"],
                attempt["run_id"],
                time.perf_counter() - reports["started"],
                reports["elapsed"],
            )
    finally:
        _worker_report_context.reset(token)


def _report_trial_result(trial, result, *, elapsed_time=None):
    if elapsed_time is not None:
        result = dict(result) if isinstance(result, dict) else {DEFAULT_METRIC: result}
        result.setdefault("time_total_s", elapsed_time)
    try:
        if isinstance(result, dict):
            report(**result)
        else:
            report(_metric=result)
    except StopIteration:
        if not trial.is_finished():
            raise


def _finish_trial(trial, *, release_model_payload=False, runner=None):
    try:
        (_runner if runner is None else runner).stop_trial(trial)
    finally:
        callback_result = getattr(trial, "_last_callback_result", None)
        if release_model_payload and isinstance(callback_result, dict):
            callback_result.pop("trained_estimator", None)


def _fail_running_trials(primary_error, *, runner, release_model_payload=False):
    if runner is None:
        return
    running = getattr(runner, "running_trials", None)
    if running is None:
        trial = getattr(runner, "running_trial", None)
        running = [] if trial is None else [trial]
    first_error = None
    for trial in list(running):
        trial.set_status(Trial.ERROR)
        try:
            _finish_trial(trial, release_model_payload=release_model_payload, runner=runner)
        except BaseException as error:
            if first_error is None:
                first_error = error
            logger.exception("Failed to complete an abandoned trial.")
    if first_error is not None and primary_error is None:
        raise first_error


def _isolate_nested_reporting(function):
    @functools.wraps(function)
    def wrapped(*args, **kwargs):
        token = _worker_report_context.set(None)
        run_token = _trial_run_context.set(None)
        try:
            return function(*args, **kwargs)
        finally:
            _trial_run_context.reset(run_token)
            _worker_report_context.reset(token)

    return wrapped


def _ray_trial_id():
    for module_name, context_api in (
        ("ray.tune", True),
        ("ray.train", True),
        ("ray.air.session", False),
        ("ray.tune", False),
    ):
        try:
            source = import_module(module_name)
        except ImportError:
            continue
        if context_api:
            context = getattr(source, "get_context", None)
            if context is None:
                continue
            source = context()
        getter = getattr(source, "get_trial_id", None)
        if getter is not None:
            trial_id = getter()
            if trial_id is not None:
                return trial_id
    raise RuntimeError("Unable to identify the active Ray Tune trial with the installed Ray APIs.")


class _RayExperimentAnalysis(EA):
    best_run_id = None
    best_run_name = None

    def get_best_trial(self, metric=None, mode=None, scope="last", filter_nan_and_inf=True):
        return _constrained_best_trial(
            self.trials,
            getattr(self, "metric_constraints", None),
            lambda trials, warn=True: LocalExperimentAnalysis._best_trial_among(
                self, trials, metric, mode, scope, filter_nan_and_inf, warn
            ),
        )


def _satisfies_metric_constraints(result, metric_constraints) -> bool:
    """Whether a trial result reports a value satisfying each metric constraint."""
    violations = _metric_constraint_violations(result, metric_constraints or ())
    return all(violation is not None and violation <= 0 for violation in violations)


def _warn_if_infeasible(analysis, metric_constraints):
    """Warn once per run if the best trial can't satisfy the constraints, as no trial does."""
    if not metric_constraints:
        return
    results = [t.last_result for t in analysis.trials if t.last_result and getattr(t, "status", None) != Trial.ERROR]
    if results and not any(_satisfies_metric_constraints(result, metric_constraints) for result in results):
        logger.warning("No trial satisfied metric_constraints; the best trial is chosen among all the trials.")


def _constrained_best_trial(trials, metric_constraints, select):
    """Select the best trial with ``select``, preferring trials that satisfy the metric constraints.

    Trials that don't report a constrained metric, or report NaN for it, count as infeasible.
    If no trial is feasible, or none of them has a valid objective value, fall back to the best
    trial overall. ``select(trials, warn)`` warns only if ``warn`` and no trial is selected.
    """
    if metric_constraints:
        feasible = [trial for trial in trials if _satisfies_metric_constraints(trial.last_result, metric_constraints)]
        best_trial = select(feasible, warn=False) if feasible else None
        if best_trial is not None:
            return best_trial
    return select(trials)


class ExperimentAnalysis(EA):
    """Class for storing the experiment results."""

    def __init__(self, trials, metric, mode, lexico_objectives=None, metric_constraints=None):
        self.best_run_id = None
        self.metric_constraints = metric_constraints
        try:
            super().__init__(self, None, trials, metric, mode)
            self.lexico_objectives = lexico_objectives
        except (TypeError, ValueError):
            self.trials = trials
            self.default_metric = metric or DEFAULT_METRIC
            self.default_mode = mode
            self.lexico_objectives = lexico_objectives

    @property
    def best_trial(self) -> Trial:
        if self.lexico_objectives is None:
            return super().best_trial
        else:
            return self.get_best_trial(self.default_metric, self.default_mode)

    @property
    def best_config(self) -> Dict:
        if self.lexico_objectives is None:
            return super().best_config
        else:
            return self.get_best_config(self.default_metric, self.default_mode)

    def lexico_best(self, trials, filter_nan_and_inf=True):
        metrics = self.lexico_objectives["metrics"]
        results = {
            index: trial.last_result
            for index, trial in enumerate(trials)
            if trial.last_result
            and getattr(trial, "status", None) != Trial.ERROR
            and all(
                # the tolerances are added to the scores as floats
                _is_valid_score(trial.last_result.get(metric), finite=filter_nan_and_inf, float_finite=True)
                for metric in metrics
            )
        }
        if not results:
            return None
        keys = list(results.keys())
        best = _lexico_best_index(list(results.values()), self.lexico_objectives)
        return trials[keys[best]] if best is not None else None

    def get_best_trial(
        self,
        metric: Optional[str] = None,
        mode: Optional[str] = None,
        scope: str = "last",
        filter_nan_and_inf: bool = True,
    ) -> Optional[Trial]:
        def select(trials, warn=True):
            if self.lexico_objectives is not None:
                return self.lexico_best(trials, filter_nan_and_inf)
            return LocalExperimentAnalysis._best_trial_among(
                self, trials, metric, mode, scope, filter_nan_and_inf, warn
            )

        return _constrained_best_trial(self.trials, self.metric_constraints, select)

    @property
    def best_result(self) -> Dict:
        best_trial = self.best_trial
        return best_trial.last_result if best_trial is not None else None

    @property
    def best_iteration(self) -> Optional[int]:
        """Help better navigate"""
        best_trial = self.best_trial
        if best_trial is None:
            return None
        best_trial_id = best_trial.trial_id
        for i, trial in enumerate(self.trials):
            if trial.trial_id == best_trial_id:
                return i
        return None


def report(_metric=None, **kwargs):
    """A function called by the HPO application to report final or intermediate
    results.

    Example:

    ```python
    import time
    from flaml import tune

    def compute_with_config(config):
        current_time = time.time()
        metric2minimize = (round(config['x'])-95000)**2
        time2eval = time.time() - current_time
        tune.report(metric2minimize=metric2minimize, time2eval=time2eval)

    analysis = tune.run(
        compute_with_config,
        config={
            'x': tune.lograndint(lower=1, upper=1000000),
            'y': tune.randint(lower=1, upper=1000000)
        },
        metric='metric2minimize', mode='min',
        num_samples=1000000, time_budget_s=60, use_ray=False)

    print(analysis.trials[-1].last_result)
    ```

    Args:
        _metric: Optional default anonymous metric for ``tune.report(value)``.
            (For compatibility with ray.tune.report)
        **kwargs: Any key value pair to be reported.

    Raises:
        StopIteration (when not using ray, i.e., _use_ray=False):
            A StopIteration exception is raised if the trial has been signaled to stop.
        SystemExit (when using ray):
            A SystemExit exception is raised if the trial has been signaled to stop by ray.
    """
    global _use_ray
    global _verbose
    global _running_trial
    global _training_iteration
    worker_report = _worker_report_context.get()
    if worker_report is not None:
        result = _copy_result(kwargs)
        if _metric is not None:
            result[DEFAULT_METRIC] = _copy_result(_metric)
        worker_report["last"] = result
        if worker_report.get("started") is not None:
            worker_report["elapsed"] = time.perf_counter() - worker_report["started"]
        return None
    if _use_ray:
        try:
            from ray import __version__ as ray_version
        except ImportError:
            # calling tune.report() outside tune.run()
            return
        metrics = _copy_result(kwargs)
        if _metric is not None:
            metrics[DEFAULT_METRIC] = _copy_result(_metric)
        metrics = _with_trial_provenance(metrics, _trial_run_context.get())
        if ray_version.startswith("1."):
            from ray import tune

            return tune.report(metrics.pop(DEFAULT_METRIC, None), **metrics)
        for module_name in ("ray.air.session", "ray.tune", "ray.train"):
            try:
                source = import_module(module_name)
            except ImportError:
                continue
            reporter = getattr(source, "report", None)
            if reporter is not None:
                return reporter(metrics=metrics)
        raise ImportError("No compatible Ray reporting API is available; install a supported ray[tune] version.")
    result = kwargs
    if _metric is not None:
        result[DEFAULT_METRIC] = _metric
    trial = getattr(_runner, "running_trial", None)
    if not trial:
        return None
    if _running_trial == trial:
        _training_iteration += 1
    else:
        _training_iteration = 0
        _running_trial = trial
    result["training_iteration"] = _training_iteration
    result["config"] = trial.config
    if INCUMBENT_RESULT in result["config"]:
        del result["config"][INCUMBENT_RESULT]
    for key, value in trial.config.items():
        result["config/" + key] = value
    _runner.process_trial_result(trial, result)
    if _verbose > 2:
        logger.info(f"result: {result}")
    if trial.is_finished():
        raise StopIteration


def _searcher_chain(searcher):
    from .searcher.suggestion import ConcurrencyLimiter

    limiter_types = (ConcurrencyLimiter,) + tuple(
        limiter
        for module in ("ray.tune.search", "ray.tune.suggest")
        if isinstance(limiter := getattr(sys.modules.get(module), "ConcurrencyLimiter", None), type)
    )
    seen = set()
    while True:
        if id(searcher) in seen:
            raise ValueError("Cyclic searcher wrappers are not supported.")
        seen.add(id(searcher))
        yield searcher
        if not any(
            isinstance(searcher, base)
            and all(
                getattr(type(searcher), name, None) is getattr(base, name, None)
                for name in ("metric", "mode", "set_search_properties")
            )
            for base in limiter_types
        ):
            return
        searcher = searcher.searcher


def _lexico_metric_and_mode(metric, mode, searcher, lexico_objectives, attached=False):
    """Return the metric and mode tune.run uses with the lexico_objectives of ``searcher``.

    The metric is the given one, else the searcher's, else the first objective. A given metric must be an
    objective or the searcher's own metric. Without a given metric, the searcher's own metric is used if it
    is an objective, or if the searcher has run trials (see _has_run_trials); otherwise the evaluation may
    report only the objectives, so the first objective is used. For an objective, the mode is the
    objective's mode, and a given mode or the searcher's own mode for that metric must match it. For the
    searcher's own metric that is not an objective, the mode is the given one, else the searcher's.

    With ``attached``, tune.run attaches its lexico_objectives to a searcher created without them. The
    metric must then be an objective: the searcher's own metric is only used if it is one, otherwise the
    first objective is.
    """
    metrics = lexico_objectives["metrics"]
    own_metric = searcher.metric
    if own_metric not in metrics and (attached or not searcher._has_run_trials()):
        own_metric = None
    if metric is not None and metric not in metrics and (attached or metric != searcher.metric):
        raise ValueError(f"metric {metric!r} is not one of the lexico_objectives {metrics} of search_alg.")
    used_metric = metric or own_metric or metrics[0]
    if used_metric not in metrics:
        return used_metric, mode or searcher.mode
    objective_mode = lexico_objectives["modes"][metrics.index(used_metric)]
    searcher_mode = searcher.mode if used_metric == searcher.metric else None
    for source, other in (("mode", mode), ("the mode of search_alg", searcher_mode)):
        if other is not None and other != objective_mode:
            raise ValueError(
                f"{source} {other!r} differs from the mode {objective_mode!r} of {used_metric!r} in lexico_objectives."
            )
    return used_metric, objective_mode


def _unwrap_searcher(searcher):
    return tuple(_searcher_chain(searcher))[-1]


def _finish_batches(runner):
    if runner is None:
        return
    from .searcher.suggestion import ConcurrencyLimiter

    owned = {trial.trial_id for trial in runner.get_trials()}
    first_error = None
    for searcher in _searcher_chain(runner._search_alg):
        if isinstance(searcher, ConcurrencyLimiter):
            try:
                searcher._flush_completed(owned)
            except BaseException as error:
                if first_error is None:
                    first_error = error
                logger.exception("Failed to flush completed trials from a closing batch.")
    if first_error is not None:
        raise first_error


def _primary_objective(searcher):
    objectives = getattr(searcher, "lexico_objectives", None)
    metric = objectives["metrics"] if objectives else getattr(searcher, "metric", None)
    return (metric[0] if metric else None) if isinstance(metric, (list, tuple)) else metric


def _objective_names(searcher):
    # every objective a configured searcher optimizes, not just the primary one
    objectives = getattr(searcher, "lexico_objectives", None)
    metric = objectives["metrics"] if objectives else getattr(searcher, "metric", None)
    return list(metric) if isinstance(metric, (list, tuple)) else [metric]


@contextmanager
def _tuning_runtime():
    global _use_ray, _verbose, _runner, _running_trial, _training_iteration

    previous = (_use_ray, _verbose, _runner, _running_trial, _training_iteration, logger.handlers, logger.level)
    state = {"handlers": [], "cleanup": None, "runner": None, "release_model_payload": False}
    token = _run_context.set(state)
    primary_error = None
    try:
        yield
    except BaseException as error:
        primary_error = error
        raise
    finally:
        errors = []
        try:
            cleanups = (
                lambda: _fail_running_trials(
                    primary_error, runner=state["runner"], release_model_payload=state["release_model_payload"]
                ),
                lambda: _finish_batches(state["runner"]),
                lambda: state["cleanup"](primary_error) if state["cleanup"] is not None else None,
            )
            for cleanup in cleanups:
                try:
                    cleanup()
                except BaseException as error:
                    errors.append(error)
                    if primary_error is not None:
                        logger.exception("Tuning cleanup failed while handling an earlier error.")
        finally:
            _use_ray, _verbose, _runner, _running_trial, _training_iteration = previous[:5]
            logger.handlers = previous[-2]
            logger.setLevel(previous[-1])
            _run_context.reset(token)
            for handler in state["handlers"]:
                try:
                    handler.close()
                except BaseException as error:
                    errors.append(error)
                    logger.exception("Failed to close an owned tuning log handler.")
        if errors and primary_error is None:
            raise errors[0]


@_isolate_nested_reporting
@_tuning_runtime()
def run(
    evaluation_function,
    config: Optional[dict] = None,
    low_cost_partial_config: Optional[dict] = None,
    cat_hp_cost: Optional[dict] = None,
    metric: Optional[str] = None,
    mode: Optional[str] = None,
    time_budget_s: Union[int, float] = None,
    points_to_evaluate: Optional[List[dict]] = None,
    evaluated_rewards: Optional[List] = None,
    resource_attr: Optional[str] = None,
    min_resource: Optional[float] = None,
    max_resource: Optional[float] = None,
    reduction_factor: Optional[float] = None,
    scheduler=None,
    search_alg=None,
    verbose: Optional[int] = 2,
    local_dir: Optional[str] = None,
    num_samples: Optional[int] = 1,
    resources_per_trial: Optional[dict] = None,
    config_constraints: Optional[List[Tuple[Callable[[dict], float], str, float]]] = None,
    metric_constraints: Optional[List[Union[Tuple[str, str, float], Tuple[str, str, float, str]]]] = None,
    max_failure: Optional[int] = 100,
    use_ray: Optional[bool] = False,
    use_spark: Optional[bool] = False,
    use_incumbent_result_in_evaluation: Optional[bool] = None,
    log_file_name: Optional[str] = None,
    lexico_objectives: Optional[dict] = None,
    force_cancel: Optional[bool] = False,
    n_concurrent_trials: Optional[int] = 0,
    mlflow_exp_name: Optional[str] = None,
    automl_info: Optional[Tuple[float]] = None,
    extra_tag: Optional[dict] = None,
    cost_attr: Optional[str] = "auto",
    cost_budget: Optional[float] = None,
    mlflow_logging: bool = True,
    **ray_args,
):
    """The function-based way of performing HPO.

    Example:

    ```python
    import time
    from flaml import tune

    def compute_with_config(config):
        current_time = time.time()
        metric2minimize = (round(config['x'])-95000)**2
        time2eval = time.time() - current_time
        tune.report(metric2minimize=metric2minimize, time2eval=time2eval)
        # if the evaluation fails unexpectedly and the exception is caught,
        # and it doesn't inform the goodness of the config,
        # return {}
        # if the failure indicates a config is bad,
        # report a bad metric value like np.inf or -np.inf
        # depending on metric mode being min or max

    analysis = tune.run(
        compute_with_config,
        config={
            'x': tune.lograndint(lower=1, upper=1000000),
            'y': tune.randint(lower=1, upper=1000000)
        },
        metric='metric2minimize', mode='min',
        num_samples=-1, time_budget_s=60, use_ray=False)

    print(analysis.trials[-1].last_result)
    ```

    Args:
        evaluation_function: A user-defined evaluation function.
            It takes a configuration as input, outputs a evaluation
            result (can be a numerical value or a dictionary of string
            and numerical value pairs) for the input configuration.
            For machine learning tasks, it usually involves training and
            scoring a machine learning model, e.g., through validation loss.
        config: A dictionary to specify the search space.
        low_cost_partial_config: A dictionary from a subset of
            controlled dimensions to the initial low-cost values.
            e.g., ```{'n_estimators': 4, 'max_leaves': 4}```

        cat_hp_cost: A dictionary from a subset of categorical dimensions
            to the relative cost of each choice.
            e.g., ```{'tree_method': [1, 1, 2]}```
            i.e., the relative cost of the
            three choices of 'tree_method' is 1, 1 and 2 respectively
        metric: A string of the metric name to optimize for.
        mode: A string in ['min', 'max'] to specify the objective as
            minimization or maximization.
        time_budget_s: int or float | The time budget in seconds.
        points_to_evaluate: A list of initial hyperparameter
            configurations to run first.
        evaluated_rewards (list): If you have previously evaluated the
            parameters passed in as points_to_evaluate you can avoid
            re-running those trials by passing in the reward attributes
            as a list so the optimiser can be told the results without
            needing to re-compute the trial. Must be the same or shorter length than
            points_to_evaluate.
            e.g.,

    ```python
    points_to_evaluate = [
        {"b": .99, "cost_related": {"a": 3}},
        {"b": .99, "cost_related": {"a": 2}},
    ]
    evaluated_rewards = [3.0]
    ```

            means that you know the reward for the first config in
            points_to_evaluate is 3.0 and want to inform run().

        resource_attr: A string to specify the resource dimension used by
            the scheduler via "scheduler".
        min_resource: A float of the minimal resource to use for the resource_attr.
        max_resource: A float of the maximal resource to use for the resource_attr.
        reduction_factor: A float of the reduction factor used for incremental
            pruning.
        scheduler: A scheduler for executing the experiment. Can be None, 'flaml',
            'asha' (or  'async_hyperband', 'asynchyperband') or a custom instance of the TrialScheduler class. Default is None:
            in this case when resource_attr is provided, the 'flaml' scheduler will be
            used, otherwise no scheduler will be used. When set 'flaml', an
            authentic scheduler implemented in FLAML will be used. It does not
            require users to report intermediate results in evaluation_function.
            Find more details about this scheduler in this paper
            https://arxiv.org/pdf/1911.04706.pdf).
            When set 'asha', the input for arguments "resource_attr",
            "min_resource", "max_resource" and "reduction_factor" will be passed
            to ASHA's "time_attr",  "max_t", "grace_period" and "reduction_factor"
            respectively. You can also provide a self-defined scheduler instance
            of the TrialScheduler class. When 'asha' or self-defined scheduler is
            used, you usually need to report intermediate results in the evaluation
            function via 'tune.report()'.
            If you would like to do some cleanup opearation when the trial is stopped
            by the scheduler, you can catch the `StopIteration` (when not using ray)
            or `SystemExit` (when using ray) exception explicitly,
            as shown in the following example.
            Please find more examples using different types of schedulers
            and how to set up the corresponding evaluation functions in
            test/tune/test_scheduler.py, and test/tune/example_scheduler.py.
    ```python
    def easy_objective(config):
        width, height = config["width"], config["height"]
        for step in range(config["steps"]):
            intermediate_score = evaluation_fn(step, width, height)
            try:
                tune.report(iterations=step, mean_loss=intermediate_score)
            except (StopIteration, SystemExit):
                # do cleanup operation here
                return
    ```
        search_alg: An instance/string of the search algorithm
            to be used. The same instance can be used for iterative tuning.
            e.g.,

    ```python
    from flaml import BlendSearch
    algo = BlendSearch(metric='val_loss', mode='min',
            space=search_space,
            low_cost_partial_config=low_cost_partial_config)
    for i in range(10):
        analysis = tune.run(compute_with_config,
            search_alg=algo, use_ray=False)
        print(analysis.trials[-1].last_result)
    ```

        verbose: 0, 1, 2, or 3. If ray or spark backend is used, their verbosity will be
            affected by this argument. 0 = silent, 1 = only status updates,
            2 = status and brief trial results, 3 = status and detailed trial results.
            Defaults to 2.
        local_dir: A string of the local dir to save ray logs if ray backend is
            used; or a local dir to save the tuning log.
        num_samples: An integer of the number of configs to try. Defaults to 1.
        resources_per_trial: A dictionary of the hardware resources to allocate
            per trial, e.g., `{'cpu': 1}`. It is only valid when using ray backend
            (by setting 'use_ray = True'). It shall be used when you need to do
            [parallel tuning](/docs/Use-Cases/Tune-User-Defined-Function#parallel-tuning).
        config_constraints: A list of config constraints to be satisfied.
            e.g., ```config_constraints = [(mem_size, '<=', 1024**3)]```

            mem_size is a function which produces a float number for the bytes
            needed for a config.
            It is used to skip configs which do not fit in memory.
        metric_constraints: A list of metric constraints to be satisfied.
            e.g., `[("precision", ">=", 0.9)]`. The sign can be ">=" or "<=".
            A nested metric is named by its keys joined with "/", e.g., "val/precision".
            A trial that reports NaN for a constrained metric, or no numeric value for it,
            doesn't satisfy the constraint, so a metric that is never reported makes every
            trial infeasible. With "skip" as the fourth item, e.g.,
            `("gpu_memory", "<=", 8, "skip")`, the constraint isn't checked for a trial without
            a value or with NaN. The best trial is chosen among the trials that satisfy all
            the constraints, or among all trials if none does or none of them has a valid
            objective value. If `search_alg` is a CFO or BlendSearch, these must be the same
            constraints as its own metric_constraints, in any order, or None to use those.
        max_failure: int | the maximal consecutive number of failures to sample
            a trial before the tuning is terminated.
        use_ray: A boolean of whether to use ray as the backend.
        use_spark: A boolean of whether to use spark as the backend.
        log_file_name: A string of the log file name. Default to None.
            When set to None:
                if local_dir is not given, no log file is created;
                if local_dir is given, the log file name will be autogenerated under local_dir.
            Only valid when verbose > 0 or use_ray is True.
        use_incumbent_result_in_evaluation: bool, default=None | Whether BlendSearch, CFO and CFOCat add the
            best result so far of the local search thread that proposed a config to that config, under the
            key `flaml.tune.INCUMBENT_RESULT`. The value is None if the thread has no result yet, and
            always with lexico_objectives. Configs from other sources, like the initial points, don't get
            the key. By default, it is off, or a given `search_alg` object keeps its own setting.
        lexico_objectives: dict, default=None | It specifics information needed to perform multi-objective
            optimization with lexicographic preferences. When lexico_objectives is not None and search_alg is
            None, the arguments metric, mode, will be invalid, and flaml's tune uses CFO with the first
            objective as the `search_alg`. A given `search_alg` object must be a CFO or a CFO subclass: the
            lexico_objectives are passed to one that has none and has not run trials yet, and must match the
            lexico_objectives of one that has them. When lexico_objectives is None, those of a given CFO or CFO
            subclass are used. With a given CFO, a given `metric` must be an objective or the searcher's own
            metric, and not "training_iteration". Without a given `metric`, the metric is the searcher's own
            metric if it is an objective, or if the searcher has already run trials; otherwise it is the
            first objective, so that the evaluation only needs to report the objectives.
            The same rule applies on every call. When tune.run passes its lexico_objectives
            to the searcher, the metric must be an objective: a searcher's own metric that is not one is
            replaced by the first objective. The mode of an objective is the objective's
            mode, and a given `mode` or a searcher's own mode that differs from it raises ValueError. For the
            searcher's own metric that is not an objective, the mode is the given `mode`, else the searcher's
            mode. A searcher that has already run trials raises ValueError, instead of restarting its search,
            when this metric or mode differs from its own. A searcher counts as having run trials if it has
            a pending trial, a trial result or a reward given with `evaluated_rewards`. Configs rejected by
            `config_constraints`, failed trials and trials of an empty config don't count, because the searcher
            keeps no result of them. `RandomSearch` keeps no results at all, so it counts every config it has
            suggested, and its metric and mode can't change after a failed trial either.
            This dictionary shall contain the following fields of key-value pairs:
            - "metrics":  a list of optimization objectives with the orders reflecting the priorities/preferences of the
            objectives.
            - "modes" (optional): a list of optimization modes (each mode either "min" or "max") corresponding to the
            objectives in the metric list. If not provided, we use "min" as the default mode for all the objectives.
            - "targets" (optional): a dictionary to specify the optimization targets on the objectives. The keys are the
            metric names (provided in "metric"), and the values are the numerical target values.
            - "tolerances" (optional): a dictionary to specify the optimality tolerances on objectives. The keys are the metric names (provided in "metrics"), and the values are the absolute/percentage tolerance in the form of numeric/string.
            E.g.,
    ```python
    lexico_objectives = {
        "metrics": ["error_rate", "pred_time"],
        "modes": ["min", "min"],
        "tolerances": {"error_rate": 0.01, "pred_time": 0.0},
        "targets": {"error_rate": 0.0},
    }
    ```
            We also support percentage tolerance.
            E.g.,
    ```python
    lexico_objectives = {
        "metrics": ["error_rate", "pred_time"],
        "modes": ["min", "min"],
        "tolerances": {"error_rate": "5%", "pred_time": "0%"},
        "targets": {"error_rate": 0.0},
    }
    ```
        force_cancel: boolean, default=False | Whether to forcely cancel the PySpark job if overtime.
        mlflow_exp_name: str, default=None | The name of the mlflow experiment. This should be specified if
            enable mlflow autologging on Spark. Otherwise it will log all the results into the experiment of the
            same name as the basename of main entry file.
        automl_info: tuple, default=None | The information of the automl run. It should be a tuple of (mlflow_log_latency,).
        n_concurrent_trials: int, default=0 | The number of concurrent trials when perform hyperparameter
            tuning with Spark. Only valid when use_spark=True and spark is required:
            `pip install flaml[spark]`. Please check
            [here](https://spark.apache.org/docs/latest/api/python/getting_started/install.html)
            for more details about installing Spark. When tune.run() is called from AutoML, it will be
            overwritten by the value of `n_concurrent_trials` in AutoML. When <= 0, the concurrent trials
            will be set to the number of executors.
        extra_tag: dict, default=None | Extra tags to be added to the mlflow runs created by autologging.
        cost_attr: None or str to specify the attribute to evaluate the cost of different trials.
            Default is "auto", which means that we will automatically choose the cost attribute to use (depending
            on the nature of the resource budget). When cost_attr is set to None, cost differences between different trials will be omitted
            in our search algorithm. When cost_attr is set to a str different from "auto" and "time_total_s",
            this cost_attr must be available in the result dict of the trial.
        cost_budget: A float of the cost budget. Only valid when cost_attr is a str different from "auto" and "time_total_s".
        mlflow_logging: Whether to enable FLAML's MLflow integration when MLflow is installed.
            Outside Fabric, an active run or enabled autologging is also required.
            Set False to disable the integration, including Fabric's trial-history collection.
        **ray_args: keyword arguments to pass to ray.tune.run().
            Only valid when use_ray=True.
    """
    global _use_ray
    global _verbose
    global _running_trial
    global _training_iteration
    global internal_mlflow
    global is_log_telemetry_tune
    configured_searcher = _unwrap_searcher(search_alg)
    searcher_constraints = getattr(configured_searcher, "_metric_constraints", None)
    _check_metric_constraints(metric_constraints)
    _check_metric_constraints(searcher_constraints)
    if metric_constraints is None:
        # Constraints configured on a supplied CFO/BlendSearch instance also apply to the analysis.
        metric_constraints = searcher_constraints
    elif hasattr(configured_searcher, "_metric_constraints") and not _same_metric_constraints(
        metric_constraints, searcher_constraints
    ):
        # the searcher penalizes only its own constraints, so explicit ones must be the same
        raise ValueError(
            f"metric_constraints {metric_constraints} differs from the metric_constraints "
            f"{searcher_constraints} of search_alg; pass them to the search_alg instead."
        )
    primary_metric = (
        (lexico_objectives["metrics"][0] if lexico_objectives else None)
        or metric
        or _primary_objective(configured_searcher)
    )
    if isinstance(primary_metric, (list, tuple)):
        primary_metric = primary_metric[0] if primary_metric else None
    # report() sets training_iteration to the framework's progress, whatever the trial reports, so
    # it can be none of the objectives, whichever searcher is used
    objective_names = [primary_metric, *((lexico_objectives or {}).get("metrics") or ())]
    objective_names += metric if isinstance(metric, (list, tuple)) else [metric]
    if configured_searcher is not None and not isinstance(configured_searcher, str):
        objective_names += (getattr(configured_searcher, "lexico_objectives", None) or {}).get("metrics") or ()
    if "training_iteration" in objective_names:
        raise ValueError("training_iteration is reserved for framework progress; choose a different objective name.")
    lexico_objectives = _with_lexico_defaults(lexico_objectives)
    inherited_objectives = False
    # the metric and mode for a given CFO with lexico_objectives, resolved the same way on every call
    lexico_metric_and_mode = None
    if configured_searcher is not None and not isinstance(configured_searcher, str):
        configured_objectives = _with_lexico_defaults(getattr(configured_searcher, "lexico_objectives", None))
        if configured_objectives is not None and lexico_objectives in (None, configured_objectives):
            # the searcher's own objectives, also when tune.run gets the same ones again; the analysis
            # reads the searcher's own dict, so that it uses the same tolerances as the search
            lexico_objectives, inherited_objectives = configured_searcher.lexico_objectives, True
        from .searcher.blendsearch import CFO

        if inherited_objectives:
            if not isinstance(configured_searcher, CFO):
                # TODO: Modify after supporting BlendSearch in lexicographic optimization
                raise ValueError(
                    f"search_alg has lexico_objectives {configured_objectives['metrics']}, but only CFO and its "
                    f"subclasses support lexicographic optimization for now, not {type(configured_searcher).__name__}."
                )
            lexico_metric_and_mode = _lexico_metric_and_mode(metric, mode, configured_searcher, lexico_objectives)
        elif lexico_objectives is not None and not isinstance(configured_searcher, CFO):
            # TODO: Modify after supporting BlendSearch in lexicographic optimization
            raise ValueError("If lexico_objectives is not None, the search_alg must be CFO or a CFO subclass for now.")
        elif lexico_objectives is None:
            pass
        elif configured_objectives is None:
            if configured_searcher._has_run_trials():
                raise ValueError(
                    "lexico_objectives can't be added to a search_alg that has already run trials; "
                    "create it with CFO(lexico_objectives=...)."
                )
            lexico_metric_and_mode = _lexico_metric_and_mode(
                metric, mode, configured_searcher, lexico_objectives, attached=True
            )
        elif configured_objectives != lexico_objectives:
            raise ValueError("lexico_objectives differs from the lexico_objectives of search_alg.")
        if lexico_metric_and_mode is not None:
            used_metric, used_mode = lexico_metric_and_mode
            # report() sets training_iteration to the framework's progress, whatever the trial reports
            if "training_iteration" in (used_metric, *lexico_objectives["metrics"]):
                raise ValueError(
                    "training_iteration is reserved for framework progress; choose a different objective name."
                )
            current_mode = configured_searcher.mode or configured_searcher._ls.mode
            if configured_searcher._has_run_trials() and (
                used_metric != configured_searcher.metric or used_mode not in (None, current_mode)
            ):
                # set_search_properties would restart the search and drop the results it has
                raise ValueError(
                    f"search_alg has already run trials with metric {configured_searcher.metric!r} and mode "
                    f"{current_mode!r}; tune.run would use {used_metric!r} and {used_mode!r}, which restarts the "
                    "search. Pass the same metric and mode, or create a new search_alg."
                )
    old_use_ray = _use_ray
    old_verbose = _verbose
    old_running_trial = _running_trial
    old_training_iteration = _training_iteration
    logged_search_alg = search_alg if search_alg is None or isinstance(search_alg, str) else "[redacted]"
    logged_extra_tag = (
        None if extra_tag is None else {key: value for key, value in extra_tag.items() if key == "extra_tag.sid"}
    )
    kusto_logger.info(
        f"tune.run: search_alg={logged_search_alg}, metric=[redacted], mode={mode}, time_budget_s={time_budget_s}, "
        f"num_samples={num_samples}, automl_info={automl_info}, "
        f"force_cancel={force_cancel}, mlflow_exp_name=[redacted], extra_tag={logged_extra_tag}, "
        f"use_spark={use_spark}, verbose={verbose}\nconfig=[redacted], "
        f"tune.run: config_entries={len(config) if isinstance(config, dict) else 0}, "
        f"has_search_alg={search_alg is not None}, custom_metric={callable(metric)}, "
        f"use_ray={use_ray is True}"
    )
    if is_log_telemetry_tune and not automl_info and is_fabric_runtime():
        log_telemetry(activity_name="flaml-tune")
        is_log_telemetry_tune = False
    if log_file_name:
        dir_name = os.path.dirname(log_file_name)
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)
    elif local_dir and verbose > 0:
        os.makedirs(local_dir, exist_ok=True)
        log_file_name = os.path.join(local_dir, "tune_" + str(datetime.datetime.now()).replace(":", "-") + ".log")
    if use_ray and use_spark:
        raise ValueError("use_ray and use_spark cannot be both True.")
    if not use_ray:
        _use_ray = False
        _verbose = verbose
        old_handlers = logger.handlers
        old_level = logger.getEffectiveLevel()
        logger.handlers = []
        global _runner
        old_runner = _runner
        assert not ray_args, "ray_args is only valid when use_ray=True"
        if (
            old_handlers
            and isinstance(old_handlers[0], logging.StreamHandler)
            and not isinstance(old_handlers[0], logging.FileHandler)
        ):
            # Add the console handler.
            logger.addHandler(old_handlers[0])
        if verbose > 0:
            if log_file_name:
                handler = logging.FileHandler(log_file_name)
                _run_context.get()["handlers"].append(handler)
                logger.addHandler(handler)
            elif not logger.hasHandlers():
                # Add the console handler.
                _ch = logging.StreamHandler(stream=sys.stdout)
                _ch.setFormatter(logger_formatter)
                _run_context.get()["handlers"].append(_ch)
                logger.addHandler(_ch)
            if verbose <= 2:
                logger.setLevel(logging.INFO)
            else:
                logger.setLevel(logging.DEBUG)
        else:
            logger.setLevel(logging.CRITICAL)

    _internal_mlflow = False
    if internal_mlflow and mlflow_logging and not automl_info:
        logging_active = mlflow.active_run() is not None or is_autolog_enabled()
        if use_ray and logging_active:
            from flaml.fabric.mlflow import _validate_ray_tracking_uri

            _validate_ray_tracking_uri(mlflow.get_tracking_uri())
        if is_fabric_runtime() or logging_active:
            mlflow_integration = MLflowIntegration("tune", mlflow_exp_name, extra_tag, only_history=not logging_active)
            evaluation_function = mlflow_integration.wrap_evaluation_function(evaluation_function)
            _internal_mlflow = True

    mlflow_finalized = False

    def cleanup_mlflow(primary_error):
        if not _internal_mlflow or mlflow_finalized:
            return
        try:
            mlflow_integration.adopt_children()
        except Exception:
            if primary_error is None:
                raise
            logger.exception("MLflow cleanup failed while handling an objective error.")

    _run_context.get()["cleanup"] = cleanup_mlflow

    from .searcher.blendsearch import CFO, BlendSearch, RandomSearch
    from .searcher.cfo_cat import CFOCat

    if search_alg is None or isinstance(search_alg, str):
        if isinstance(search_alg, str):
            assert search_alg in [
                "BlendSearch",
                "CFO",
                "CFOCat",
                "RandomSearch",
            ], f"search_alg={search_alg} is not recognized. 'BlendSearch', 'CFO', 'CFOCat' and 'RandomSearch' are supported."

        flaml_scheduler_resource_attr = (
            flaml_scheduler_min_resource
        ) = flaml_scheduler_max_resource = flaml_scheduler_reduction_factor = None
        if scheduler in (None, "flaml"):
            # when scheduler is set 'flaml' or None, we will use a scheduler that is
            # authentic to the search algorithms in flaml. After setting up
            # the search algorithm accordingly, we need to set scheduler to
            # None in case it is later used in the trial runner.
            flaml_scheduler_resource_attr = resource_attr
            flaml_scheduler_min_resource = min_resource
            flaml_scheduler_max_resource = max_resource
            flaml_scheduler_reduction_factor = reduction_factor
            scheduler = None
        if lexico_objectives:
            # TODO: Modify after supporting BlendSearch in lexicographic optimization
            SearchAlgorithm = CFO
            logger.info(
                f"Using search algorithm {SearchAlgorithm.__name__} for lexicographic optimization. Note that when providing other search algorithms, we use CFO instead temporarily."
            )
            metric = lexico_objectives["metrics"][0] or DEFAULT_METRIC
        else:
            if not search_alg or search_alg == "BlendSearch":
                try:
                    import optuna as _

                    SearchAlgorithm = BlendSearch
                    logger.info(f"Using search algorithm {SearchAlgorithm.__name__}.")
                except ImportError:
                    if search_alg == "BlendSearch":
                        raise ValueError("To use BlendSearch, run: pip install flaml[blendsearch]")
                    else:
                        SearchAlgorithm = CFO
                        logger.warning("Using CFO for search. To use BlendSearch, run: pip install flaml[blendsearch]")
            else:
                SearchAlgorithm = locals()[search_alg]
                logger.info(f"Using search algorithm {SearchAlgorithm.__name__}.")
            metric = metric or DEFAULT_METRIC
        search_alg = SearchAlgorithm(
            metric=metric,
            mode=mode,
            space=config,
            points_to_evaluate=points_to_evaluate,
            evaluated_rewards=evaluated_rewards,
            low_cost_partial_config=low_cost_partial_config,
            cat_hp_cost=cat_hp_cost,
            time_budget_s=time_budget_s,
            num_samples=num_samples,
            resource_attr=flaml_scheduler_resource_attr,
            min_resource=flaml_scheduler_min_resource,
            max_resource=flaml_scheduler_max_resource,
            reduction_factor=flaml_scheduler_reduction_factor,
            config_constraints=config_constraints,
            metric_constraints=metric_constraints,
            use_incumbent_result_in_evaluation=use_incumbent_result_in_evaluation,
            lexico_objectives=lexico_objectives,
            cost_attr=cost_attr,
            cost_budget=cost_budget,
        )
    else:
        if lexico_metric_and_mode is not None:
            metric, mode = lexico_metric_and_mode
            if (
                metric == configured_searcher.metric
                and configured_searcher.mode is None
                and mode == configured_searcher._ls.mode
            ):
                # FLOW2 already uses this mode (it minimizes without one), so record it without
                # set_search_properties resetting a searcher that has run trials
                configured_searcher._mode = mode
        else:
            metric = metric or configured_searcher.metric or DEFAULT_METRIC
            mode = mode or configured_searcher.mode
        searcher = configured_searcher
        if isinstance(searcher, BlendSearch) and use_incumbent_result_in_evaluation is not None:
            searcher._use_incumbent_result_in_evaluation = use_incumbent_result_in_evaluation
        if lexico_objectives and searcher.lexico_objectives is None:
            searcher.lexico_objectives = searcher._ls.lexico_objectives = lexico_objectives

        if isinstance(searcher, BlendSearch):
            setting = {}
            if time_budget_s:
                setting["time_budget_s"] = time_budget_s
            if num_samples > 0:
                setting["num_samples"] = num_samples
            searcher.set_search_properties(metric, mode, config, **setting)
        else:
            searcher.set_search_properties(metric, mode, config)
        if "training_iteration" in _objective_names(searcher):
            try:
                raise ValueError(
                    "training_iteration is reserved for framework progress; configure a different searcher objective."
                )
            finally:
                _use_ray = old_use_ray
                _verbose = old_verbose
                _running_trial = old_running_trial
                _training_iteration = old_training_iteration
                if not use_ray:
                    _runner = old_runner
                    logger.handlers = old_handlers
                    logger.setLevel(old_level)
    if scheduler in ("asha", "asynchyperband", "async_hyperband"):
        params = {}
        # scheduler resource_dimension=resource_attr
        if resource_attr:
            params["time_attr"] = resource_attr
        if max_resource:
            params["max_t"] = max_resource
        if min_resource:
            params["grace_period"] = min_resource
        if reduction_factor:
            params["reduction_factor"] = reduction_factor
        if ray_available:
            from ray.tune.schedulers import ASHAScheduler

            scheduler = ASHAScheduler(**params)
    if use_ray:
        try:
            from ray import tune
        except ImportError:
            raise ImportError("Failed to import ray tune. " "Please install ray[tune] or set use_ray=False")
        if callable(evaluation_function) and not isinstance(evaluation_function, type):
            wrapped_evaluation = evaluation_function
            bind_trial_id = _internal_mlflow and mlflow_integration.autolog

            @contextmanager
            def ray_trial(kwargs):
                trial_id = _ray_trial_id() if bind_trial_id else None
                with _capture_trial_run(trial_id, capture_metrics=_internal_mlflow, backend="ray") as attempt:
                    if bind_trial_id:
                        kwargs["_flaml_trial_id"] = trial_id
                    yield attempt

            def ray_result(result, attempt):
                if inspect.isgenerator(result):
                    result.close()
                    raise TypeError("Use a generator function, not a callable returning a generator.")
                if isinstance(result, dict) and not result:
                    raise RuntimeError("FLAML evaluation returned an empty result; the trial failed.")
                return _with_trial_provenance(result, attempt)

            @functools.wraps(wrapped_evaluation)
            def ray_evaluation(*args, **kwargs):
                with ray_trial(kwargs) as attempt:
                    return ray_result(wrapped_evaluation(*args, **kwargs), attempt)

            @functools.wraps(wrapped_evaluation)
            def ray_generator(*args, **kwargs):
                with ray_trial(kwargs) as attempt, closing(wrapped_evaluation(*args, **kwargs)) as iterator:
                    for result in iterator:
                        yield ray_result(result, attempt)

            evaluation_function = ray_generator if inspect.isgeneratorfunction(wrapped_evaluation) else ray_evaluation
        if _internal_mlflow:
            mlflow_integration._native_ray = True
            if mlflow_integration.autolog:

                class _MLflowTrialCallback(tune.Callback):
                    def on_trial_error(self, iteration, trials, trial, **info):
                        mlflow_integration._record_native_trial(trial, "ERROR", metric)

                    def on_trial_complete(self, iteration, trials, trial, **info):
                        mlflow_integration._record_native_trial(trial, "TERMINATED", metric)

                ray_args["callbacks"] = [_MLflowTrialCallback(), *(ray_args.get("callbacks") or [])]
        _use_ray = True
        try:
            analysis = tune.run(
                evaluation_function,
                metric=metric,
                mode=mode,
                search_alg=search_alg,
                scheduler=scheduler,
                time_budget_s=time_budget_s,
                verbose=verbose,
                local_dir=local_dir,
                num_samples=num_samples,
                resources_per_trial=resources_per_trial,
                **ray_args,
            )
            if ray_available and isinstance(analysis, EA):
                native = analysis
                analysis = _RayExperimentAnalysis.__new__(_RayExperimentAnalysis)
                analysis.__dict__.update(native.__dict__)
                analysis.metric_constraints = metric_constraints
            if not automl_info:
                _warn_if_infeasible(analysis, metric_constraints)
            if log_file_name:
                with open(log_file_name, "w") as f:
                    for trial in analysis.trials:
                        f.write(f"result: {trial.last_result}\n")
            analysis.search_space = config
            if _internal_mlflow:
                for trial in analysis.trials:
                    last_result = trial.last_result or {}
                    mlflow_integration._finalize_native_trial(trial, last_result.get(_MLFLOW_RUN_ID))
                    if trial.last_result:
                        mlflow_integration.record_trial(
                            _reported_trial_metrics(trial.last_result, metric),
                            trial,
                            metric,
                            run_id=trial.last_result.get(_MLFLOW_RUN_ID),
                        )
                mlflow_integration.log_tune(analysis, metric)
                mlflow_finalized = True
            return analysis
        finally:
            _use_ray = old_use_ray
            _verbose = old_verbose
            _running_trial = old_running_trial
            _training_iteration = old_training_iteration

    if use_spark:
        # parallel run with spark
        spark_available, spark_error_msg = check_spark()
        if not spark_available:
            raise spark_error_msg
        try:
            from joblib import Parallel, delayed, parallel_backend
            from joblibspark import register_spark
            from pyspark.sql import SparkSession
        except ImportError as e:
            raise ImportError(f"{e}. Try pip install flaml[spark] or set use_spark=False.")
        from flaml.tune.searcher.suggestion import ConcurrencyLimiter

        from .trial_runner import SparkTrialRunner

        register_spark()
        spark = SparkSession.builder.getOrCreate()
        sc = spark._jsc.sc()
        num_executors = len([executor.host() for executor in sc.statusTracker().getExecutorInfos()]) - 1
        """
        By default, the number of executors is the number of VMs in the cluster. And we can
        launch one trial per executor. However, sometimes we can launch more trials than
        the number of executors (e.g., local mode). In this case, we can set the environment
        variable `FLAML_MAX_CONCURRENT` to override the detected `num_executors`.

        `max_concurrent` is the maximum number of concurrent trials defined by `search_alg`,
        `FLAML_MAX_CONCURRENT` will also be used to override `max_concurrent` if `search_alg`
        is not an instance of `ConcurrencyLimiter`.

        The final number of concurrent trials is the minimum of `max_concurrent` and
        `num_executors` if `n_concurrent_trials<=0` (default, automl cases), otherwise the
        minimum of `max_concurrent` and `n_concurrent_trials` (tuning cases).
        """
        time_start = time.time()
        try:
            FLAML_MAX_CONCURRENT = int(os.getenv("FLAML_MAX_CONCURRENT", 0))
        except ValueError:
            FLAML_MAX_CONCURRENT = 0
        num_executors = max(num_executors, FLAML_MAX_CONCURRENT, 1)
        max_spark_parallelism = max(spark.sparkContext.defaultParallelism, FLAML_MAX_CONCURRENT)
        if scheduler:
            scheduler.set_search_properties(metric=metric, mode=mode)
        if isinstance(search_alg, ConcurrencyLimiter):
            max_concurrent = max(1, search_alg.max_concurrent)
        else:
            max_concurrent = max(1, max_spark_parallelism)
        passed_in_n_concurrent_trials = max(n_concurrent_trials, max_concurrent)
        n_concurrent_trials = min(
            n_concurrent_trials if n_concurrent_trials > 0 else num_executors,
            max_concurrent,
        )
        kusto_logger.info(
            f"Use {n_concurrent_trials} concurrent trials in spark. FLAML_MAX_CONCURRENT={FLAML_MAX_CONCURRENT}. "
            f"num_executors={num_executors}. max_spark_parallelism={max_spark_parallelism}. max_concurrent={max_concurrent}."
        )
        if n_concurrent_trials < passed_in_n_concurrent_trials:
            logger.warning(
                f"The actual concurrent trials is {n_concurrent_trials}. You can set the environment "
                f"variable `FLAML_MAX_CONCURRENT` to '{passed_in_n_concurrent_trials}' to override the detected num of executors."
            )
        with parallel_backend("spark"):
            with Parallel(n_jobs=n_concurrent_trials, verbose=max(0, (verbose - 1) * 50)) as parallel:
                try:
                    _runner = SparkTrialRunner(
                        search_alg=search_alg,
                        scheduler=scheduler,
                        metric=metric,
                        mode=mode,
                    )
                    _run_context.get().update(runner=_runner, release_model_payload=bool(automl_info))
                    num_trials = 0
                    if time_budget_s is None:
                        time_budget_s = np.inf
                    num_failures = 0
                    upperbound_num_failures = (len(evaluated_rewards) if evaluated_rewards else 0) + max_failure
                    logger.debug(f"automl_info: {automl_info}")
                    while (
                        time.time() - time_start < time_budget_s
                        and (num_samples < 0 or num_trials < num_samples)
                        and num_failures < upperbound_num_failures
                    ):
                        while len(_runner.running_trials) < n_concurrent_trials and (
                            num_samples < 0 or num_trials < num_samples
                        ):
                            # suggest trials for spark
                            trial_next = _runner.step()
                            if trial_next:
                                num_trials += 1
                            else:
                                if getattr(configured_searcher, "exhausted", False) is True or (
                                    _runner.running_trials
                                    and getattr(configured_searcher, "allow_partial_batch", False) is True
                                ):
                                    break
                                num_failures += 1  # break with upperbound_num_failures consecutive failures
                                logger.debug(f"consecutive failures is {num_failures}")
                                if num_failures >= upperbound_num_failures:
                                    break
                        trials_to_run = _runner.running_trials
                        if automl_info and automl_info[1] == "all" and automl_info[0] > 0 and time_budget_s < np.inf:
                            time_budget_s -= automl_info[0] * len(trials_to_run)
                            logger.debug(f"Remaining time budget with mlflow log latency: {time_budget_s} seconds.")
                        if not trials_to_run:
                            if getattr(configured_searcher, "exhausted", False) is True:
                                break
                            logger.warning(f"fail to sample a trial for {max_failure} times in a row, stopping.")
                            kusto_logger.warning(f"fail to sample a trial for {max_failure} times in a row, stopping.")
                            break
                        if time.time() - time_start >= time_budget_s:
                            _fail_running_trials(None, runner=_runner, release_model_payload=bool(automl_info))
                            break
                        logger.info(
                            f"Number of trials: {num_trials}/{num_samples}, {len(_runner.running_trials)} RUNNING,"
                            f" {len(_runner._trials) - len(_runner.running_trials)} TERMINATED"
                        )
                        logger.debug(
                            f"Configs of Trials to run: {[trial_to_run.config for trial_to_run in trials_to_run]}"
                        )
                        results = None
                        trials_by_id = {trial.trial_id: trial for trial in trials_to_run}
                        primary_error = None
                        try:
                            with PySparkOvertimeMonitor(time_start, time_budget_s, force_cancel, parallel=parallel):
                                # The configured Parallel instance still uses Spark; inline trials need a local backend.
                                with parallel_backend("threading"):
                                    results = parallel(
                                        delayed(_evaluate_spark_trial)(
                                            evaluation_function,
                                            trial_to_run.config,
                                            trial_to_run.trial_id,
                                            (
                                                {"_flaml_trial_id": trial_to_run.trial_id}
                                                if _internal_mlflow and mlflow_integration.autolog
                                                else {}
                                            ),
                                        )
                                        for trial_to_run in trials_to_run
                                    )
                            while results:
                                outcome = results.pop(0)
                                result = outcome.result
                                trial_to_run = trials_by_id[outcome.trial_id]
                                _runner.running_trial = trial_to_run
                                if outcome.last_report is not None:
                                    _report_trial_result(
                                        trial_to_run,
                                        outcome.last_report,
                                        elapsed_time=getattr(outcome, "report_elapsed_time", None),
                                    )
                                if isinstance(result, dict) and not result:
                                    trial_to_run.set_status(Trial.ERROR)
                                elif result is not None and not trial_to_run.is_finished():
                                    logger.info(f"Brief result: {result}")
                                    _report_trial_result(
                                        trial_to_run, result, elapsed_time=getattr(outcome, "elapsed_time", None)
                                    )
                                if _internal_mlflow and trial_to_run.last_result is not None:
                                    mlflow_integration.record_trial(
                                        _reported_trial_metrics(trial_to_run.last_reported_result, metric),
                                        trial_to_run,
                                        metric,
                                        run_id=outcome.mlflow_run_id,
                                    )
                                _finish_trial(trial_to_run, release_model_payload=bool(automl_info))
                        except BaseException as error:
                            primary_error = error
                            raise
                        finally:
                            _fail_running_trials(primary_error, runner=_runner, release_model_payload=bool(automl_info))
                        num_failures = 0
                    analysis = ExperimentAnalysis(
                        _runner.get_trials(),
                        metric=metric,
                        mode=mode,
                        lexico_objectives=lexico_objectives,
                        metric_constraints=metric_constraints,
                    )
                    analysis.search_space = config
                    if not automl_info:
                        _warn_if_infeasible(analysis, metric_constraints)

                    if _internal_mlflow:
                        mlflow_integration.log_tune(analysis, metric)
                        mlflow_finalized = True
                        # try:
                        #     _best_config = analysis.best_config
                        # except Exception:
                        #     _best_config = None
                        # if _best_config:
                        #     parallel(
                        #         delayed(mlflow_integration.retrain)(evaluation_function, analysis.best_config)
                        #         for dummy in [0]
                        #     )

                    return analysis
                finally:
                    # recover the global variables in case of nested run
                    _use_ray = old_use_ray
                    _verbose = old_verbose
                    _running_trial = old_running_trial
                    _training_iteration = old_training_iteration
                    if not use_ray:
                        _runner = old_runner
                        logger.handlers = old_handlers
                        logger.setLevel(old_level)

    # simple sequential run without using tune.run() from ray
    time_start = time.time()
    _use_ray = False
    if scheduler:
        scheduler.set_search_properties(metric=metric, mode=mode)
    from .trial_runner import SequentialTrialRunner

    try:
        _runner = SequentialTrialRunner(
            search_alg=search_alg,
            scheduler=scheduler,
            metric=metric,
            mode=mode,
        )
        _run_context.get().update(runner=_runner, release_model_payload=bool(automl_info))
        num_trials = 0
        if time_budget_s is None:
            time_budget_s = np.inf
        num_failures = 0
        upperbound_num_failures = (len(evaluated_rewards) if evaluated_rewards else 0) + max_failure
        while (
            time.time() - time_start < time_budget_s
            and (num_samples < 0 or num_trials < num_samples)
            and num_failures < upperbound_num_failures
        ):
            trial_to_run = _runner.step()
            if trial_to_run:
                num_trials += 1
                if verbose:
                    logger.info(f"trial {num_trials} config: {trial_to_run.config}")
                result = None
                primary_error = None
                try:
                    with _capture_trial_run(trial_to_run.trial_id, backend="local"):
                        monitor = PySparkOvertimeMonitor(time_start, time_budget_s, force_cancel)
                        with monitor:
                            try:
                                result = evaluation_function(
                                    trial_to_run.config,
                                    **(
                                        {"_flaml_trial_id": trial_to_run.trial_id}
                                        if _internal_mlflow and mlflow_integration.autolog
                                        else {}
                                    ),
                                )
                            except StopIteration:
                                if not trial_to_run.is_finished():
                                    raise
                    logger.debug(f"result in tune: {trial_to_run}, {result}")
                    if getattr(monitor, "_cancelled_error", False) or isinstance(result, dict) and not result:
                        trial_to_run.set_status(Trial.ERROR)
                    elif result is not None and not trial_to_run.is_finished():
                        _report_trial_result(trial_to_run, result)
                    if _internal_mlflow and trial_to_run.last_result is not None:
                        mlflow_integration.record_trial(
                            _reported_trial_metrics(trial_to_run.last_reported_result, metric),
                            trial_to_run,
                            metric,
                        )
                except BaseException as error:
                    primary_error = error
                    trial_to_run.set_status(Trial.ERROR)
                    raise
                finally:
                    try:
                        _finish_trial(trial_to_run, release_model_payload=bool(automl_info))
                    except BaseException:
                        if primary_error is None:
                            raise
                        logger.exception("Failed to complete an errored trial.")
                num_failures = 0
                if trial_to_run.last_result is None:
                    # application stops tuning by returning None
                    # TODO document this feature when it is finalized
                    break
            else:
                # break with upperbound_num_failures consecutive failures
                num_failures += 1
        if num_failures == upperbound_num_failures:
            logger.warning(f"fail to sample a trial for {max_failure} times in a row, stopping.")
            kusto_logger.warning(f"fail to sample a trial for {max_failure} times in a row, stopping.")
        analysis = ExperimentAnalysis(
            _runner.get_trials(),
            metric=metric,
            mode=mode,
            lexico_objectives=lexico_objectives,
            metric_constraints=metric_constraints,
        )
        analysis.search_space = config
        if not automl_info:
            _warn_if_infeasible(analysis, metric_constraints)
        if _internal_mlflow:
            mlflow_integration.log_tune(analysis, metric)
            mlflow_finalized = True
            if analysis.best_run_id is not None:
                logger.info(f"Best MLflow run name: {analysis.best_run_name}")
                logger.info(f"Best MLflow run id: {analysis.best_run_id}")
            # try:
            #     _best_config = analysis.best_config
            # except Exception:
            #     _best_config = None
            # if _best_config:
            #     mlflow_integration.retrain(evaluation_function, analysis.best_config)

        return analysis
    finally:
        # recover the global variables in case of nested run
        _use_ray = old_use_ray
        _verbose = old_verbose
        _running_trial = old_running_trial
        _training_iteration = old_training_iteration
        if not use_ray:
            _runner = old_runner
            logger.handlers = old_handlers
            logger.setLevel(old_level)


class Tuner:
    """Tuner is the class-based way of launching hyperparameter tuning jobs compatible with Ray Tune 2.

    Args:
        trainable: A user-defined evaluation function.
            It takes a configuration as input, outputs a evaluation
            result (can be a numerical value or a dictionary of string
            and numerical value pairs) for the input configuration.
            For machine learning tasks, it usually involves training and
            scoring a machine learning model, e.g., through validation loss.
        param_space: Search space of the tuning job.
            One thing to note is that both preprocessor and dataset can be tuned here.
        tune_config: Tuning algorithm specific configs.
            Refer to ray.tune.tune_config.TuneConfig for more info.
        run_config: Runtime configuration that is specific to individual trials.
            If passed, this will overwrite the run config passed to the Trainer,
            if applicable. Refer to ray.air.config.RunConfig for more info.

    Usage pattern:

    .. code-block:: python

        from sklearn.datasets import load_breast_cancer

        from ray import tune
        from ray.data import from_pandas
        from ray.air.config import RunConfig, ScalingConfig
        from ray.train.xgboost import XGBoostTrainer
        from ray.tune.tuner import Tuner

        def get_dataset():
            data_raw = load_breast_cancer(as_frame=True)
            dataset_df = data_raw["data"]
            dataset_df["target"] = data_raw["target"]
            dataset = from_pandas(dataset_df)
            return dataset

        trainer = XGBoostTrainer(
            label_column="target",
            params={},
            datasets={"train": get_dataset()},
        )

        param_space = {
            "scaling_config": ScalingConfig(
                num_workers=tune.grid_search([2, 4]),
                resources_per_worker={
                    "CPU": tune.grid_search([1, 2]),
                },
            ),
            # You can even grid search various datasets in Tune.
            # "datasets": {
            #     "train": tune.grid_search(
            #         [ds1, ds2]
            #     ),
            # },
            "params": {
                "objective": "binary:logistic",
                "tree_method": "approx",
                "eval_metric": ["logloss", "error"],
                "eta": tune.loguniform(1e-4, 1e-1),
                "subsample": tune.uniform(0.5, 1.0),
                "max_depth": tune.randint(1, 9),
            },
        }
        tuner = Tuner(trainable=trainer, param_space=param_space,
            run_config=RunConfig(name="my_tune_run"))
        analysis = tuner.fit()

    To retry a failed tune run, you can then do

    .. code-block:: python

        tuner = Tuner.restore(experiment_checkpoint_dir)
        tuner.fit()

    ``experiment_checkpoint_dir`` can be easily located near the end of the
    console output of your first failed run.
    """
