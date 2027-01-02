# !
#  * Copyright (c) Microsoft Corporation. All rights reserved.
#  * Licensed under the MIT License. See LICENSE file in the
#  * project root for license information.
import pickle
import time
from functools import partial
from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np

try:
    from ray import __version__ as ray_version

    assert ray_version >= "1.10.0"
    if ray_version.startswith("1."):
        from ray.tune.suggest import Searcher
        from ray.tune.suggest.optuna import OptunaSearch as GlobalSearch
    else:
        from ray.tune.search import Searcher
        from ray.tune.search.optuna import OptunaSearch as GlobalSearch
except (ImportError, AssertionError):
    from .suggestion import OptunaSearch as GlobalSearch
    from .suggestion import Searcher
import copy
import logging

from .. import INCUMBENT_RESULT
from .._objectives import (
    _as_python_number,
    _check_metric_constraints,
    _lexico_best_index,
    _metric_constraint_violations,
    _to_float,
    _with_lexico_defaults,
)
from ..result import TIME_TOTAL_S
from ..space import add_cost_to_space, copy_space, define_by_run_func, indexof, is_constant, normalize
from ..trial import flatten_dict, unflatten_dict
from .flow2 import FLOW2
from .search_thread import SearchThread

SEARCH_THREAD_EPS = 1.0
PENALTY = 1e10  # penalty term for constraints
logger = logging.getLogger(__name__)


class _PlaceholderCost(float):
    """The cost assumed for a result that doesn't report one. It isn't a value for the metric constraints."""


class BlendSearch(Searcher):
    """class for BlendSearch algorithm."""

    lagrange = "_lagrange"  # suffix for lagrange-modified metric
    LocalSearch = FLOW2
    # the trial being completed from a reward alone, see _complete_from_reward
    _reward_only_trial = None
    # metric constraints already warned about as missing from a result
    _unreported_metric_constraints = frozenset()
    # whether a trial that started from the low-cost config violated the metric constraints
    _low_cost_start_infeasible = False

    def __init__(
        self,
        metric: Optional[str] = None,
        mode: Optional[str] = None,
        space: Optional[dict] = None,
        low_cost_partial_config: Optional[dict] = None,
        cat_hp_cost: Optional[dict] = None,
        points_to_evaluate: Optional[List[dict]] = None,
        evaluated_rewards: Optional[List] = None,
        time_budget_s: Union[int, float] = None,
        num_samples: Optional[int] = None,
        resource_attr: Optional[str] = None,
        min_resource: Optional[float] = None,
        max_resource: Optional[float] = None,
        reduction_factor: Optional[float] = None,
        global_search_alg: Optional[Searcher] = None,
        config_constraints: Optional[List[Tuple[Callable[[dict], float], str, float]]] = None,
        metric_constraints: Optional[List[Union[Tuple[str, str, float], Tuple[str, str, float, str]]]] = None,
        seed: Optional[int] = 20,
        cost_attr: Optional[str] = "auto",
        cost_budget: Optional[float] = None,
        experimental: Optional[bool] = False,
        lexico_objectives: Optional[dict] = None,
        use_incumbent_result_in_evaluation=False,
        allow_empty_config=False,
    ):
        """Constructor.

        Args:
            metric: A string of the metric name to optimize for.
            mode: A string in ['min', 'max'] to specify the objective as
                minimization or maximization.
            space: A dictionary to specify the search space.
            low_cost_partial_config: A dictionary from a subset of
                controlled dimensions to the initial low-cost values.
                E.g., ```{'n_estimators': 4, 'max_leaves': 4}```.
            cat_hp_cost: A dictionary from a subset of categorical dimensions
                to the relative cost of each choice.
                E.g., ```{'tree_method': [1, 1, 2]}```.
                I.e., the relative cost of the three choices of 'tree_method'
                is 1, 1 and 2 respectively.
            points_to_evaluate: Initial parameter suggestions to be run first.
            evaluated_rewards (list): If you have previously evaluated the
                parameters passed in as points_to_evaluate you can avoid
                re-running those trials by passing in the reward attributes
                as a list so the optimiser can be told the results without
                needing to re-compute the trial. Must be the same or shorter length than
                points_to_evaluate. When provided, `mode` must be specified.
                With metric_constraints, these points can start a local search, but they only
                count as satisfying the constraints if every constraint is on the metric itself,
                since a reward has no other values. The search starts from the best reward that
                satisfies the constraints on the metric, or violates them the least if none does.
            time_budget_s: int or float | Time budget in seconds.
            num_samples: int | The number of configs to try. -1 means no limit on the
                number of configs to try.
            resource_attr: A string to specify the resource dimension and the best
                performance is assumed to be at the max_resource.
            min_resource: A float of the minimal resource to use for the resource_attr.
            max_resource: A float of the maximal resource to use for the resource_attr.
            reduction_factor: A float of the reduction factor used for
                incremental pruning.
            global_search_alg: A Searcher instance as the global search
                instance. If omitted, Optuna is used. The following algos have
                known issues when used as global_search_alg:
                - HyperOptSearch raises exception sometimes
                - TuneBOHB has its own scheduler
            config_constraints: A list of config constraints to be satisfied.
                E.g., ```config_constraints = [(mem_size, '<=', 1024**3)]```.
                `mem_size` is a function which produces a float number for the bytes
                needed for a config.
                It is used to skip configs which do not fit in memory.
            metric_constraints: A list of metric constraints to be satisfied.
                E.g., `[("precision", ">=", 0.9)]`. The sign can be ">=" or "<=".
                A nested metric is named by its keys joined with "/", e.g., "val/precision".
                A trial that reports NaN for a constrained metric, or no numeric value for it,
                is treated as violating the constraint. With "skip" as the fourth item, e.g.,
                `("gpu_memory", "<=", 8, "skip")`, the constraint isn't checked for such a trial.
            seed: An integer of the random seed.
            cost_attr: None or str to specify the attribute to evaluate the cost of different trials.
                Default is "auto", which means that we will automatically choose the cost attribute to use (depending
                on the nature of the resource budget). When cost_attr is set to None, cost differences between different trials will be omitted
                in our search algorithm. When cost_attr is set to a str different from "auto" and "time_total_s",
                this cost_attr must be available in the result dict of the trial.
            cost_budget: A float of the cost budget. Only valid when cost_attr is a str different from "auto" and "time_total_s".
            lexico_objectives: dict, default=None | It specifics information needed to perform multi-objective
                optimization with lexicographic preferences. This is only supported in CFO currently.
                When lexico_objectives is not None, the arguments metric, mode will be invalid.
                This dictionary shall contain the  following fields of key-value pairs:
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
            experimental: A bool of whether to use experimental features.
        """
        self._eps = SEARCH_THREAD_EPS
        self._input_cost_attr = cost_attr
        if cost_attr == "auto":
            if time_budget_s is not None:
                self.cost_attr = TIME_TOTAL_S
            else:
                self.cost_attr = None
            self._cost_budget = None
        else:
            self.cost_attr = cost_attr
            self._cost_budget = cost_budget
        self.penalty = PENALTY  # penalty term for constraints
        self._metric, self._mode = metric, mode
        self._use_incumbent_result_in_evaluation = use_incumbent_result_in_evaluation
        self.lexico_objectives = _with_lexico_defaults(lexico_objectives)
        init_config = low_cost_partial_config or {}
        if space:
            space, init_config, points_to_evaluate = self._copy_space(
                global_search_alg, space, init_config, points_to_evaluate
            )
        if not init_config:
            logger.info(
                "No low-cost partial config given to the search algorithm. "
                "For cost-frugal search, "
                "consider providing low-cost values for cost-related hps via "
                "'low_cost_partial_config'. More info can be found at "
                "https://microsoft.github.io/FLAML/docs/FAQ#about-low_cost_partial_config-in-tune"
            )
        if evaluated_rewards:
            assert mode, "mode must be specified when evaluted_rewards is provided."
            num_points = len(points_to_evaluate or ())
            if len(evaluated_rewards) > num_points:
                raise ValueError(
                    f"evaluated_rewards has more rewards ({len(evaluated_rewards)}) "
                    f"than points_to_evaluate has points ({num_points})."
                )
            self._points_to_evaluate = []
            self._evaluated_rewards = []
            new_points_to_evaluate = points_to_evaluate[len(evaluated_rewards) :]
            self._all_rewards = evaluated_rewards
            # a point without a finite reward failed, so it is no start point, whatever the constraints say. The
            # global search doesn't get it either: Optuna rejects a NaN, and takes an infinite reward for a result
            evaluated = [(p, r) for p, r in zip(points_to_evaluate, evaluated_rewards) if FLOW2._valid_objective(r)]
            self._evaluated_points = [p for p, _ in evaluated]
            evaluated_rewards = [r for _, r in evaluated]
            # how much each reward violates the constraints on the metric itself; it can't show the other ones
            violations = [
                sum(max(v or 0, 0) for v in _metric_constraint_violations({metric: r}, metric_constraints or ()))
                for _, r in evaluated
            ]
            # the best reward that satisfies them, or that violates them the least if none does
            smallest = min(violations, default=None)
            candidates = [r for (_, r), violation in zip(evaluated, violations) if violation == smallest]
            best = (max if mode == "max" else min)(candidates, default=None)
            # only keep the best points as start points
            for p, r in evaluated:
                if r == best:
                    self._points_to_evaluate.append(p)
                    self._evaluated_rewards.append(r)
            self._points_to_evaluate.extend(new_points_to_evaluate)
        else:
            # copy so that popping evaluated points does not empty the caller's list
            self._points_to_evaluate = list(points_to_evaluate or [])
            self._evaluated_rewards = evaluated_rewards or []
        self._config_constraints = config_constraints
        self._metric_constraints = metric_constraints
        _check_metric_constraints(metric_constraints)
        if metric_constraints:
            # metric modified by lagrange
            metric += self.lagrange
        self._cat_hp_cost = cat_hp_cost or {}
        if space:
            add_cost_to_space(space, init_config, self._cat_hp_cost)
        self._ls = self.LocalSearch(
            init_config,
            metric,
            mode,
            space,
            resource_attr,
            min_resource,
            max_resource,
            reduction_factor,
            self.cost_attr,
            seed,
            self.lexico_objectives,
        )
        # the local search shares the objectives, so later changes to them reach it too
        self._ls.lexico_objectives = self.lexico_objectives
        if global_search_alg is not None:
            self._gs = global_search_alg
            if space and hasattr(self._gs, "space") and not callable(getattr(self._gs, "_space", None)):
                # The global search has to see the choices in the same order as the local search.
                # If it samples with a function, _copy_space has already done what is needed.
                self._gs.space = space
        elif getattr(self, "__name__", None) != "CFO":
            # Use define-by-run for OptunaSearch when needed:
            # - Hierarchical/conditional spaces are best supported via define-by-run.
            # - Ray Tune domain/grid specs can trigger an "unresolved search space" warning
            #   unless we switch to define-by-run.
            use_define_by_run = bool(getattr(self._ls, "hierarchical", False))
            if (not use_define_by_run) and isinstance(space, dict) and space:
                try:
                    from .variant_generator import parse_spec_vars

                    _, domain_vars, grid_vars = parse_spec_vars(space)
                    use_define_by_run = bool(domain_vars or grid_vars)
                except Exception:
                    # Be conservative: if we can't determine whether the space is
                    # unresolved, fall back to the original behavior.
                    use_define_by_run = False

            self._use_define_by_run = use_define_by_run
            if use_define_by_run:
                gs_space = partial(define_by_run_func, space=space)
                evaluated_rewards = None  # not supported by define-by-run
            else:
                gs_space = space
            gs_seed = seed - 10 if (seed - 10) >= 0 else seed - 11 + (1 << 32)
            self._gs_seed = gs_seed
            if experimental:
                import optuna as ot

                sampler = ot.samplers.TPESampler(seed=gs_seed, multivariate=True, group=True)
            else:
                sampler = None
            try:
                assert evaluated_rewards
                self._gs = GlobalSearch(
                    space=gs_space,
                    metric=metric,
                    mode=mode,
                    seed=gs_seed,
                    sampler=sampler,
                    points_to_evaluate=self._evaluated_points,
                    evaluated_rewards=evaluated_rewards,
                )
            except (AssertionError, ValueError):
                try:
                    self._gs = GlobalSearch(
                        space=gs_space,
                        metric=metric,
                        mode=mode,
                        seed=gs_seed,
                        sampler=sampler,
                    )
                except ValueError:
                    # Ray Tune's OptunaSearch converts Tune domains into Optuna
                    # distributions. Optuna disallows integer log distributions
                    # with step != 1 (e.g., qlograndint with q>1), which can
                    # raise here. Fall back to FLAML's OptunaSearch wrapper,
                    # which handles these spaces more permissively.
                    if getattr(GlobalSearch, "__module__", "").startswith("ray.tune"):
                        from .suggestion import OptunaSearch as _FallbackOptunaSearch

                        self._gs = _FallbackOptunaSearch(
                            space=gs_space,
                            metric=metric,
                            mode=mode,
                            seed=gs_seed,
                            sampler=sampler,
                        )
                    else:
                        raise
            self._gs.space = space
        else:
            self._gs = None
        self._experimental = experimental
        if getattr(self, "__name__", None) == "CFO" and points_to_evaluate and len(self._points_to_evaluate) > 1:
            # use the best config in points_to_evaluate as the start point
            self._candidate_start_points = {}
            self._started_from_low_cost = not low_cost_partial_config
        else:
            self._candidate_start_points = None
        self._time_budget_s, self._num_samples = time_budget_s, num_samples
        self._allow_empty_config = allow_empty_config
        if space is not None:
            self._init_search()

    @staticmethod
    def _copy_space(global_search, space, init_config, points_to_evaluate):
        """Copy the space and the points in it, so that the caller can use them for another search.

        The choices are sorted in place. A custom function as the global search samples from the
        caller's space and needs the same order there. Nothing is copied in this case, unless the
        function is a partial of define_by_run_func, which can use the copy instead.
        """
        gs_space = getattr(global_search, "_space", None)
        if callable(gs_space) and not (
            isinstance(gs_space, partial)
            and gs_space.func is define_by_run_func
            and gs_space.keywords.get("space") is space
        ):
            return space, init_config, points_to_evaluate
        space, init_config, points_to_evaluate = copy_space(space, init_config, points_to_evaluate)
        if callable(gs_space):
            global_search._space = partial(gs_space, space=space)
            global_search.space = space  # the search decodes the sampled choices with it
        return space, init_config, points_to_evaluate

    def set_search_properties(
        self,
        metric: Optional[str] = None,
        mode: Optional[str] = None,
        config: Optional[Dict] = None,
        **spec,
    ) -> bool:
        if config and not self._ls.space:
            config, self._ls.init_config, self._points_to_evaluate = self._copy_space(
                self._gs, config, self._ls.init_config, self._points_to_evaluate
            )
            self._ls.best_config = flatten_dict(self._ls.init_config)
        metric_changed = mode_changed = False
        if metric and self._metric != metric:
            metric_changed = True
            self._metric = metric
        if metric and self._metric_constraints:
            # metric modified by lagrange
            metric += self.lagrange
            # TODO: don't change metric for global search methods that
            # can handle constraints already
        if mode and self._mode != mode:
            mode_changed = True
            self._mode = mode
        if not self._ls.space:
            # the search space can be set only once
            if config:
                add_cost_to_space(config, self._ls.init_config, self._cat_hp_cost)
            self._ls.set_search_properties(metric, mode, config)
            if self._gs is not None:
                if getattr(self._ls, "hierarchical", False) and hasattr(self, "_gs_seed"):
                    # A hierarchical space needs define-by-run, which is not supported via
                    # set_search_properties. Rebuild the default global search as __init__ does.
                    from functools import partial

                    self._use_define_by_run = True
                    self._gs = GlobalSearch(
                        space=partial(define_by_run_func, space=config),
                        metric=metric or self._gs.metric,
                        mode=mode or self._gs.mode,
                        seed=self._gs_seed,
                        sampler=self._gs._sampler,
                    )
                    self._gs.space = config
                else:
                    self._gs.set_search_properties(metric, mode, config)
                    if not (callable(getattr(self._gs, "_space", None)) and hasattr(self._gs, "space")):
                        # a custom function that has a space keeps it, as in __init__
                        self._gs.space = config
            self._init_search()
        else:
            if metric_changed or mode_changed:
                # reset search when metric or mode changed
                self._ls.set_search_properties(metric, mode)
                if self._gs is not None:
                    self._gs = GlobalSearch(
                        space=self._gs._space,
                        metric=metric,
                        mode=mode,
                        seed=self._gs_seed,
                    )
                    self._gs.space = self._ls.space
                self._init_search()
        if spec:
            # CFO doesn't need these settings
            if "time_budget_s" in spec:
                self._time_budget_s = spec["time_budget_s"]  # budget from now
                now = time.time()
                self._time_used += now - self._start_time
                self._start_time = now
                self._set_deadline()
                if self._input_cost_attr == "auto" and self._time_budget_s:
                    self.cost_attr = self._ls.cost_attr = TIME_TOTAL_S
            if "metric_target" in spec:
                metric_target = spec["metric_target"]
                if metric_target is not None:
                    # e.g. AutoML's best loss, which can be of any real type and size
                    metric_target = _to_float(metric_target)
                # a bare target, like the best loss of AutoML, doesn't tell whether it satisfies the constraints,
                # unless it is the one that a result has already set and verified
                verified = getattr(self, "_metric_target_unverified", None) is False
                if not verified or metric_target != self._metric_target:
                    self._metric_target_unverified = bool(self._metric_constraints)
                self._metric_target = metric_target
            num_samples = spec.get("num_samples")
            if num_samples is not None:
                self._num_samples = (
                    (num_samples + len(self._result) + len(self._trial_proposed_by))
                    if num_samples > 0  # 0 is currently treated the same as -1
                    else num_samples
                )
        return True

    def _set_deadline(self):
        if self._time_budget_s is not None:
            self._deadline = self._time_budget_s + self._start_time
            self._set_eps()
        else:
            self._deadline = np.inf

    def _set_eps(self):
        """set eps for search threads according to time budget"""
        self._eps = max(min(self._time_budget_s / 1000.0, 1.0), 1e-9)

    def _init_search(self):
        """initialize the search"""
        self._start_time = time.time()
        self._time_used = 0
        self._set_deadline()
        self._is_ls_ever_converged = False
        self._subspace = {}  # the subspace for each trial id
        self._metric_target = np.inf * self._ls.metric_op
        # whether the target comes from a result that isn't known to satisfy the metric constraints: one that
        # violates them, or only a reward, without a value for each of them; None before any result
        self._metric_target_unverified = None
        self._search_thread_pool = {
            # id: int -> thread: SearchThread
            0: SearchThread(self._ls.mode, self._gs, self.cost_attr, self._eps)
        }
        self._thread_count = 1  # total # threads created
        self._init_used = self._ls.init_config is None
        self._trial_proposed_by = {}  # trial_id: str -> thread_id: int
        self._trial_signatures = {}
        self._low_cost_trials = set()  # running trials that start from the low-cost config
        self._low_cost_start_infeasible = False
        self._ls_bound_min = normalize(
            copy.deepcopy(self._ls.init_config),
            self._ls.space,
            self._ls.init_config,
            {},
            recursive=True,
        )
        self._ls_bound_max = normalize(
            copy.deepcopy(self._ls.init_config),
            self._ls.space,
            self._ls.init_config,
            {},
            recursive=True,
        )
        self._gs_admissible_min = self._ls_bound_min.copy()
        self._gs_admissible_max = self._ls_bound_max.copy()

        if self._metric_constraints:
            self._metric_constraint_satisfied = False
            self._metric_constraint_penalty = [self.penalty for _ in self._metric_constraints]
        else:
            self._metric_constraint_satisfied = True
            self._metric_constraint_penalty = None
        self.best_resource = self._ls.min_resource
        i = 0
        # config_signature: tuple -> result: Dict
        self._result = {}
        # signatures whose entry in self._result is a placeholder for a config rejected by
        # config_constraints, not an evaluation; they go with the results they mark
        self._config_constraint_signatures = set()
        self._has_suggested = False  # only RandomSearch sets it
        self._empty_config_suggested = False  # whether the empty config, i.e., the default values, was suggested
        self._cost_used = 0
        while self._evaluated_rewards:
            # go over the evaluated rewards
            trial_id = f"trial_for_evaluated_{i}"
            self.suggest(trial_id)
            i += 1

    def save(self, checkpoint_path: str):
        """save states to a checkpoint path."""
        self._time_used += time.time() - self._start_time
        self._start_time = time.time()
        save_object = self
        with open(checkpoint_path, "wb") as outputFile:
            pickle.dump(save_object, outputFile)

    def __setstate__(self, state):
        self.__dict__.update(state)
        if hasattr(self, "_trial_signatures") or not hasattr(self, "_trial_proposed_by"):
            return
        self._trial_signatures = {}
        for trial_id, thread_id in self._trial_proposed_by.items():
            thread = self._search_thread_pool.get(thread_id)
            searcher = getattr(thread, "_search_alg", None)
            if isinstance(searcher, FLOW2) and trial_id in searcher._configs:
                config = searcher._configs[trial_id][0]
                signature = self._ls.config_signature(config, self._subspace.get(trial_id, self._ls.space))
                if signature in self._result:
                    self._trial_signatures[trial_id] = signature
        missing = set(self._trial_proposed_by) - self._trial_signatures.keys()
        pending = [
            signature
            for signature, result in self._result.items()
            if not result and signature not in self._trial_signatures.values()
        ]
        if len(missing) == len(pending) == 1:
            self._trial_signatures[missing.pop()] = pending[0]
        elif missing and pending:
            logger.warning("Legacy checkpoint has pending configurations without recoverable trial identity.")

    def restore(self, checkpoint_path: str):
        """restore states from checkpoint."""
        with open(checkpoint_path, "rb") as inputFile:
            state = pickle.load(inputFile)
        self.__dict__ = state.__dict__
        self._start_time = time.time()
        self._set_deadline()

    @property
    def metric_target(self):
        return self._metric_target

    def _improves_metric_target(self, objective, unverified):
        """Whether a result improves the target: a result known to satisfy the metric constraints goes
        before one that violates them or has no value for one, then the better penalized objective wins."""
        target_unverified = getattr(self, "_metric_target_unverified", None)
        if target_unverified is not None and unverified != target_unverified:
            return target_unverified
        # compared directly in the direction of the mode, without subtracting the float inf placeholder
        return objective > self._metric_target if self._ls.metric_op < 0 else objective < self._metric_target

    @property
    def is_ls_ever_converged(self):
        return self._is_ls_ever_converged

    def _valid_result(self, result):
        if not result:
            return False
        objective = (
            {name: result.get(name) for name in self.lexico_objectives["metrics"]}
            if self.lexico_objectives is not None
            else result.get(self._ls.metric)
        )
        return FLOW2._valid_objective(objective)

    @staticmethod
    def _result_config(result):
        config = result.get("config")
        return (
            config.copy() if config else {key[7:]: value for key, value in result.items() if key.startswith("config/")}
        )

    def _best_candidate(self, candidates):
        eligible = [(key, result) for key, result in candidates if self._valid_result(result)]
        if not eligible:
            return None
        if self.lexico_objectives is not None:
            best = _lexico_best_index([result for _, result in eligible], self.lexico_objectives)
            return eligible[best][0] if best is not None else None
        return min(eligible, key=lambda item: self._ls._to_minimize(item[1][self._ls.metric]))[0]

    def _penalized_objective(self, result, update_penalty, reward_only=False):
        """Return the objective of a result plus its constraint penalty, whether the result satisfies the
        metric constraints as far as it shows, and whether it lacks a value to tell.

        Only completed trials update the penalty coefficients (``update_penalty``); intermediate
        reports are penalized the same way, so that a local search doesn't take an infeasible
        intermediate result as its incumbent. A missing value violates its constraint, unless
        ``reward_only``: such a result can't show whether the constraint holds.
        """
        # the penalty is a float, which e.g. a Decimal loss doesn't mix with, and NumPy scalars such as
        # float16 would overflow in the arithmetic below
        objective = float(_as_python_number(result[self._metric]))
        satisfied, unknown = True, False
        # the largest penalty term, for a missing or infinite value. It is the same for every trial,
        # so a trial with a worse objective and a larger violation never scores better, and it keeps
        # the penalized objective finite. A violating trial can then still score better than a
        # feasible one when its objective is far better; _metric_target prefers the feasible one
        cap = self.penalty**2
        reported = {key: value for key, value in result.items() if not isinstance(value, _PlaceholderCost)}
        constraints = self._metric_constraints
        if reward_only:
            # the other metrics are unknown here, not missing, so "skip" doesn't apply
            constraints = [constraint[:3] for constraint in constraints]
        for i, violation in enumerate(_metric_constraint_violations(reported, constraints)):
            if violation is None:
                if reward_only:
                    # the result can still start a local search
                    unknown = True
                    continue
                name = self._metric_constraints[i][0]
                # an intermediate report can lack a metric that the trial reports at its end
                if update_penalty and name not in self._unreported_metric_constraints:
                    logger.warning(
                        f"Trial result has no numeric value for {name!r} in metric constraints; "
                        "treating it as violated."
                    )
                    self._unreported_metric_constraints |= {name}
                violation = np.inf
            if violation <= 0:
                continue
            satisfied = False
            if not np.isfinite(violation):
                # a missing, NaN or infinite value adds a fixed large term, which keeps the
                # penalized objective finite, so the global search still learns from the trial
                objective += cap * self._ls.metric_op
                continue
            # add penalty term to the metric; it grows with the violation but never
            # exceeds the term for a missing or infinite value, also when the product overflows
            term = self._metric_constraint_penalty[i] * violation
            if term <= cap:
                # this form keeps a tiny term, for which cap / term would overflow
                objective += term / (1 + term / cap) * self._ls.metric_op
            else:
                objective += cap / (1 + cap / term) * self._ls.metric_op
            if update_penalty and self._metric_constraint_penalty[i] < self.penalty:
                self._metric_constraint_penalty[i] += violation
        return objective, satisfied, unknown

    def on_trial_complete(self, trial_id: str, result: Optional[Dict] = None, error: bool = False):
        """search thread updater and cleaner."""
        reserved_signature = self._trial_signatures.pop(trial_id, None)
        if (error or not result) and reserved_signature is not None and not self._result.get(reserved_signature):
            self._result.pop(reserved_signature, None)
        metric_constraint_satisfied = True
        # whether the result has only a reward and doesn't show if each metric constraint holds
        metric_constraint_unknown = False
        if result and not error and self._metric_constraints and FLOW2._valid_objective(result.get(self._metric)):
            # account for metric constraints if any
            objective, metric_constraint_satisfied, metric_constraint_unknown = self._penalized_objective(
                result, update_penalty=True, reward_only=trial_id == self._reward_only_trial
            )
            result[self._metric + self.lagrange] = objective
            if metric_constraint_satisfied and not metric_constraint_unknown:
                if not self._metric_constraint_satisfied:
                    # found a feasible point
                    self._metric_constraint_penalty = [1 for _ in self._metric_constraints]
                self._metric_constraint_satisfied = True
        low_cost_trials = getattr(self, "_low_cost_trials", set())
        if trial_id in low_cost_trials:
            low_cost_trials.remove(trial_id)
            if self._gs is None and not metric_constraint_satisfied:
                # without a global search, restarts are random steps from the low-cost config:
                # let them go further, and try other unordered choices, see _low_cost_start
                self._low_cost_start_infeasible = True
                self._expand_admissible_region(
                    self._ls_bound_min,
                    self._ls_bound_max,
                    self._subspace.get(trial_id, self._ls.space),
                )
        thread_id = self._trial_proposed_by.get(trial_id)
        if thread_id in self._search_thread_pool:
            self._search_thread_pool[thread_id].on_trial_complete(trial_id, result, error)
            del self._trial_proposed_by[trial_id]
        if result:
            config = self._result_config(result)
            if self._allow_empty_config and not config:
                return
            signature = self._ls.config_signature(config, self._subspace.get(trial_id, {}))
            if not error:  # add to result cache
                self._cost_used += result.get(self.cost_attr, 0)
                self._result[signature] = result
                # an evaluation replaces a placeholder for a rejected config
                getattr(self, "_config_constraint_signatures", set()).discard(signature)
                # update target metric if improved
                objective = result.get(self._ls.metric)
                valid_result = self._valid_result(result)
                if valid_result:
                    objective = float(objective)
                # an unverified result guides the search until one is known to satisfy the constraints
                unverified = metric_constraint_unknown or not metric_constraint_satisfied
                if valid_result and self._improves_metric_target(objective, unverified):
                    self._metric_target = objective
                    self._metric_target_unverified = unverified
                    if self._ls.resource:
                        self._best_resource = config[self._ls.resource_attr]
                if thread_id:
                    if not self._metric_constraint_satisfied:
                        # no point has been found to satisfy metric constraint
                        self._expand_admissible_region(
                            self._ls_bound_min,
                            self._ls_bound_max,
                            self._subspace.get(trial_id, self._ls.space),
                        )
                    if (
                        valid_result
                        and self._gs is not None
                        and self._experimental
                        and (not getattr(self, "_use_define_by_run", False))
                    ):
                        self._gs.add_evaluated_point(flatten_dict(config), objective)
                        # TODO: recover when supported
                        # converted = convert_key(config, self._gs.space)
                        # logger.info(converted)
                        # self._gs.add_evaluated_point(converted, objective)
                elif (
                    metric_constraint_satisfied
                    # without a global search, a space of only unordered choices has no random steps:
                    # start a local search from the penalized result of an infeasible start point.
                    # In other spaces it could get stuck where every point nearby is equally bad.
                    or (
                        self._gs is None
                        and not self._metric_constraint_satisfied
                        and len(self._ls._unordered_cat_hp) == len(self._ls._tunable_keys)
                    )
                ) and self._create_condition(result):
                    # thread creator
                    thread_id = self._thread_count
                    self._started_from_given = self._candidate_start_points and trial_id in self._candidate_start_points
                    if self._started_from_given:
                        del self._candidate_start_points[trial_id]
                    else:
                        self._started_from_low_cost = True
                    self._create_thread(config, result, self._subspace.get(trial_id, self._ls.space))
                # reset admissible region to ls bounding box
                self._gs_admissible_min.update(self._ls_bound_min)
                self._gs_admissible_max.update(self._ls_bound_max)
        # cleaner
        if thread_id and thread_id in self._search_thread_pool:
            # local search thread
            self._clean(thread_id)
        if trial_id in self._subspace and not (
            self._candidate_start_points and trial_id in self._candidate_start_points
        ):
            del self._subspace[trial_id]

    def _complete_from_reward(self, trial_id: str, result: Dict):
        """Complete a trial whose result has only the reward, e.g., from evaluated_rewards.

        The reward can only show whether a metric constraint on the metric itself holds. With any other
        constraint, the result can start a local search but doesn't count as satisfying the constraints.
        """
        self._reward_only_trial = trial_id
        try:
            self.on_trial_complete(trial_id, result)
        finally:
            self._reward_only_trial = None

    def _create_thread(self, config, result, space):
        if self.lexico_objectives is None:
            obj = result.get(self._ls.metric)
        else:
            obj = {k: result.get(k) for k in self.lexico_objectives["metrics"]}
        self._search_thread_pool[self._thread_count] = SearchThread(
            self._ls.mode,
            self._ls.create(
                config,
                obj,
                cost=result.get(self.cost_attr, 1),
                space=space,
            ),
            self.cost_attr,
            self._eps,
        )
        self._thread_count += 1
        self._update_admissible_region(
            unflatten_dict(config),
            self._ls_bound_min,
            self._ls_bound_max,
            space,
            self._ls.space,
        )

    def _update_admissible_region(
        self,
        config,
        admissible_min,
        admissible_max,
        subspace: Dict = {},
        space: Dict = {},
    ):
        # update admissible region
        normalized_config = normalize(config, subspace, config, {})
        for key in admissible_min:
            value = normalized_config[key]
            if isinstance(admissible_max[key], list) and hasattr(space[key], "categories"):
                domain = space[key]
                choice = indexof(domain, value)
                self._update_admissible_region(
                    value,
                    admissible_min[key][choice],
                    admissible_max[key][choice],
                    subspace[key],
                    domain[choice],
                )
                if len(admissible_max[key]) > len(domain.categories):
                    # points + index
                    normal = (choice + 0.5) / len(domain.categories)
                    admissible_max[key][-1] = max(normal, admissible_max[key][-1])
                    admissible_min[key][-1] = min(normal, admissible_min[key][-1])
            elif isinstance(value, dict) and isinstance(admissible_max[key], dict):
                self._update_admissible_region(
                    value,
                    admissible_min[key],
                    admissible_max[key],
                    subspace[key],
                    space[key],
                )
            elif isinstance(admissible_max[key], (int, float)):
                if isinstance(value, dict):
                    # a dictionary in a choice that also has other values: use the position of the choice
                    value = (indexof(space[key], value) + 0.5) / len(space[key].categories)
                if value > admissible_max[key]:
                    admissible_max[key] = value
                elif value < admissible_min[key]:
                    admissible_min[key] = value

    def _create_condition(self, result: Dict) -> bool:
        """create thread condition"""
        if len(self._search_thread_pool) < 2:
            return True
        if not self._valid_result(result):
            return False
        obj_median = np.median([thread.obj_best1 for id, thread in self._search_thread_pool.items() if id])
        return self._ls._to_minimize(result[self._ls.metric]) < obj_median

    def _clean(self, thread_id: int):
        """delete thread and increase admissible region if converged,
        merge local threads if they are close
        """
        assert thread_id
        todelete = set()
        for id in self._search_thread_pool:
            if id and id != thread_id:
                if self._inferior(id, thread_id):
                    todelete.add(id)
        for id in self._search_thread_pool:
            if id and id != thread_id:
                if self._inferior(thread_id, id):
                    todelete.add(thread_id)
                    break
        create_new = False
        if self._search_thread_pool[thread_id].converged:
            self._is_ls_ever_converged = True
            todelete.add(thread_id)
            self._expand_admissible_region(
                self._ls_bound_min,
                self._ls_bound_max,
                self._search_thread_pool[thread_id].space,
            )
            if self._candidate_start_points:
                if not self._started_from_given:
                    # remove start points whose perf is worse than the converged
                    obj = self._search_thread_pool[thread_id].obj_best1
                    worse = [
                        trial_id
                        for trial_id, r in self._candidate_start_points.items()
                        if r is not None
                        and (not self._valid_result(r) or self._ls._to_minimize(r[self._ls.metric]) >= obj)
                    ]
                    # logger.info(f"remove candidate start points {worse} than {obj}")
                    for trial_id in worse:
                        del self._candidate_start_points[trial_id]
                if self._candidate_start_points and self._started_from_low_cost:
                    create_new = True
        for id in todelete:
            del self._search_thread_pool[id]
        if create_new:
            self._create_thread_from_best_candidate()

    def _create_thread_from_best_candidate(self):
        if any(result is None for result in self._candidate_start_points.values()):
            return
        best_trial_id = self._best_candidate(self._candidate_start_points.items())
        if best_trial_id is not None:
            # create a new thread
            result = self._candidate_start_points[best_trial_id]
            config = self._result_config(result)
            self._started_from_given = True
            del self._candidate_start_points[best_trial_id]
            self._create_thread(config, result, self._subspace.get(best_trial_id, self._ls.space))

    def _expand_admissible_region(self, lower, upper, space):
        """expand the admissible region for the subspace `space`"""
        for key in upper:
            ub = upper[key]
            if isinstance(ub, list):
                # a list is also possible as a fixed value
                choice = isinstance(space[key], dict) and space[key].get("_choice_")
                if choice:
                    self._expand_admissible_region(lower[key][choice], upper[key][choice], space[key])
            elif isinstance(ub, dict):
                self._expand_admissible_region(lower[key], ub, space[key])
            elif isinstance(ub, (int, float)):  # not a fixed value such as a string
                upper[key] += self._ls.STEPSIZE
                lower[key] -= self._ls.STEPSIZE

    def _inferior(self, id1: int, id2: int) -> bool:
        """whether thread id1 is inferior to id2"""
        t1 = self._search_thread_pool[id1]
        t2 = self._search_thread_pool[id2]
        if t1.obj_best1 < t2.obj_best2:
            return False
        elif t1.resource and t1.resource < t2.resource:
            return False
        elif t2.reach(t1):
            return True
        return False

    def on_trial_result(self, trial_id: str, result: Dict):
        """receive intermediate result."""
        if trial_id not in self._trial_proposed_by:
            return
        thread_id = self._trial_proposed_by[trial_id]
        if thread_id not in self._search_thread_pool:
            return
        if result and self._metric_constraints and FLOW2._valid_objective(result.get(self._metric)):
            result[self._metric + self.lagrange] = self._penalized_objective(result, update_penalty=False)[0]
        self._search_thread_pool[thread_id].on_trial_result(trial_id, result)

    def suggest(self, trial_id: str) -> Optional[Dict]:
        """choose thread, suggest a valid config."""
        if self._init_used and not self._points_to_evaluate:
            if self._cost_budget and self._cost_used >= self._cost_budget:
                return None
            choice, backup = self._select_thread()
            config = self._search_thread_pool[choice].suggest(trial_id)
            if not choice and config is not None and self._ls.resource:
                config[self._ls.resource_attr] = self.best_resource
            elif choice and config is None:
                # local search thread finishes
                if self._search_thread_pool[choice].converged:
                    self._expand_admissible_region(
                        self._ls_bound_min,
                        self._ls_bound_max,
                        self._search_thread_pool[choice].space,
                    )
                    del self._search_thread_pool[choice]
                return
            # preliminary check; not checking config validation
            space = self._search_thread_pool[choice].space
            skip = self._should_skip(choice, trial_id, config, space)
            use_rs = 0
            if skip:
                if choice:
                    return
                # use rs when BO fails to suggest a config
                config, space = self._ls.complete_config({})
                skip = self._should_skip(-1, trial_id, config, space)
                if skip:
                    return
                use_rs = 1
            if choice or self._valid(
                config,
                self._ls.space,
                space,
                self._gs_admissible_min,
                self._gs_admissible_max,
            ):
                # LS or valid or no backup choice
                self._trial_proposed_by[trial_id] = choice
                self._search_thread_pool[choice].running += use_rs
            else:  # invalid config proposed by GS
                if choice == backup:
                    # use CFO's init point
                    init_config = self._ls.init_config
                    config, space = self._ls.complete_config(init_config, self._ls_bound_min, self._ls_bound_max)
                    self._trial_proposed_by[trial_id] = choice
                    self._search_thread_pool[choice].running += 1
                else:
                    thread = self._search_thread_pool[backup]
                    config = thread.suggest(trial_id)
                    space = thread.space
                    skip = self._should_skip(backup, trial_id, config, space)
                    if skip:
                        return
                    self._trial_proposed_by[trial_id] = backup
                    choice = backup
            if not choice:  # global search
                # temporarily relax admissible region for parallel proposals
                self._update_admissible_region(
                    config,
                    self._gs_admissible_min,
                    self._gs_admissible_max,
                    space,
                    self._ls.space,
                )
            else:
                self._update_admissible_region(
                    config,
                    self._ls_bound_min,
                    self._ls_bound_max,
                    space,
                    self._ls.space,
                )
                self._gs_admissible_min.update(self._ls_bound_min)
                self._gs_admissible_max.update(self._ls_bound_max)
            signature = self._ls.config_signature(config, space)
            self._result[signature] = {}
            self._trial_signatures[trial_id] = signature
            self._subspace[trial_id] = space
        else:  # use init config
            if self._candidate_start_points is not None and self._points_to_evaluate:
                self._candidate_start_points[trial_id] = None
            reward = None
            # after the empty config, a restart needs a new start point, unless there is nothing to tune
            needs_new_start = (
                not self._points_to_evaluate
                and getattr(self, "_empty_config_suggested", False)
                and not is_constant(self._ls.space)
            )
            if self._points_to_evaluate:
                init_config = self._points_to_evaluate.pop(0)
                if self._evaluated_rewards:
                    reward = self._evaluated_rewards.pop(0)
                from_low_cost = False
            else:
                init_config = self._ls.init_config
                from_low_cost = True
            if self._allow_empty_config and not init_config and not needs_new_start:
                assert reward is None, "Empty config can't have reward."
                self._empty_config_suggested = True
                return init_config
            if from_low_cost:
                config, space = self._low_cost_start()
            else:
                config, space = self._ls.complete_config(init_config, self._ls_bound_min, self._ls_bound_max)
            config_signature = self._ls.config_signature(config, space)
            if reward is None:
                result = self._result.get(config_signature)
                if result:  # tried before
                    return
                elif result is None:  # not tried before
                    if self._violate_config_constriants(config, config_signature):
                        # violate config constraints
                        return
                    self._result[config_signature] = {}
                    self._trial_signatures[trial_id] = config_signature
                else:  # running but no result yet
                    return
            self._init_used = True
            if from_low_cost:
                self.__dict__.setdefault("_low_cost_trials", set()).add(trial_id)  # not in old checkpoints
            self._trial_proposed_by[trial_id] = 0
            self._search_thread_pool[0].running += 1
            self._subspace[trial_id] = space
            if reward is not None:
                # the reward goes last, as the metric can be the cost itself
                result = {self.cost_attr: _PlaceholderCost(1), self._metric: reward, "config": config}
                # result = self._result[config_signature]
                self._complete_from_reward(trial_id, result)
                return
        if self._use_incumbent_result_in_evaluation:
            if self._trial_proposed_by[trial_id] > 0:
                choice_thread = self._search_thread_pool[self._trial_proposed_by[trial_id]]
                config[INCUMBENT_RESULT] = choice_thread.best_result
        return config

    def _low_cost_start(self) -> Tuple[Dict, Dict]:
        """Get a start point from the low-cost config.

        The first one is the low-cost config, the next ones are random steps from it. These steps keep the
        unordered choices, so if a start point violated the metric constraints, the choices are sampled.
        """
        init_config = self._ls.init_config
        config, space = self._ls.complete_config(init_config, self._ls_bound_min, self._ls_bound_max)
        if self._low_cost_start_infeasible:
            unordered = {
                key
                for key, value in init_config.items()
                # a list holds the low-cost config of each choice
                if getattr(self._ls.space.get(key), "ordered", True) is False and not isinstance(value, list)
            }
            if unordered:
                config, space = self._ls.complete_config(
                    {key: value for key, value in config.items() if key not in unordered}
                )
        return config, space

    def _has_run_trials(self):
        """Whether a trial is pending or has a result, not counting configs rejected by config_constraints.

        Rewards given with ``evaluated_rewards`` count as results, also before the search space is
        known, while they wait to be added to the results.
        """
        if getattr(self, "_trial_proposed_by", None) or getattr(self, "_evaluated_rewards", None):
            return True
        rejected = getattr(self, "_config_constraint_signatures", ())
        return any(result and signature not in rejected for signature, result in getattr(self, "_result", {}).items())

    def _violate_config_constriants(self, config, config_signature):
        """check if config violates config constraints.
        If so, set the result to worst and return True.
        """
        if not self._config_constraints:
            return False
        for constraint in self._config_constraints:
            func, sign, threshold = constraint
            value = func(config)
            if (
                sign == "<="
                and value > threshold
                or sign == ">="
                and value < threshold
                or sign == ">"
                and value <= threshold
                or sign == "<"
                and value > threshold
            ):
                self._result[config_signature] = {
                    self._metric: np.inf * self._ls.metric_op,
                    "time_total_s": 1,
                }
                # these entries are not evaluations, see _has_run_trials
                self.__dict__.setdefault("_config_constraint_signatures", set()).add(config_signature)
                return True
        return False

    def _should_skip(self, choice, trial_id, config, space) -> bool:
        """if config is None or config's result is known or constraints are violated
        return True; o.w. return False
        """
        if config is None:
            return True
        config_signature = self._ls.config_signature(config, space)
        exists = config_signature in self._result
        if not exists:
            # check constraints
            exists = self._violate_config_constriants(config, config_signature)
        if exists:  # suggested before (including violate constraints)
            if choice >= 0:  # not fallback to rs
                result = self._result.get(config_signature)
                if result:  # finished
                    self._search_thread_pool[choice].on_trial_complete(trial_id, result, error=False)
                    if choice:
                        # local search thread
                        self._clean(choice)
                # else:     # running
                #     # tell the thread there is an error
                #     self._search_thread_pool[choice].on_trial_complete(
                #         trial_id, {}, error=True)
            return True
        return False

    def _select_thread(self) -> Tuple:
        """thread selector; use can_suggest to check LS availability"""
        # calculate min_eci according to the budget left
        min_eci = np.inf
        if self.cost_attr == TIME_TOTAL_S:
            now = time.time()
            min_eci = self._deadline - now
            if min_eci <= 0:
                # return -1, -1
                # keep proposing new configs assuming no budget left
                min_eci = 0
            elif self._num_samples and self._num_samples > 0:
                # estimate time left according to num_samples limitation
                num_finished = len(self._result)
                num_proposed = num_finished + len(self._trial_proposed_by)
                num_left = max(self._num_samples - num_proposed, 0)
                if num_proposed > 0:
                    time_used = now - self._start_time + self._time_used
                    min_eci = min(min_eci, time_used / num_finished * num_left)
                # print(f"{min_eci}, {time_used / num_finished * num_left}, {num_finished}, {num_left}")
        elif self.cost_attr is not None and self._cost_budget:
            min_eci = max(self._cost_budget - self._cost_used, 0)
        elif self._num_samples and self._num_samples > 0:
            num_finished = len(self._result)
            num_proposed = num_finished + len(self._trial_proposed_by)
            min_eci = max(self._num_samples - num_proposed, 0)
        # update priority
        max_speed = 0
        for thread in self._search_thread_pool.values():
            if thread.speed > max_speed:
                max_speed = thread.speed
        for thread in self._search_thread_pool.values():
            thread.update_eci(self._metric_target, max_speed)
            if thread.eci < min_eci:
                min_eci = thread.eci
        for thread in self._search_thread_pool.values():
            thread.update_priority(min_eci)

        top_thread_id = backup_thread_id = 0
        priority1 = priority2 = self._search_thread_pool[0].priority
        for thread_id, thread in self._search_thread_pool.items():
            if thread_id and thread.can_suggest:
                priority = thread.priority
                if priority > priority1:
                    priority1 = priority
                    top_thread_id = thread_id
                if priority > priority2 or backup_thread_id == 0:
                    priority2 = priority
                    backup_thread_id = thread_id
        return top_thread_id, backup_thread_id

    def _valid(self, config: Dict, space: Dict, subspace: Dict, lower: Dict, upper: Dict) -> bool:
        """config validator"""
        normalized_config = normalize(config, subspace, config, {})
        for key, lb in lower.items():
            if key in config:
                value = normalized_config[key]
                if isinstance(lb, list):
                    if not hasattr(space[key], "categories"):
                        continue  # a fixed list
                    index = indexof(space[key], value)
                    domain = space[key].categories[index]
                    nestedspace = subspace[key]
                    lb = lb[index]
                    ub = upper[key][index]
                elif isinstance(lb, dict):
                    nestedspace = subspace[key]
                    domain = space[key]
                    ub = upper[key]
                else:
                    nestedspace = None
                if nestedspace:
                    valid = self._valid(value, domain, nestedspace, lb, ub)
                    if not valid:
                        return False
                elif isinstance(lower[key], (int, float)) and (  # not a fixed value such as a string
                    value + self._ls.STEPSIZE < lower[key] or value > upper[key] + self._ls.STEPSIZE
                ):
                    return False
        return True

    @property
    def results(self) -> List[Dict]:
        """A list of dicts of results for each evaluated configuration.

        Each dict has "config" and metric names as keys.
        The returned dict includes the initial results provided via `evaluated_reward`.
        """
        return [x for x in getattr(self, "_result", {}).values() if x]


try:
    from ray import __version__ as ray_version

    assert ray_version >= "1.10.0"
    from ray.tune import (
        choice,
        loguniform,
        qloguniform,
        qrandint,
        qrandn,
        quniform,
        randint,
        randn,
        uniform,
    )
except (ImportError, AssertionError):
    from ..sample import (
        choice,
        loguniform,
        qloguniform,
        qrandint,
        qrandn,
        quniform,
        randint,
        randn,
        uniform,
    )

try:
    from nni.tuner import Tuner as NNITuner
    from nni.utils import extract_scalar_reward
except ImportError:
    NNITuner = object

    def extract_scalar_reward(x: Dict):
        return x.get("default")


class BlendSearchTuner(BlendSearch, NNITuner):
    """Tuner class for NNI."""

    def receive_trial_result(self, parameter_id, parameters, value, **kwargs):
        """Receive trial's final result.

        Args:
            parameter_id: int.
            parameters: object created by `generate_parameters()`.
            value: final metrics of the trial, including default metric.
        """
        reported = value if isinstance(value, dict) else {}
        result = {
            # other reported metrics, e.g., for metric constraints
            **reported,
            "config": parameters,
            # if nni does not report training cost,
            # using sequence as an approximation.
            # if no sequence, using a constant 1
            self.cost_attr: reported.get(self.cost_attr, _PlaceholderCost(reported.get("sequence", 1))),
            # the reward goes last, as the metric can be the cost itself
            self._metric: extract_scalar_reward(value),
        }
        if isinstance(value, dict):
            self.on_trial_complete(str(parameter_id), result)
        else:
            self._complete_from_reward(str(parameter_id), result)

    ...

    def generate_parameters(self, parameter_id, **kwargs) -> Dict:
        """Returns a set of trial (hyper-)parameters, as a serializable object.

        Args:
            parameter_id: int.
        """
        return self.suggest(str(parameter_id))

    ...

    def update_search_space(self, search_space):
        """Required by NNI.

        Tuners are advised to support updating search space at run-time.
        If a tuner can only set search space once before generating first hyper-parameters,
        it should explicitly document this behaviour.

        Args:
            search_space: JSON object created by experiment owner.
        """
        config = {}
        for key, value in search_space.items():
            v = value.get("_value")
            _type = value["_type"]
            if _type == "choice":
                config[key] = choice(v)
            elif _type == "randint":
                config[key] = randint(*v)
            elif _type == "uniform":
                config[key] = uniform(*v)
            elif _type == "quniform":
                config[key] = quniform(*v)
            elif _type == "loguniform":
                config[key] = loguniform(*v)
            elif _type == "qloguniform":
                config[key] = qloguniform(*v)
            elif _type == "normal":
                config[key] = randn(*v)
            elif _type == "qnormal":
                config[key] = qrandn(*v)
            else:
                raise ValueError(f"unsupported type in search_space {_type}")
        # low_cost_partial_config is passed to constructor,
        # which is before update_search_space() is called
        init_config = self._ls.init_config
        add_cost_to_space(config, init_config, self._cat_hp_cost)
        self._ls = self.LocalSearch(
            init_config,
            self._ls.metric,
            self._mode,
            config,
            self._ls.resource_attr,
            self._ls.min_resource,
            self._ls.max_resource,
            self._ls.resource_multiple_factor,
            cost_attr=self.cost_attr,
            seed=self._ls.seed,
            lexico_objectives=self.lexico_objectives,
        )
        self._ls.lexico_objectives = self.lexico_objectives
        if self._gs is not None:
            self._gs = GlobalSearch(
                space=config,
                metric=self._metric,
                mode=self._mode,
                sampler=self._gs._sampler,
            )
            self._gs.space = config
        self._init_search()


class CFO(BlendSearchTuner):
    """class for CFO algorithm."""

    __name__ = "CFO"

    def suggest(self, trial_id: str) -> Optional[Dict]:
        # Number of threads is 1 or 2. Thread 0 is a vacuous thread
        assert len(self._search_thread_pool) < 3, len(self._search_thread_pool)
        # When a local thread converges, the number of threads is 1
        # Need to restart
        self._init_used = len(self._search_thread_pool) == 2
        return super().suggest(trial_id)

    def _select_thread(self) -> Tuple:
        for key in self._search_thread_pool:
            if key:
                return key, key

    def _create_condition(self, result: Dict) -> bool:
        """create thread condition"""
        if self._points_to_evaluate:
            # still evaluating user-specified init points
            # we evaluate all candidate start points before we
            # create the first local search thread
            return False
        if len(self._search_thread_pool) == 2:
            return False
        if self._candidate_start_points and self._thread_count == 1:
            if not self._valid_result(result) or any(value is None for value in self._candidate_start_points.values()):
                return False
            # result needs to match or exceed the best candidate start point
            if self.lexico_objectives is not None:
                marker = object()
                return self._best_candidate([*self._candidate_start_points.items(), (marker, result)]) is marker
            obj_best = min(
                (
                    self._ls._to_minimize(r[self._ls.metric])
                    for r in self._candidate_start_points.values()
                    if self._valid_result(r)
                ),
                default=np.inf,
            )

            return self._ls._to_minimize(result[self._ls.metric]) <= obj_best
        else:
            return True

    def on_trial_complete(self, trial_id: str, result: Optional[Dict] = None, error: bool = False):
        super().on_trial_complete(trial_id, result, error)
        if self._candidate_start_points and trial_id in self._candidate_start_points:
            # the trial is a candidate start point, unless it is empty: a local search needs the values
            if error or not self._valid_result(result) or not self._result_config(result):
                del self._candidate_start_points[trial_id]
                self._subspace.pop(trial_id, None)
            else:
                self._candidate_start_points[trial_id] = result
            if len(self._search_thread_pool) < 2 and not self._points_to_evaluate:
                self._create_thread_from_best_candidate()


class RandomSearch(CFO):
    """Class for random search."""

    def suggest(self, trial_id: str) -> Optional[Dict]:
        if self._points_to_evaluate:
            config = super().suggest(trial_id)
        else:
            config, _ = self._ls.complete_config({})
        if config is not None:
            self._has_suggested = True
        return config

    def _has_run_trials(self):
        # it keeps no results, so every suggested config counts: also an empty one, and one whose trial failed
        return getattr(self, "_has_suggested", False) or super()._has_run_trials()

    def on_trial_complete(self, trial_id: str, result: Optional[Dict] = None, error: bool = False):
        return

    def on_trial_result(self, trial_id: str, result: Dict):
        return
