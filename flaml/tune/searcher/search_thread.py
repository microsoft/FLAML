# !
#  * Copyright (c) Microsoft Corporation. All rights reserved.
#  * Licensed under the MIT License. See LICENSE file in the
#  * project root for license information.
from typing import Dict, Optional

import numpy as np

try:
    from ray import __version__ as ray_version

    assert ray_version >= "1.10.0"
    if ray_version.startswith("1."):
        from ray.tune.suggest import Searcher
    else:
        from ray.tune.search import Searcher
except (ImportError, AssertionError):
    from .suggestion import Searcher
import logging

from ..result import TIME_TOTAL_S
from ..space import add_cost_to_space, unflatten_hierarchical
from .flow2 import FLOW2

logger = logging.getLogger(__name__)


def _recursive_dict_update(target: Dict, source: Dict) -> None:
    """Recursively update target dictionary with source dictionary.

    Unlike dict.update(), this function merges nested dictionaries instead of
    replacing them entirely. This is crucial for configurations with nested
    structures (e.g., XGBoost params).

    Args:
        target: The dictionary to be updated (modified in place).
        source: The dictionary containing values to merge into target.

    Example:
        >>> target = {'params': {'eta': 0.1, 'max_depth': 3}}
        >>> source = {'params': {'verbosity': 0}}
        >>> _recursive_dict_update(target, source)
        >>> target
        {'params': {'eta': 0.1, 'max_depth': 3, 'verbosity': 0}}
    """
    for key, value in source.items():
        if isinstance(value, dict) and key in target and isinstance(target[key], dict):
            _recursive_dict_update(target[key], value)
        else:
            target[key] = value


class SearchThread:
    """Class of global or local search thread."""

    def __init__(
        self,
        mode: str = "min",
        search_alg: Optional[Searcher] = None,
        cost_attr: Optional[str] = TIME_TOTAL_S,
        eps: Optional[float] = 1.0,
    ):
        """When search_alg is omitted, use local search FLOW2."""
        self._search_alg = search_alg
        self._is_ls = isinstance(search_alg, FLOW2)
        self._mode = mode
        self._metric_op = 1 if mode == "min" else -1
        cost = getattr(search_alg, "cost_incumbent", None)
        self.cost_best = self.cost_last = self.cost_total = self.cost_best1 = 0 if cost is None else cost
        self._eps = eps
        self.cost_best2 = 0
        best_obj = getattr(search_alg, "best_obj", None)
        self.obj_best1 = self.obj_best2 = best_obj if FLOW2._valid_objective(best_obj) else np.inf
        self.best_result = None
        # eci: estimated cost for improvement
        self.eci = self.cost_best
        self.priority = self.speed = 0
        self._init_config = True
        self.running = 0  # the number of running trials from the thread
        # trials whose proposal of the underlying search algorithm is still outstanding (not completed or retired)
        self._proposed = set()
        # trials whose proposal was retired while the trial runs another configuration
        self._replaced = set()
        # completions of trials restored from an older checkpoint whose proposals cannot be told apart
        self._unattributed = 0
        self.cost_attr = cost_attr
        if search_alg:
            self.space = self._space = search_alg.space  # unflattened space
            if self.space and not isinstance(search_alg, FLOW2) and isinstance(search_alg._space, dict):
                # remember const config
                self._const = add_cost_to_space(self.space, {}, {})

    def __setstate__(self, state):
        self.__dict__.update(state)
        # checkpoints written before proposals were tracked have no such sets: their proposals are not tracked
        # and complete as before, except where the ownership of outstanding trials is ambiguous (see below)
        legacy = not hasattr(self, "_proposed")
        for name in ("_proposed", "_replaced"):
            if not hasattr(self, name):
                setattr(self, name, set())
        if not hasattr(self, "_unattributed"):
            self._unattributed = 0
        search_alg = getattr(self, "_search_alg", None)
        if (
            legacy
            and search_alg is not None
            and not isinstance(search_alg, FLOW2)
            and not hasattr(search_alg, "_ot_trials")
            and self._init_config
            and self.running > 1
        ):
            # the initial configuration and a proposal of this search algorithm are outstanding, and the checkpoint
            # does not say which trial is which: reporting either to the algorithm could hand it a trial it never
            # proposed, so the completions of these trials are not reported to it
            self._unattributed = self.running
            logger.warning(
                "Checkpoint written before proposals were tracked: %d outstanding trials cannot be attributed to the "
                "search algorithm, their completions are not reported to it.",
                self.running,
            )
        for name in ("obj_best1", "obj_best2"):
            if not FLOW2._valid_objective(getattr(self, name, None)):
                setattr(self, name, np.inf)
        for name in ("cost_best", "cost_last", "cost_total", "cost_best1", "cost_best2"):
            if getattr(self, name, None) is None:
                setattr(self, name, 0)

    def suggest(self, trial_id: str) -> Optional[Dict]:
        """Use the suggest() of the underlying search algorithm."""
        if isinstance(self._search_alg, FLOW2):
            config = self._search_alg.suggest(trial_id)
        else:
            try:
                config = self._search_alg.suggest(trial_id)
                if isinstance(self._search_alg._space, dict):
                    _recursive_dict_update(config, self._const)
                else:
                    # define by run
                    config, self.space = unflatten_hierarchical(config, self._space)
            except FloatingPointError:
                logger.warning("The global search method raises FloatingPointError. " "Ignoring for this iteration.")
                config = None
        if config is not None:
            self.running += 1
            if not isinstance(self._search_alg, FLOW2):
                self._proposed.add(trial_id)
        return config

    def retire_proposal(self, trial_id: str, replaced: bool = False) -> bool:
        """Drop the proposal of the underlying search algorithm for the trial without recording a result:
        the algorithm is told the trial failed (so that it can propose again) and the running slot is released.

        Set `replaced` when the trial goes on with another configuration: its later result and completion are
        then not reported to the algorithm, which never proposed that configuration.
        """
        if replaced:
            # also when the proposal was completed already (e.g. by _should_skip): the backend has had its say
            self._replaced.add(trial_id)
        if trial_id not in self._proposed:
            return False
        self._proposed.discard(trial_id)
        search_alg = self._search_alg
        ot_trials = getattr(search_alg, "_ot_trials", None)
        # an Optuna backend only knows the trials it asked for; any other Searcher is told through the protocol
        if ot_trials is None or trial_id in ot_trials:
            search_alg.on_trial_complete(trial_id, None, error=True)
        self.running -= 1
        return True

    def update_priority(self, eci: Optional[float] = 0):
        # optimistic projection
        self.priority = eci * self.speed - self.obj_best1

    def update_eci(self, metric_target: float, max_speed: Optional[float] = np.inf):
        # calculate eci: estimated cost for improvement over metric_target
        best_obj = metric_target * self._metric_op
        if not self.speed:
            self.speed = max_speed
        self.eci = max(self.cost_total - self.cost_best1, self.cost_best1 - self.cost_best2)
        if self.obj_best1 > best_obj and self.speed > 0:
            self.eci = max(self.eci, 2 * (self.obj_best1 - best_obj) / self.speed)

    def _update_speed(self):
        # calculate speed; use 0 for invalid speed temporarily
        if self.obj_best2 > self.obj_best1:
            # discount the speed if there are unfinished trials
            self.speed = (
                (self.obj_best2 - self.obj_best1) / self.running / (max(self.cost_total - self.cost_best2, self._eps))
            )
        else:
            self.speed = 0

    def on_trial_complete(self, trial_id: str, result: Optional[Dict] = None, error: bool = False):
        """Update the statistics of the thread."""
        if not self._search_alg:
            return
        proposed = trial_id in self._proposed
        self._proposed.discard(trial_id)
        replaced = trial_id in self._replaced
        self._replaced.discard(trial_id)
        if not proposed and not replaced and self._unattributed > 0:
            # an outstanding trial of an older checkpoint
            self._unattributed -= 1
            replaced = True
        optuna_trials = getattr(self._search_alg, "_ot_trials", None)
        if replaced:
            # the proposal of the search algorithm for this trial was retired
            pass
        elif optuna_trials is None or trial_id in optuna_trials:
            if self._is_ls or not self._init_config or optuna_trials is not None or proposed:
                callback_result, callback_error = result, error
                if optuna_trials is not None and result and not error:
                    metrics = self._search_alg.metric
                    values = (
                        [result.get(key) for key in metrics] if isinstance(metrics, list) else [result.get(metrics)]
                    )
                    if any(value is None for value in values):
                        callback_result = None
                    elif not all(FLOW2._valid_objective(value) for value in values):
                        callback_result, callback_error = None, True
                try:
                    self._search_alg.on_trial_complete(
                        trial_id, None if callback_error else callback_result, callback_error
                    )
                except RuntimeError as e:
                    # rs is used in place of optuna sometimes
                    if not str(e).endswith("has already finished and can not be updated."):
                        raise e
            else:
                # init config is not proposed by self._search_alg
                # under this thread
                self._init_config = False
        if result:
            self.cost_last = result.get(self.cost_attr, 1)
            self.cost_total += self.cost_last
            if (
                not error
                and self._search_alg.metric in result
                and FLOW2._valid_objective(result[self._search_alg.metric])
                and getattr(self._search_alg, "lexico_objectives", None) is None
            ):
                # TODO: Improve this behavior. When lexico_objectives is provided to CFO,
                # related variables are not callable.
                obj = result[self._search_alg.metric] * self._metric_op
                if obj < self.obj_best1 or self.best_result is None:
                    self.cost_best2 = self.cost_best1
                    self.cost_best1 = self.cost_total
                    self.obj_best2 = obj if np.isinf(self.obj_best1) else self.obj_best1
                    self.obj_best1 = obj
                    self.cost_best = self.cost_last
                    self.best_result = result
            if getattr(self._search_alg, "lexico_objectives", None) is None:
                # TODO: Improve this behavior. When lexico_objectives is provided to CFO,
                # related variables are not callable.
                self._update_speed()
        self.running -= 1
        assert self.running >= 0

    def on_trial_result(self, trial_id: str, result: Dict):
        # TODO update the statistics of the thread with partial result?
        if not self._search_alg:
            return
        if trial_id in self._replaced:
            pass
        elif not hasattr(self._search_alg, "_ot_trials") or (trial_id in self._search_alg._ot_trials):
            valid = True
            if hasattr(self._search_alg, "_ot_trials"):
                metric = self._search_alg.metric
                valid = (
                    all(FLOW2._valid_objective(result.get(key)) for key in metric)
                    if isinstance(metric, list)
                    else FLOW2._valid_objective(result.get(metric))
                )
            try:
                if valid:
                    self._search_alg.on_trial_result(trial_id, result)
            except RuntimeError as e:
                # rs is used in place of optuna sometimes
                if not str(e).endswith("has already finished and can not be updated."):
                    raise e
        new_cost = result.get(self.cost_attr, 1)
        if self.cost_last < new_cost:
            self.cost_last = new_cost
            # self._update_speed()

    @property
    def converged(self) -> bool:
        return self._search_alg.converged

    @property
    def resource(self) -> float:
        return self._search_alg.resource

    def reach(self, thread) -> bool:
        """Whether the incumbent can reach the incumbent of thread."""
        return self._search_alg.reach(thread._search_alg)

    @property
    def can_suggest(self) -> bool:
        """Whether the thread can suggest new configs."""
        return self._search_alg.can_suggest
