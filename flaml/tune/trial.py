# Copyright 2020 The Ray Authors.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

# http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# This source file is adapted here because ray does not fully support Windows.

# Copyright (c) Microsoft Corporation.
import math
import operator
import time
import uuid
from collections import Counter, OrderedDict, defaultdict, deque
from decimal import Decimal
from fractions import Fraction
from numbers import Number

import numpy as np

from ._objectives import _compare, _is_finite, _to_exact


def _copy_result(value, memo=None):
    """Snapshot report containers without cloning opaque model or artifact payloads."""
    container_type = type(value)
    if container_type not in (dict, list, tuple, Counter, defaultdict, OrderedDict):
        return value
    if memo is None:
        memo = {}
    identity = id(value)
    if identity in memo:
        return memo[identity]
    if isinstance(value, dict):
        result = memo[identity] = (
            defaultdict(value.default_factory) if container_type is defaultdict else container_type()
        )
        for key, item in value.items():
            result[key] = _copy_result(item, memo)
    elif isinstance(value, list):
        result = memo[identity] = []
        result.extend(_copy_result(item, memo) for item in value)
    else:
        items = [_copy_result(item, memo) for item in value]
        if identity not in memo:
            memo[identity] = tuple(items)
    return memo[identity]


def flatten_dict(dt, delimiter="/", prevent_delimiter=False):
    dt = dt.copy()
    if prevent_delimiter and any(delimiter in key for key in dt):
        # Raise if delimiter is any of the keys
        raise ValueError(
            "Found delimiter `{}` in key when trying to flatten array."
            "Please avoid using the delimiter in your specification."
        )
    while any(isinstance(v, dict) for v in dt.values()):
        remove = []
        add = {}
        for key, value in dt.items():
            if isinstance(value, dict):
                for subkey, v in value.items():
                    if prevent_delimiter and delimiter in subkey:
                        # Raise  if delimiter is in any of the subkeys
                        raise ValueError(
                            "Found delimiter `{}` in key when trying to "
                            "flatten array. Please avoid using the delimiter "
                            "in your specification."
                        )
                    add[delimiter.join([key, str(subkey)])] = v
                remove.append(key)
        dt.update(add)
        for k in remove:
            del dt[k]
    return dt


def unflatten_dict(dt, delimiter="/"):
    """Unflatten dict. Does not support unflattening lists."""
    dict_type = type(dt)
    out = dict_type()
    for key, val in dt.items():
        path = key.split(delimiter)
        item = out
        for k in path[:-1]:
            item = item.setdefault(k, dict_type())
        item[path[-1]] = val
    return out


def _infinite_beyond_float(value):
    """``value`` as a float, which is infinite if a finite ``value`` is beyond the float range."""
    try:
        return float(value)
    except OverflowError:
        return math.inf if value > 0 else -math.inf


def _average(formula, values, exact_formula=None):
    """``formula(values)``, and the exact average if that has to be used instead, otherwise None.

    It is used if the values don't mix, like a Decimal and a float, or if the average is beyond the float
    range. The first value returned is then its float, which is infinite in the second case.
    """
    try:
        average = formula(values)
        # an average of np.timedelta64 values keeps its unit
        if isinstance(average, np.timedelta64) or math.isfinite(average) or not all(map(_is_finite, values)):
            return average, None
    except (ArithmeticError, TypeError):
        finite = [_is_finite(value) for value in values]
        if not all(finite):
            return formula([0.0 if is_finite else float(value) for value, is_finite in zip(values, finite)]), None
    exact = (exact_formula or formula)([Fraction(_to_exact(value)) for value in values])
    return _infinite_beyond_float(exact), exact


class Trial:
    """A trial object holds the state for one model training run.
    Trials are themselves managed by the TrialRunner class, which implements
    the event loop for submitting trial runs to a Ray cluster.
    Trials start in the PENDING state, and transition to RUNNING once started.
    On error it transitions to ERROR, otherwise TERMINATED on success.
    Attributes:
        trainable_name (str): Name of the trainable object to be executed.
        config (dict): Provided configuration dictionary with evaluated params.
        trial_id (str): Unique identifier for the trial.
        local_dir (str): Local_dir as passed to tune.run.
        logdir (str): Directory where the trial logs are saved.
        evaluated_params (dict): Evaluated parameters by search algorithm,
        experiment_tag (str): Identifying trial name to show in the console.
        resources (Resources): Amount of resources that this trial will use.
        status (str): One of PENDING, RUNNING, PAUSED, TERMINATED, ERROR/
        error_file (str): Path to the errors that this trial has raised.
    """

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    TERMINATED = "TERMINATED"
    ERROR = "ERROR"

    @classmethod
    def generate_id(cls):
        return str(uuid.uuid1().hex)[:8]

    def update_last_result(self, result):
        if self.experiment_tag:
            result.update(experiment_tag=self.experiment_tag)

        self.last_result = result
        self.last_update_time = time.time()

        for metric, value in flatten_dict(result).items():
            if isinstance(value, Number):
                if isinstance(value, Decimal) and value.is_nan():
                    # a signaling NaN can't be converted to a float
                    value = math.nan
                # Accumulate in Python arithmetic so narrow NumPy scalars do not overflow before division.
                # np.timedelta64 is an integer subclass, but its averages must retain the duration units.
                sample = value
                if isinstance(value, (np.integer, np.floating)) and not isinstance(value, np.timedelta64):
                    sample = value.item()
                if metric not in self.metric_analysis:
                    self.metric_analysis[metric] = {
                        "max": value,
                        "min": value,
                        "avg": sample,
                        "last": value,
                    }
                    self.metric_n_steps[metric] = {}
                    self.metric_n_reports[metric] = 1
                    for n in self.n_steps:
                        key = f"last-{n:d}-avg"
                        self.metric_analysis[metric][key] = sample
                        # Store n as string for correct restore.
                        self.metric_n_steps[metric][str(n)] = deque([sample], maxlen=n)
                else:
                    self.metric_n_reports[metric] += 1
                    step = self.metric_n_reports[metric]
                    # like max() and min() of floats, also for a NaN after a Decimal, or for types that don't mix
                    for scope, is_better in (("max", operator.gt), ("min", operator.lt)):
                        if not _compare(is_better, self.metric_analysis[metric][scope], value):
                            self.metric_analysis[metric][scope] = value
                    # the last average is kept exact if it is beyond the float range: later reports can bring it back
                    average, exact = _average(
                        lambda values: 1 / step * (values[0] + (step - 1) * values[1]),
                        (sample, self._exact_averages.pop(metric, self.metric_analysis[metric]["avg"])),
                        lambda values: (values[0] + (step - 1) * values[1]) / step,
                    )
                    self.metric_analysis[metric]["avg"] = average
                    if exact is not None and math.isinf(average):
                        self._exact_averages[metric] = exact
                    self.metric_analysis[metric]["last"] = value

                    for n in self.n_steps:
                        key = f"last-{n:d}-avg"
                        window = self.metric_n_steps[metric][str(n)]
                        window.append(sample)
                        self.metric_analysis[metric][key] = _average(lambda values: sum(values) / len(values), window)[
                            0
                        ]

    def set_status(self, status):
        """Sets the status of the trial."""
        self.status = status
        if status == Trial.RUNNING:
            if self.start_time is None:
                self.start_time = time.time()

    def is_finished(self):
        return self.status in [Trial.ERROR, Trial.TERMINATED]
