"""!
 * Copyright (c) Microsoft Corporation. All rights reserved.
 * Licensed under the MIT License.
"""

import base64
import json
import logging
import os
from contextlib import contextmanager
from decimal import Decimal
from fractions import Fraction
from typing import IO

import numpy as np

from flaml.tune._objectives import _to_float

logger = logging.getLogger("flaml.automl")


def _encode_record(record):
    arrays = []
    keys = []
    tuples = []

    def encode(value, path):
        if isinstance(value, (np.integer, np.floating, np.bool_)) and path and path[0] in ("config", "hyperparameters"):
            # Keep ordinary scalar values readable by existing JSON consumers.
            raw = encode(np.asarray(value), path)
            arrays[-1]["scalar"] = raw
        if isinstance(value, np.ndarray):
            if type(value) is not np.ndarray:
                raise TypeError(f"Unsupported training log array subclass: {type(value).__name__}")
            if (
                value.dtype.hasobject
                or value.dtype.fields is not None
                or value.dtype.metadata is not None
                or not value.itemsize
                or np.dtype(value.dtype.str) != value.dtype
            ):
                raise TypeError(f"Unsupported training log array dtype: {value.dtype}")
            arrays.append({"path": path, "dtype": value.dtype.str, "shape": value.shape})
            return base64.b64encode(value.tobytes()).decode("ascii")
        if isinstance(value, dict):
            encoded = {}
            for key, item in value.items():
                if not isinstance(key, str):
                    if isinstance(key, np.generic):
                        key = key.item()
                    if key is not None and not isinstance(key, (bool, int, float)):
                        raise TypeError(f"Unsupported training log key type: {type(key).__name__}")
                    name = json.dumps(key, allow_nan=False)
                    keys.append([path, name, key])
                else:
                    name = key
                if name in encoded:
                    raise ValueError(f"Ambiguous training log key: {name!r}")
                encoded[name] = encode(item, [*path, name])
            return encoded
        if isinstance(value, (list, tuple)):
            if isinstance(value, tuple):
                tuples.append(path)
            return [encode(item, [*path, i]) for i, item in enumerate(value)]
        if isinstance(value, np.bool_):
            return bool(value)
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            return float(value)
        if isinstance(value, (Decimal, Fraction)) and path[0] == "logged_metric":
            # a custom metric can log numbers of any real type, and JSON has only floats for them
            return _to_float(value)
        return value

    data = encode(record, [])
    if arrays:
        data["_flaml_arrays_v1"] = arrays
    if keys:
        data["_flaml_keys_v1"] = keys
    if tuples:
        data["_flaml_tuples_v1"] = tuples
    return json.dumps(data)


def _restore_record_types(data):
    # Only paths listed by the writer denote arrays. User dictionaries have no reserved keys.
    for array in data.pop("_flaml_arrays_v1", []):
        path = array["path"]
        parent = data
        for key in path[:-1]:
            parent = parent[key]
        dtype = np.dtype(array["dtype"])
        shape = array["shape"]
        if dtype.hasobject or dtype.fields is not None or not dtype.itemsize or dtype.str != array["dtype"]:
            raise ValueError("Invalid training log array dtype")
        if not isinstance(shape, list) or any(type(dim) is not int or dim < 0 for dim in shape):
            raise ValueError("Invalid training log array shape")
        raw = base64.b64decode(array.get("scalar", parent[path[-1]]), validate=True)
        value = np.frombuffer(raw, dtype=dtype).reshape(tuple(shape)).copy()
        parent[path[-1]] = value[()] if "scalar" in array else value
    for path in reversed(data.pop("_flaml_tuples_v1", [])):
        parent = data
        for part in path[:-1]:
            parent = parent[part]
        parent[path[-1]] = tuple(parent[path[-1]])
    # Rebuild nested mappings before their parents, retaining the original key order.
    mappings = {}
    for path, name, key in data.pop("_flaml_keys_v1", []):
        mappings.setdefault(tuple(path), {})[name] = key
    for path in sorted(mappings, key=len, reverse=True):
        parent = data
        for part in path:
            parent = parent[part]
        names = mappings[path]
        if not isinstance(parent, dict) or any(
            name not in parent or key in parent or name != json.dumps(key, allow_nan=False)
            for name, key in names.items()
        ):
            raise ValueError("Invalid training log key metadata")
        restored = {names.get(name, name): item for name, item in parent.items()}
        if len(restored) != len(parent):
            raise ValueError("Ambiguous training log key metadata")
        parent.clear()
        parent.update(restored)
    return data


class TrainingLogRecord:
    # Legacy records have no constraint information; keep their loss-only ordering.
    metric_constraints_satisfied = True

    def __init__(
        self,
        record_id: int,
        iter_per_learner: int,
        logged_metric: float,
        trial_time: float,
        wall_clock_time: float,
        validation_loss: float,
        config: dict,
        learner: str,
        sample_size: int,
        training_info=None,
        metric_constraints_satisfied=None,
    ):
        self.record_id = record_id
        self.iter_per_learner = iter_per_learner
        self.logged_metric = logged_metric
        self.trial_time = trial_time
        self.wall_clock_time = wall_clock_time
        self.validation_loss = _to_float(validation_loss)
        self.config = config
        self.learner = learner
        self.sample_size = sample_size
        if training_info is not None:
            self.training_info = training_info
        if metric_constraints_satisfied is not None:
            self.metric_constraints_satisfied = metric_constraints_satisfied

    def dump(self, fp: IO[str]):
        fp.write(str(self))

    def is_better_than(self, loss, sample_size, metric_constraints_satisfied=True):
        if not np.isfinite(self.validation_loss):
            return False
        if self.metric_constraints_satisfied != metric_constraints_satisfied:
            return self.metric_constraints_satisfied
        return self.validation_loss < loss or (
            self.validation_loss == loss
            and sample_size is not None
            and self.sample_size is not None
            and self.sample_size > sample_size
        )

    @classmethod
    def load(cls, json_str: str):
        d = _restore_record_types(json.loads(json_str))
        return cls(**d)

    def __str__(self):
        return _encode_record(vars(self))


class TrainingLogCheckPoint(TrainingLogRecord):
    def __init__(self, curr_best_record_id: int):
        self.curr_best_record_id = curr_best_record_id


class TrainingLogWriter:
    def __init__(self, output_filename: str):
        self.output_filename = output_filename
        self.file = None
        self.current_best_loss_record_id = None
        self.current_best_loss = float("+inf")
        self.current_best_feasible = False
        self.current_sample_size = None
        self.current_record_id = 0

    def open(self):
        self._open(append=False)

    def append_open(self):
        self._open(append=True)

    def _open(self, append):
        self.close()
        try:
            if append:
                try:
                    with training_log_reader(self.output_filename) as reader:
                        for record in reader.records():
                            self.current_record_id = max(self.current_record_id, record.record_id + 1)
                except FileNotFoundError:
                    pass
            self.file = open(self.output_filename, "a" if append else "w")
            if append:
                with open(self.output_filename, "rb") as existing:
                    existing.seek(0, os.SEEK_END)
                    if existing.tell():
                        existing.seek(-1, os.SEEK_END)
                        if existing.read(1) not in (b"\n", b"\r"):
                            self.file.write("\n")
        except BaseException:
            self.close()
            raise

    def append(
        self,
        it_counter: int,
        train_loss: float,
        trial_time: float,
        wall_clock_time: float,
        validation_loss,
        config,
        learner,
        sample_size,
        training_info=None,
        metric_constraints_satisfied=None,
    ):
        if self.file is None:
            raise OSError("Call open() to open the output file first.")
        if validation_loss is None:
            raise ValueError("TEST LOSS NONE ERROR!!!")
        record = TrainingLogRecord(
            self.current_record_id,
            it_counter,
            train_loss,
            trial_time,
            wall_clock_time,
            validation_loss,
            config,
            learner,
            int(sample_size) if sample_size is not None else None,
            training_info,
            metric_constraints_satisfied,
        )
        is_best = record.is_better_than(self.current_best_loss, self.current_sample_size, self.current_best_feasible)
        self.file.write(str(record) + "\n")
        self.file.flush()
        if is_best:
            self.current_best_loss = record.validation_loss
            self.current_best_feasible = record.metric_constraints_satisfied
            self.current_sample_size = record.sample_size
            self.current_best_loss_record_id = self.current_record_id
        self.current_record_id += 1

    def checkpoint(self):
        if self.file is None:
            raise OSError("Call open() to open the output file first.")
        if self.current_best_loss_record_id is None:
            logger.warning("flaml.training_log: checkpoint() called before any record is written, skipped.")
            return
        record = TrainingLogCheckPoint(self.current_best_loss_record_id)
        record.dump(self.file)
        self.file.write("\n")
        self.file.flush()

    def close(self):
        try:
            if self.file is not None:
                self.file.close()
        finally:
            self.file = None  # for pickle


class TrainingLogReader:
    def __init__(self, filename: str):
        self.filename = filename
        self.file = None

    def open(self):
        self.file = open(self.filename)

    def records(self):
        if self.file is None:
            raise OSError("Call open() before reading log file.")
        # Iterating over the file itself would disable tell(), which get_record() needs.
        for line in iter(self.file.readline, ""):
            data = _restore_record_types(json.loads(line))
            if len(data) == 1:
                # Skip checkpoints.
                continue
            yield TrainingLogRecord(**data)

    def close(self):
        if self.file is not None:
            self.file.close()
        self.file = None  # for pickle

    def get_record(self, record_id) -> TrainingLogRecord:
        if self.file is None:
            raise OSError("Call open() before reading log file.")
        position = self.file.tell()
        self.file.seek(0)
        try:
            for rec in self.records():
                if rec.record_id == record_id:
                    return rec
        finally:
            self.file.seek(position)
        raise ValueError(f"Cannot find record with id {record_id}.")


@contextmanager
def training_log_writer(filename: str, append: bool = False):
    """Open a training log. Concurrent independent fits must use distinct files."""
    try:
        w = TrainingLogWriter(filename)
        if not append:
            w.open()
        else:
            w.append_open()
        yield w
    finally:
        w.close()


@contextmanager
def training_log_reader(filename: str):
    try:
        r = TrainingLogReader(filename)
        r.open()
        yield r
    finally:
        r.close()
