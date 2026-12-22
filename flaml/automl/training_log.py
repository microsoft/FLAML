"""!
 * Copyright (c) Microsoft Corporation. All rights reserved.
 * Licensed under the MIT License.
"""

import base64
import json
import logging
import os
from contextlib import contextmanager
from typing import IO

import numpy as np

logger = logging.getLogger("flaml.automl")


class _TrainingLogEncoder(json.JSONEncoder):
    def default(self, value):
        if isinstance(value, np.ndarray):
            if value.dtype.hasobject or value.dtype.fields is not None or not value.itemsize:
                raise TypeError(f"Unsupported training log array dtype: {value.dtype}")
            return {
                "__flaml_ndarray_v1__": base64.b64encode(value.tobytes()).decode("ascii"),
                "dtype": value.dtype.str,
                "shape": value.shape,
            }
        if isinstance(value, np.bool_):
            return bool(value)
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            return float(value)
        return super().default(value)


def _decode_training_log_value(value):
    if value.keys() != {"__flaml_ndarray_v1__", "dtype", "shape"}:
        return value
    dtype = np.dtype(value["dtype"])
    shape = value["shape"]
    if dtype.hasobject or dtype.fields is not None or not dtype.itemsize or dtype.str != value["dtype"]:
        raise ValueError("Invalid training log array dtype")
    if not isinstance(shape, list) or any(type(dim) is not int or dim < 0 for dim in shape):
        raise ValueError("Invalid training log array shape")
    data = base64.b64decode(value["__flaml_ndarray_v1__"], validate=True)
    return np.frombuffer(data, dtype=dtype).reshape(tuple(shape)).copy()


class TrainingLogRecord:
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
    ):
        self.record_id = record_id
        self.iter_per_learner = iter_per_learner
        self.logged_metric = logged_metric
        self.trial_time = trial_time
        self.wall_clock_time = wall_clock_time
        self.validation_loss = float(validation_loss)
        self.config = config
        self.learner = learner
        self.sample_size = sample_size
        if training_info is not None:
            self.training_info = training_info

    def dump(self, fp: IO[str]):
        fp.write(str(self))

    @classmethod
    def load(cls, json_str: str):
        d = json.loads(json_str, object_hook=_decode_training_log_value)
        return cls(**d)

    def __str__(self):
        return json.dumps(vars(self), cls=_TrainingLogEncoder)


class TrainingLogCheckPoint(TrainingLogRecord):
    def __init__(self, curr_best_record_id: int):
        self.curr_best_record_id = curr_best_record_id


class TrainingLogWriter:
    def __init__(self, output_filename: str):
        self.output_filename = output_filename
        self.file = None
        self.current_best_loss_record_id = None
        self.current_best_loss = float("+inf")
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
            sample_size,
            training_info,
        )
        if (
            validation_loss < self.current_best_loss
            or validation_loss == self.current_best_loss
            and self.current_sample_size is not None
            and sample_size > self.current_sample_size
        ):
            self.current_best_loss = validation_loss
            self.current_sample_size = sample_size
            self.current_best_loss_record_id = self.current_record_id
        self.current_record_id += 1
        record.dump(self.file)
        self.file.write("\n")
        self.file.flush()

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
        for line in self.file:
            data = json.loads(line, object_hook=_decode_training_log_value)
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
        for rec in self.records():
            if rec.record_id == record_id:
                return rec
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
