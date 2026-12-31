import json
import pickle
import sys
import threading
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

from flaml import AutoML
from flaml.automl.training_log import TrainingLogRecord, training_log_reader, training_log_writer


def append_trial(writer, n_estimators):
    writer.append(1, None, 0.1, 0.1, 1.0 / n_estimators, {"n_estimators": n_estimators}, "rf", 100)


def test_log_lookup_is_independent_of_iteration(tmp_path):
    filename = tmp_path / "lookup.log"
    with training_log_writer(filename) as writer:
        append_trial(writer, 4)
        writer.checkpoint()
        append_trial(writer, 8)

    with training_log_reader(filename) as reader:
        records = reader.records()
        assert next(records).record_id == 0
        assert reader.get_record(1).config == {"n_estimators": 8}
        assert reader.get_record(0).config == {"n_estimators": 4}
        with pytest.raises(ValueError, match="Cannot find record"):
            reader.get_record(99)
        assert [r.record_id for r in records] == [1]
        assert reader.get_record(0).record_id == 0


def test_training_log_preserves_array_types_without_converting_lists(tmp_path):
    filename = tmp_path / "arrays.log"
    arrays = [np.arange(12, dtype=">i4").reshape(3, 4)[:, ::2], np.empty((0, 2)), np.array(3, dtype=np.int8)]
    literal = {"__flaml_ndarray_v1__": "not an array", "dtype": "example", "shape": [1]}
    config = {
        "arrays": arrays,
        "ordinary": [[1, 2], literal],
        "flags": [np.bool_(True), np.float32(0.25)],
        "nested": {1: (np.int64(3),), "middle": 4, 2: {0: 1, 1: 2}},
    }
    with training_log_writer(filename) as writer:
        writer.append(1, None, 0.1, 0.1, 0.2, {"literal": literal}, "fixed", 100)
    with training_log_writer(filename, append=True) as writer:
        writer.append(2, None, 0.2, 0.2, 0.1, config, "fixed", 100)
    legacy, encoded = filename.read_text().splitlines()
    assert json.loads(encoded)["config"]["nested"]["1"] == [3]
    assert TrainingLogRecord.load(legacy).config["literal"] == literal
    with training_log_reader(filename) as reader:
        for record in (reader.get_record(1), TrainingLogRecord.load(encoded)):
            assert record.config["ordinary"] == [[1, 2], literal]
            assert record.config["flags"] == [True, 0.25]
            nested = record.config["nested"]
            assert list(nested) == [1, "middle", 2] and list(nested[2]) == [0, 1]
            assert isinstance(nested[1], tuple) and isinstance(nested[1][0], np.int64)
            assert len(record.config["arrays"]) == len(arrays)
            for actual, expected in zip(record.config["arrays"], arrays):
                assert actual.shape == expected.shape and actual.dtype == expected.dtype
                np.testing.assert_array_equal(actual, expected)


def test_training_log_checkpoint_matches_replay_on_ties(tmp_path):
    from flaml.automl.automl import _select_training_log_record

    filename = tmp_path / "tied.log"
    with training_log_writer(filename) as writer:
        for index, (loss, rows) in enumerate([(-np.inf, 300), (0.1, 100), (0.1, None), (0.1, 200)]):
            writer.append(index, None, 0.1, index, loss, {}, "fixed", rows)
        writer.checkpoint()
    best, _ = _select_training_log_record(filename, -1, np.inf, True)
    assert json.loads(filename.read_text().splitlines()[-1])["curr_best_record_id"] == best.record_id == 3


def test_training_log_accepts_numbers_of_any_real_type(tmp_path):
    # a custom metric can return and log them, but JSON only has floats
    filename = tmp_path / "numbers.log"
    metrics = {"decimal": Decimal("0.25"), "fractions": [Fraction(1, 2)]}
    with training_log_writer(filename) as writer:
        writer.append(1, metrics, 0.1, 0.1, 10**400, {}, "fixed", 100)
    with training_log_reader(filename) as reader:
        (record,) = reader.records()
    assert record.logged_metric == {"decimal": 0.25, "fractions": [0.5]}
    assert record.validation_loss == sys.float_info.max


def test_training_log_rejects_lossy_extension_dtype(tmp_path):
    ml_dtypes = pytest.importorskip("ml_dtypes")
    array = np.array([1, 2], dtype=ml_dtypes.bfloat16)
    if np.dtype(array.dtype.str) == array.dtype:
        pytest.skip("The installed dtype has a lossless NumPy string representation")
    filename = tmp_path / "extension.log"
    with training_log_writer(filename) as writer, pytest.raises(TypeError, match="bfloat16"):
        writer.append(1, None, 0.1, 0.1, 0.1, {"values": array}, "fixed", 100)
    assert not filename.read_bytes()


def test_training_log_rejects_masked_arrays_without_advancing_checkpoint(tmp_path):
    filename = tmp_path / "masked.log"
    with training_log_writer(filename) as writer:
        append_trial(writer, 4)
        masked = np.ma.array([1, 2], mask=[False, True])
        with pytest.raises(TypeError, match="MaskedArray"):
            writer.append(2, None, 0.1, 0.2, 0.0, {"values": masked}, "fixed", 100)
        append_trial(writer, 8)
        writer.checkpoint()
    with training_log_reader(filename) as reader:
        assert [record.record_id for record in reader.records()] == [0, 1]
    assert json.loads(filename.read_text().splitlines()[-1]) == {"curr_best_record_id": 1}


def test_training_log_validates_before_writing_or_advancing_ids(tmp_path):
    filename = tmp_path / "checked.log"
    with training_log_writer(filename) as writer:
        writer.append(1, None, 0.1, 0.1, "0.25", {"weights": {0: 1, 1: 2}}, "rf", 100)
        with pytest.raises(ValueError, match="Ambiguous"):
            writer.append(2, None, 0.1, 0.2, 0.1, {"weights": {1: 1, "1": 2}}, "rf", 100)
        with pytest.raises(ValueError):
            writer.append(2, None, 0.1, 0.2, 0.25, {}, "rf", "invalid")
        append_trial(writer, 8)
        writer.checkpoint()
    with training_log_reader(filename) as reader:
        first, second = reader.records()
    assert first.config["weights"] == {0: 1, 1: 2}
    assert first.validation_loss == 0.25 and second.record_id == 1
    assert json.loads(filename.read_text().splitlines()[-1]) == {"curr_best_record_id": 1}


def test_appended_trial_can_be_loaded_from_checkpoint(tmp_path):
    filename = tmp_path / "training.log"
    for count, append in ((4, False), (8, True), (16, True)):
        with training_log_writer(filename, append=append) as writer:
            append_trial(writer, count)
            writer.checkpoint()

    records = [json.loads(line) for line in filename.read_text().splitlines()]
    checkpoint_id = records[-1]["curr_best_record_id"]
    estimator = AutoML().get_estimator_from_log(str(filename), checkpoint_id, "classification")
    assert estimator.n_estimators == 16
    assert [record["record_id"] for record in records if "record_id" in record] == [0, 1, 2]
    assert [record["curr_best_record_id"] for record in records if "curr_best_record_id" in record] == [0, 1, 2]


@pytest.mark.parametrize("existing_ids", [[], [0], [2, 5], [5, 2], [0, 1, 0]])
def test_append_uses_next_unused_record_id(tmp_path, existing_ids):
    filename = tmp_path / "training.log"
    with training_log_writer(filename) as writer:
        for record_id in existing_ids:
            writer.current_record_id = record_id
            append_trial(writer, 4)
        writer.checkpoint()
    original = filename.read_bytes()

    with training_log_writer(filename, append=True) as writer:
        append_trial(writer, 8)
        append_trial(writer, 16)
        writer.checkpoint()

    assert filename.read_bytes().startswith(original)
    expected = max(existing_ids, default=-1) + 1
    with training_log_reader(filename) as reader:
        records = list(reader.records())
    assert [record.record_id for record in records] == existing_ids + [expected, expected + 1]
    with training_log_reader(filename) as reader:
        assert reader.get_record(expected).config == {"n_estimators": 8}


def test_append_creates_missing_log(tmp_path):
    filename = tmp_path / "new.log"
    with training_log_writer(filename, append=True) as writer:
        append_trial(writer, 4)

    with training_log_reader(filename) as reader:
        assert reader.get_record(0).config == {"n_estimators": 4}


def test_appended_checkpoint_keeps_current_run_best(tmp_path):
    filename = tmp_path / "training.log"
    with training_log_writer(filename) as writer:
        append_trial(writer, 16)
        writer.checkpoint()
    with training_log_writer(filename, append=True) as writer:
        append_trial(writer, 4)
        writer.checkpoint()

    records = [json.loads(line) for line in filename.read_text().splitlines()]
    assert records[-1] == {"curr_best_record_id": 1}
    with training_log_reader(filename) as reader:
        assert reader.get_record(1).config == {"n_estimators": 4}


def test_append_skips_checkpoint_only_log(tmp_path):
    filename = tmp_path / "training.log"
    filename.write_text('{"curr_best_record_id": 10}\n')
    with training_log_writer(filename, append=True) as writer:
        append_trial(writer, 4)
    with training_log_reader(filename) as reader:
        assert reader.get_record(0).config == {"n_estimators": 4}


@pytest.mark.parametrize("checkpoint_tail", [False, True])
@pytest.mark.parametrize("line_ending", [b"", b"\n", b"\r\n", b"\r"])
def test_append_preserves_valid_record_and_checkpoint_tails(tmp_path, checkpoint_tail, line_ending):
    filename = tmp_path / "training.log"
    with training_log_writer(filename) as writer:
        append_trial(writer, 4)
        if checkpoint_tail:
            writer.checkpoint()
    original = filename.read_bytes().rstrip(b"\r\n") + line_ending
    filename.write_bytes(original)

    with training_log_writer(filename, append=True) as writer:
        append_trial(writer, 8)
        writer.checkpoint()

    assert filename.read_bytes().startswith(original)
    with training_log_reader(filename) as reader:
        assert [record.record_id for record in reader.records()] == [0, 1]
    checkpoint_id = json.loads(filename.read_text().splitlines()[-1])["curr_best_record_id"]
    estimator = AutoML().get_estimator_from_log(str(filename), checkpoint_id, "classification")
    assert estimator.n_estimators == 8


@pytest.mark.parametrize("append", [False, True])
def test_writer_does_not_wait_for_another_fit(tmp_path, append):
    filename = tmp_path / "training.log"
    opened = threading.Event()
    errors = []

    def open_other_writer():
        try:
            with training_log_writer(filename, append=append):
                opened.set()
        except BaseException as error:
            errors.append(error)

    with training_log_writer(filename):
        other = threading.Thread(target=open_other_writer)
        other.start()
        opened_while_first_active = opened.wait(2)
    other.join(timeout=10)
    assert not other.is_alive()
    assert not errors
    assert opened_while_first_active, "Logging must not wait for another fit to finish"
    assert not filename.with_suffix(".log.lock").exists()


@pytest.mark.parametrize("append", [False, True])
def test_writer_closes_after_context_error(tmp_path, append):
    filename = tmp_path / "training.log"
    with pytest.raises(RuntimeError, match="training failed"):
        with training_log_writer(filename, append=append) as writer:
            append_trial(writer, 4)
            raise RuntimeError("training failed")

    writer.close()
    assert pickle.loads(pickle.dumps(writer)).file is None
    with training_log_reader(filename) as reader:
        assert reader.get_record(0).config == {"n_estimators": 4}


def test_append_preserves_invalid_log(tmp_path):
    filename = tmp_path / "training.log"
    original = '{"record_id":'
    filename.write_text(original)
    with pytest.raises(json.JSONDecodeError):
        with training_log_writer(filename, append=True):
            pytest.fail("An invalid log should not be opened for append")

    assert filename.read_text() == original
    assert not filename.with_suffix(".log.lock").exists()


def test_writer_handles_open_error(tmp_path):
    filename = tmp_path / "training.log"
    filename.mkdir()
    with pytest.raises(OSError):
        with training_log_writer(filename):
            pytest.fail("A directory should not be opened as a log file")

    assert not filename.with_suffix(".log.lock").exists()


def test_default_writer_overwrites_existing_records(tmp_path):
    filename = tmp_path / "training.log"
    for count in (4, 8):
        with training_log_writer(filename) as writer:
            append_trial(writer, count)
            writer.checkpoint()

    with training_log_reader(filename) as reader:
        records = list(reader.records())
    assert [record.record_id for record in records] == [0]
    assert records[0].config == {"n_estimators": 8}


def test_autofe_fit_append_preserves_records_without_resuming_previous_search(tmp_path):
    filename = tmp_path / "autofe.log"
    X = np.arange(120.0).reshape(40, 3)
    y = np.tile([0, 1], 20)
    automl = AutoML(
        estimator_list=["rf"],
        max_iter=2,
        n_jobs=1,
        verbose=0,
        mlflow_logging=False,
        featurization="auto",
        eval_method="holdout",
        log_type="all",
        log_file_name=str(filename),
    )
    automl.fit(X, y, metric=lambda *args: (0.1, {}))
    original_bytes = filename.read_bytes()
    with training_log_reader(filename) as reader:
        first = list(reader.records())
    assert first
    assert all(any(name.startswith("fe.") for name in record.config) for record in first)

    automl.fit(X, y, metric=lambda *args: (0.9, {}), append_log=True)
    assert filename.read_bytes().startswith(original_bytes)
    with training_log_reader(filename) as reader:
        combined = list(reader.records())
    assert len(combined) > len(first)
    assert [record.record_id for record in combined] == list(range(len(combined)))
    assert automl.best_loss == pytest.approx(0.9)
    assert all(record.validation_loss == pytest.approx(0.9) for record in combined[len(first) :])
    checkpoint = json.loads(filename.read_text().splitlines()[-1])["curr_best_record_id"]
    assert checkpoint >= len(first)


@pytest.mark.parametrize("log_type", ["all", "better"])
@pytest.mark.parametrize("threshold", [None, 5, 1000])
def test_retrain_from_log_respects_metric_constraints(tmp_path, log_type, threshold):
    from sklearn.datasets import make_classification

    def metric(X_val, y_val, estimator, *args):
        n_trees = estimator.params["n_estimators"]
        return float(n_trees), {"n_trees": n_trees}

    X, y = make_classification(n_samples=200, n_features=5, random_state=0)
    filename = tmp_path / "constraints.log"
    fit = AutoML()
    fit.fit(
        X,
        y,
        task="classification",
        metric=metric,
        estimator_list=["lgbm"],
        eval_method="holdout",
        n_jobs=1,
        seed=1,
        max_iter=4,
        metric_constraints=[] if threshold is None else [("n_trees", ">=", threshold)],
        starting_points={"lgbm": [{"n_estimators": 4}, {"n_estimators": 8}]},
        log_file_name=str(filename),
        log_type=log_type,
        verbose=0,
        featurization="off",
    )
    with training_log_reader(filename) as reader:
        records = list(reader.records())
    assert records[0].config["n_estimators"] == 4
    if threshold is not None:
        assert [r.metric_constraints_satisfied for r in records] == [
            r.logged_metric["n_trees"] >= threshold for r in records
        ]
    else:
        assert all("metric_constraints_satisfied" not in vars(r) for r in records)
    if threshold == 5:
        assert fit.best_config["n_estimators"] >= threshold
        assert max(record.validation_loss for record in records) > records[0].validation_loss

    retrained = AutoML()
    retrained.retrain_from_log(str(filename), X, y, task="classification", train_full=True, n_jobs=1)
    assert retrained.model.params["n_estimators"] == fit.best_config["n_estimators"]
    checkpoint = json.loads(filename.read_text().splitlines()[-1])["curr_best_record_id"]
    assert records[checkpoint].config["n_estimators"] == fit.best_config["n_estimators"]

    # Explicit record and last-trial selection must not impose feasibility ranking.
    retrained.retrain_from_log(str(filename), X, y, task="classification", train_full=True, n_jobs=1, record_id=0)
    assert retrained.model.params["n_estimators"] == 4
    retrained.retrain_from_log(str(filename), X, y, task="classification", train_full=True, n_jobs=1, train_best=False)
    assert retrained.model.params["n_estimators"] == records[-1].config["n_estimators"]


def test_constrained_checkpoint_and_time_budget(tmp_path):
    from flaml.automl.automl import _select_training_log_record

    filename = tmp_path / "ranked.log"
    with training_log_writer(filename) as writer:
        for i, (loss, feasible, rows) in enumerate(
            [
                (0.1, False, 100),
                (np.inf, True, 200),
                (0.3, True, 100),
                (0.01, False, 300),
                (0.3, True, 200),
                (0.2, True, 100),
            ]
        ):
            writer.append(i, {}, 0.1, i, loss, {}, "rf", rows, metric_constraints_satisfied=feasible)
        writer.checkpoint()
    for cutoff, expected in [(1, 0), (3, 2), (4, 4), (5, 5)]:
        best, _ = _select_training_log_record(filename, -1, cutoff, True)
        assert best.record_id == expected
    assert json.loads(filename.read_text().splitlines()[-1])["curr_best_record_id"] == 5
    with training_log_reader(filename) as reader:
        assert reader.get_record(3).metric_constraints_satisfied is False
    # A legacy unconstrained record remains eligible without a new JSON field.
    with training_log_writer(filename, append=True) as writer:
        writer.append(0, {}, 0.1, 6, 0.15, {}, "rf", 100)
    best, _ = _select_training_log_record(filename, -1, 6, True)
    assert best.record_id == 6
    assert "metric_constraints_satisfied" not in vars(best)
