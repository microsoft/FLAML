import importlib
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event, local
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

CONFIG = "pandas_on_Spark.compute.fail_on_ansi_mode"


def _session(name, original):
    values = {} if original in (None, "unset") else {CONFIG: json.dumps(original)}
    conf = Mock()
    conf.get.side_effect = lambda key, default=None: values.get(key, default)
    conf.set.side_effect = values.__setitem__
    conf.unset.side_effect = lambda key: values.pop(key, None)
    return SimpleNamespace(
        conf=conf,
        values=values,
        _jsparkSession=SimpleNamespace(sessionUUID=lambda: name),
    )


def _configure(monkeypatch, sessions, original):
    module = importlib.import_module("flaml.automl.spark")
    current = local()

    def active():
        return getattr(current, "session", sessions[0])

    def get_option(key):
        if original is None:
            raise KeyError(key)
        return json.loads(active().conf.get(CONFIG, "true"))

    monkeypatch.setattr(module, "_pandas_ansi_scopes", {}, raising=False)
    monkeypatch.setattr(
        module,
        "SparkSession",
        SimpleNamespace(getActiveSession=active, builder=SimpleNamespace(getOrCreate=active)),
    )
    monkeypatch.setattr(
        module,
        "ps",
        SimpleNamespace(
            get_option=get_option,
            set_option=lambda key, value: active().conf.set(CONFIG, json.dumps(value)),
        ),
    )
    return module, current


@pytest.mark.parametrize("original", [True, False, "unset", None])
@pytest.mark.parametrize("separate_sessions", [False, True])
def test_ansi_scopes_overlap_and_restore_only_their_last_owner(monkeypatch, original, separate_sessions):
    first = _session("first", original)
    second = _session("second", original) if separate_sessions else first
    sessions = [first, second]
    before = [session.values.copy() for session in sessions]
    module, current = _configure(monkeypatch, sessions, original)
    entered = [Event(), Event()]
    release = [Event(), Event()]

    def operation(index):
        current.session = sessions[index]
        with module._pandas_on_spark_ansi_context():
            entered[index].set()
            assert release[index].wait(10)

    with ThreadPoolExecutor(max_workers=2) as executor:
        try:
            left = executor.submit(operation, 0)
            assert entered[0].wait(5)
            right = executor.submit(operation, 1)
            assert entered[1].wait(3), "A running Spark operation must not hold the metadata lock."
            release[0].set()
            left.result(timeout=5)
            if separate_sessions:
                assert first.values == before[0]
            if original is not None:
                assert second.values.get(CONFIG) == "false"
            release[1].set()
            right.result(timeout=5)
        finally:
            for event in release:
                event.set()
    assert [session.values for session in sessions] == before
    assert module._pandas_ansi_scopes == {}
    if original in (False, None):
        assert all(not session.conf.set.called and not session.conf.unset.called for session in sessions)


def test_nested_ansi_failure_restores_the_original_unset_option(monkeypatch):
    session = _session("nested", "unset")
    module, _ = _configure(monkeypatch, [session], "unset")
    with pytest.raises(ValueError, match="operation failed"):
        with module._pandas_on_spark_ansi_context():
            with module._pandas_on_spark_ansi_context():
                raise ValueError("operation failed")
    assert session.values == {}
    assert module._pandas_ansi_scopes == {}


def test_ansi_scope_restores_its_original_session_after_active_session_changes(monkeypatch):
    first = _session("first", True)
    second = _session("second", False)
    module, current = _configure(monkeypatch, [first, second], True)
    with module._pandas_on_spark_ansi_context():
        current.session = second
    assert first.values == {CONFIG: "true"}
    assert second.values == {CONFIG: "false"}
    assert module._pandas_ansi_scopes == {}


def test_ansi_scope_read_failure_does_not_start_an_untracked_operation(monkeypatch):
    session = _session("active", True)
    module, _ = _configure(monkeypatch, [session], True)
    with module._pandas_on_spark_ansi_context():
        with monkeypatch.context() as failed:
            failed.setattr(module.ps, "get_option", Mock(side_effect=RuntimeError("config unavailable")))
            with pytest.raises(RuntimeError, match="config unavailable"):
                with module._pandas_on_spark_ansi_context():
                    pytest.fail("The operation must not run without joining the active scope.")
        assert session.values == {CONFIG: "false"}
    assert session.values == {CONFIG: "true"}
    assert module._pandas_ansi_scopes == {}
