import pytest

from flaml.tune.searcher.suggestion import Searcher


def test_config_constraint():
    from flaml import tune

    # Test dict return value
    def evaluate_config_dict(config):
        metric = (round(config["x"]) - 85000) ** 2 - config["x"] / config["y"]
        return {"metric": metric}

    def config_constraint(config):
        if config["y"] >= config["x"]:
            return 1
        else:
            return 0

    analysis = tune.run(
        evaluate_config_dict,
        config={
            "x": tune.qloguniform(lower=1, upper=100000, q=1),
            "y": tune.qrandint(lower=2, upper=100000, q=2),
        },
        config_constraints=[(config_constraint, "<", 0.5)],
        metric="metric",
        mode="max",
        num_samples=100,
        log_file_name="logs/config_constraint.log",
    )

    assert analysis.best_config["x"] > analysis.best_config["y"]
    assert analysis.trials[0].config["x"] > analysis.trials[0].config["y"]


def test_config_constraint_strict_less_than_excludes_threshold():
    from flaml import CFO, tune

    evaluated = []

    def evaluate_config(config):
        evaluated.append(config["n"])
        return {"metric": config["n"]}

    space = {"n": tune.randint(0, 11)}
    tune.run(
        evaluate_config,
        config=space,
        search_alg=CFO(
            space=space,
            metric="metric",
            mode="min",
            config_constraints=[(lambda config: config["n"], "<", 5)],
            points_to_evaluate=[{"n": 5}, {"n": 3}],
        ),
        metric="metric",
        mode="min",
        num_samples=2,
        use_ray=False,
        verbose=0,
    )
    # the boundary point is skipped and the next feasible point is evaluated
    assert evaluated[0] == 3
    assert max(evaluated) < 5


def test_blendsearch_rejected_fallback_retires_global_proposal():
    from unittest import mock

    from optuna.trial import TrialState

    from flaml import BlendSearch, tune

    space = {"n": tune.randint(0, 11)}
    searcher = BlendSearch(
        space=space,
        metric="metric",
        mode="min",
        low_cost_partial_config={"n": 5},
        points_to_evaluate=[{"n": 0}],
        config_constraints=[(lambda config: config["n"], "<", 5)],
    )
    # the first trial stays outstanding
    assert searcher.suggest("t1") == {"n": 0}
    thread = searcher._search_thread_pool[0]
    study = thread._search_alg._ot_study

    def running_trials():
        return [t for t in study.get_trials(deepcopy=False) if t.state == TrialState.RUNNING]

    baseline_running = thread.running
    baseline_trials = len(running_trials())
    # only the admissibility check is forced to fail: the proposals and their accounting stay real,
    # and the fallback is the low cost init point, which sits on the threshold of the strict '<' constraint
    with mock.patch.object(searcher, "_valid", return_value=False):
        for i in range(3):
            study.enqueue_trial({"n": 1 + i})
            assert searcher.suggest(f"t{i + 2}") is None
    assert thread.running == baseline_running
    assert len(running_trials()) == baseline_trials
    assert not any(t in searcher._trial_proposed_by for t in ("t2", "t3", "t4"))


class _PendingSearcher:
    """A minimal non-Optuna global search: like a concurrency-limited backend it refuses to suggest while a
    proposal of an earlier trial is still pending, and only a completion call (error or not) releases it."""

    def __new__(cls, space, proposals):
        from flaml.tune.searcher.suggestion import Searcher

        class Pending(Searcher):
            def __init__(self):
                super().__init__(metric="metric", mode="min")
                self.space = self._space = space
                self.proposals = list(proposals)
                self.pending = set()
                self.completed = []

            def suggest(self, trial_id):
                if self.pending or not self.proposals:
                    return None
                self.pending.add(trial_id)
                return dict(self.proposals.pop(0))

            def on_trial_complete(self, trial_id, result=None, error=False):
                self.pending.discard(trial_id)
                self.completed.append((trial_id, error))

        return Pending()


def test_blendsearch_rejected_fallback_retires_non_optuna_proposal():
    from unittest import mock

    from flaml import BlendSearch, tune

    space = {"n": tune.randint(0, 11)}
    backend = _PendingSearcher(space, [{"n": 1 + i} for i in range(3)])
    searcher = BlendSearch(
        space=space,
        metric="metric",
        mode="min",
        low_cost_partial_config={"n": 5},
        points_to_evaluate=[{"n": 0}],
        global_search_alg=backend,
        config_constraints=[(lambda config: config["n"], "<", 5)],
    )
    assert searcher.suggest("t1") == {"n": 0}
    thread = searcher._search_thread_pool[0]
    baseline_running = thread.running
    # the admissibility check is forced to fail; the fallback (the init point) violates the strict '<' constraint
    with mock.patch.object(searcher, "_valid", return_value=False):
        for i in range(3):
            assert searcher.suggest(f"t{i + 2}") is None
            # the backend was told the rejected proposal is gone, so it can propose again
            assert backend.pending == set()
    assert [trial for trial, error in backend.completed] == ["t2", "t3", "t4"]
    assert all(error for _, error in backend.completed)
    assert thread.running == baseline_running
    assert not any(t in searcher._trial_proposed_by for t in ("t2", "t3", "t4"))


def _duplicate_proposal_setup(replacement):
    """An Optuna proposal that duplicates the running init point; `replacement` is what the random fallback
    (complete_config({})) returns. Only the admissibility check is forced to fail."""
    from unittest import mock

    from optuna.trial import TrialState

    from flaml import BlendSearch, tune

    space = {"n": tune.randint(0, 11)}
    searcher = BlendSearch(
        space=space,
        metric="metric",
        mode="min",
        low_cost_partial_config={"n": 5},
        points_to_evaluate=[{"n": 0}],
        config_constraints=[(lambda config: config["n"], "<", 5)],
    )
    assert searcher.suggest("t1") == {"n": 0}  # stays running
    thread = searcher._search_thread_pool[0]
    study = thread._search_alg._ot_study
    original_complete = searcher._ls.complete_config

    def complete_config(partial, *args, **kwargs):
        if partial == {}:  # the random fallback
            return original_complete(dict(replacement), *args, **kwargs)
        return original_complete(partial, *args, **kwargs)

    def running_trials():
        return [t for t in study.get_trials(deepcopy=False) if t.state == TrialState.RUNNING]

    study.enqueue_trial({"n": 0})  # the global search proposes the configuration that is already running
    baseline = thread.running, len(running_trials())
    patches = (
        mock.patch.object(searcher, "_valid", return_value=False),
        mock.patch.object(searcher._ls, "complete_config", side_effect=complete_config),
    )
    return searcher, thread, baseline, running_trials, patches


def test_blendsearch_rejected_fallback_after_random_replacement_retires_proposal():
    # the duplicate proposal is replaced by a feasible random config, whose fallback is then rejected
    searcher, thread, baseline, running_trials, (no_valid, replace) = _duplicate_proposal_setup({"n": 2})
    with no_valid, replace:
        assert searcher.suggest("t2") is None
    assert (thread.running, len(running_trials())) == baseline
    assert "t2" not in searcher._trial_proposed_by


def test_blendsearch_duplicate_proposal_with_duplicate_replacement_retires_proposal():
    # the random replacement is itself already running, so nothing is proposed at all
    searcher, thread, baseline, running_trials, (no_valid, replace) = _duplicate_proposal_setup({"n": 0})
    with no_valid, replace:
        assert searcher.suggest("t2") is None
    assert (thread.running, len(running_trials())) == baseline
    assert "t2" not in searcher._trial_proposed_by


def _optuna_trials(searcher, *states):
    return [
        t for t in searcher._search_thread_pool[0]._search_alg._ot_study.get_trials(deepcopy=False) if t.state in states
    ]


def _with_local_thread():
    """the initial trial is complete, so a local search thread (1) exists next to the global one (0)"""
    from flaml import BlendSearch, tune

    space = {"x": tune.uniform(0, 10), "y": tune.uniform(0, 10)}
    searcher = BlendSearch(
        space=space,
        metric="m",
        mode="min",
        low_cost_partial_config={"x": 5, "y": 5},
        points_to_evaluate=[{"x": 1.0, "y": 1.0}],
    )
    first = searcher.suggest("t1")
    searcher.on_trial_complete("t1", {"m": 3.0, "config": first, "time_total_s": 1.0})
    assert sorted(searcher._search_thread_pool) == [0, 1]
    assert searcher._select_thread() == (0, 1)
    return searcher


def test_blendsearch_rejected_global_proposal_is_retired_when_a_local_backup_is_rejected_too():
    from unittest import mock

    from optuna.trial import TrialState

    searcher = _with_local_thread()
    glob, local = searcher._search_thread_pool[0], searcher._search_thread_pool[1]
    baseline = glob.running, local.running
    assert not _optuna_trials(searcher, TrialState.RUNNING)
    with mock.patch.object(searcher, "_valid", return_value=False):
        with mock.patch.object(local, "suggest", return_value=None):
            assert searcher.suggest("t2") is None
    assert (glob.running, local.running) == baseline
    assert not _optuna_trials(searcher, TrialState.RUNNING)
    assert "t2" not in searcher._trial_proposed_by


def test_blendsearch_rejected_global_proposal_is_retired_when_a_local_backup_is_used():
    from unittest import mock

    from optuna.trial import TrialState

    searcher = _with_local_thread()
    glob, local = searcher._search_thread_pool[0], searcher._search_thread_pool[1]
    baseline = glob.running, local.running
    with mock.patch.object(searcher, "_valid", return_value=False):
        config = searcher.suggest("t2")
    assert config is not None and searcher._trial_proposed_by["t2"] == 1
    # the trial runs on the local thread: the global proposal is gone, the local thread holds the one slot
    assert (glob.running, local.running) == (baseline[0], baseline[1] + 1)
    assert not _optuna_trials(searcher, TrialState.RUNNING)
    searcher.on_trial_complete("t2", {"m": 2.0, "config": config, "time_total_s": 1.0})
    assert (glob.running, local.running) == baseline


def _single_thread_setup(constraints=None):
    from flaml import BlendSearch, tune

    searcher = BlendSearch(
        space={"n": tune.randint(0, 11)},
        metric="m",
        mode="min",
        low_cost_partial_config={"n": 5},
        points_to_evaluate=[{"n": 0}],
        config_constraints=constraints,
    )
    assert searcher.suggest("t1") == {"n": 0}  # the initial trial stays outstanding
    return searcher, searcher._search_thread_pool[0]


def test_blendsearch_replaced_proposal_is_retired_and_counted_once(caplog):
    from unittest import mock

    from optuna.trial import TrialState

    searcher, glob = _single_thread_setup()
    study = glob._search_alg._ot_study
    baseline = glob.running
    study.enqueue_trial({"n": 1})
    # the proposal (n=1) is not admissible: the low cost init point (n=5) is run in its place
    with mock.patch.object(searcher, "_valid", return_value=False):
        config = searcher.suggest("t2")
    assert config == {"n": 5}
    assert glob.running == baseline + 1
    assert not _optuna_trials(searcher, TrialState.RUNNING)
    with caplog.at_level("WARNING"):
        searcher.on_trial_complete("t2", {"m": 5.0, "config": config, "time_total_s": 1.0})
    assert glob.running == baseline
    # the search never saw a result for the configuration it proposed, and is not told about this trial twice
    assert [t.params for t in _optuna_trials(searcher, TrialState.COMPLETE)] == []
    assert [t.params for t in _optuna_trials(searcher, TrialState.FAIL)] == [{"n": 1}]
    assert not [r for r in caplog.records if "already finished" in r.getMessage()]


def test_blendsearch_constraint_rejected_first_proposal_is_completed_in_the_backend():
    from unittest import mock

    from optuna.trial import TrialState

    # the initial trial is still outstanding, so the global thread has not completed anything yet
    searcher, glob = _single_thread_setup([(lambda config: config["n"], "<", 5)])
    study = glob._search_alg._ot_study
    baseline = glob.running
    original_complete = searcher._ls.complete_config

    def complete_config(partial, *args, **kwargs):
        if partial == {}:  # the random fallback is a violating configuration as well
            return original_complete({"n": 8}, *args, **kwargs)
        return original_complete(partial, *args, **kwargs)

    study.enqueue_trial({"n": 7})
    with mock.patch.object(searcher._ls, "complete_config", side_effect=complete_config):
        assert searcher.suggest("t2") is None
    assert glob.running == baseline
    assert not _optuna_trials(searcher, TrialState.RUNNING)
    assert "t2" not in searcher._trial_proposed_by
    searcher.on_trial_complete("t1", {"m": 1.0, "config": {"n": 0}, "time_total_s": 1.0})
    assert glob.running == baseline - 1


def test_blendsearch_random_replacement_of_a_completed_proposal_is_not_reported_to_the_backend(caplog):
    from unittest import mock

    searcher, glob = _single_thread_setup()
    study = glob._search_alg._ot_study
    searcher.on_trial_complete("t1", {"m": 1.0, "config": {"n": 0}, "time_total_s": 1.0})
    # a later stage of a run: the global thread passes completions on to its backend
    glob._init_config = False
    baseline = glob.running
    original_complete = searcher._ls.complete_config

    def complete_config(partial, *args, **kwargs):
        if partial == {}:  # the random fallback
            return original_complete({"n": 2}, *args, **kwargs)
        return original_complete(partial, *args, **kwargs)

    # the proposal duplicates the finished initial point: _should_skip completes it in the backend,
    # then a random configuration runs in its place under the same trial id
    study.enqueue_trial({"n": 0})
    with mock.patch.object(searcher._ls, "complete_config", side_effect=complete_config):
        with mock.patch.object(searcher, "_valid", return_value=True):
            with mock.patch.object(searcher, "_select_thread", return_value=(0, 0)):
                config = searcher.suggest("t2")
    assert config == {"n": 2}
    assert glob.running == baseline + 1
    with caplog.at_level("WARNING"):
        searcher.on_trial_complete("t2", {"m": 2.0, "config": config, "time_total_s": 1.0})
    assert glob.running == baseline
    # the backend is not told about this trial a second time
    assert not [r for r in caplog.records if "already finished" in r.getMessage()]


def _checkpoint_without_lifecycle_sets(searcher, path):
    """a checkpoint as written before the threads tracked their proposals: the pickles carry no such sets"""
    import pickle

    searcher.save(path)
    with open(path, "rb") as f:
        state = pickle.load(f)
    for thread in state._search_thread_pool.values():
        thread.__dict__.pop("_proposed", None)
        thread.__dict__.pop("_replaced", None)
        assert "_proposed" not in thread.__dict__ and "_replaced" not in thread.__dict__
    with open(path, "wb") as f:
        pickle.dump(state, f)


def test_blendsearch_restore_of_a_checkpoint_without_lifecycle_sets(tmp_path):
    from flaml import BlendSearch, tune

    searcher, glob = _single_thread_setup()  # the initial trial t1 is outstanding
    path = str(tmp_path / "blendsearch.ckpt")
    _checkpoint_without_lifecycle_sets(searcher, path)
    restored = BlendSearch(space={"n": tune.randint(0, 11)}, metric="m", mode="min")
    restored.restore(path)
    thread = restored._search_thread_pool[0]
    baseline = thread.running
    assert baseline == 1
    # the outstanding trial completes
    restored.on_trial_complete("t1", {"m": 1.0, "config": {"n": 0}, "time_total_s": 1.0})
    assert thread.running == baseline - 1
    # the threads track their proposals again, and nothing is outstanding in the old checkpoint
    assert thread._proposed == set() and thread._replaced == set()
    assert thread.retire_proposal("t1") is False


def test_blendsearch_restore_of_an_older_checkpoint_completes_an_outstanding_global_proposal(tmp_path):
    from optuna.trial import TrialState

    from flaml import BlendSearch, tune

    space = {"n": tune.randint(0, 100)}
    searcher = BlendSearch(space=space, metric="m", mode="min", low_cost_partial_config={"n": 5})
    first = searcher.suggest("t1")
    searcher.on_trial_complete("t1", {"m": 1.0, "config": first, "time_total_s": 1.0})
    searcher.suggest("t2")  # goes to the local thread
    proposal = searcher.suggest("t3")  # proposed by the global (Optuna) thread
    assert searcher._trial_proposed_by["t3"] == 0 and searcher._search_thread_pool[0]._proposed == {"t3"}
    path = str(tmp_path / "blendsearch.ckpt")
    _checkpoint_without_lifecycle_sets(searcher, path)
    restored = BlendSearch(space=space, metric="m", mode="min")
    restored.restore(path)
    glob = restored._search_thread_pool[0]
    baseline = glob.running
    restored.on_trial_complete("t3", {"m": 3.0, "config": proposal, "time_total_s": 1.0})
    # the backend still gets the result of the trial it proposed
    assert glob.running == baseline - 1
    assert len(_optuna_trials(restored, TrialState.COMPLETE)) == 1
    assert not [t for t in _optuna_trials(restored, TrialState.RUNNING) if t.params == proposal]


def _suggest_and_complete(searcher, rounds, first=1):
    suggested = []
    for i in range(first, first + rounds):
        config = searcher.suggest(f"t{i}")
        suggested.append(None if config is None else config["n"])
        if config is not None:
            searcher.on_trial_complete(f"t{i}", {"m": config["n"], "time_total_s": 1, "config": config})
    return suggested


@pytest.mark.parametrize("low_cost", [None, {"n": 3}], ids=["no_low_cost", "low_cost_3"])
@pytest.mark.parametrize(
    "points", [[{"n": 5}, {"n": 3}], [{"n": 3}, {"n": 5}]], ids=["boundary_first", "boundary_last"]
)
def test_cfo_rejected_start_point_does_not_block_local_search(points, low_cost):
    """a start point rejected by the strict constraint leaves no pending start-point entry behind, so local search
    is created from the feasible start point instead of restarting from it for ever"""
    from flaml import CFO, tune

    searcher = CFO(
        space={"n": tune.randint(0, 11)},
        metric="m",
        mode="min",
        config_constraints=[(lambda config: config["n"], "<", 5)],
        points_to_evaluate=[dict(point) for point in points],  # the searcher consumes the list it is given
        low_cost_partial_config=dict(low_cost) if low_cost else None,
    )
    suggested = _suggest_and_complete(searcher, 8)
    assert suggested.count(3) == 1
    assert 5 not in suggested
    assert None not in searcher._candidate_start_points.values()
    assert len(searcher._search_thread_pool) == 2  # the local search thread started from the feasible point
    assert any(n is not None and n != 3 for n in suggested)


class _SingleSlotBackend(Searcher):
    """A pickleable non-Optuna global search that proposes one configuration at a time and only proposes again
    after the proposal was completed"""

    def __init__(self, space, proposals, slots=1):
        super().__init__(metric="metric", mode="min")
        self.space = self._space = space
        self.slots = slots
        self.proposals = list(proposals)
        self.pending = set()
        self.completed = []

    def suggest(self, trial_id):
        if len(self.pending) >= self.slots or not self.proposals:
            return None
        self.pending.add(trial_id)
        return dict(self.proposals.pop(0))

    def on_trial_complete(self, trial_id, result=None, error=False):
        self.pending.discard(trial_id)
        self.completed.append((trial_id, error))


@pytest.mark.parametrize("order", [("t1", "t2"), ("t2", "t1")], ids=["init_first", "proposal_first"])
def test_blendsearch_restore_with_overlapping_custom_backend_never_reports_a_foreign_trial(tmp_path, order):
    """the initial trial t1 and a proposal t2 of a custom backend are outstanding when the checkpoint is written;
    the backend is never handed t1, a trial it did not propose, and is left with no proposal outstanding"""
    import pickle

    from flaml import BlendSearch, tune

    space = {"n": tune.randint(0, 11)}
    searcher = BlendSearch(
        space=space,
        metric="metric",
        mode="min",
        points_to_evaluate=[{"n": 0}],
        global_search_alg=_SingleSlotBackend(space, [{"n": 1}, {"n": 2}]),
    )
    assert searcher.suggest("t1") == {"n": 0}
    assert searcher.suggest("t2") == {"n": 1}
    path = str(tmp_path / "blendsearch.ckpt")
    searcher.save(path)
    restored = BlendSearch(space=space, metric="metric", mode="min")
    restored.restore(path)
    restored = pickle.loads(pickle.dumps(restored))  # no state is lost by a second round trip
    thread = restored._search_thread_pool[0]
    backend = thread._search_alg
    for trial in order:
        restored.on_trial_complete(trial, {"metric": 1.0, "config": {"n": 0}, "time_total_s": 1.0})
    assert backend.completed == [("t2", False)] and backend.pending == set()
    assert thread.running == 0


def test_blendsearch_restore_of_an_older_checkpoint_with_ambiguous_trials_is_rejected(tmp_path):
    """an old-format checkpoint with the initial trial and a custom backend's proposal outstanding cannot say which
    is which: the restore fails instead of returning a backend whose proposal can never be completed"""
    from flaml import BlendSearch, tune

    space = {"n": tune.randint(0, 11)}
    searcher = BlendSearch(
        space=space,
        metric="metric",
        mode="min",
        points_to_evaluate=[{"n": 0}],
        global_search_alg=_SingleSlotBackend(space, [{"n": 1}, {"n": 2}]),
    )
    assert searcher.suggest("t1") == {"n": 0}
    assert searcher.suggest("t2") == {"n": 1}
    path = str(tmp_path / "blendsearch.ckpt")
    _checkpoint_without_lifecycle_sets(searcher, path)
    restored = BlendSearch(space=space, metric="metric", mode="min")
    with pytest.raises(ValueError, match="written by an older FLAML version"):
        restored.restore(path)


def test_blendsearch_legacy_restore_after_the_initial_trial_reports_every_backend_proposal(tmp_path):
    """the initial trial is done and two backend proposals are outstanding: nothing is ambiguous, so an old-format
    checkpoint reports both completions to the backend as before (a capacity-limited backend needs them)"""
    from flaml import BlendSearch, tune

    space = {"n": tune.randint(0, 11)}
    searcher = BlendSearch(
        space=space,
        metric="metric",
        mode="min",
        points_to_evaluate=[{"n": 0}],
        global_search_alg=_SingleSlotBackend(space, [{"n": 1}, {"n": 2}], slots=2),
    )
    assert searcher.suggest("t1") == {"n": 0}
    searcher.on_trial_complete("t1", {"metric": 1.0, "config": {"n": 0}, "time_total_s": 1.0})
    assert searcher.suggest("t2") == {"n": 1}
    assert searcher.suggest("t3") == {"n": 2}
    path = str(tmp_path / "blendsearch.ckpt")
    _checkpoint_without_lifecycle_sets(searcher, path)
    restored = BlendSearch(space=space, metric="metric", mode="min")
    restored.restore(path)
    backend = restored._search_thread_pool[0]._search_alg
    for trial in ("t2", "t3"):
        restored.on_trial_complete(trial, {"metric": 1.0, "config": {"n": 1}, "time_total_s": 1.0})
    assert backend.completed == [("t2", False), ("t3", False)]
    assert backend.pending == set()


@pytest.mark.parametrize("points", [[{"c": 0}, {"c": 2}], [{"c": 2}, {"c": 0}]], ids=["reject_last", "reject_first"])
def test_cfo_rejected_last_start_point_leaves_initialization_finished_for_categorical_space(points):
    """the local thread is created when the last start point is rejected: the initial point is not suggested again
    and the other feasible choice is reached"""
    from flaml import CFO, tune

    searcher = CFO(
        space={"c": tune.choice([0, 1, 2])},
        metric="m",
        mode="min",
        config_constraints=[(lambda config: config["c"], "<", 2)],
        points_to_evaluate=[dict(point) for point in points],
        low_cost_partial_config={"c": 0},
    )
    suggested = []
    for i in range(1, 9):
        config = searcher.suggest(f"t{i}")
        suggested.append(None if config is None else config["c"])
        if config is not None:
            searcher.on_trial_complete(f"t{i}", {"m": config["c"], "time_total_s": 1, "config": config})
    assert len(searcher._search_thread_pool) == 2
    assert searcher._init_used
    assert 1 in suggested
    assert 2 not in suggested
