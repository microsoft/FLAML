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
