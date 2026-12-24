"""Search-thread state and configuration contracts."""

from decimal import Decimal
from fractions import Fraction
from itertools import permutations

import numpy as np
import pytest

from flaml.tune.searcher.search_thread import _recursive_dict_update


def test_recursive_dict_update_simple():
    """Test simple non-nested dictionary update."""
    target = {"a": 1, "b": 2}
    source = {"c": 3}
    _recursive_dict_update(target, source)
    assert target == {"a": 1, "b": 2, "c": 3}


def test_recursive_dict_update_override():
    """Test that source values override target values for non-dict values."""
    target = {"a": 1, "b": 2}
    source = {"b": 3}
    _recursive_dict_update(target, source)
    assert target == {"a": 1, "b": 3}


def test_recursive_dict_update_nested():
    """Test nested dictionary merge (the main use case for XGBoost params)."""
    target = {
        "num_boost_round": 10,
        "params": {
            "max_depth": 12,
            "eta": 0.020168455186106736,
            "min_child_weight": 1.4504723523894132,
            "scale_pos_weight": 3.794258636185337,
            "gamma": 0.4985070123025904,
        },
    }
    source = {
        "params": {
            "verbosity": 3,
            "booster": "gbtree",
            "eval_metric": "auc",
            "tree_method": "hist",
            "objective": "binary:logistic",
        }
    }
    _recursive_dict_update(target, source)

    # Check that sampled params are preserved
    assert target["params"]["max_depth"] == 12
    assert target["params"]["eta"] == 0.020168455186106736
    assert target["params"]["min_child_weight"] == 1.4504723523894132
    assert target["params"]["scale_pos_weight"] == 3.794258636185337
    assert target["params"]["gamma"] == 0.4985070123025904

    # Check that const params are added
    assert target["params"]["verbosity"] == 3
    assert target["params"]["booster"] == "gbtree"
    assert target["params"]["eval_metric"] == "auc"
    assert target["params"]["tree_method"] == "hist"
    assert target["params"]["objective"] == "binary:logistic"

    # Check top-level param is preserved
    assert target["num_boost_round"] == 10


def test_recursive_dict_update_deeply_nested():
    """Test deeply nested dictionary merge."""
    target = {"a": {"b": {"c": 1, "d": 2}}}
    source = {"a": {"b": {"e": 3}}}
    _recursive_dict_update(target, source)
    assert target == {"a": {"b": {"c": 1, "d": 2, "e": 3}}}


def test_recursive_dict_update_mixed_types():
    """Test that non-dict values in source replace dict values in target."""
    target = {"a": {"b": 1}}
    source = {"a": 2}
    _recursive_dict_update(target, source)
    assert target == {"a": 2}


def test_recursive_dict_update_empty_dicts():
    """Test with empty dictionaries."""
    target = {}
    source = {"a": 1}
    _recursive_dict_update(target, source)
    assert target == {"a": 1}

    target = {"a": 1}
    source = {}
    _recursive_dict_update(target, source)
    assert target == {"a": 1}


def test_recursive_dict_update_none_values():
    """Test that None values are properly handled."""
    target = {"a": 1, "b": None}
    source = {"b": 2, "c": None}
    _recursive_dict_update(target, source)
    assert target == {"a": 1, "b": 2, "c": None}


@pytest.mark.parametrize("through_thread", [False, True])
def test_failed_intermediate_scores_are_not_completed_optuna_observations(through_thread):
    from optuna.trial import TrialState

    from flaml import tune
    from flaml.tune.searcher.search_thread import SearchThread
    from flaml.tune.searcher.suggestion import OptunaSearch

    space = {"x": tune.uniform(0, 1)}
    searcher = OptunaSearch(space, metric="loss", mode="min")
    searcher.space = space
    proposer = SearchThread(search_alg=searcher) if through_thread else searcher
    for trial_id, loss, error in (("failed", -10.0, True), ("successful", 1.0, False)):
        config = proposer.suggest(trial_id)
        result = {"loss": loss, "config": config, "training_iteration": 0, "time_total_s": 1.0}
        proposer.on_trial_result(trial_id, result)
        proposer.on_trial_complete(trial_id, result, error=error)

    assert [trial.state for trial in searcher._ot_study.trials] == [TrialState.FAIL, TrialState.COMPLETE]
    assert searcher._ot_study.best_value == 1.0
    if through_thread:
        assert proposer.running == 0
        assert proposer.obj_best1 == 1.0
        assert proposer.best_result["loss"] == 1.0


@pytest.mark.parametrize("points", [[0, 1], [1, 0], [0, 2]])
def test_cfo_does_not_restart_from_a_failed_candidate(points):
    from flaml import tune
    from flaml.tune.searcher.blendsearch import CFO

    searcher = CFO(
        space={"x": tune.choice([0, 1, 2])},
        points_to_evaluate=[{"x": value} for value in points],
        metric="loss",
        mode="min",
    )

    def objective(config):
        loss = 1.0 if config["x"] == 1 else -10.0
        tune.report(loss=loss)
        return {"loss": loss} if config["x"] == 1 else {}

    result = tune.run(objective, search_alg=searcher, num_samples=2, mlflow_logging=False, verbose=0)
    assert [trial.status for trial in result.trials] == ["TERMINATED" if value == 1 else "ERROR" for value in points]
    local_threads = [thread for thread in searcher._search_thread_pool.values() if thread._is_ls]
    assert len(local_threads) == (1 if 1 in points else 0)
    assert all(thread.obj_best1 == 1.0 for thread in local_threads)
    assert all(not candidate or candidate["loss"] == 1.0 for candidate in searcher._candidate_start_points.values())


@pytest.mark.parametrize("lexicographic", [False, True])
@pytest.mark.parametrize("successful_sibling", [False, True])
@pytest.mark.parametrize("sibling_finishes_first", [False, True])
def test_failed_provisional_incumbent_rolls_back_without_losing_successes(
    lexicographic, successful_sibling, sibling_finishes_first
):
    from flaml import tune
    from flaml.tune.searcher.flow2 import FLOW2

    space = {"x": tune.uniform(0, 1)}
    objectives = (
        {
            "metrics": ["loss", "cost"],
            "modes": ["min", "min"],
            "tolerances": {"loss": 0.0, "cost": 0.0},
            "targets": {"loss": -float("inf"), "cost": -float("inf")},
        }
        if lexicographic
        else None
    )
    initial = {"x": 0.5}
    searcher = FLOW2(initial, metric="loss", mode="min", space=space, lexico_objectives=objectives)
    searcher = searcher.create(initial, {"loss": 10.0, "cost": 2.0} if lexicographic else 10.0, 1.0, space)
    failed = searcher.suggest("failed")
    successful = searcher.suggest("successful") if successful_sibling else None
    searcher.on_trial_result("failed", {"loss": 0.0, "cost": 2.0, "time_total_s": 1.0})
    assert searcher.best_config == failed

    if successful_sibling:
        searcher.on_trial_result("successful", {"loss": 5.0, "cost": 1.0, "time_total_s": 2.0})
        if sibling_finishes_first:
            searcher.on_trial_complete("successful", {"loss": 5.0, "cost": 1.0, "time_total_s": 2.0})
    searcher.on_trial_complete("failed", {"loss": 0.0, "cost": 2.0, "time_total_s": 3.0}, error=True)
    if successful_sibling and not sibling_finishes_first:
        searcher.on_trial_complete("successful", {"loss": 5.0, "cost": 1.0, "time_total_s": 2.0})

    assert searcher.best_config == (successful if successful_sibling else initial)
    assert (searcher.best_obj["loss"] if lexicographic else searcher.best_obj) == (5.0 if successful_sibling else 10.0)
    if lexicographic:
        assert 0.0 not in searcher._histories["loss"]
    assert searcher.suggest("next") is not None
    assert searcher._proposed_by["next"] == searcher.incumbent


def test_failed_provisional_resource_trial_restores_a_partial_initial_config():
    from flaml import tune
    from flaml.tune.searcher.flow2 import FLOW2

    initial = {"x": 0.5}
    searcher = FLOW2(
        initial,
        metric="loss",
        mode="min",
        space={"x": tune.uniform(0, 1)},
        resource_attr="rows",
        min_resource=1,
        max_resource=10,
    )
    assert searcher.suggest("failed")["rows"] == 1
    searcher.on_trial_result("failed", {"loss": 1.0})
    searcher.on_trial_complete("failed", error=True)
    assert searcher.best_config == initial
    assert searcher.best_obj is None
    assert searcher.suggest("next")["rows"] == 1


@pytest.mark.parametrize("tolerance", [0.0, "0%"])
def test_lexicographic_rollback_uses_the_secondary_metric_at_the_boundary(tolerance):
    from flaml import tune
    from flaml.tune.searcher.flow2 import FLOW2

    space = {"x": tune.uniform(0, 1)}
    initial = {"x": 0.5}
    objectives = {
        "metrics": ["loss", "cost"],
        "modes": ["min", "min"],
        "tolerances": {"loss": tolerance, "cost": 0.0},
        "targets": {"loss": -float("inf"), "cost": -float("inf")},
    }
    searcher = FLOW2(initial, metric="loss", mode="min", space=space, lexico_objectives=objectives)
    searcher = searcher.create(initial, {"loss": 1.0, "cost": 10.0}, 1.0, space)
    searcher.suggest("failed")
    successful = searcher.suggest("successful")
    searcher.on_trial_result("failed", {"loss": 0.0, "cost": 5.0})
    searcher.on_trial_complete("successful", {"loss": 1.0, "cost": 1.0})
    searcher.on_trial_complete("failed", error=True)
    assert searcher.best_config == successful
    assert searcher.best_obj == {"loss": 1.0, "cost": 1.0}


@pytest.mark.parametrize("seeded", [False, True])
@pytest.mark.parametrize("lexicographic", [False, True])
@pytest.mark.parametrize("invalid", [float("nan"), None])
def test_nan_report_does_not_hide_a_finite_completed_sibling(seeded, lexicographic, invalid):
    from flaml import tune
    from flaml.tune.searcher.flow2 import FLOW2

    space = {"x": tune.uniform(0, 1)}
    initial = {"x": 0.5}
    objectives = (
        {
            "metrics": ["loss", "cost"],
            "modes": ["min", "min"],
            "tolerances": {"loss": 0.0, "cost": 0.0},
            "targets": {"loss": -float("inf"), "cost": -float("inf")},
        }
        if lexicographic
        else None
    )
    searcher = FLOW2(initial, metric="loss", mode="min", space=space, lexico_objectives=objectives)
    if seeded:
        searcher = searcher.create(initial, {"loss": 10.0, "cost": 2.0} if lexicographic else 10.0, 1.0, space)
    successful = searcher.suggest("successful")
    searcher.suggest("failed")
    searcher.on_trial_result("successful", {"loss": invalid, "cost": 1.0})
    searcher.on_trial_result("failed", {"loss": 0.0, "cost": 2.0})
    searcher.on_trial_complete("successful", {"loss": 5.0, "cost": 1.0})
    searcher.on_trial_complete("failed", error=True)
    assert searcher.best_obj == ({"loss": 5.0, "cost": 1.0} if lexicographic else 5.0)
    assert searcher.best_config == successful


@pytest.mark.parametrize("late_improvement", [False, True])
@pytest.mark.parametrize("lexicographic", [False, True])
@pytest.mark.parametrize("legacy_checkpoint", [False, True])
def test_scalar_rollback_preserves_observation_order_when_completion_order_differs(
    late_improvement, lexicographic, legacy_checkpoint
):
    from flaml import tune
    from flaml.tune.searcher.flow2 import FLOW2

    space = {"x": tune.uniform(0, 1)}
    initial = {"x": 0.5}
    objectives = (
        {
            "metrics": ["loss", "cost"],
            "modes": ["min", "min"],
            "tolerances": {"loss": 0.0, "cost": 0.0},
            "targets": {"loss": -float("inf"), "cost": -float("inf")},
        }
        if lexicographic
        else None
    )
    searcher = FLOW2(initial, metric="loss", mode="min", space=space, lexico_objectives=objectives)
    searcher = searcher.create(initial, {"loss": 10.0, "cost": 1.0} if lexicographic else 10.0, 9.0, space)
    configs = {name: searcher.suggest(name) for name in ("first", "second")}
    searcher.on_trial_result("first", {"loss": 7.0 if late_improvement else 5.0, "cost": 1.0, "time_total_s": 1.0})
    searcher.on_trial_result("second", {"loss": 5.0, "cost": 1.0, "time_total_s": 2.0})
    if late_improvement:
        searcher.on_trial_result("first", {"loss": 5.0, "cost": 1.0, "time_total_s": 1.0})
    order = ("first", "second") if late_improvement else ("second", "first")
    for name in order:
        searcher.on_trial_complete(name, {"loss": 5.0, "cost": 1.0, "time_total_s": 1.0 if name == "first" else 2.0})
    winner = "second" if late_improvement else "first"
    assert searcher.best_config == configs[winner]
    if legacy_checkpoint:
        import pickle

        for field in ("_observation_order", "_next_observation_order", "_committed_order"):
            searcher.__dict__.pop(field, None)
        searcher = pickle.loads(pickle.dumps(searcher))
    assert searcher.suggest("failed") is not None
    searcher.on_trial_result("failed", {"loss": 7.0, "cost": 1.0})
    searcher.on_trial_complete("failed", error=True)
    assert searcher.best_config == configs[winner]
    assert searcher.cost_incumbent == (2.0 if late_improvement else 1.0)


@pytest.mark.parametrize("lexicographic", [False, True])
@pytest.mark.parametrize("bad_score", [float("nan"), None, float("inf"), -float("inf"), "not numeric"])
def test_invalid_flow2_seed_and_final_scores_do_not_poison_finite_trials(lexicographic, bad_score):
    from flaml import tune
    from flaml.tune.searcher.flow2 import FLOW2

    space = {"x": tune.uniform(0, 1)}
    initial = {"x": 0.5}
    objectives = (
        {
            "metrics": ["loss", "cost"],
            "modes": ["min", "min"],
            "tolerances": {"loss": 0.0, "cost": 0.0},
            "targets": {"loss": -float("inf"), "cost": -float("inf")},
        }
        if lexicographic
        else None
    )
    invalid = {"loss": 1.0, "cost": bad_score} if lexicographic else bad_score
    searcher = FLOW2(initial, metric="loss", mode="min", space=space, lexico_objectives=objectives)
    searcher = searcher.create(initial, invalid, 1.0, space)
    searcher.suggest("invalid")
    searcher.on_trial_complete("invalid", invalid if isinstance(invalid, dict) else {"loss": invalid})
    successful = searcher.suggest("successful")
    assert successful is not None
    searcher.on_trial_complete("successful", {"loss": 5.0, "cost": 1.0})
    assert searcher.best_config == successful
    assert searcher.best_obj == ({"loss": 5.0, "cost": 1.0} if lexicographic else 5.0)
    searcher.suggest("worse")
    searcher.on_trial_result("worse", {"loss": 100.0, "cost": 100.0})
    searcher.on_trial_complete("worse", {"loss": 100.0, "cost": 100.0})
    assert searcher.best_config == successful
    assert searcher.best_obj == ({"loss": 5.0, "cost": 1.0} if lexicographic else 5.0)


@pytest.mark.parametrize("algorithm", ["CFO", "BlendSearch"])
@pytest.mark.parametrize("invalid", [float("nan"), None])
@pytest.mark.parametrize("explicit_points", [False, True])
def test_public_search_recovers_from_an_invalid_initial_score(algorithm, invalid, explicit_points):
    from flaml import tune
    from flaml.tune.searcher import blendsearch

    visited = []
    searcher = getattr(blendsearch, algorithm)(
        space={"x": tune.uniform(0, 1)},
        low_cost_partial_config={"x": 0.5},
        points_to_evaluate=[{"x": 0.5}, {"x": 0.7}] if explicit_points else None,
        metric="loss",
        mode="min",
    )

    def objective(config):
        visited.append(config.copy())
        return {"loss": invalid if len(visited) == 1 else 1.0}

    analysis = tune.run(objective, search_alg=searcher, num_samples=2, mlflow_logging=False, verbose=0)
    assert len(visited) == 2
    assert analysis.best_result["loss"] == 1.0
    assert analysis.best_config == visited[1]


@pytest.mark.parametrize("invalid", [float("nan"), None, float("inf"), -float("inf"), "not numeric"])
@pytest.mark.parametrize("valid_sibling", [False, True])
def test_lexicographic_analysis_filters_the_entire_objective_vector(invalid, valid_sibling):
    from flaml.tune.trial_runner import SimpleTrial
    from flaml.tune.tune import ExperimentAnalysis

    trials = []
    for index, cost in enumerate([invalid, 1.0] if valid_sibling else [invalid]):
        trial = SimpleTrial({"x": index})
        trial.set_status("RUNNING")
        trial.update_last_result({"loss": 1.0, "cost": cost})
        trial.set_status("TERMINATED")
        trials.append(trial)
    objectives = {
        "metrics": ["loss", "cost"],
        "modes": ["min", "min"],
        "tolerances": {"loss": 0.0, "cost": 0.0},
        "targets": {"loss": -float("inf"), "cost": -float("inf")},
    }
    analysis = ExperimentAnalysis(trials, metric="loss", mode="min", lexico_objectives=objectives)
    if valid_sibling:
        assert analysis.best_trial is trials[1]
        assert analysis.best_result["cost"] == 1.0
    else:
        assert analysis.get_best_trial() is None
        assert analysis.best_result is None
        assert analysis.best_iteration is None


def test_last_result_selection_does_not_reuse_a_superseded_score():
    from flaml import tune

    def objective(config):
        if config["x"] == 0:
            tune.report(loss=0.0)
            return {"loss": None}
        return {"loss": 1.0}

    result = tune.run(
        objective,
        config={"x": tune.choice([0, 1])},
        points_to_evaluate=[{"x": 0}, {"x": 1}],
        metric="loss",
        mode="min",
        num_samples=2,
        mlflow_logging=False,
        verbose=0,
    )
    assert result.best_config == {"x": 1}
    assert result.best_result["loss"] == 1.0
    assert result.get_best_trial(scope="all").config == {"x": 0}


def test_lexicographic_analysis_honors_the_explicit_infinity_filter_override():
    from flaml.tune.trial_runner import SimpleTrial
    from flaml.tune.tune import ExperimentAnalysis

    trials = []
    for index, loss in enumerate([-float("inf"), 1.0]):
        trial = SimpleTrial({"x": index})
        trial.update_last_result({"loss": loss, "cost": 1.0})
        trial.set_status("TERMINATED")
        trials.append(trial)
    objectives = {
        "metrics": ["loss", "cost"],
        "modes": ["min", "min"],
        "tolerances": {"loss": 0.0, "cost": 0.0},
        "targets": {"loss": -float("inf"), "cost": -float("inf")},
    }
    result = ExperimentAnalysis(trials, metric="loss", mode="min", lexico_objectives=objectives)
    assert result.best_trial is trials[1]
    assert result.get_best_trial(filter_nan_and_inf=False) is trials[0]


@pytest.mark.parametrize("mode, best", [("min", 1), ("max", 3)])
@pytest.mark.parametrize("tolerance", [0.01, "5%", Decimal("0.01")])
@pytest.mark.parametrize("huge", [10**400, -(10**400)], ids=["huge", "negative_huge"])
def test_lexicographic_analysis_of_scores_that_do_not_mix_with_floats(mode, best, tolerance, huge):
    # a Decimal doesn't mix with a float tolerance, and an int beyond the float range overflows
    from flaml.tune.trial_runner import SimpleTrial
    from flaml.tune.tune import ExperimentAnalysis

    if (huge > 0) == (mode == "max"):
        # it is finite, so it can be the best score
        best = 0
    trials = []
    for index, score in enumerate([huge, Decimal("1.0"), Decimal("1.5"), Decimal("2.0")]):
        trial = SimpleTrial({"x": index})
        trial.update_last_result({"score": score, "cost": Decimal(1)})
        trial.set_status("TERMINATED")
        trials.append(trial)
    objectives = {
        "metrics": ["score", "cost"],
        "modes": [mode, "min"],
        "tolerances": {"score": tolerance, "cost": 0.0},
        "targets": {"score": -float("inf") if mode == "min" else float("inf"), "cost": -float("inf")},
    }
    result = ExperimentAnalysis(trials, metric="score", mode=mode, lexico_objectives=objectives)
    assert result.best_trial is trials[best]
    assert result.best_result["score"] is trials[best].last_result["score"]
    assert result.best_config == {"x": best}
    assert result.get_best_trial(filter_nan_and_inf=False) is trials[best]


def _lexicographic_best(scores, tolerance, mode="min", target=None, **kwargs):
    # the index of the best score, where each score costs less than the next one, so that a tie goes to the first
    from flaml.tune.trial_runner import SimpleTrial
    from flaml.tune.tune import ExperimentAnalysis

    trials = []
    for index, score in enumerate(scores):
        trial = SimpleTrial({"x": index})
        trial.update_last_result({"score": score, "cost": index})
        trial.set_status("TERMINATED")
        trials.append(trial)
    objectives = {
        "metrics": ["score", "cost"],
        "modes": [mode, "min"],
        "tolerances": {"score": tolerance, "cost": 0},
        "targets": {"score": target or (-float("inf") if mode == "min" else float("inf")), "cost": 0},
    }
    result = ExperimentAnalysis(trials, metric="score", mode=mode, lexico_objectives=objectives)
    best = result.get_best_trial(**kwargs)
    return best and best.config["x"]


@pytest.mark.parametrize("tolerance", [0, 0.0, "0%", Decimal(0), 1e-50])
@pytest.mark.parametrize(
    "worse, better",
    [
        # as floats, each pair is equal
        (Decimal("1.0000000000000000001"), Decimal("1")),
        (Decimal("1"), Decimal("0.9999999999999999999")),
        # negating a Decimal rounds it to 28 digits
        (Decimal("1." + "0" * 40 + "1"), Decimal("1")),
        (Fraction(10**20 + 1, 10**20), Fraction(1)),
        (2**53 + 1, 2**53),
        (2**53 + 1, float(2**53)),
        (10**400 + 1, 10**400),
    ],
    ids=["decimal_above", "decimal_below", "decimal_40_digits", "fraction", "int", "int_and_float", "int_beyond_float"],
)
def test_lexicographic_best_is_exact(worse, better, tolerance):
    assert _lexicographic_best([worse, better], tolerance) == 1
    assert _lexicographic_best([-worse if isinstance(worse, int) else -Fraction(worse), -better], tolerance, "max") == 1
    if isinstance(worse, Decimal):
        assert _lexicographic_best([better, worse], tolerance, "max") == 1


@pytest.mark.parametrize("tolerance", [0, 0.0, "0%", Decimal(0)])
def test_zero_lexicographic_tolerance_adds_nothing_to_the_best_score(tolerance):
    # a float holds the best score exactly, but prints it as 1000000000000000.4
    scores = [Decimal("1000000000000000.39"), Decimal("1000000000000000.375")]
    assert _lexicographic_best(scores, tolerance) == 1
    assert _lexicographic_best([-score for score in scores], tolerance, "max") == 1
    # a dominated float of 1.1, which is slightly larger, doesn't make room for the first score
    scores = [Decimal("1.10000000000000001"), Decimal("1.1")]
    assert _lexicographic_best(scores, tolerance) == 1
    assert _lexicographic_best([*scores, 1.1], tolerance) == 1
    # a target still does
    assert _lexicographic_best(scores, tolerance, target=1.2) == 0


@pytest.mark.parametrize("mode, sign", [("min", 1), ("max", -1)])
@pytest.mark.parametrize("tolerance", [0, "0%"])
def test_zero_lexicographic_tolerance_compares_with_the_target_as_given(tolerance, mode, sign):
    # the float 0.1 is slightly larger than the Decimal, and the target is the float
    scores = [0.1 * sign, Decimal("0.1") * sign]
    assert _lexicographic_best(scores, tolerance, mode, target=0.1 * sign) == 0
    assert _lexicographic_best([*scores, 0.05 * sign], tolerance, mode, target=0.1 * sign) == 0
    assert _lexicographic_best(scores, tolerance, mode, target=Decimal("0.1") * sign) == 1


@pytest.mark.parametrize("mode", ["min", "max"])
@pytest.mark.parametrize(
    "worse, better",
    [(2**53 + 1, 2**53), (Decimal("1.0000000000000000001"), 1), (Fraction(10**20 + 1, 10**20), np.int32(1))],
)
def test_lexicographic_search_is_exact(mode, worse, better):
    # as floats, the scores are equal, and the worse one costs less
    if mode == "max":
        worse, better = better, worse
    from flaml import tune
    from flaml.tune.searcher.flow2 import FLOW2

    objectives = {"metrics": ["score", "cost"], "modes": [mode, "min"], "tolerances": {}, "targets": {}}
    searcher = FLOW2({"x": 0.5}, space={"x": tune.uniform(0, 1)}, lexico_objectives=objectives)
    for index, score in enumerate((worse, better)):
        config = searcher.suggest(str(index))
        searcher.on_trial_complete(str(index), {"score": score, "cost": index})
    assert searcher.best_config == config
    assert _lexicographic_best([worse, better], 0, mode) == 1


def test_lexicographic_target_is_exact():
    # a score that reaches the target counts as good as a better one
    just_below_one = Decimal("0." + "9" * 40)
    assert _lexicographic_best([just_below_one, Decimal(1)], 0, "max", target=just_below_one) == 0
    assert _lexicographic_best([just_below_one, Decimal(1)], 0, "max", target=Decimal(1)) == 1


@pytest.mark.parametrize("number", [float, Decimal, Fraction])
@pytest.mark.parametrize(
    "score, tolerance, tie",
    [
        ("0.4", 0.3, True),
        ("0.41", 0.3, False),
        ("0.11", "10%", True),
        ("0.12", "10%", False),
        ("9", float("inf"), True),
    ],
)
def test_lexicographic_tolerance_of_exact_scores(number, score, tolerance, tie):
    # with a float tolerance, a Decimal of 0.4 is within 0.3 of 0.1, like the float
    assert _lexicographic_best([number(score), number("0.1")], tolerance) == (0 if tie else 1)


@pytest.mark.parametrize("mode", ["min", "max"])
@pytest.mark.parametrize("tolerance", [0.2, "20%", Decimal("0.2")])
@pytest.mark.parametrize(
    "one", [1, 1.0, np.float32(1), np.longdouble(1), Fraction(1)], ids=lambda one: type(one).__name__
)
def test_lexicographic_best_does_not_depend_on_the_order_of_equal_scores(one, tolerance, mode):
    from flaml.tune._objectives import _lexico_best_index

    objectives = {
        "metrics": ["score", "cost"],
        "modes": [mode, "min"],
        "tolerances": {"score": tolerance, "cost": 0},
        "targets": {"score": -float("inf") if mode == "min" else float("inf"), "cost": -float("inf")},
    }
    # the last two are equal, and 1.2 is within the tolerance of both
    scores = [(Decimal("1.2"), 0), (one, 1), (Decimal(1), 2)]
    for order in permutations(scores):
        results = [{"score": score if mode == "min" else -score, "cost": cost} for score, cost in order]
        assert results[_lexico_best_index(results, objectives)]["cost"] == 0


@pytest.mark.parametrize("number", [Decimal, Fraction])
@pytest.mark.parametrize(
    "mode, tolerance, best, score", [("max", 0.95, 1.0, "0.05"), ("max", "95%", 1, "0.05"), ("min", 0.7, 2.5, "3.2")]
)
def test_lexicographic_winner_is_not_dominated(mode, tolerance, best, score, number):
    from flaml import tune
    from flaml.tune._objectives import _lexico_best_index
    from flaml.tune.searcher.flow2 import FLOW2

    objectives = {
        "metrics": ["score", "cost"],
        "modes": [mode, "min"],
        "tolerances": {"score": tolerance, "cost": 0},
        "targets": {"score": -float("inf") if mode == "min" else float("inf"), "cost": -float("inf")},
    }
    # the float is slightly better than the exact score, and costs less
    assert float(score) > number(score) if mode == "max" else float(score) >= number(score)
    for scores in ([(best, 5), (float(score), 0)], [(best, 5), (float(score), 0), (number(score), 1)]):
        for order in permutations(scores):
            results = [{"score": value, "cost": cost} for value, cost in order]
            assert results[_lexico_best_index(results, objectives)]["cost"] == 0
            # the search has the same incumbent
            searcher = FLOW2(
                {"x": 0.5}, metric="score", mode=mode, space={"x": tune.uniform(0, 1)}, lexico_objectives=objectives
            )
            for index, result in enumerate(results):
                searcher.suggest(str(index))
                searcher.on_trial_complete(str(index), result)
            assert searcher.best_obj["cost"] == 0


@pytest.mark.parametrize("mode", ["min", "max"])
@pytest.mark.parametrize("one", [1, 1.0, Decimal(1), Fraction(1)], ids=lambda one: type(one).__name__)
def test_lexicographic_tolerance_has_one_bound_for_all_types(one, mode):
    def best(scores):
        return _lexicographic_best([score if mode == "min" else -score for score in scores], 0.1, mode)

    # 1.1 is within 0.1 of 1, whatever its type, although a float of 1.1 is slightly more
    for score in (1.1, Decimal("1.1"), Fraction("1.1"), Fraction(1.1)):
        assert best([score, one]) == 0
    # and nothing beyond it, not even by less than a float can tell
    beyond = Decimal("1.10000000000000001")
    for score in (np.nextafter(1.1, 2), beyond, Fraction(beyond)):
        assert best([score, one]) == 1
    # but what is better than a score within the tolerance is within it too
    assert beyond < 1.1
    assert best([beyond, 1.1, one]) == best([beyond, one, 1.1]) == 0


def test_lexicographic_tolerance_of_ints():
    # an int that a float can hold is one, so 1.1 is within 0.1 of 1, although it is slightly more than 11/10
    assert _lexicographic_best([1.1, 1], 0.1) == 0
    assert _lexicographic_best([1.11, 1], 0.1) == 1
    assert _lexicographic_best([10**400 + 1, 10**400], 1) == 0
    assert _lexicographic_best([10**400 + 2, 10**400], 1) == 1
    assert _lexicographic_best([10**400 + 2, 10**400], float("inf")) == 0
    # a float would round the sum of 2**60 and 200 up to 2**60 + 256
    for tolerance in (200, 200.0, Decimal(200)):
        for number in (int, Decimal, Fraction):
            assert _lexicographic_best([number(2**60 + 200), 2**60], tolerance) == 0
            assert _lexicographic_best([number(2**60 + 201), 2**60], tolerance) == 1
        for number in (int, float, Decimal, Fraction):
            assert _lexicographic_best([number(2**60 + 256), 2**60], tolerance) == 1
            assert _lexicographic_best([number(2**60 + 256), 2**60], tolerance + 56) == 0


@pytest.mark.parametrize("nan", [float("nan"), Decimal("NaN"), Decimal("sNaN"), np.longdouble("nan")])
def test_lexicographic_analysis_of_nan(nan):
    for scores, best in (([nan, 2.0, 1.0], 2), ([1.0, nan], 0)):
        assert _lexicographic_best(scores, 0.0) == best
        # nothing is as good as a NaN
        assert _lexicographic_best(scores, 0.0, filter_nan_and_inf=False) is None


@pytest.mark.parametrize("infinity", [float("-inf"), Decimal("-Infinity"), np.longdouble("-inf")])
@pytest.mark.parametrize("tolerance", [0.0, "5%", Decimal("0.1")])
def test_lexicographic_analysis_of_infinity(infinity, tolerance):
    for number in (float, Decimal):
        assert _lexicographic_best([number("1"), infinity], tolerance) == 0
        assert _lexicographic_best([number("1"), infinity], tolerance, filter_nan_and_inf=False) == 1


@pytest.mark.skipif(
    np.finfo(np.longdouble).nmant <= np.finfo(float).nmant, reason="np.longdouble is as precise as a float"
)
def test_best_trial_keeps_the_digits_of_longdouble():
    from flaml.tune.trial_runner import SimpleTrial
    from flaml.tune.tune import ExperimentAnalysis

    one = np.longdouble(1)
    huge = np.finfo(np.longdouble).max / 4
    # as floats, the first pair is equal and the second one infinite
    for smaller, larger in ((one, one + np.longdouble(2) ** -60), (huge, huge * 2)):
        assert _lexicographic_best([larger, smaller], 0.0) == 1
        assert _lexicographic_best([smaller, larger], 0.0, "max") == 1
        trials = []
        for score in (smaller, larger, smaller):
            trial = SimpleTrial({})
            trial.update_last_result({"score": score})
            trial.set_status("TERMINATED")
            trials.append(trial)
        for scope in ("last", "all", "avg"):
            analysis = ExperimentAnalysis(trials[1:], metric="score", mode="min")
            assert analysis.get_best_trial(scope=scope) is trials[2]
            analysis = ExperimentAnalysis(trials[:2], metric="score", mode="max")
            assert analysis.get_best_trial(scope=scope) is trials[1]


@pytest.mark.parametrize("bound", [float, Decimal])
def test_lexicographic_search_with_decimals_matches_floats(bound):
    from flaml import tune

    def run(number, bound):
        result = tune.run(
            lambda config: {"loss": number(str(abs(config["x"] - 0.3))), "gain": number(str(config["x"]))},
            config={"x": tune.uniform(0, 1)},
            low_cost_partial_config={"x": 0.1},
            lexico_objectives={
                "metrics": ["loss", "gain"],
                "modes": ["min", "max"],
                "tolerances": {"loss": "5%", "gain": bound("0.01")},
                "targets": {"loss": bound("0"), "gain": bound("1")},
            },
            num_samples=10,
            mlflow_logging=False,
            verbose=0,
        )
        assert isinstance(result.best_result["loss"], number)
        return [trial.config for trial in result.trials], result.best_config

    assert run(Decimal, bound) == run(float, float)


def test_blendsearch_rejects_an_invalid_global_candidate_after_seeding():
    from flaml import BlendSearch, tune

    searcher = BlendSearch(space={"x": tune.uniform(0, 1)}, metric="loss", mode="min")
    config = searcher.suggest("seed")
    searcher.on_trial_complete("seed", {"loss": 1.0, "config": config})
    assert len(searcher._search_thread_pool) == 2
    assert not searcher._create_condition({"loss": None})
    assert not searcher._create_condition({"loss": float("nan")})


@pytest.mark.parametrize(
    "mode,scores,target", [("max", [0.8, 0.78, 0.7], float("inf")), ("min", [-10, -9.7, -9], -float("inf"))]
)
def test_lexicographic_percentage_bounds_agree_with_search_for_signed_objectives(mode, scores, target):
    from flaml import tune
    from flaml.tune.searcher.flow2 import FLOW2
    from flaml.tune.trial_runner import SimpleTrial
    from flaml.tune.tune import ExperimentAnalysis

    objectives = {
        "metrics": ["score", "cost"],
        "modes": [mode, "min"],
        "tolerances": {"score": "5%", "cost": 0.0},
        "targets": {"score": target, "cost": -float("inf")},
    }
    searcher = FLOW2(
        {"x": 0.5}, metric="score", mode=mode, space={"x": tune.uniform(0, 1)}, lexico_objectives=objectives
    )
    trials = []
    for index, (score, cost) in enumerate(zip(scores, [10.0, 1.0, 0.0])):
        trial_id = str(index)
        config = searcher.suggest(trial_id)
        result = {"score": score, "cost": cost}
        searcher.on_trial_complete(trial_id, result)
        trial = SimpleTrial(config, trial_id)
        trial.update_last_result(result.copy())
        trial.set_status("TERMINATED")
        trials.append(trial)
    analysis = ExperimentAnalysis(trials, metric="score", mode=mode, lexico_objectives=objectives)
    assert analysis.best_trial is trials[1]
    assert searcher.best_config == trials[1].config
    assert searcher._f_best["cost"] == 1.0


@pytest.mark.parametrize("backend", ["FLOW2", "CFO"])
@pytest.mark.parametrize("failed_intermediate", [False, True])
@pytest.mark.parametrize(
    "mode,scores,tolerance",
    [("min", [2, 1, 0], 1), ("min", [100, 96, 92], "5%"), ("max", [0.8, 0.84, 0.88], "5%")],
)
def test_lexicographic_incumbent_follows_a_moving_frontier(backend, failed_intermediate, mode, scores, tolerance):
    import pickle

    from flaml import tune
    from flaml.tune.searcher.blendsearch import CFO
    from flaml.tune.searcher.flow2 import FLOW2
    from flaml.tune.trial_runner import SimpleTrial
    from flaml.tune.tune import ExperimentAnalysis

    objectives = {
        "metrics": ["score", "cost"],
        "modes": [mode, "min"],
        "tolerances": {"score": tolerance, "cost": 0.0},
        "targets": {"score": float("inf") if mode == "max" else -float("inf"), "cost": -float("inf")},
    }
    settings = {
        "space": {"x": tune.uniform(0, 1)},
        "metric": "score",
        "mode": mode,
        "lexico_objectives": objectives,
        "cost_attr": "time_total_s",
    }
    searcher = FLOW2({"x": 0.5}, **settings) if backend == "FLOW2" else CFO(points_to_evaluate=[{"x": 0.5}], **settings)
    trials = []

    def assert_incumbent(index):
        local = (
            searcher
            if backend == "FLOW2"
            else next(thread._search_alg for thread in searcher._search_thread_pool.values() if thread._is_ls)
        )
        expected = trials[index]
        assert local.best_config == expected.config
        assert local.incumbent == local.normalize(expected.config)
        assert local.best_obj == {
            "score": -scores[index] if mode == "max" else scores[index],
            "cost": index * 10,
        }
        assert local.cost_incumbent == (index + 1) * 11
        assert local._f_best["cost"] == index * 10

    for index, (score, cost) in enumerate(zip(scores, [0, 10, 20])):
        trial_id = str(index)
        config = searcher.suggest(trial_id)
        assert config is not None
        result = {"score": score, "cost": cost, "time_total_s": (index + 1) * 11, "config": config}
        trial = SimpleTrial(config, trial_id)
        trial.update_last_result(result.copy())
        trial.set_status("ERROR" if index == 2 and failed_intermediate else "TERMINATED")
        trials.append(trial)
        if index == 2 and failed_intermediate:
            searcher.on_trial_result(trial_id, result.copy())
            assert_incumbent(1)
        searcher.on_trial_complete(trial_id, result.copy(), error=index == 2 and failed_intermediate)

    expected_index = 0 if failed_intermediate else 1
    analysis = ExperimentAnalysis(trials, metric="score", mode=mode, lexico_objectives=objectives)
    assert analysis.best_trial is trials[expected_index]
    assert_incumbent(expected_index)
    searcher = pickle.loads(pickle.dumps(searcher))
    assert_incumbent(expected_index)


@pytest.mark.parametrize("report_intermediate", [False, True])
def test_lexicographic_frontier_can_restore_a_partial_resource_seed(report_intermediate):
    from flaml import tune
    from flaml.tune.searcher.flow2 import FLOW2

    initial = {"x": 0.5}
    space = {"x": tune.uniform(0, 1)}
    objectives = {
        "metrics": ["score", "cost"],
        "modes": ["min", "min"],
        "tolerances": {"score": 1.0, "cost": 0.0},
        "targets": {"score": -float("inf"), "cost": -float("inf")},
    }
    searcher = FLOW2(
        initial,
        metric="score",
        mode="min",
        space=space,
        lexico_objectives=objectives,
        resource_attr="rows",
        min_resource=1,
        max_resource=4,
    )
    searcher = searcher.create(initial, {"score": 0.0, "cost": 10.0}, 11.0, space)
    cheaper = searcher.suggest("cheaper")
    searcher.on_trial_complete("cheaper", {"score": 1.0, "cost": 0.0})
    assert searcher.best_config == cheaper
    searcher.suggest("frontier")
    result = {"score": -0.5, "cost": 20.0}
    if report_intermediate:
        searcher.on_trial_result("frontier", result)
    else:
        searcher.on_trial_complete("frontier", result)
    assert searcher.best_config == initial
    assert searcher.best_obj == {"score": 0.0, "cost": 10.0}
    assert searcher.cost_incumbent == 11.0
    assert searcher.resource == 1
    assert searcher.suggest("next")["rows"] >= 1


@pytest.mark.parametrize("invalid", [None, float("nan")])
def test_cfo_starts_local_search_after_all_explicit_candidates_are_invalid(invalid):
    from flaml import CFO, tune

    searcher = CFO(
        space={"x": tune.uniform(0, 1)},
        points_to_evaluate=[{"x": 0.2}, {"x": 0.8}],
        low_cost_partial_config={"x": 0.5},
        metric="loss",
        mode="min",
    )
    visited = []

    def objective(config):
        visited.append(config.copy())
        return {"loss": invalid if len(visited) <= 2 else 1.0}

    tune.run(objective, search_alg=searcher, num_samples=4, mlflow_logging=False, verbose=0)
    assert len(visited) == 4
    assert any(thread._is_ls for thread in searcher._search_thread_pool.values())
    assert not searcher._candidate_start_points


@pytest.mark.parametrize("invalid", [None, float("nan")])
def test_cfo_resumes_local_search_with_completed_invalid_legacy_candidates(invalid):
    import pickle

    from flaml import CFO, tune

    searcher = CFO(space={"x": tune.uniform(0, 1)}, low_cost_partial_config={"x": 0.5}, metric="loss", mode="min")
    searcher._candidate_start_points = {"legacy-completed": {"loss": invalid, "config": {"x": 0.2}}}
    restored = pickle.loads(pickle.dumps(searcher))
    result = tune.run(
        lambda config: {"loss": 1.0},
        search_alg=restored,
        num_samples=2,
        time_budget_s=2,
        max_failure=2,
        mlflow_logging=False,
        verbose=0,
    )
    assert result.best_result["loss"] == 1.0
    assert any(thread._is_ls for thread in restored._search_thread_pool.values())


@pytest.mark.parametrize("lexicographic,reverse", [(False, False), (True, False), (True, True)])
def test_cfo_uses_the_best_completed_start_and_its_nested_config(lexicographic, reverse):
    from flaml import CFO, tune

    objectives = (
        {
            "metrics": ["loss", "cost"],
            "modes": ["min", "min"],
            "tolerances": {"loss": 0.0, "cost": 0.0},
            "targets": {"loss": -float("inf"), "cost": -float("inf")},
        }
        if lexicographic
        else None
    )
    searcher = CFO(
        space={"x": tune.uniform(0, 1)},
        low_cost_partial_config={"x": 0.5},
        points_to_evaluate=[{"x": 0.2}, {"x": 0.8}],
        metric="loss",
        mode="min",
        lexico_objectives=objectives,
    )
    configs = {key: searcher.suggest(key) for key in ("best", "worse")}
    for key in ("worse", "best") if reverse else ("best", "worse"):
        searcher.on_trial_complete(
            key,
            {
                "loss": 1.0 if lexicographic or key == "best" else 2.0,
                "cost": 1.0 if key == "best" else 100.0,
                "config": configs[key],
            },
        )
    local = next(thread._search_alg for thread in searcher._search_thread_pool.values() if thread._is_ls)
    assert local.best_config == configs["best"]


@pytest.mark.parametrize("invalid_result", [{"loss": None}, {"diagnostic": 1}])
def test_convergence_discards_invalid_legacy_candidates(invalid_result):
    from types import SimpleNamespace

    from flaml import CFO, tune

    space = {"x": tune.uniform(0, 1)}
    searcher = CFO(space=space, metric="loss", mode="min")
    searcher._candidate_start_points = {"invalid": invalid_result}
    searcher._started_from_given = searcher._started_from_low_cost = False
    searcher._search_thread_pool[1] = SimpleNamespace(converged=True, space=space, obj_best1=1.0)
    searcher._clean(1)
    assert not searcher._candidate_start_points


def test_cfo_releases_a_configuration_when_the_objective_fails_before_reporting():
    from flaml import tune
    from flaml.tune.searcher.blendsearch import CFO

    searcher = CFO(space={"x": 1}, metric="loss", mode="min")

    def objective(config):
        raise ValueError("failed before reporting")

    with pytest.raises(ValueError, match="failed before reporting"):
        tune.run(objective, search_alg=searcher, num_samples=1, mlflow_logging=False, verbose=0)
    assert searcher.suggest("retry") == {"x": 1}


def test_cfo_releases_an_unreported_normal_stop_configuration():
    from flaml import tune
    from flaml.tune.searcher.blendsearch import CFO

    searcher = CFO(space={"x": 1}, metric="loss", mode="min")
    tune.run(lambda config: None, search_alg=searcher, num_samples=1, mlflow_logging=False, verbose=0)
    assert searcher.suggest("retry") == {"x": 1}


def test_scalar_rollback_retains_only_committed_best_and_unfinished_observations():
    from flaml import tune
    from flaml.tune.searcher.flow2 import FLOW2

    searcher = FLOW2({"x": 0.5}, metric="loss", mode="min", space={"x": tune.uniform(0, 1)})
    for index in range(24):
        successful, failed = f"successful-{index}", f"failed-{index}"
        config = searcher.suggest(successful)
        assert config is not None
        score = 30.0 - index
        searcher.on_trial_complete(successful, {"loss": score})
        assert searcher.suggest(failed) is not None
        searcher.on_trial_result(failed, {"loss": -10.0})
        searcher.on_trial_complete(failed, error=True)
        assert searcher.best_obj == score
        assert searcher.best_config == config
        assert not searcher._observations


def test_automl_completion_releases_estimator_payloads_from_the_search_cache():
    import numpy as np

    from flaml import AutoML

    X = np.random.RandomState(3).normal(size=(60, 3))
    automl = AutoML(
        estimator_list=["rf"],
        max_iter=3,
        n_jobs=1,
        task="classification",
        retrain_full=False,
        mlflow_logging=False,
        verbose=0,
    )
    automl.fit(X, (X[:, 0] > 0).astype(int))
    searcher = automl._search_states["rf"].search_alg
    searcher = getattr(searcher, "searcher", searcher)
    cached = [result for result in searcher._result.values() if result]
    assert cached
    assert all("trained_estimator" not in result for result in cached)
    assert all("val_loss" in result for result in cached)
    assert len(automl.predict(X[:3])) == 3


@pytest.mark.parametrize("callback_fails", [None, "searcher", "scheduler"])
def test_raised_local_objective_completes_the_retained_searcher(monkeypatch, callback_fails):
    from unittest.mock import Mock

    from optuna.trial import TrialState

    from flaml import tune
    from flaml.tune.searcher.suggestion import ConcurrencyLimiter, OptunaSearch

    searcher = OptunaSearch({"x": tune.uniform(0, 1)}, metric="loss", mode="min")
    limiter = ConcurrencyLimiter(searcher, max_concurrent=1)
    complete = searcher.on_trial_complete

    def on_complete(*args, **kwargs):
        complete(*args, **kwargs)
        if callback_fails == "searcher":
            raise RuntimeError("completion callback failed")

    monkeypatch.setattr(searcher, "on_trial_complete", on_complete)
    scheduler = None
    if callback_fails == "scheduler":
        scheduler = Mock()
        scheduler.on_trial_result.return_value = "CONTINUE"
        scheduler.on_trial_remove.side_effect = RuntimeError("scheduler removal failed")
    failure = ValueError("objective failed after reporting")

    def objective(config):
        tune.report(loss=0.0)
        raise failure

    with pytest.raises(ValueError) as caught:
        tune.run(objective, search_alg=limiter, scheduler=scheduler, num_samples=1, mlflow_logging=False, verbose=0)
    assert caught.value is failure
    assert searcher._ot_study.trials[0].state == TrialState.FAIL
    monkeypatch.setattr(searcher, "on_trial_complete", complete)
    assert limiter.suggest("next") is not None
    limiter.on_trial_complete("next", {"loss": 2.0})
    assert searcher._ot_study.best_value == 2.0


def test_batched_limiter_completes_siblings_and_releases_slots_after_a_callback_error(monkeypatch):
    from optuna.trial import TrialState

    from flaml import tune
    from flaml.tune.searcher.suggestion import ConcurrencyLimiter, OptunaSearch

    searcher = OptunaSearch({"x": tune.uniform(0, 1)}, metric="loss", mode="min")
    limiter = ConcurrencyLimiter(searcher, max_concurrent=2, batch=True)
    complete = searcher.on_trial_complete
    failure = RuntimeError("first completion failed")

    def on_complete(trial_id, *args, **kwargs):
        complete(trial_id, *args, **kwargs)
        if trial_id == "first":
            raise failure

    monkeypatch.setattr(searcher, "on_trial_complete", on_complete)
    assert limiter.suggest("first") is not None
    assert limiter.suggest("second") is not None
    limiter.on_trial_complete("first", {"loss": 1.0})
    with pytest.raises(RuntimeError) as caught:
        limiter.on_trial_complete("second", {"loss": 2.0})
    assert caught.value is failure
    assert not limiter.live_trials and not limiter.cached_results
    assert all(trial.state == TrialState.COMPLETE for trial in searcher._ot_study.trials)
    assert limiter.suggest("next") is not None
    limiter.on_trial_complete("next", {"loss": 3.0})
    assert limiter.live_trials == {"next"}
    assert limiter.suggest("last") is not None
    limiter.on_trial_complete("last", {"loss": 4.0})
    assert not limiter.live_trials


@pytest.mark.parametrize("error", [False, True])
def test_limiter_preserves_full_normal_batches_but_flushes_aborted_partial_batches(error):
    from optuna.trial import TrialState

    from flaml import tune
    from flaml.tune.searcher.suggestion import ConcurrencyLimiter, OptunaSearch

    searcher = OptunaSearch({"x": tune.uniform(0, 1)}, metric="loss", mode="min")
    limiter = ConcurrencyLimiter(searcher, max_concurrent=2, batch=True)
    limiter.suggest("first")
    limiter.on_trial_complete("first", None if error else {"loss": 1.0}, error=error)
    if error:
        assert not limiter.live_trials
        assert searcher._ot_study.trials[0].state == TrialState.FAIL
    else:
        assert limiter.live_trials == {"first"}
        assert searcher._ot_study.trials[0].state == TrialState.RUNNING
        limiter.suggest("second")
        limiter.on_trial_complete("second", {"loss": 2.0})
        assert not limiter.live_trials
        assert all(trial.state == TrialState.COMPLETE for trial in searcher._ot_study.trials)


@pytest.mark.parametrize("limited", [False, True])
@pytest.mark.parametrize("preconfigured", [False, True])
def test_effective_searcher_objective_cannot_remain_framework_progress(limited, preconfigured):
    from unittest.mock import Mock

    import flaml.tune.tune as tuning
    from flaml import tune
    from flaml.tune.searcher.suggestion import ConcurrencyLimiter, OptunaSearch

    space = {"x": tune.uniform(0, 1)}
    searcher = OptunaSearch(space if preconfigured else None, metric="training_iteration", mode="max")
    configured = ConcurrencyLimiter(searcher, max_concurrent=1) if limited else searcher
    objective = Mock(return_value={"loss": 1.0})
    before = (tuning._use_ray, tuning._runner, tuning.logger.handlers, tuning.logger.getEffectiveLevel())
    settings = dict(
        config=space,
        metric="loss",
        mode="min",
        search_alg=configured,
        num_samples=1,
        mlflow_logging=False,
        verbose=0,
    )
    if preconfigured:
        with pytest.raises(ValueError, match="training_iteration.*reserved"):
            tune.run(objective, **settings)
        objective.assert_not_called()
        assert searcher._ot_study.trials == []
    else:
        result = tune.run(objective, **settings)
        assert result.best_result["loss"] == 1.0
        assert searcher.metric == "loss"
    assert (tuning._use_ray, tuning._runner, tuning.logger.handlers, tuning.logger.getEffectiveLevel()) == before


@pytest.mark.parametrize("layers", [1, 2])
def test_retained_limiter_uses_its_current_underlying_objective(layers):
    from flaml import tune
    from flaml.tune.searcher.suggestion import ConcurrencyLimiter, OptunaSearch

    searcher = OptunaSearch(None, metric="training_iteration", mode="max")
    configured = searcher
    for _ in range(layers):
        configured = ConcurrencyLimiter(configured, max_concurrent=1)
    settings = dict(search_alg=configured, num_samples=1, mlflow_logging=False, verbose=0)
    tune.run(lambda config: {"loss": 1.0}, config={"x": tune.uniform(0, 1)}, metric="loss", mode="min", **settings)
    result = tune.run(lambda config: {"loss": 2.0}, **settings)
    assert result.best_result["loss"] == 2.0
    assert configured.metric == "loss" and configured.mode == "min"


@pytest.mark.parametrize("algorithm", ["lexicographic", "multiobjective"])
@pytest.mark.parametrize("subclassed", [False, True])
def test_configured_primary_objective_cannot_be_framework_progress(algorithm, subclassed):
    from unittest.mock import Mock

    from flaml import tune
    from flaml.tune.searcher.blendsearch import CFO
    from flaml.tune.searcher.suggestion import ConcurrencyLimiter, OptunaSearch

    space = {"x": tune.uniform(0, 1)}
    if algorithm == "lexicographic":
        searcher = CFO(
            space=space,
            metric="loss",
            mode="min",
            lexico_objectives={
                "metrics": ["training_iteration", "loss"],
                "modes": ["max", "min"],
                "tolerances": {"training_iteration": 0.0, "loss": 0.0},
                "targets": {"training_iteration": float("inf"), "loss": -float("inf")},
            },
        )
    else:
        searcher = OptunaSearch(space, metric=["training_iteration", "loss"], mode=["max", "min"])

    class TransparentLimiter(ConcurrencyLimiter):
        pass

    outer = TransparentLimiter if subclassed else ConcurrencyLimiter
    configured = outer(ConcurrencyLimiter(searcher, max_concurrent=1), max_concurrent=1)
    objective = Mock(return_value={"loss": 1.0})
    with pytest.raises(ValueError, match="training_iteration.*reserved"):
        tune.run(objective, search_alg=configured, num_samples=1, mlflow_logging=False, verbose=0)
    objective.assert_not_called()


@pytest.mark.parametrize("fail_second", [False, True])
@pytest.mark.parametrize("layers", [1, 2])
def test_tuning_settles_its_successful_tail_batch_on_normal_and_exceptional_exit(fail_second, layers):
    from optuna.trial import TrialState

    from flaml import tune
    from flaml.tune.searcher.suggestion import ConcurrencyLimiter, OptunaSearch

    failure = ValueError("second suggestion failed")

    class Searcher(OptunaSearch):
        attempts = 0

        def suggest(self, trial_id):
            self.attempts += 1
            if fail_second and self.attempts == 2:
                raise failure
            return super().suggest(trial_id)

    searcher = Searcher({"x": tune.uniform(0, 1)}, metric="loss", mode="min")
    configured = searcher
    wrappers = []
    for _ in range(layers):
        configured = ConcurrencyLimiter(configured, max_concurrent=2, batch=True)
        wrappers.append(configured)
    settings = dict(search_alg=configured, num_samples=2 if fail_second else 1, mlflow_logging=False, verbose=0)
    if fail_second:
        with pytest.raises(ValueError) as caught:
            tune.run(lambda config: {"loss": 1.0}, **settings)
        assert caught.value is failure
    else:
        tune.run(lambda config: {"loss": 1.0}, **settings)
    assert all(not wrapper.live_trials and not wrapper.cached_results for wrapper in wrappers)
    assert [trial.state for trial in searcher._ot_study.trials] == [TrialState.COMPLETE]


def test_tail_batch_cleanup_does_not_drain_a_borrowed_cached_trial():
    from optuna.trial import TrialState

    from flaml import tune
    from flaml.tune.searcher.suggestion import ConcurrencyLimiter, OptunaSearch

    searcher = OptunaSearch({"x": tune.uniform(0, 1)}, metric="loss", mode="min")
    limiter = ConcurrencyLimiter(searcher, max_concurrent=3, batch=True)
    limiter.suggest("borrowed")
    limiter.on_trial_complete("borrowed", {"loss": 0.0})
    tune.run(lambda config: {"loss": 1.0}, search_alg=limiter, num_samples=1, mlflow_logging=False, verbose=0)
    assert limiter.live_trials == {"borrowed"}
    assert set(limiter.cached_results) == {"borrowed"}
    assert [trial.state for trial in searcher._ot_study.trials] == [TrialState.RUNNING, TrialState.COMPLETE]


def test_checkpoint_settles_cached_completed_batch_results(tmp_path):
    from optuna.trial import TrialState

    from flaml import tune
    from flaml.tune.searcher.suggestion import ConcurrencyLimiter, OptunaSearch

    searcher = OptunaSearch({"x": tune.uniform(0, 1)}, metric="loss", mode="min")
    limiter = ConcurrencyLimiter(searcher, max_concurrent=2, batch=True)
    limiter.suggest("completed")
    limiter.on_trial_complete("completed", {"loss": 1.0})
    checkpoint = str(tmp_path / "batch.pkl")
    limiter.save(checkpoint)
    assert not limiter.live_trials
    restored = OptunaSearch({"x": tune.uniform(0, 1)}, metric="loss", mode="min")
    restored.restore(checkpoint)
    assert [trial.state for trial in restored._ot_study.trials] == [TrialState.COMPLETE]


@pytest.mark.parametrize("invalid_return", [False, True])
def test_define_by_run_failure_settles_the_allocated_optuna_trial(invalid_return):
    from optuna.trial import TrialState

    from flaml.tune.searcher.suggestion import OptunaSearch

    failure = ValueError("configuration failed")

    def space(trial):
        trial.suggest_float("x", 0, 1)
        if invalid_return:
            return ["invalid"]
        raise failure

    searcher = OptunaSearch(space, metric="loss", mode="min")
    with pytest.raises(TypeError if invalid_return else ValueError) as caught:
        searcher.suggest("failed")
    if not invalid_return:
        assert caught.value is failure
    assert [trial.state for trial in searcher._ot_study.trials] == [TrialState.FAIL]
    assert "failed" in searcher._completed_trials


@pytest.mark.parametrize(
    "metric,result,state",
    [
        ("loss", {"loss": float("nan")}, "FAIL"),
        ("loss", {"loss": float("inf")}, "FAIL"),
        ("loss", {"loss": None}, "PRUNED"),
        (["loss", "cost"], {"loss": 1.0}, "PRUNED"),
    ],
)
def test_optuna_invalid_completions_reach_a_real_terminal_state(metric, result, state):
    from flaml import tune
    from flaml.tune.searcher.suggestion import OptunaSearch

    searcher = OptunaSearch(
        {"x": tune.uniform(0, 1)}, metric=metric, mode=["min", "min"] if isinstance(metric, list) else "min"
    )
    searcher.suggest("trial")
    searcher.on_trial_complete("trial", result)
    assert searcher._ot_study.trials[0].state.name == state
    assert "trial" in searcher._completed_trials


def test_optuna_storage_failure_is_not_recorded_as_a_completed_trial(monkeypatch):
    from flaml import tune
    from flaml.tune.searcher.suggestion import OptunaSearch

    searcher = OptunaSearch({"x": tune.uniform(0, 1)}, metric="loss", mode="min")
    searcher.suggest("trial")
    failure = RuntimeError("storage unavailable")
    with monkeypatch.context() as state:
        state.setattr(searcher._ot_study, "tell", lambda *args, **kwargs: (_ for _ in ()).throw(failure))
        with pytest.raises(RuntimeError) as caught:
            searcher.on_trial_complete("trial", {"loss": 1.0})
        assert caught.value is failure
    assert "trial" not in searcher._completed_trials
    assert searcher._ot_study.trials[0].state.name == "RUNNING"
    searcher.on_trial_complete("trial", {"loss": 1.0})
    assert "trial" in searcher._completed_trials
    assert searcher._ot_study.trials[0].state.name == "COMPLETE"


def test_partial_reports_do_not_abort_constrained_or_optuna_search():
    from flaml import CFO, tune
    from flaml.tune.searcher.suggestion import OptunaSearch

    space = {"x": tune.uniform(0, 1)}

    def objective(config):
        tune.report(memory=1.0)
        tune.report(loss=None)
        return {"loss": 1.0, "memory": 1.0}

    for searcher in (
        CFO(space=space, metric="loss", mode="min", metric_constraints=[("memory", "<=", 2.0)]),
        OptunaSearch(space, metric="loss", mode="min"),
    ):
        result = tune.run(objective, search_alg=searcher, num_samples=1, mlflow_logging=False, verbose=0)
        assert result.best_result["loss"] == 1.0


def test_diagnostic_only_reports_still_record_local_search_costs():
    from flaml import tune
    from flaml.tune.searcher.flow2 import FLOW2
    from flaml.tune.searcher.search_thread import SearchThread

    local = FLOW2({"x": 0.5}, metric="loss", mode="min", space={"x": tune.uniform(0, 1)})
    thread = SearchThread("min", local)
    thread.suggest("trial")
    thread.on_trial_result("trial", {"time_total_s": 4.0})
    assert local._trial_cost["trial"] == 4.0
    assert thread.cost_last == 4.0


@pytest.mark.parametrize("phase", ["ray-arguments", "searcher", "tracking", "success"])
def test_tuning_restores_runtime_and_closes_owned_logs_even_when_setup_fails(tmp_path, monkeypatch, phase):
    import logging
    from unittest.mock import Mock

    import flaml.tune.tune as tuning
    from flaml import tune
    from flaml.tune.searcher.suggestion import OptunaSearch

    before = (
        tuning._use_ray,
        tuning._verbose,
        tuning._runner,
        tuning._running_trial,
        tuning._training_iteration,
        tuning.logger.handlers,
        tuning.logger.level,
    )
    owned = []
    add_handler = tuning.logger.addHandler

    def capture(handler):
        if isinstance(handler, logging.FileHandler):
            owned.append(handler)
        add_handler(handler)

    monkeypatch.setattr(tuning.logger, "addHandler", capture)
    searcher = OptunaSearch(None, metric="loss", mode="min")
    settings = dict(
        config={"x": tune.uniform(0, 1)},
        metric="loss",
        mode="min",
        search_alg=searcher,
        num_samples=1,
        mlflow_logging=False,
        log_file_name=str(tmp_path / "owned.log"),
        verbose=1,
    )
    if phase == "ray-arguments":
        settings["unexpected_ray_argument"] = True
    elif phase == "searcher":
        monkeypatch.setattr(searcher, "set_search_properties", Mock(side_effect=ValueError("searcher setup failed")))
    elif phase == "tracking":
        settings["mlflow_logging"] = True
        monkeypatch.setattr(tuning, "internal_mlflow", True)
        monkeypatch.setattr(tuning.mlflow, "active_run", Mock(return_value=object()))
        monkeypatch.setattr(tuning, "MLflowIntegration", Mock(side_effect=ValueError("tracking setup failed")))
    try:
        if phase == "success":
            assert tune.run(lambda config: {"loss": 1.0}, **settings).best_result["loss"] == 1.0
        else:
            with pytest.raises(AssertionError if phase == "ray-arguments" else ValueError):
                tune.run(lambda config: {"loss": 1.0}, **settings)
        assert (
            tuning._use_ray,
            tuning._verbose,
            tuning._runner,
            tuning._running_trial,
            tuning._training_iteration,
            tuning.logger.handlers,
            tuning.logger.level,
        ) == before
        if phase != "ray-arguments":
            assert owned and all(handler.stream is None for handler in owned)
    finally:
        for handler in owned:
            handler.close()
        tuning._use_ray, tuning._verbose, tuning._runner, tuning._running_trial, tuning._training_iteration = before[:5]
        tuning.logger.handlers = before[-2]
        tuning.logger.setLevel(before[-1])


def test_cyclic_searcher_wrappers_fail_before_evaluation():
    from unittest.mock import Mock

    from flaml import tune
    from flaml.tune.searcher.suggestion import ConcurrencyLimiter, OptunaSearch

    wrapper = ConcurrencyLimiter(OptunaSearch(None, metric="loss", mode="min"), max_concurrent=1)
    wrapper.searcher = wrapper
    objective = Mock()
    with pytest.raises(ValueError, match="Cyclic searcher"):
        tune.run(objective, search_alg=wrapper, metric="loss", mlflow_logging=False)
    objective.assert_not_called()


@pytest.mark.parametrize("reserved", [False, True])
def test_custom_searcher_incidental_member_does_not_replace_its_public_interface(reserved):
    from unittest.mock import Mock

    from flaml import tune
    from flaml.tune.searcher.suggestion import Searcher

    class CustomSearcher(Searcher):
        def __init__(self):
            super().__init__(metric="training_iteration" if reserved else "loss", mode="min")
            self.searcher = object()
            self.configured = False

        def set_search_properties(self, metric, mode, config):
            self.configured = True
            if reserved:
                return False
            self._metric, self._mode = metric, mode
            return True

        def suggest(self, trial_id):
            return {"x": 1}

        def on_trial_complete(self, *args, **kwargs):
            pass

    searcher = CustomSearcher()
    objective = Mock(return_value={"loss": 1.0})
    settings = dict(search_alg=searcher, metric="loss", mode="min", num_samples=1, mlflow_logging=False, verbose=0)
    if reserved:
        with pytest.raises(ValueError, match="training_iteration.*reserved"):
            tune.run(objective, **settings)
        objective.assert_not_called()
    else:
        assert tune.run(objective, **settings).best_result["loss"] == 1.0
    assert searcher.configured


@pytest.mark.parametrize("search_alg", [None, "CFO", "BlendSearch"])
def test_training_iteration_is_rejected_as_a_later_objective_of_any_searcher(search_alg):
    from unittest.mock import Mock

    from flaml import tune

    lexico_objectives = {
        "metrics": ["loss", "training_iteration"],
        "modes": ["min", "max"],
        "tolerances": {"loss": 0.0, "training_iteration": 0.0},
        "targets": {"loss": -float("inf"), "training_iteration": float("inf")},
    }
    objective = Mock(return_value={"loss": 1.0})
    with pytest.raises(ValueError, match="training_iteration.*reserved"):
        tune.run(
            objective,
            config={"x": tune.uniform(0, 1)},
            lexico_objectives=lexico_objectives,
            search_alg=search_alg,
            num_samples=1,
            mlflow_logging=False,
            verbose=0,
        )
    objective.assert_not_called()


@pytest.mark.parametrize("metric", [None, "loss", ["loss", "other"]])
def test_training_iteration_is_rejected_in_a_configured_searchers_metric_list(metric):
    from unittest.mock import Mock

    pytest.importorskip("optuna")
    from flaml import tune
    from flaml.tune.searcher.suggestion import OptunaSearch

    space = {"x": tune.uniform(0, 1)}
    # the searcher keeps its own metric list when tune.run passes another metric
    searcher = OptunaSearch(space, metric=["loss", "training_iteration"], mode=["min", "max"])
    mode = None if metric is None else ("min" if isinstance(metric, str) else ["min", "max"])
    objective = Mock(return_value={"loss": 1.0, "other": 1.0})
    with pytest.raises(ValueError, match="training_iteration.*reserved"):
        tune.run(
            objective,
            search_alg=searcher,
            metric=metric,
            mode=mode,
            num_samples=1,
            use_ray=False,
            mlflow_logging=False,
            verbose=0,
        )
    objective.assert_not_called()
