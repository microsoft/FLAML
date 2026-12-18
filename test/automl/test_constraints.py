from functools import partial
from urllib.error import URLError

import pytest
from sklearn.datasets import fetch_openml
from sklearn.externals._arff import ArffException
from sklearn.model_selection import train_test_split

from flaml import tune
from flaml.automl import AutoML, size
from flaml.automl.model import LGBMEstimator

dataset = "credit-g"


def test_metric_constraints():
    # impose metric constrains via "pred_time_limit"
    automl = AutoML()

    automl_settings = {
        "estimator_list": ["xgboost"],
        "task": "classification",
        "log_file_name": f"test/constraints_{dataset}.log",
        "n_jobs": 1,
        "log_type": "all",
        "retrain_full": "budget",
        "keep_search_state": True,
        "time_budget": 5,
        "pred_time_limit": 5.1e-05,
    }

    try:
        X, y = fetch_openml(name=dataset, return_X_y=True)
    except (ArffException, ValueError, URLError):
        from sklearn.datasets import make_classification

        X, y = make_classification(n_samples=1000, n_features=20, n_informative=10, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=42)
    automl.fit(X_train=X_train, y_train=y_train, **automl_settings)
    print(automl.estimator_list)
    print(automl.search_space)
    print(automl.points_to_evaluate)
    config = automl.best_config.copy()
    config["learner"] = automl.best_estimator
    automl.trainable(config)
    print("metric constraints used in automl", automl.metric_constraints)

    analysis = tune.run(
        automl.trainable,
        automl.search_space,
        metric="val_loss",
        mode="min",
        low_cost_partial_config=automl.low_cost_partial_config,
        points_to_evaluate=automl.points_to_evaluate,
        cat_hp_cost=automl.cat_hp_cost,
        resource_attr=automl.resource_attr,
        min_resource=automl.min_resource,
        max_resource=automl.max_resource,
        time_budget_s=automl._state.time_budget,
        config_constraints=[(partial(size, automl._state.learner_classes), "<=", automl._mem_thres)],
        metric_constraints=automl.metric_constraints,
        num_samples=5,
    )
    if analysis.trials:
        print(analysis.trials[-1])


def custom_metric(
    X_val,
    y_val,
    estimator,
    labels,
    X_train,
    y_train,
    weight_val,
    weight_train,
    *args,
):
    import time

    from sklearn.metrics import log_loss

    start = time.time()
    y_pred = estimator.predict_proba(X_val)
    pred_time = (time.time() - start) / len(X_val)
    val_loss = log_loss(y_val, y_pred, labels=labels, sample_weight=weight_val)
    y_pred = estimator.predict_proba(X_train)
    train_loss = log_loss(y_train, y_pred, labels=labels, sample_weight=weight_train)
    alpha = 0.5
    return val_loss * (1 + alpha) - alpha * train_loss, {
        "val_loss": val_loss,
        "val_train_loss_gap": val_loss - train_loss,
        "pred_time": pred_time,
    }


def test_metric_constraints_custom():
    automl = AutoML()
    # When you are providing a custom metric function, you can also specify constraints
    # on one or more of the metrics reported via the second object, i.e., a metrics_to_log dictionary,
    # returned by the custom metric function.
    # For example, in the following code, we add a constraint on the `pred_time` metrics and `val_train_loss_gap` metric
    # reported in `custom_metric` defined above, respectively.
    automl_settings = {
        "estimator_list": ["xgboost"],
        "task": "classification",
        "log_file_name": f"test/constraints_custom_{dataset}.log",
        "n_jobs": 1,
        "metric": custom_metric,
        "log_type": "all",
        "retrain_full": "budget",
        "keep_search_state": True,
        "time_budget": 1,
        "metric_constraints": [
            ("pred_time", "<=", 5.1e-05),
            ("val_train_loss_gap", "<=", 0.05),
        ],
    }

    try:
        X, y = fetch_openml(name=dataset, return_X_y=True)
    except (ArffException, ValueError, URLError):
        from sklearn.datasets import make_classification

        X, y = make_classification(n_samples=1000, n_features=20, n_informative=10, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=42)
    automl.fit(X_train=X_train, y_train=y_train, **automl_settings)
    print(automl.estimator_list)
    print(automl.search_space)
    print(automl.points_to_evaluate)
    print(f"Best minimization objective on validation data: {automl.best_loss:.4g}")
    print(
        "pred_time of the best config on validation data: {:.4g}".format(automl.metrics_for_best_config[1]["pred_time"])
    )
    print(
        "val_train_loss_gap of the best config on validation data: {:.4g}".format(
            automl.metrics_for_best_config[1]["val_train_loss_gap"]
        )
    )

    config = automl.best_config.copy()
    config["learner"] = automl.best_estimator
    automl.trainable(config)
    print("metric constraints in automl", automl.metric_constraints)

    analysis = tune.run(
        automl.trainable,
        automl.search_space,
        metric="val_loss",
        mode="min",
        low_cost_partial_config=automl.low_cost_partial_config,
        points_to_evaluate=automl.points_to_evaluate,
        cat_hp_cost=automl.cat_hp_cost,
        resource_attr=automl.resource_attr,
        min_resource=automl.min_resource,
        max_resource=automl.max_resource,
        time_budget_s=automl._state.time_budget,
        config_constraints=[(partial(size, automl._state.learner_classes), "<=", automl._mem_thres)],
        metric_constraints=automl.metric_constraints,
        num_samples=5,
    )
    if analysis.trials:
        print(analysis.trials[-1])


def test_config_constraints():
    from sklearn.datasets import make_classification

    from flaml.automl.model import LGBMEstimator
    from flaml.automl.training_log import training_log_reader

    MAX_N_ESTIMATORS = 16

    class ConstrainedLGBM(LGBMEstimator):
        """LGBM estimator that caps n_estimators via config_constraints."""

        @classmethod
        def config_constraints(cls):
            return [(lambda config: config["n_estimators"], "<=", MAX_N_ESTIMATORS)]

    automl = AutoML()
    automl.add_learner("constrained_lgbm", ConstrainedLGBM)

    log_file_name = f"test/config_constraints_{dataset}.log"
    automl_settings = {
        "estimator_list": ["constrained_lgbm"],
        "task": "classification",
        "log_file_name": log_file_name,
        "n_jobs": 1,
        "log_type": "all",
        "keep_search_state": True,
        "time_budget": 10,
    }

    X, y = make_classification(n_samples=1000, n_features=20, n_informative=10, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=42)
    automl.fit(X_train=X_train, y_train=y_train, **automl_settings)

    # The best config must honor the estimator's constraint.
    assert automl.best_config["n_estimators"] <= MAX_N_ESTIMATORS, automl.best_config

    # Deterministic guard: every config that was actually trained (and therefore
    # logged) must satisfy the constraint, i.e. no violating config was explored.
    n_records = 0
    with training_log_reader(log_file_name) as reader:
        for record in reader.records():
            n_records += 1
            assert (
                record.config["n_estimators"] <= MAX_N_ESTIMATORS
            ), f"a trained config violates the constraint: n_estimators={record.config['n_estimators']}"
    assert n_records > 0, "no configs were trained; the test did not exercise the search"


@pytest.mark.parametrize("hpo_method", ["cfo", "bs", "random", "optuna"])
@pytest.mark.parametrize("sign, threshold", [("<=", 4), ("<", 16), (">=", 16)])
def test_config_constraints_enforced(hpo_method, sign, threshold):
    """Every config that is trained honors the estimator's config constraints.

    ``<= 4`` only allows the smallest n_estimators, which random and optuna
    search would otherwise exceed; ``< 16`` checks that the bound is strict;
    ``>= 16`` excludes the low-cost initial n_estimators (4), so the search has
    to start from a feasible config instead.
    """
    import operator

    from sklearn.datasets import make_classification

    from flaml.automl.model import LGBMEstimator

    satisfied = {"<=": operator.le, "<": operator.lt, ">=": operator.ge}[sign]
    trained = []

    class ConstrainedLGBM(LGBMEstimator):
        @classmethod
        def config_constraints(cls):
            return [(lambda config: config["n_estimators"], sign, threshold)]

        def fit(self, X_train, y_train, budget=None, free_mem_ratio=0, **kwargs):
            trained.append(self.params["n_estimators"])
            return super().fit(X_train, y_train, budget=budget, free_mem_ratio=free_mem_ratio, **kwargs)

    automl = AutoML()
    automl.add_learner("constrained_lgbm", ConstrainedLGBM)
    X, y = make_classification(n_samples=600, n_features=10, random_state=0)
    automl.fit(
        X,
        y,
        task="classification",
        estimator_list=["constrained_lgbm"],
        hpo_method=hpo_method,
        max_iter=6,
        time_budget=-1,
        n_jobs=1,
        retrain_full=False,
        verbose=0,
    )
    assert trained, "no config was trained"
    assert all(satisfied(n, threshold) for n in trained), trained
    assert satisfied(automl.best_config["n_estimators"], threshold), automl.best_config


def test_config_constraints_starting_point():
    """A starting point that violates the config constraints is not trained."""
    from sklearn.datasets import make_classification

    from flaml.automl.model import LGBMEstimator

    trained = []

    class ConstrainedLGBM(LGBMEstimator):
        @classmethod
        def config_constraints(cls):
            return [(lambda config: config["n_estimators"], ">=", 16)]

        def fit(self, X_train, y_train, budget=None, free_mem_ratio=0, **kwargs):
            trained.append(self.params["n_estimators"])
            return super().fit(X_train, y_train, budget=budget, free_mem_ratio=free_mem_ratio, **kwargs)

    automl = AutoML()
    automl.add_learner("constrained_lgbm", ConstrainedLGBM)
    X, y = make_classification(n_samples=600, n_features=10, random_state=0)
    automl.fit(
        X,
        y,
        task="classification",
        estimator_list=["constrained_lgbm"],
        starting_points={"constrained_lgbm": [{"n_estimators": 8}, {"n_estimators": 32}]},
        max_iter=4,
        time_budget=-1,
        n_jobs=1,
        retrain_full=False,
        verbose=0,
    )
    assert trained and all(n >= 16 for n in trained), trained
    assert 32 in trained, trained


class _MinEstimatorsLGBM(LGBMEstimator):
    """Module-level (so picklable) learner whose constraint is a lambda."""

    @classmethod
    def config_constraints(cls):
        return [(lambda config: config["n_estimators"], ">=", 16)]


def _search_state(learner_class, max_iter=10, starting_point=None, custom_hp=None, seed=0):
    import numpy as np

    from flaml.automl.state import SearchState
    from flaml.automl.task.factory import task_factory

    return SearchState(
        learner_class,
        np.zeros((100, 3)),
        task_factory("classification"),
        starting_point=starting_point,
        custom_hp=custom_hp,
        max_iter=max_iter,
        budget=10,
        seed=seed,
    )


def _recording_lgbm(constraints, trained, search_space=None):
    """An LGBM learner with ``constraints`` that records the params of every fit."""

    class RecordingLGBM(LGBMEstimator):
        @classmethod
        def config_constraints(cls):
            return constraints

        @classmethod
        def search_space(cls, data_size, task, **params):
            if search_space is not None:
                return search_space
            return super().search_space(data_size=data_size, task=task, **params)

        def fit(self, X_train, y_train, budget=None, free_mem_ratio=0, **kwargs):
            trained.append(dict(self.params))
            return super().fit(X_train, y_train, budget=budget, free_mem_ratio=free_mem_ratio, **kwargs)

    return RecordingLGBM


def _fit(learner_class, **settings):
    from sklearn.datasets import make_classification

    automl = AutoML()
    automl.add_learner("constrained_lgbm", learner_class)
    X, y = make_classification(n_samples=600, n_features=10, random_state=0)
    settings = {
        "task": "classification",
        "estimator_list": ["constrained_lgbm"],
        "time_budget": -1,
        "n_jobs": 1,
        "verbose": 0,
        **settings,
    }
    automl.fit(X, y, **settings)
    return automl


def test_config_constraints_one_shot_trains_feasible_init():
    """With max_iter=1 the initial config is trained directly, so it must be feasible."""
    from flaml import tune

    trained = []
    space = {"n_estimators": {"domain": tune.randint(4, 65), "init_value": 32, "low_cost_init_value": 4}}
    learner = _recording_lgbm([(lambda config: config["n_estimators"], "<=", 16)], trained, space)
    automl = _fit(learner, max_iter=1)
    assert trained and all(params["n_estimators"] <= 16 for params in trained), trained
    assert automl.model.estimator.n_estimators <= 16


def test_config_constraints_domain_without_init_value():
    """An hp without init_value or low_cost_init_value is completed before it is checked."""
    from flaml import tune

    trained = []
    space = {"n_estimators": {"domain": tune.randint(4, 9)}}
    learner = _recording_lgbm([(lambda config: config["n_estimators"], "<=", 8)], trained, space)
    _fit(learner, max_iter=4, retrain_full=False)
    assert trained and all(params["n_estimators"] <= 8 for params in trained), trained


def test_config_constraints_only_infeasible_starting_points():
    """When every user starting point is infeasible, the search starts from a feasible config."""
    trained = []
    learner = _recording_lgbm([(lambda config: config["n_estimators"], ">=", 16)], trained)
    _fit(learner, max_iter=3, retrain_full=False, starting_points={"constrained_lgbm": [{"n_estimators": 8}]})
    assert trained and all(params["n_estimators"] >= 16 for params in trained), trained


def test_config_constraints_partial_starting_point_is_kept():
    """A partial user starting point is completed with feasible values, not dropped."""
    trained = []
    learner = _recording_lgbm([(lambda config: config["n_estimators"], ">=", 16)], trained)
    _fit(learner, max_iter=2, retrain_full=False, starting_points={"constrained_lgbm": [{"num_leaves": 10}]})
    assert trained and all(params["n_estimators"] >= 16 for params in trained), trained
    assert trained[0]["num_leaves"] == 10, trained


def test_config_constraints_categorical_domain():
    """An infeasible default of an unordered categorical hp is repaired."""
    from flaml import tune

    state = _search_state(
        _MinEstimatorsLGBM, custom_hp={"n_estimators": {"domain": tune.choice([4, 8, 32]), "init_value": 4}}
    )
    assert [config["n_estimators"] for config in state.init_config] == [32]


def test_config_constraints_nested_domain():
    """Nested (hierarchical) domains are sampled completely before they are checked."""
    from flaml import tune

    class Nested(LGBMEstimator):
        @classmethod
        def search_space(cls, data_size, task, **params):
            return {"sub": {"domain": tune.choice([{"n": tune.randint(1, 10)}])}}

        @classmethod
        def config_constraints(cls):
            return [(lambda config: config["sub"]["n"], ">=", 5)]

    state = _search_state(Nested)
    assert len(state.init_config) == 1 and state.init_config[0]["sub"]["n"] >= 5, state.init_config


def test_config_constraints_budget_trimmed_config_is_not_selected():
    """A fit that keeps fewer iterations than the constraint allows is not selected."""
    trained = []

    class TrimmingLGBM(_recording_lgbm([(lambda config: config["n_estimators"], ">=", 16)], trained)):
        def fit(self, X_train, y_train, budget=None, free_mem_ratio=0, **kwargs):
            result = super().fit(X_train, y_train, budget=budget, free_mem_ratio=free_mem_ratio, **kwargs)
            if self.params["n_estimators"] > 20:
                # as if a time budget stopped the boosting early
                self.params["n_estimators"] = 8
            return result

    automl = _fit(TrimmingLGBM, max_iter=6, retrain_full=False)
    assert automl.best_config is None or automl.best_config["n_estimators"] >= 16, automl.best_config


@pytest.mark.parametrize("hpo_method", ["optuna", "random"])
def test_config_constraints_rejected_configs_not_logged(hpo_method, tmp_path):
    """Configs skipped because of the constraints are not written to the training log."""
    from flaml.automl.training_log import training_log_reader

    trained = []
    learner = _recording_lgbm([(lambda config: config["n_estimators"], "<=", 4)], trained)
    log_file_name = str(tmp_path / "constraints.log")
    _fit(learner, hpo_method=hpo_method, max_iter=6, retrain_full=False, log_type="all", log_file_name=log_file_name)
    with training_log_reader(log_file_name) as reader:
        records = [record for record in reader.records() if record.record_id >= 0]
    assert records and all(record.config["n_estimators"] <= 4 for record in records), [
        record.config for record in records
    ]


def test_estimator_constraint_sanitizes_config():
    """Constraint functions only receive hyperparameters, in both search paths."""
    from flaml.automl.state import EstimatorConstraint

    seen = []

    class Strict(LGBMEstimator):
        @classmethod
        def config_constraints(cls):
            return [(lambda config: seen.append(dict(config)) or sum(config.values()), "<=", 10)]

    joint = EstimatorConstraint(Strict, 0, "<=", "strict")
    assert joint({"ml": {"learner": "strict", "_choice_": 1, "n_estimators": 3, "FLAML_sample_size": 100}}) == 3
    assert joint({"ml": {"learner": "other", "n_estimators": 30}}) == float("-inf")
    sequential = EstimatorConstraint(Strict, 0, "<=")
    assert sequential({"n_estimators": 4, "FLAML_sample_size": 100}) == 4
    assert seen == [{"n_estimators": 3}, {"n_estimators": 4}]


def test_config_constraints_picklable():
    """Searchers hold picklable constraints even when the estimator returns a lambda."""
    import pickle

    from flaml.automl.automl import _joint_config_constraints

    constraints = pickle.loads(pickle.dumps(_joint_config_constraints({"min_lgbm": _MinEstimatorsLGBM})))
    assert constraints[0][0]({"ml": {"learner": "min_lgbm", "n_estimators": 20}}) == 20

    automl = AutoML()
    automl.add_learner("constrained_lgbm", _MinEstimatorsLGBM)
    from sklearn.datasets import make_classification

    X, y = make_classification(n_samples=300, n_features=5, random_state=0)
    automl.fit(
        X,
        y,
        task="classification",
        estimator_list=["constrained_lgbm"],
        max_iter=3,
        time_budget=-1,
        n_jobs=1,
        verbose=0,
        keep_search_state=True,
    )
    pickle.loads(pickle.dumps(automl))


def test_rejected_trial_result():
    """A rejected trial reports no metric_for_logging (MLflow expects None or a dict)."""
    import time
    from types import SimpleNamespace

    from flaml.automl.state import AutoMLState

    state = SimpleNamespace(learner_classes={"min_lgbm": _MinEstimatorsLGBM}, _start_time_flag=time.time())
    result = AutoMLState._compute_with_config_base({"n_estimators": 4}, state, "min_lgbm", is_report=False)
    assert result["config_rejected"] and result["metric_for_logging"] is None


def test_config_constraints_one_shot_without_feasible_config():
    """With max_iter=1 and no feasible config, fit stops before training anything."""
    from flaml import tune

    trained = []
    space = {"n_estimators": {"domain": tune.randint(4, 9)}}
    learner = _recording_lgbm([(lambda config: config["n_estimators"], "<=", 3)], trained, space)
    with pytest.raises(ValueError, match="<= 3"):
        _fit(learner, max_iter=1)
    assert trained == []


def test_train_with_config_rejects_empty_config():
    """An empty config trains the estimator's defaults, which can't be checked against the constraints."""
    from types import SimpleNamespace

    from flaml.automl.state import AutoMLState

    state = SimpleNamespace(learner_classes={"min_lgbm": _MinEstimatorsLGBM}, data_size_full=100)
    with pytest.raises(ValueError, match="config constraints"):
        AutoMLState._train_with_config(state, "min_lgbm", {})


def test_config_constraints_early_stopped_model_is_rejected():
    """An estimator whose fitted model kept fewer iterations than configured is checked on the kept count."""
    trained = []

    class EarlyStoppedLGBM(_recording_lgbm([(lambda config: config["n_estimators"], ">=", 16)], trained)):
        def fit(self, X_train, y_train, budget=None, free_mem_ratio=0, **kwargs):
            result = super().fit(X_train, y_train, budget=budget, free_mem_ratio=free_mem_ratio, **kwargs)
            # as LGBMEstimator does after early stopping: only the model is updated
            self._model.set_params(n_estimators=8)
            return result

    with pytest.raises(ValueError, match="fewer iterations"):
        _fit(EarlyStoppedLGBM, max_iter=1)
    automl = _fit(EarlyStoppedLGBM, max_iter=4, retrain_full=False)
    assert automl.best_config is None, automl.best_config


def test_config_constraints_without_low_cost_values():
    """CFO restarts of a constrained learner propose complete configs, not empty ones."""
    from flaml import tune

    trained = []
    space = {
        "n_estimators": {"domain": tune.randint(8, 11), "init_value": 8},
        "num_leaves": {"domain": tune.randint(4, 7), "init_value": 4},
    }
    learner = _recording_lgbm([(lambda config: config["n_estimators"], ">=", 8)], trained, space)
    _fit(learner, max_iter=40, retrain_full=False)
    assert trained and all(params["n_estimators"] >= 8 for params in trained), trained


def test_config_constraints_constant_hp_with_optuna():
    """Optuna leaves constant hps out of its configs; the constraints still see them."""
    from flaml import tune

    trained = []
    space = {
        "n_estimators": {"domain": 8},
        "num_leaves": {"domain": tune.randint(4, 33), "init_value": 4},
    }
    learner = _recording_lgbm([(lambda config: config["n_estimators"], "<=", 8)], trained, space)
    _fit(learner, hpo_method="optuna", max_iter=4, retrain_full=False)
    assert len(trained) > 1, trained


def test_materialize_resolves_domains_in_lists():
    import numpy as np

    from flaml import tune
    from flaml.automl.state import _materialize

    value = _materialize({"layers": [tune.randint(1, 10), 3]}, np.random.RandomState(0))
    assert isinstance(value["layers"][0], int) and value["layers"][1] == 3


def test_config_constraints_hierarchical_init_value():
    """A hierarchical init value and per-choice low-cost values are resolved before they are checked."""
    from flaml import tune

    class Hierarchical(LGBMEstimator):
        @classmethod
        def search_space(cls, data_size, task, **params):
            return {
                "sub": {
                    "domain": tune.choice([{"n": tune.randint(1, 10)}]),
                    "init_value": {"n": tune.randint(1, 10)},
                    "low_cost_init_value": [{"n": 1}],
                }
            }

        @classmethod
        def config_constraints(cls):
            return [(lambda config: config["sub"]["n"], ">=", 5)]

    state = _search_state(Hierarchical)
    assert len(state.init_config) == 1 and state.init_config[0]["sub"]["n"] >= 5, state.init_config


def test_config_constraints_partial_starting_point_uses_repaired_default():
    """The hps a partial starting point leaves out come from the repaired default, not the raw init values."""
    from flaml import tune

    class TwoHps(LGBMEstimator):
        @classmethod
        def search_space(cls, data_size, task, **params):
            return {
                "x": {"domain": tune.randint(0, 1000), "init_value": 0},
                "y": {"domain": tune.randint(0, 10), "init_value": 0},
            }

        @classmethod
        def config_constraints(cls):
            return [(lambda config: config["x"], ">=", 500)]

    (default,) = _search_state(TwoHps).init_config
    assert default["x"] >= 500
    state = _search_state(TwoHps, starting_point={"y": 7})
    assert state.init_config == [{"x": default["x"], "y": 7}], (state.init_config, default)


if __name__ == "__main__":
    test_metric_constraints()
    test_metric_constraints_custom()
    test_config_constraints()
