import pytest
from sklearn.datasets import make_classification

from flaml import AutoML, tune


@pytest.mark.parametrize("max_iter", [0, 1])
@pytest.mark.parametrize("estimator", ["rf", "extra_tree"])
def test_no_search_with_time_budget(estimator, max_iter):
    X, y = make_classification(n_samples=200, n_features=6, random_state=0)
    automl = AutoML()
    # max_iter < 2 skips the search and retrains the initial config on a fresh estimator
    # (with the time budget still set) without any earlier trial of this estimator.
    automl.fit(X, y, task="classification", time_budget=5, max_iter=max_iter, estimator_list=[estimator], verbose=0)
    assert automl.best_estimator == estimator
    assert automl.predict(X).shape == (200,)
    assert automl.model.estimator.n_estimators == automl.best_config["n_estimators"]


def test_zero_shot_data_starting_points_with_time_budget():
    X, y = make_classification(n_samples=200, n_features=6, random_state=0)
    automl = AutoML()
    automl.fit(
        X,
        y,
        task="classification",
        time_budget=60,
        max_iter=0,
        starting_points="data",
        estimator_list=["rf", "extra_tree"],
        verbose=0,
    )
    assert automl.predict(X).shape == (200,)


@pytest.mark.parametrize("estimator", ["rf", "extra_tree"])
def test_fresh_retrain_respects_finite_budget(estimator):
    from flaml.automl.model import ExtraTreesEstimator, RandomForestEstimator

    X, y = make_classification(n_samples=200, n_features=6, random_state=0)
    cls = RandomForestEstimator if estimator == "rf" else ExtraTreesEstimator
    capped = cls(task="classification", n_estimators=1000)
    capped.fit(X, y, budget=1e-6, is_retrain=True)
    assert capped.params["n_estimators"] < 1000
    # no budget: retraining keeps the full configured size
    full = cls(task="classification", n_estimators=50)
    full.fit(X, y, is_retrain=True)
    assert full.params["n_estimators"] == 50


@pytest.mark.parametrize("estimator", ["rf", "extra_tree"])
def test_no_search_best_config_reports_fitted_size(estimator):
    X, y = make_classification(n_samples=200, n_features=6, random_state=0)
    automl = AutoML()
    starting_points = {estimator: {"n_estimators": 100}}
    automl.fit(
        X,
        y,
        task="classification",
        time_budget=1e-6,
        max_iter=0,
        starting_points=starting_points,
        estimator_list=[estimator],
        verbose=0,
    )
    fitted = automl.model.estimator.n_estimators
    assert fitted < 100
    assert fitted == len(automl.model.estimator.estimators_)
    assert automl.best_config["n_estimators"] == fitted
    assert automl.best_config_per_estimator[estimator]["n_estimators"] == fitted
    # the caller's starting point is left untouched
    assert starting_points[estimator]["n_estimators"] == 100


def test_no_search_best_config_unchanged_without_cap():
    X, y = make_classification(n_samples=200, n_features=6, random_state=0)
    automl = AutoML()
    automl.fit(
        X,
        y,
        task="classification",
        time_budget=60,
        max_iter=0,
        starting_points={"rf": {"n_estimators": 20}},
        estimator_list=["rf"],
        verbose=0,
    )
    assert automl.model.estimator.n_estimators == 20
    assert automl.best_config["n_estimators"] == 20


@pytest.mark.parametrize("estimator", ["rf", "extra_tree"])
@pytest.mark.parametrize(
    "starting_points",
    [
        {"n_estimators": 100},
        [{"n_estimators": 100, "max_features": 0.5}],
        [{"max_features": 0.5}],
        [{}],
    ],
    ids=["dict", "list_full", "list_partial", "list_empty"],
)
def test_no_search_capped_size_is_reported_everywhere(estimator, starting_points):
    import copy

    snapshot = copy.deepcopy(starting_points)
    X, y = make_classification(n_samples=200, n_features=6, random_state=0)
    automl = AutoML()
    automl.fit(
        X,
        y,
        task="classification",
        time_budget=1e-6,
        max_iter=0,
        starting_points={estimator: starting_points},
        estimator_list=[estimator],
        verbose=0,
    )
    fitted = automl.model.estimator.n_estimators
    assert fitted < 100
    assert fitted == len(automl.model.estimator.estimators_)
    assert automl.best_config["n_estimators"] == fitted
    assert automl.best_config_per_estimator[estimator]["n_estimators"] == fitted
    history = automl.config_history
    assert list(history) == [automl.best_iteration]
    assert history[automl.best_iteration][0] == estimator
    assert history[automl.best_iteration][1] == automl.best_config
    if isinstance(starting_points, list) and "max_features" in starting_points[0]:
        # the other keys of a partial configuration are kept
        assert automl.best_config["max_features"] == 0.5
    # the caller's starting points are left untouched
    assert starting_points == snapshot


def test_fresh_retrain_does_not_probe_past_budget(monkeypatch):
    import time

    from flaml.automl.model import RandomForestEstimator

    X, y = make_classification(n_samples=200, n_features=6, random_state=0)
    est = RandomForestEstimator(task="classification", n_estimators=40)
    requested = []

    def fake_fit(self, X_train, y_train, **kwargs):
        requested.append(self.params["n_estimators"])
        return 0.9 if self.params["n_estimators"] == 1 else 0.01

    clock = {"now": 1000.0}
    monkeypatch.setattr(time, "time", lambda: clock["now"])

    def advancing_fit(self, X_train, y_train, **kwargs):
        d = fake_fit(self, X_train, y_train, **kwargs)
        clock["now"] += d
        return d

    monkeypatch.setattr(RandomForestEstimator, "_fit", advancing_fit)
    est.fit(X, y, budget=1.0, is_retrain=True)
    # after a one-tree probe used 0.9s of 1s, no four-tree probe is requested
    assert 4 not in requested
    assert est.params["n_estimators"] < 40


def _patched_psutil(monkeypatch, avail):
    """replace the optional psutil import of the model module by a synthetic memory reader"""
    from types import SimpleNamespace

    from flaml.automl import model as model_module

    fake = SimpleNamespace(virtual_memory=lambda: SimpleNamespace(available=avail["v"], total=10000))
    monkeypatch.setattr(model_module, "psutil", fake)


def test_fresh_retrain_memory_cap_is_applied_to_final_fit(monkeypatch):
    from flaml.automl.model import RandomForestEstimator

    X, y = make_classification(n_samples=200, n_features=6, random_state=0)
    est = RandomForestEstimator(task="classification", n_estimators=40)
    avail = {"v": 250}
    _patched_psutil(monkeypatch, avail)
    fits = []

    def fake_fit(self, X_train, y_train, **kwargs):
        n = self.params["n_estimators"]
        fits.append(n)
        avail["v"] -= 100 * n  # every tree retains 100 units
        return 0.0001

    monkeypatch.setattr(RandomForestEstimator, "_fit", fake_fit)
    est.fit(X, y, budget=60, is_retrain=True)
    # 250 units available at 100 per tree: the model kept may not exceed the 2-tree cap
    assert est.params["n_estimators"] <= 2
    assert fits[-1] == est.params["n_estimators"]


def test_fresh_retrain_releases_the_probe_before_the_final_fit(monkeypatch):
    from types import SimpleNamespace

    from flaml.automl.model import RandomForestEstimator

    X, y = make_classification(n_samples=200, n_features=6, random_state=0)
    est = RandomForestEstimator(task="classification", n_estimators=40)
    start = 250
    avail = {"v": start}
    _patched_psutil(monkeypatch, avail)
    peaks = []

    def fake_fit(self, X_train, y_train, **kwargs):
        n = self.params["n_estimators"]
        retained = self._model.units if getattr(self, "_model", None) is not None else 0
        # the new forest is built while whatever the estimator still holds stays in memory
        peaks.append(retained + 100 * n)
        self._model = SimpleNamespace(units=100 * n)
        avail["v"] = start - 100 * n
        return 0.0001

    monkeypatch.setattr(RandomForestEstimator, "_fit", fake_fit)
    est.fit(X, y, budget=60, is_retrain=True)
    assert len(peaks) == 2  # one-tree probe, then the final fit
    assert est.params["n_estimators"] > 1
    # the probe's memory is not held on top of the final forest: peak stays within what was available
    assert max(peaks) <= start


def test_no_search_uncapped_partial_config_does_not_gain_a_size_key():
    from sklearn.ensemble import ExtraTreesClassifier

    from flaml.automl.model import SKLearnEstimator

    class DefaultSizeDiffersEstimator(SKLearnEstimator):
        # stops by itself (no HAS_CALLBACK attribute), like CatBoost, whose config2params default size (8192)
        # differs from DEFAULT_ITER (1000): nothing is capped, so no size key may appear
        ITER_HP = "n_estimators"
        DEFAULT_ITER = 1000

        @classmethod
        def search_space(cls, data_size, **params):
            return {"n_estimators": {"domain": tune.lograndint(lower=4, upper=64), "init_value": 8}}

        def config2params(self, config: dict) -> dict:
            params = super().config2params(config)
            params["n_estimators"] = params.get("n_estimators", 8)
            return params

        def __init__(self, task="binary", **config):
            super().__init__(task, **config)
            self.estimator_class = ExtraTreesClassifier

    X, y = make_classification(n_samples=200, n_features=6, random_state=0)
    automl = AutoML()
    automl.add_learner("stub", DefaultSizeDiffersEstimator)
    automl.fit(
        X,
        y,
        task="classification",
        time_budget=60,
        max_iter=0,
        starting_points={"stub": [{}]},
        estimator_list=["stub"],
        verbose=0,
    )
    assert automl.model.estimator.n_estimators == 8
    assert automl.best_config == {}
    assert not automl.best_config_per_estimator["stub"]
    assert automl.config_history[automl.best_iteration][1] == {}


@pytest.mark.parametrize("regression", [False, True])
def test_no_search_histgb_keeps_the_search_space_key(regression):
    """histgb converts n_estimators to max_iter: an uncapped fit reports the config as it was given and the
    returned configuration can be reused as a starting point"""
    if regression:
        from sklearn.datasets import make_regression

        X, y = make_regression(n_samples=200, n_features=6, random_state=0)
        task = "regression"
    else:
        X, y = make_classification(n_samples=200, n_features=6, random_state=0)
        task = "classification"
    automl = AutoML()
    automl.fit(
        X,
        y,
        task=task,
        time_budget=-1,
        max_iter=0,
        starting_points={"histgb": [{"n_estimators": 8}]},
        estimator_list=["histgb"],
        verbose=0,
    )
    assert automl.model.estimator.max_iter == 8
    assert automl.best_config == {"n_estimators": 8}
    assert automl.best_config_per_estimator["histgb"] == {"n_estimators": 8}
    assert automl.config_history[automl.best_iteration][1] == {"n_estimators": 8}
    # the returned configuration is a valid starting point and a later n_estimators is not masked
    again = AutoML()
    again.fit(
        X,
        y,
        task=task,
        time_budget=-1,
        max_iter=0,
        starting_points={"histgb": [{**automl.best_config, "n_estimators": 16}]},
        estimator_list=["histgb"],
        verbose=0,
    )
    assert again.model.estimator.max_iter == 16
    assert again.best_config == {"n_estimators": 16}
    searched = AutoML()
    searched.fit(
        X,
        y,
        task=task,
        time_budget=-1,
        max_iter=3,
        starting_points={"histgb": [automl.best_config]},
        estimator_list=["histgb"],
        verbose=0,
    )
    assert searched.best_estimator == "histgb"
    # the supplied n_estimators=8 starting point was the configuration that was evaluated and kept
    assert searched.best_config["n_estimators"] == 8
    assert searched.config_history[searched.best_iteration][1]["n_estimators"] == 8
    assert searched.model.estimator.max_iter == 8


def test_no_search_report_does_not_call_the_converter_again():
    """a learner whose config2params needs the constructor-provided n_jobs is converted once, as without the report"""
    from flaml.automl.model import RandomForestEstimator

    calls = []

    class StrictConverterRF(RandomForestEstimator):
        def config2params(self, config: dict) -> dict:
            params = config.copy()
            calls.append(params["n_jobs"])
            params.pop("FLAML_sample_size", None)
            return params

    X, y = make_classification(n_samples=200, n_features=6, random_state=0)
    automl = AutoML()
    automl.add_learner("strict_rf", StrictConverterRF)
    automl.fit(
        X,
        y,
        task="classification",
        time_budget=60,
        max_iter=0,
        starting_points={"strict_rf": [{"n_estimators": 4}]},
        estimator_list=["strict_rf"],
        verbose=0,
    )
    assert len(automl.model.estimator.estimators_) == 4
    assert automl.best_config == {"n_estimators": 4}
    assert len(calls) == 1


def test_no_search_converted_size_is_not_taken_for_a_cap():
    """a learner whose config2params doubles n_estimators fits 8 trees for a requested 4 without any cap:
    best_config keeps the requested 4, so refitting from it gives the same forest"""
    from flaml.automl.model import RandomForestEstimator

    class DoublingRF(RandomForestEstimator):
        def config2params(self, config: dict) -> dict:
            params = super().config2params(config)
            params["n_estimators"] = 2 * params["n_estimators"]
            return params

    X, y = make_classification(n_samples=200, n_features=6, random_state=0)
    automl = AutoML()
    automl.add_learner("doubling_rf", DoublingRF)
    # no time budget: nothing can be capped, so the gap between 4 and 8 is the conversion alone
    settings = {"task": "classification", "time_budget": -1, "max_iter": 0, "estimator_list": ["doubling_rf"]}
    automl.fit(X, y, starting_points={"doubling_rf": [{"n_estimators": 4}]}, verbose=0, **settings)
    assert len(automl.model.estimator.estimators_) == 8
    assert automl.best_config == {"n_estimators": 4}
    assert automl.best_config_per_estimator["doubling_rf"] == {"n_estimators": 4}
    assert automl.config_history[automl.best_iteration][1] == {"n_estimators": 4}
    refit = AutoML()
    refit.add_learner("doubling_rf", DoublingRF)
    refit.fit(X, y, starting_points={"doubling_rf": [automl.best_config]}, verbose=0, **settings)
    assert len(refit.model.estimator.estimators_) == 8


def test_no_search_converted_size_under_a_cap_keeps_the_requested_size():
    """the same doubling learner with an explicit size and a budget that caps the retrain: the fitted size is a
    conversion of the requested 4 (replaying would fit 2 trees), so best_config keeps the requested 4"""
    from flaml.automl.model import RandomForestEstimator

    class DoublingRF(RandomForestEstimator):
        def config2params(self, config: dict) -> dict:
            params = super().config2params(config)
            params["n_estimators"] = 2 * params["n_estimators"]
            return params

    X, y = make_classification(n_samples=200, n_features=6, random_state=0)
    automl = AutoML()
    automl.add_learner("doubling_rf", DoublingRF)
    automl.fit(
        X,
        y,
        task="classification",
        time_budget=1e-6,
        max_iter=0,
        starting_points={"doubling_rf": [{"n_estimators": 4}]},
        estimator_list=["doubling_rf"],
        verbose=0,
    )
    assert automl.best_config == {"n_estimators": 4}
    assert automl.config_history[automl.best_iteration][1] == {"n_estimators": 4}


@pytest.mark.parametrize("starting_point", [{}, {"n_estimators": 8}], ids=["omitted", "supplied"])
def test_no_search_callback_learner_default_size_stays_omitted(starting_point):
    """a learner that records a smaller completed size than requested keeps its configuration as given: an
    omitted size stays omitted and a supplied one is not replaced (only the capped tree learners report a size)"""
    from sklearn.ensemble import ExtraTreesClassifier

    from flaml.automl.model import SKLearnEstimator

    class CompletesEarlyEstimator(SKLearnEstimator):
        ITER_HP = "n_estimators"
        DEFAULT_ITER = 8

        @classmethod
        def search_space(cls, data_size, **params):
            return {"n_estimators": {"domain": tune.lograndint(lower=4, upper=64), "init_value": 8}}

        def config2params(self, config: dict) -> dict:
            params = super().config2params(config)
            params["n_estimators"] = params.get("n_estimators", 8)
            return params

        def __init__(self, task="binary", **config):
            super().__init__(task, **config)
            self.estimator_class = ExtraTreesClassifier

        def fit(self, X_train, y_train, budget=None, free_mem_ratio=0, **kwargs):
            train_time = super().fit(X_train, y_train, budget=budget, free_mem_ratio=free_mem_ratio, **kwargs)
            self.params["n_estimators"] = 3  # completed size, as an early-stopping learner records it
            return train_time

    X, y = make_classification(n_samples=200, n_features=6, random_state=0)
    automl = AutoML()
    automl.add_learner("early", CompletesEarlyEstimator)
    automl.fit(
        X,
        y,
        task="classification",
        time_budget=60,
        max_iter=0,
        starting_points={"early": [starting_point]},
        estimator_list=["early"],
        verbose=0,
    )
    assert automl.best_config == starting_point
    assert (automl.best_config_per_estimator["early"] or {}) == starting_point
    assert automl.config_history[automl.best_iteration][1] == starting_point


def test_no_search_capped_size_with_disabled_size_domain_is_reported():
    """a size that is not searched (domain None) but was supplied is replaced by the fitted size, in every place"""
    X, y = make_classification(n_samples=200, n_features=6, random_state=0)
    automl = AutoML()
    automl.fit(
        X,
        y,
        task="classification",
        time_budget=1e-6,
        max_iter=0,
        starting_points={"rf": [{"n_estimators": 100}]},
        custom_hp={"rf": {"n_estimators": {"domain": None}}},
        estimator_list=["rf"],
        verbose=0,
    )
    fitted = automl.model.estimator.n_estimators
    assert fitted < 100
    assert automl.best_config["n_estimators"] == fitted
    assert automl.best_config_per_estimator["rf"]["n_estimators"] == fitted
    assert automl.config_history[automl.best_iteration][1]["n_estimators"] == fitted
    # the configuration the search state hands to logging describes the fitted model too
    assert automl._search_states["rf"].config["n_estimators"] == fitted


def test_no_search_capped_omitted_size_with_disabled_size_domain_is_reported():
    X, y = make_classification(n_samples=200, n_features=6, random_state=0)
    automl = AutoML()
    automl.fit(
        X,
        y,
        task="classification",
        time_budget=1e-6,
        max_iter=0,
        starting_points={"rf": [{}]},
        custom_hp={"rf": {"n_estimators": {"domain": None}}},
        estimator_list=["rf"],
        verbose=0,
    )
    fitted = automl.model.estimator.n_estimators
    assert fitted < 100
    assert automl.best_config["n_estimators"] == fitted
    assert automl.best_config_per_estimator["rf"]["n_estimators"] == fitted
    assert automl.config_history[automl.best_iteration][1]["n_estimators"] == fitted


def _literal_default_rf():
    from flaml.automl.model import RandomForestEstimator

    class LiteralDefaultRF(RandomForestEstimator):
        # the learner's own default size is a literal tree count, different from DEFAULT_ITER
        def config2params(self, config: dict) -> dict:
            params = super().config2params(config)
            params.setdefault("n_estimators", 8)
            return params

    return LiteralDefaultRF


def test_no_search_capped_explicit_size_is_reported_only_when_the_converter_replays_it():
    """a learner whose config2params floors the size at 4: a request for 100 trees capped to 1 fits 1 tree, but
    a configuration saying 1 would be refitted with 4, so best_config keeps the requested 100"""
    from flaml.automl.model import RandomForestEstimator

    class FlooredRF(RandomForestEstimator):
        def config2params(self, config: dict) -> dict:
            params = super().config2params(config)
            params["n_estimators"] = max(4, params["n_estimators"])
            return params

    X, y = make_classification(n_samples=200, n_features=6, random_state=0)
    automl = AutoML()
    automl.add_learner("floored_rf", FlooredRF)
    automl.fit(
        X,
        y,
        task="classification",
        time_budget=1e-6,
        max_iter=0,
        starting_points={"floored_rf": [{"n_estimators": 100}]},
        estimator_list=["floored_rf"],
        verbose=0,
    )
    assert len(automl.model.estimator.estimators_) < 4
    assert automl.best_config == {"n_estimators": 100}
    assert automl.best_config_per_estimator["floored_rf"] == {"n_estimators": 100}
    assert automl.config_history[automl.best_iteration][1] == {"n_estimators": 100}


def test_no_search_capped_explicit_size_with_an_indeterminate_replay_keeps_the_fit():
    """a converter that accepts 100 trees but returns pd.NA for the capped size of 1 cannot replay it:
    the fit still completes and best_config keeps the requested 100"""
    import pandas as pd

    from flaml.automl.model import RandomForestEstimator

    class NARF(RandomForestEstimator):
        def config2params(self, config: dict) -> dict:
            params = super().config2params(config)
            if params["n_estimators"] != 100:
                params["n_estimators"] = pd.NA
            return params

    X, y = make_classification(n_samples=200, n_features=6, random_state=0)
    automl = AutoML()
    automl.add_learner("na_rf", NARF)
    automl.fit(
        X,
        y,
        task="classification",
        time_budget=1e-6,
        max_iter=0,
        starting_points={"na_rf": [{"n_estimators": 100}]},
        estimator_list=["na_rf"],
        verbose=0,
    )
    assert len(automl.model.estimator.estimators_) < 100
    assert automl.best_config == {"n_estimators": 100}


def test_no_search_capped_literal_default_size_is_reported_and_replays():
    """a learner that fills in its own literal size when none is configured: a cap below that size is recorded
    and refitting from the recorded configuration gives the same forest"""
    cls = _literal_default_rf()
    X, y = make_classification(n_samples=200, n_features=6, random_state=0)
    kwargs = {
        "task": "classification",
        "max_iter": 0,
        "estimator_list": ["literal_rf"],
        "custom_hp": {"literal_rf": {"n_estimators": {"domain": None}}},
        "verbose": 0,
    }
    automl = AutoML()
    automl.add_learner("literal_rf", cls)
    automl.fit(X, y, starting_points={"literal_rf": [{}]}, time_budget=1e-6, **kwargs)
    fitted = len(automl.model.estimator.estimators_)
    assert fitted < 8
    assert automl.best_config == {"n_estimators": fitted}
    assert automl.best_config_per_estimator["literal_rf"] == {"n_estimators": fitted}
    assert automl.config_history[automl.best_iteration][1] == {"n_estimators": fitted}
    refit = AutoML()
    refit.add_learner("literal_rf", cls)
    refit.fit(X, y, starting_points={"literal_rf": [automl.best_config]}, time_budget=-1, **kwargs)
    assert len(refit.model.estimator.estimators_) == fitted


def test_no_search_uncapped_literal_default_size_stays_omitted():
    cls = _literal_default_rf()
    X, y = make_classification(n_samples=200, n_features=6, random_state=0)
    automl = AutoML()
    automl.add_learner("literal_rf", cls)
    automl.fit(
        X,
        y,
        task="classification",
        time_budget=-1,
        max_iter=0,
        starting_points={"literal_rf": [{}]},
        custom_hp={"literal_rf": {"n_estimators": {"domain": None}}},
        estimator_list=["literal_rf"],
        verbose=0,
    )
    assert len(automl.model.estimator.estimators_) == 8
    assert automl.best_config == {}


def test_no_search_capped_converted_default_size_is_not_reported_as_a_replayable_size():
    """the omitted size is doubled by the learner: a capped count is not a configuration value that replays"""
    from flaml.automl.model import RandomForestEstimator

    class DoublingDefaultRF(RandomForestEstimator):
        def config2params(self, config: dict) -> dict:
            params = super().config2params(config)
            params["n_estimators"] = 2 * params.get("n_estimators", 4)
            return params

    X, y = make_classification(n_samples=200, n_features=6, random_state=0)
    automl = AutoML()
    automl.add_learner("doubling_default_rf", DoublingDefaultRF)
    automl.fit(
        X,
        y,
        task="classification",
        time_budget=1e-6,
        max_iter=0,
        starting_points={"doubling_default_rf": [{}]},
        custom_hp={"doubling_default_rf": {"n_estimators": {"domain": None}}},
        estimator_list=["doubling_default_rf"],
        verbose=0,
    )
    assert automl.best_config == {}
