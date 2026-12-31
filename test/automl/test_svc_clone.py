import pickle

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import make_classification
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression

from flaml.automl.model import ElasticNetEstimator, SVCEstimator


@pytest.mark.parametrize("random_state", [None, 7, np.int64(13), np.random.RandomState(17)])
def test_svc_clone_preserves_random_state(random_state):
    if isinstance(random_state, np.random.RandomState):
        random_state.normal()
        expected_state = random_state.get_state()
    estimator = SVCEstimator(random_state=random_state)
    cloned = clone(estimator)
    actual = cloned.get_params()["random_state"]
    if isinstance(random_state, np.random.RandomState):
        np.testing.assert_equal(actual.get_state(), expected_state)
        np.testing.assert_equal(random_state.get_state(), expected_state)
    else:
        assert actual == random_state
    assert "random_seed" not in cloned.get_params()


@pytest.mark.parametrize(
    "config, expected",
    [({}, 10242048), ({"random_seed": 23}, 23), ({"random_seed": 23, "random_state": 7}, 7)],
)
def test_svc_random_seed_alias(config, expected):
    estimator = SVCEstimator(**config)
    cloned = clone(estimator)
    assert estimator.get_params()["random_state"] == expected
    assert cloned.get_params()["random_state"] == expected
    assert "random_seed" not in estimator.get_params()
    X, y = make_classification(n_samples=40, n_features=4, random_state=0)
    cloned.fit(X, y)
    assert cloned.model.random_state == expected


def test_svc_stacking():
    X, y = make_classification(n_samples=60, n_features=4, random_state=0)
    stacking = StackingClassifier(
        estimators=[("svc", SVCEstimator(random_state=np.int64(7)))],
        final_estimator=LogisticRegression(),
        cv=2,
    )
    stacking.fit(X, y)
    assert stacking.named_estimators_["svc"].model.random_state == 7
    assert stacking.predict(X).shape == y.shape


@pytest.mark.parametrize("random_state", [10242048, 1234567])
@pytest.mark.parametrize("cls, config", [(SVCEstimator, {"penalty": "l1"}), (ElasticNetEstimator, {})])
def test_learners_can_be_cloned_in_another_process(cls, config, random_state):
    # stacking with several jobs pickles the learners before it clones them
    estimator = pickle.loads(pickle.dumps(cls(random_state=random_state, **config)))
    cloned = clone(estimator)
    assert cloned.get_params() == estimator.get_params()
    assert cloned.get_params()["random_state"] == random_state


def test_svc_l1_penalty_replaces_an_unsupported_loss():
    assert SVCEstimator(penalty="l1", loss="hinge").get_params()["loss"] == "squared_hinge"
    assert SVCEstimator(penalty="l2", loss="hinge").get_params()["loss"] == "hinge"
