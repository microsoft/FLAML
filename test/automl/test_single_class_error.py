import numpy as np
import pandas as pd
import pytest

from flaml import AutoML


def _fit(X, y, groups, **kwargs):
    AutoML().fit(
        X,
        y,
        task="classification",
        groups=groups,
        split_type="group",
        eval_method="holdout",
        max_iter=2,
        **{"estimator_list": ["lrl1"], **kwargs},
    )


def test_sample_with_one_class_says_where_the_rows_come_from():
    X = np.random.default_rng(0).random((3000, 3))
    y = np.repeat([0, 1], 1500)
    groups = np.repeat(np.arange(60), 50)
    with pytest.raises(ValueError, match="first 500 training rows.*sample=False"):
        _fit(X, y, groups, min_sample_size=500)


def test_training_split_with_one_class_says_so():
    X = np.random.default_rng(0).random((200, 3))
    groups = np.repeat(np.arange(4), 50)
    # the group left for validation is the only one with the second class
    y = np.repeat([0, 0, 0, 1], 50)
    with pytest.raises(ValueError, match="all training rows have the same label") as error:
        _fit(X, y, groups)
    assert "2 classes" in str(error.value.__cause__)


def test_sampling_is_not_blamed_when_the_whole_training_split_has_one_class():
    X = np.random.default_rng(0).random((4000, 3))
    groups = np.repeat(np.arange(4), 1000)
    y = np.repeat([0, 0, 0, 1], 1000)
    with pytest.raises(ValueError, match="all training rows have the same label"):
        _fit(X, y, groups, min_sample_size=500)


def test_unrelated_error_keeps_its_message():
    def broken_metric(*args, **kwargs):
        raise ValueError("my metric is broken")

    X = np.random.default_rng(0).random((200, 3))
    groups = np.repeat(np.arange(4), 50)
    y = np.repeat([0, 0, 0, 1], 50)
    with pytest.raises(ValueError, match="^my metric is broken"):
        _fit(X, y, groups, estimator_list=["rf"], metric=broken_metric)


def test_autofe_still_skips_a_candidate_that_needs_two_classes():
    X = pd.DataFrame(np.random.default_rng(0).random((300, 4)), columns=list("abcd"))
    automl = AutoML()
    automl.fit(
        X,
        pd.Series(np.zeros(300, int)),
        task="classification",
        metric="accuracy",
        eval_method="holdout",
        split_type="uniform",
        estimator_list=["lgbm"],
        featurization="auto",
        max_iter=40,
        n_jobs=1,
        seed=1,
    )
    assert automl.best_loss == 0
