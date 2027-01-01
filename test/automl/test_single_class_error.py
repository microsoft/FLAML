import numpy as np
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
        estimator_list=["lrl1"],
        max_iter=2,
        **kwargs,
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
