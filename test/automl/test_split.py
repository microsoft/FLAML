from test._artifact_paths import artifact_path
from test.conftest import available_estimators
from urllib.error import URLError

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import fetch_openml, load_iris
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GroupKFold, KFold, train_test_split

from flaml.automl import AutoML

dataset = "credit-g"


def _test(split_type):
    from sklearn.externals._arff import ArffException

    automl = AutoML()

    automl_settings = {
        "time_budget": 2,
        # "metric": 'accuracy',
        "task": "classification",
        "log_file_name": artifact_path(__file__, f"test/{dataset}.log"),
        "model_history": True,
        "log_training_metric": True,
        "split_type": split_type,
    }

    try:
        X, y = fetch_openml(name=dataset, return_X_y=True)
    except (ArffException, ValueError, URLError):
        from sklearn.datasets import make_classification

        X, y = make_classification(n_samples=1000, n_features=20, n_informative=10, random_state=42)
    if split_type != "time":
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=42)
    else:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, shuffle=False)
    automl.fit(X_train=X_train, y_train=y_train, **automl_settings)

    pred = automl.predict(X_test)
    acc = accuracy_score(y_test, pred)

    print(acc)


def _test_uniform():
    _test(split_type="uniform")


def test_time():
    _test(split_type="time")


@pytest.mark.parametrize("split_type, weight_type", [("time", list), ("uniform", tuple)])
def test_cv_keeps_sequence_weights_aligned_with_rows(split_type, weight_type):
    X = np.arange(90, dtype=float).reshape(-1, 1)
    y = np.sin(X[:, 0])
    weights = weight_type(range(1, len(X) + 1))

    def check_weights(X_val, y_val, estimator, labels, X_train, y_train, weight_val, weight_train, *args):
        np.testing.assert_array_equal(weight_train, np.asarray(X_train)[:, 0] + 1)
        np.testing.assert_array_equal(weight_val, np.asarray(X_val)[:, 0] + 1)
        return np.average((y_val - estimator.predict(X_val)) ** 2, weights=weight_val), {}

    automl = AutoML()
    automl.fit(
        X,
        y,
        task="regression",
        sample_weight=weights,
        eval_method="cv",
        split_type=split_type,
        n_splits=3,
        metric=check_weights,
        estimator_list=["rf"],
        max_iter=2,
        n_jobs=1,
        verbose=0,
    )
    assert np.isfinite(automl.best_loss)


@pytest.mark.parametrize("allow_label_overlap", [True, False])
@pytest.mark.parametrize("weight_type", [list, tuple])
def test_holdout_keeps_sequence_weights_aligned_with_rare_classes(allow_label_overlap, weight_type):
    X = np.arange(120, dtype=float).reshape(-1, 1)
    y = np.where(X[:, 0] < 3, 2, X[:, 0] % 2)
    weights = weight_type(range(1, len(X) + 1))
    checked = []

    def check_weights(X_val, y_val, estimator, labels, X_train, y_train, weight_val, weight_train, *args):
        np.testing.assert_array_equal(weight_train, np.asarray(X_train)[:, 0] + 1)
        np.testing.assert_array_equal(weight_val, np.asarray(X_val)[:, 0] + 1)
        assert set(y_train) == set(y_val) == {0, 1, 2}
        checked.append(len(X_train))
        return 0, {}

    AutoML().fit(
        X,
        y,
        task="classification",
        sample_weight=weights,
        eval_method="holdout",
        allow_label_overlap=allow_label_overlap,
        metric=check_weights,
        estimator_list=["rf"],
        max_iter=2,
        n_jobs=1,
        verbose=0,
    )
    assert checked
    assert weights == weight_type(range(1, len(X) + 1))


def test_time_split_with_sample_weight():
    """Regression for #887 and #1553: split_type='time' + sample_weight + holdout."""
    from sklearn.datasets import make_classification

    X, y = make_classification(n_samples=200, n_features=10, n_informative=5, random_state=42)
    sample_weight = np.ones(len(y))
    automl = AutoML()
    automl.fit(
        X_train=X,
        y_train=y,
        sample_weight=sample_weight,
        split_type="time",
        retrain_full=True,
        eval_method="holdout",
        task="classification",
        time_budget=-1,
        max_iter=2,
        estimator_list=["lgbm"],
    )
    assert automl.model is not None


@pytest.mark.parametrize("weight_type", [np.asarray, list, tuple])
def test_group_split_with_sample_weight_alignment(weight_type):
    """Regression for group holdout: sample_weight must be split by the group
    train/val indices, not left full-length and sliced positionally downstream."""
    from unittest.mock import patch

    from sklearn.ensemble import RandomForestClassifier

    n = 200
    rng = np.random.default_rng(42)
    # column 0 is a row id, so each row's expected weight is recoverable from X
    X = np.column_stack([np.arange(n, dtype=float), rng.normal(size=n)])
    groups = np.repeat(np.arange(20), 10)
    y = (groups % 2).astype(int)
    sample_weight = weight_type(1000.0 + np.arange(n, dtype=float))

    captured = []
    original_fit = RandomForestClassifier.fit

    def spy_fit(self, X, y, sample_weight=None, **kwargs):
        captured.append(
            (
                np.asarray(X).copy(),
                None if sample_weight is None else np.asarray(sample_weight, dtype=float).copy(),
            )
        )
        return original_fit(self, X, y, sample_weight=sample_weight, **kwargs)

    automl = AutoML()
    with patch.object(RandomForestClassifier, "fit", spy_fit):
        automl.fit(
            X_train=X,
            y_train=y,
            sample_weight=sample_weight,
            groups=groups,
            split_type="group",
            eval_method="holdout",
            task="classification",
            time_budget=-1,
            max_iter=2,
            estimator_list=["rf"],
        )
    assert automl.model is not None
    assert captured
    for X_fit, weight_fit in captured:
        assert weight_fit is not None
        # each row trains with its own weight (1000 + row id) after the split
        np.testing.assert_array_equal(weight_fit, 1000.0 + np.asarray(X_fit)[:, 0])
    # the validation loss must be weighted as well
    assert automl._state.weight_val is not None


def test_group_split_with_sample_weight_series_alignment():
    """Same regression as above, but sample_weight is a pd.Series with a
    non-default index, to verify the group branch slices it positionally
    (.iloc) rather than by label."""
    from unittest.mock import patch

    from sklearn.ensemble import RandomForestClassifier

    n = 200
    rng = np.random.default_rng(7)
    X = pd.DataFrame(
        {"id": np.arange(n, dtype=float), "feat": rng.normal(size=n)},
    )
    groups = np.repeat(np.arange(20), 10)
    y = pd.Series((groups % 2).astype(int))
    # non-default index: label != positional order, so .loc and .iloc would disagree
    weight_index = np.arange(n) + 500
    sample_weight = pd.Series(1000.0 + np.arange(n, dtype=float), index=weight_index)

    captured = []
    original_fit = RandomForestClassifier.fit

    def spy_fit(self, X, y, sample_weight=None, **kwargs):
        captured.append(
            (
                np.asarray(X).copy(),
                None if sample_weight is None else np.asarray(sample_weight, dtype=float).copy(),
            )
        )
        return original_fit(self, X, y, sample_weight=sample_weight, **kwargs)

    automl = AutoML()
    with patch.object(RandomForestClassifier, "fit", spy_fit):
        automl.fit(
            X_train=X,
            y_train=y,
            sample_weight=sample_weight,
            groups=groups,
            split_type="group",
            eval_method="holdout",
            task="classification",
            time_budget=-1,
            max_iter=2,
            estimator_list=["rf"],
        )
    assert automl.model is not None
    assert captured
    for X_fit, weight_fit in captured:
        assert weight_fit is not None
        # each row trains with its own weight (1000 + row id) after the split,
        # regardless of the Series' original (non-default) index
        np.testing.assert_array_equal(weight_fit, 1000.0 + np.asarray(X_fit)[:, 0])
    assert automl._state.weight_val is not None


@pytest.mark.parametrize("as_frame", [False, True])
@pytest.mark.parametrize("weighted", [False, True])
def test_group_holdout_samples_are_not_in_caller_order(weighted, as_frame):
    """Rows sorted by class: the first trials, on a sample, must see both classes."""
    n = 2000
    row = np.arange(n)
    groups = np.repeat(np.arange(100), 20)
    y = (groups >= 50).astype(int)
    X = np.column_stack([row, np.random.default_rng(0).normal(size=n)])
    if as_frame:
        X, y = pd.DataFrame(X, columns=["row", "x"], index=row + 7), pd.Series(y, index=row + 7)
    trials = []

    def metric(X_val, y_val, estimator, labels, X_train, y_train, weight_val, weight_train, config, gv, gt):
        for X_part, y_part, weight, group in (
            (X_train, y_train, weight_train, gt),
            (X_val, y_val, weight_val, gv),
        ):
            rows = np.asarray(X_part)[:, 0].astype(int)
            np.testing.assert_array_equal(np.asarray(y_part), rows >= 1000)
            np.testing.assert_array_equal(np.asarray(group), rows // 20)
            if weighted:
                np.testing.assert_array_equal(np.asarray(weight), rows + 1)
        assert not set(np.asarray(gt)) & set(np.asarray(gv))
        # the rows of a group stay together, except in a group cut by the sample size
        assert (np.diff(np.asarray(gt)) != 0).sum() + 1 == len(np.unique(gt))
        trials.append((len(y_train), np.mean(y_train)))
        return 1 - estimator.score(X_val, y_val), {}

    AutoML().fit(
        X,
        y,
        task="classification",
        metric=metric,
        groups=groups,
        split_type="group",
        eval_method="holdout",
        sample_weight=row + 1.0 if weighted else None,
        estimator_list=["rf"],
        min_sample_size=100,
        max_iter=3,
        n_jobs=1,
        verbose=0,
    )
    assert trials[0][0] == 100
    assert all(0 < positive < 1 for _, positive in trials), trials


def test_group_holdout_leaves_ranking_order_alone():
    groups = np.repeat(np.arange(40), 10)
    rng = np.random.default_rng(0)
    automl = AutoML()
    automl.fit(
        rng.random((400, 3)),
        rng.integers(0, 3, 400),
        task="rank",
        groups=groups,
        eval_method="holdout",
        estimator_list=["lgbm"],
        max_iter=1,
        n_jobs=1,
        verbose=0,
        keep_search_state=True,
    )
    assert (np.diff(automl._state.groups) >= 0).all()


def test_groups_for_classification_task():
    from sklearn.datasets import make_classification

    X, y = make_classification(n_samples=1000, n_features=20, n_informative=10, random_state=42)

    automl_settings = {
        "max_iter": 5,
        "n_jobs": 1,
        "task": "classification",
        "log_file_name": artifact_path(__file__, "test/groups.log"),
        "model_history": True,
        "eval_method": "cv",
        "groups": np.random.default_rng(42).integers(10, size=len(y)),
        "estimator_list": available_estimators("catboost", "lgbm", "rf", "xgboost", "kneighbor"),
        "learner_selector": "roundrobin",
    }

    def check_fit():
        automl = AutoML()
        automl.fit(X, y, **automl_settings)
        assert automl.best_estimator in automl_settings["estimator_list"]
        assert isinstance(automl.model.estimator, automl.model.estimator_class)
        assert len(automl.predict(X[:5])) == 5

    check_fit()

    automl_settings["eval_method"] = "holdout"
    check_fit()

    automl_settings["split_type"] = GroupKFold(n_splits=3)
    with pytest.raises(AssertionError):
        AutoML().fit(X, y, **automl_settings)

    automl_settings["eval_method"] = "cv"
    check_fit()


def test_groups_for_regression_task():
    """Append nonsensical groups to iris dataset and use it to test that GroupKFold works for regression tasks"""
    iris_dict_data = load_iris(as_frame=True)  # numpy arrays
    iris_data = iris_dict_data["frame"]  # pandas dataframe data + target

    rng = np.random.default_rng(42)
    iris_data["cluster"] = rng.integers(
        low=0, high=5, size=iris_data.shape[0]
    )  # np.random.randint(0, 5, iris_data.shape[0])

    automl = AutoML()
    X = iris_data[["sepal length (cm)", "sepal width (cm)", "petal length (cm)"]].to_numpy()
    y = iris_data["petal width (cm)"]
    X_train, X_test, y_train, y_test, groups_train, groups_test = train_test_split(
        X, y, iris_data["cluster"], random_state=42
    )
    automl_settings = {
        "max_iter": 5,
        "time_budget": -1,
        "metric": "r2",
        "task": "regression",
        "estimator_list": ["lgbm", "rf", "xgboost", "kneighbor"],
        "eval_method": "cv",
        "split_type": "uniform",
        "groups": groups_train,
    }
    automl.fit(X_train, y_train, **automl_settings)


def test_groups_with_sample_weights():
    """Verifies that sample weights can be used with group splits i.e. that https://github.com/microsoft/FLAML/issues/1396 remains fixed"""
    iris_dict_data = load_iris(as_frame=True)  # numpy arrays
    iris_data = iris_dict_data["frame"]  # pandas dataframe data + target
    iris_data["cluster"] = np.random.randint(0, 5, iris_data.shape[0])
    automl = AutoML()

    X = iris_data[["sepal length (cm)", "sepal width (cm)", "petal length (cm)"]].to_numpy()
    y = iris_data["petal width (cm)"]
    sample_weight = pd.Series(np.random.rand(X.shape[0]))
    (
        X_train,
        X_test,
        y_train,
        y_test,
        groups_train,
        groups_test,
        sample_weight_train,
        sample_weight_test,
    ) = train_test_split(X, y, iris_data["cluster"], sample_weight, random_state=42)
    automl_settings = {
        "max_iter": 5,
        "time_budget": -1,
        "metric": "r2",
        "task": "regression",
        "log_file_name": "error.log",
        "log_type": "all",
        "estimator_list": ["lgbm"],
        "eval_method": "cv",
        "split_type": "group",
        "groups": groups_train,
        "sample_weight": sample_weight_train,
    }
    automl.fit(X_train, y_train, **automl_settings)
    assert automl.model is not None


def test_stratified_groupkfold():
    import numpy as np
    import pandas as pd
    from sklearn.datasets import make_classification
    from sklearn.model_selection import StratifiedGroupKFold

    features, y_train = make_classification(n_samples=400, n_features=6, n_informative=4, n_redundant=0, random_state=0)
    X_train = pd.DataFrame(features, columns=[f"feature_{index}" for index in range(features.shape[1])])
    X_train["Airline"] = pd.Categorical([f"airline_{index % 20}" for index in range(len(X_train))])
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)

    automl = AutoML(mlflow_logging=False, n_jobs=1, max_iter=2, verbose=0)
    settings = {
        "time_budget": 6,
        "metric": "ap",
        "eval_method": "cv",
        "split_type": splitter,
        "groups": X_train["Airline"],
        "estimator_list": ["lgbm"],
    }

    automl.fit(X_train=X_train, y_train=y_train, **settings)
    assert automl.model is not None
    assert np.isfinite(automl.best_loss)
    assert automl.predict_proba(X_train).shape == (len(X_train), 2)


def test_rank():
    from sklearn.externals._arff import ArffException

    try:
        X, y = fetch_openml(name=dataset, return_X_y=True)
        y = y.cat.codes
    except (ArffException, ValueError, URLError):
        from sklearn.datasets import make_classification

        X, y = make_classification(n_samples=1000, n_features=20, n_informative=10, random_state=42)
    import numpy as np

    automl = AutoML()
    automl_settings = {
        "time_budget": 2,
        "task": "rank",
        "log_file_name": f"test/{dataset}.log",
        "model_history": True,
        "eval_method": "cv",
        "groups": np.array([0] * 200 + [1] * 200 + [2] * 200 + [3] * 200 + [4] * 100 + [5] * 100),  # group labels
        "learner_selector": "roundrobin",
    }
    automl.fit(X, y, **automl_settings)

    automl = AutoML()
    automl_settings = {
        "time_budget": 2,
        "task": "rank",
        "metric": "ndcg@5",  # 5 can be replaced by any number
        "log_file_name": f"test/{dataset}.log",
        "model_history": True,
        "groups": [200] * 4 + [100] * 2,  # alternative way: group counts
        # "estimator_list": ['lgbm', 'xgboost'],  # list of ML learners
        "learner_selector": "roundrobin",
    }
    automl.fit(X, y, **automl_settings)


def test_object():
    from sklearn.externals._arff import ArffException

    try:
        X, y = fetch_openml(name=dataset, return_X_y=True)
    except (ArffException, ValueError, URLError):
        from sklearn.datasets import make_classification

        X, y = make_classification(n_samples=1000, n_features=20, n_informative=10, random_state=42)

    import numpy as np

    class TestKFold(KFold):
        def __init__(self, n_splits):
            self.n_splits = int(n_splits)

        def split(self, X):
            rng = np.random.default_rng()
            train_num = int(len(X) * 0.8)
            for _ in range(self.n_splits):
                permu_idx = rng.permutation(len(X))
                yield permu_idx[:train_num], permu_idx[train_num:]

        def get_n_splits(self, X=None, y=None, groups=None):
            return self.n_splits

    automl = AutoML()
    automl_settings = {
        "time_budget": 2,
        "task": "classification",
        "log_file_name": f"test/{dataset}.log",
        "model_history": True,
        "log_training_metric": True,
        "split_type": TestKFold(5),
    }
    automl.fit(X, y, **automl_settings)
    assert automl._state.eval_method == "cv", "eval_method must be 'cv' for custom data splitter"

    kf = TestKFold(5)
    kf.shuffle = True
    automl_settings["split_type"] = kf
    automl.fit(X, y, **automl_settings)


if __name__ == "__main__":
    test_groups_for_classification_task()
