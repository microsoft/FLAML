import pickle
import sys
import warnings
from copy import deepcopy
from test._artifact_paths import TEST_DATA_HOME, artifact_path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn import config_context
from sklearn.base import BaseEstimator, clone
from sklearn.datasets import fetch_california_housing, load_breast_cancer, load_diabetes, load_iris
from sklearn.ensemble import BaggingClassifier
from sklearn.ensemble import ExtraTreesClassifier as SklearnExtraTreesClassifier
from sklearn.ensemble import RandomForestClassifier as BaseRandomForestClassifier
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.tree import DecisionTreeClassifier

import flaml.default
from flaml import AutoML
from flaml.default import (
    flamlize_estimator,
    portfolio,
    preprocess_and_suggest_hyperparams,
    regret,
    suggest_config,
    suggest_hyperparams,
    suggest_learner,
)

ExtraTreesClassifier = flamlize_estimator(SklearnExtraTreesClassifier, "extra_tree", "classification")


def test_greedy_feedback(path="test/default", strategy="greedy-feedback"):
    # sys.argv = f"portfolio.py --output {path} --input {path} --metafeatures {path}/all/metafeatures.csv --task binary --estimator lgbm xgboost xgb_limitdepth rf extra_tree --strategy {strategy}".split()
    # portfolio.main()
    # sys.argv = f"portfolio.py --output {path} --input {path} --metafeatures {path}/all/metafeatures.csv --task multiclass --estimator lgbm xgboost xgb_limitdepth rf extra_tree --strategy {strategy}".split()
    # portfolio.main()
    sys.argv = f"portfolio.py --output {path} --input {path} --metafeatures {path}/all/metafeatures.csv --task regression --estimator lgbm --strategy {strategy}".split()
    portfolio.main()


def test_build_portfolio(path="test/default", strategy="greedy"):
    sys.argv = f"portfolio.py --output {path} --input {path} --metafeatures {path}/all/metafeatures.csv --task binary --estimator lgbm xgboost xgb_limitdepth rf extra_tree --strategy {strategy}".split()
    portfolio.main()
    sys.argv = f"portfolio.py --output {path} --input {path} --metafeatures {path}/all/metafeatures.csv --task multiclass --estimator lgbm xgboost xgb_limitdepth rf extra_tree --strategy {strategy}".split()
    portfolio.main()
    sys.argv = f"portfolio.py --output {path} --input {path} --metafeatures {path}/all/metafeatures.csv --task regression --estimator lgbm xgboost xgb_limitdepth rf extra_tree --strategy {strategy}".split()
    portfolio.main()


def test_iris(as_frame=True):
    automl = AutoML()
    automl_settings = {
        "time_budget": 2,
        "metric": "accuracy",
        "task": "classification",
        "log_file_name": artifact_path(__file__, "test/iris.log"),
        "n_jobs": 1,
        "starting_points": "data",
    }
    X_train, y_train = load_iris(return_X_y=True, as_frame=as_frame)
    automl.fit(X_train, y_train, **automl_settings)
    automl_settings["starting_points"] = "data:test/default"
    automl.fit(X_train, y_train, **automl_settings)


def test_housing(as_frame=True):
    automl = AutoML()
    automl_settings = {
        "time_budget": 2,
        "task": "regression",
        "estimator_list": ["xgboost", "lgbm"],
        "log_file_name": artifact_path(__file__, "housing.log"),
        "n_jobs": 1,
        "starting_points": "data",
        "max_iter": 0,
    }
    X_train, y_train = fetch_california_housing(
        return_X_y=True, as_frame=as_frame, data_home=TEST_DATA_HOME, download_if_missing=False
    )
    automl.fit(X_train, y_train, **automl_settings)


def test_regret():
    sys.argv = "regret.py --result_csv test/default/lgbm/results.csv --task_type binary --output test/default/lgbm/binary_regret.csv".split()
    regret.main()


def test_suggest_classification():
    location = "test/default"
    X_train, y_train = load_breast_cancer(return_X_y=True, as_frame=True)
    suggested = suggest_hyperparams("classification", X_train, y_train, "lgbm", location=location)
    print(suggested)
    suggested = preprocess_and_suggest_hyperparams("classification", X_train, y_train, "xgboost", location=location)
    print(suggested)
    suggested = suggest_hyperparams("classification", X_train, y_train, "xgb_limitdepth", location=location)
    print(suggested)

    X, y = load_iris(return_X_y=True, as_frame=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=42)
    (
        hyperparams,
        estimator_class,
        X,
        y,
        feature_transformer,
        label_transformer,
    ) = preprocess_and_suggest_hyperparams("classification", X_train, y_train, "lgbm", location=location)
    with open("test/default/feature_transformer", "wb") as f:
        pickle.dump(feature_transformer, f, pickle.HIGHEST_PROTOCOL)
    model = estimator_class(**hyperparams)  # estimator_class is LGBMClassifier
    model.fit(X, y)
    X_test = feature_transformer.transform(X_test)
    y_pred = label_transformer.inverse_transform(pd.Series(model.predict(X_test).astype(int)))
    print(y_pred)
    suggested = suggest_hyperparams("classification", X_train, y_train, "xgboost", location=location)
    print(suggested)
    suggested = preprocess_and_suggest_hyperparams(
        "classification", X_train, y_train, "xgb_limitdepth", location=location
    )
    print(suggested)
    suggested = suggest_hyperparams("classification", X_train, y_train, "xgb_limitdepth", location=location)
    suggested = suggest_learner(
        "classification",
        X_train,
        y_train,
        estimator_list=["xgboost", "xgb_limitdepth"],
        location=location,
    )
    print(suggested)


def test_suggest_regression():
    location = "test/default"
    X_train, y_train = fetch_california_housing(
        return_X_y=True, as_frame=True, data_home=TEST_DATA_HOME, download_if_missing=False
    )
    suggested = suggest_hyperparams("regression", X_train, y_train, "lgbm", location=location)
    print(suggested)
    suggested = preprocess_and_suggest_hyperparams("regression", X_train, y_train, "xgboost", location=location)
    print(suggested)
    suggested = suggest_hyperparams("regression", X_train, y_train, "xgb_limitdepth", location=location)
    print(suggested)
    suggested = suggest_learner("regression", X_train, y_train, location=location)
    print(suggested)


def test_rf():
    from flaml.default import RandomForestClassifier, RandomForestRegressor

    X_train, y_train = load_breast_cancer(return_X_y=True, as_frame=True)
    rf = RandomForestClassifier()
    rf.fit(X_train[:100], y_train[:100])
    rf.predict(X_train)
    rf.predict_proba(X_train)
    print(rf)

    location = "test/default"
    X_train, y_train = fetch_california_housing(
        return_X_y=True, as_frame=True, data_home=TEST_DATA_HOME, download_if_missing=False
    )
    rf = RandomForestRegressor(default_location=location)
    rf.fit(X_train[:100], y_train[:100])
    rf.predict(X_train)
    print(rf)


def test_extratrees():
    from flaml.default import ExtraTreesClassifier, ExtraTreesRegressor

    X_train, y_train = load_iris(return_X_y=True, as_frame=True)
    classifier = ExtraTreesClassifier()
    classifier.fit(X_train[:100], y_train[:100])
    classifier.predict(X_train)
    classifier.predict_proba(X_train)
    print(classifier)

    location = "test/default"
    X_train, y_train = fetch_california_housing(
        return_X_y=True, as_frame=True, data_home=TEST_DATA_HOME, download_if_missing=False
    )
    regressor = ExtraTreesRegressor(default_location=location)
    regressor.fit(X_train[:100], y_train[:100])
    regressor.predict(X_train)
    print(regressor)


@pytest.mark.parametrize("estimator_name", ["RandomForestClassifier", "ExtraTreesClassifier"])
@pytest.mark.parametrize("feature", ["string", "category", "datetime"])
def test_forest_classifier_predict_transforms_features_once(estimator_name, feature):
    import flaml.default

    rng = np.random.RandomState(0)
    n = 200
    code = rng.randint(3, size=n)
    if feature == "datetime":
        values = pd.to_datetime(np.array(["2024-01-15", "2024-02-15", "2024-03-15"])[code])
    else:
        values = np.array(["red", "green", "blue"])[code]
        if feature == "category":
            values = pd.Categorical(values)
    X = pd.DataFrame({"feature": values, "noise": rng.rand(n)})
    y = pd.Series(np.where(code == 0, "yes", "no"))

    classifier = getattr(flaml.default, estimator_name)(n_estimators=10, n_jobs=1, random_state=0)
    classifier.fit(X, y)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        y_pred = classifier.predict(X)

    # sklearn's forest classifiers predict through predict_proba, so both must see the
    # same once-transformed features.
    y_proba = classifier.predict_proba(X)
    np.testing.assert_array_equal(y_pred, classifier.classes_[y_proba.argmax(axis=1)])
    assert (y_pred == y).mean() > 0.9
    assert not [w for w in caught if "unseen at fit time" in str(w.message)]


needs_clone_hook = pytest.mark.skipif(
    not hasattr(BaseEstimator, "__sklearn_clone__"), reason="requires scikit-learn >= 1.3"
)
flamlized_classifiers = pytest.mark.parametrize(
    "estimator_name", ["RandomForestClassifier", "ExtraTreesClassifier", "LGBMClassifier", "XGBClassifier"]
)


@flamlized_classifiers
def test_flamlized_set_params(estimator_name):
    import flaml.default

    X, y = load_iris(return_X_y=True, as_frame=True)
    estimator = getattr(flaml.default, estimator_name)(n_jobs=1).set_params(n_estimators=3)
    assert estimator.fit(X, y).n_estimators == 3


@needs_clone_hook
@flamlized_classifiers
def test_flamlized_clone(estimator_name):
    import flaml.default

    X, y = load_iris(return_X_y=True, as_frame=True)
    estimator = getattr(flaml.default, estimator_name)(n_jobs=1)
    suggested = estimator.suggest_hyperparams(X, y)[0]
    assert clone(estimator).suggest_hyperparams(X, y)[0] == suggested

    estimator.set_params(n_estimators=3).fit(X, y)
    assert clone(estimator).suggest_hyperparams(X, y)[0] == {**suggested, "n_estimators": 3}

    estimator.set_params(default_location="somewhere")
    assert clone(estimator)._default_location == "somewhere"


@needs_clone_hook
@flamlized_classifiers
def test_flamlized_clone_drops_earlier_suggestions(estimator_name):
    import flaml.default

    iris, cancer = load_iris(return_X_y=True, as_frame=True), load_breast_cancer(return_X_y=True, as_frame=True)
    estimator = getattr(flaml.default, estimator_name)(n_jobs=1)
    params = estimator.get_params()
    cloned = clone(estimator.fit(*iris).fit(*iris))
    assert cloned.get_params() == params
    assert cloned.fit(*cancer).get_params() == type(estimator)(n_jobs=1).fit(*cancer).get_params()


@needs_clone_hook
@pytest.mark.parametrize("fit_first", [True, False])
# lightgbm itself ignores an attribute set after set_params
@pytest.mark.parametrize("estimator_name", ["RandomForestClassifier", "ExtraTreesClassifier", "XGBClassifier"])
def test_flamlized_clone_keeps_attribute_edits(estimator_name, fit_first):
    import flaml.default

    X, y = load_iris(return_X_y=True, as_frame=True)
    estimator = getattr(flaml.default, estimator_name)(n_jobs=1)
    if fit_first:
        estimator.fit(X, y)
    estimator.n_estimators = 3
    for model in (clone(estimator), clone(deepcopy(estimator))):
        assert model._params == {"n_jobs": 1, "n_estimators": 3}
        assert model.fit(X, y).n_estimators == 3
    assert estimator.fit(X, y).n_estimators == 3


def _fit_with_suggested(**suggested):
    from flaml.default import RandomForestClassifier

    class WithSuggested(RandomForestClassifier):
        def suggest_hyperparams(self, X, y):
            hyperparams, *rest = super().suggest_hyperparams(X, y)
            return {**suggested, **hyperparams}, *rest

    estimator = WithSuggested(n_jobs=1).fit(*load_breast_cancer(return_X_y=True, as_frame=True))
    assert clone(estimator)._params == {"n_jobs": 1}
    return estimator


@needs_clone_hook
def test_flamlized_clone_keeps_in_place_edits():
    estimator = _fit_with_suggested(class_weight={0: 1, 1: 1})
    estimator.class_weight[0] = 5
    assert clone(estimator).class_weight == {0: 5, 1: 1}


@needs_clone_hook
@pytest.mark.skipif(
    "monotonic_cst" not in BaseRandomForestClassifier().get_params(), reason="requires scikit-learn >= 1.4"
)
@pytest.mark.parametrize("container", [list, np.array])
def test_flamlized_clone_keeps_in_place_edits_of_arrays(container):
    n_features = load_breast_cancer().data.shape[1]
    estimator = _fit_with_suggested(monotonic_cst=container([0] * n_features))
    estimator.monotonic_cst[0] = 1
    assert list(clone(estimator).monotonic_cst) == [1] + [0] * (n_features - 1)


@needs_clone_hook
def test_flamlized_clone_keeps_nested_changes_made_after_fit():
    class WithSuggestedTree(flamlize_estimator(BaggingClassifier, "rf", "classification")):
        def suggest_hyperparams(self, X, y):
            self._feature_transformer = self._label_transformer = None
            return {"estimator": DecisionTreeClassifier(), **self._params}, "rf", X, y

    X, y = load_iris(return_X_y=True)
    estimator = WithSuggestedTree(n_estimators=2).fit(X, y).set_params(estimator__max_depth=2)
    cloned = clone(estimator)
    assert cloned.estimator.max_depth == 2
    assert cloned.fit(X, y).estimator.max_depth == 2

    # the same change made on the nested estimator itself
    estimator = WithSuggestedTree(n_estimators=2).fit(X, y)
    estimator.estimator.set_params(max_depth=2)
    assert clone(estimator).estimator.max_depth == 2
    assert estimator.fit(X, y).estimator.max_depth == 2


@flamlized_classifiers
def test_flamlized_refit_drops_earlier_suggestions(estimator_name):
    import flaml.default

    # xgboost >= 3.5 refuses to refit a model on another number of classes, so both are binary
    X, y = load_iris(return_X_y=True, as_frame=True)
    iris, cancer = (X[y > 0], y[y > 0]), load_breast_cancer(return_X_y=True, as_frame=True)
    estimator_class = getattr(flaml.default, estimator_name)
    for first, second in [(iris, cancer), (cancer, iris)]:
        refitted = estimator_class(n_jobs=1).fit(*first).fit(*second)
        assert refitted.get_params() == estimator_class(n_jobs=1).fit(*second).get_params()


def test_flamlized_xgb_refit_with_another_portfolio():
    from flaml.default import XGBClassifier

    X, y = load_iris(return_X_y=True, as_frame=True)
    refitted = XGBClassifier(n_jobs=1, max_depth=0).fit(X, y).set_params(max_depth=6).fit(X, y)
    assert refitted.get_params() == XGBClassifier(n_jobs=1, max_depth=6).fit(X, y).get_params()


@needs_clone_hook
def test_flamlized_xgb_random_state():
    import xgboost

    from flaml.default import XGBClassifier

    X, y = load_iris(return_X_y=True, as_frame=True)
    estimator = XGBClassifier(n_jobs=1, random_state=np.random.RandomState(0))
    hyperparams, _, X_transformed, y_transformed = estimator.suggest_hyperparams(X, y)
    native_rng = np.random.RandomState(0)
    native = xgboost.XGBClassifier(**{**hyperparams, "random_state": native_rng}).fit(X_transformed, y_transformed)

    estimator.fit(X, y)
    assert estimator.get_booster().save_config() == native.get_booster().save_config()
    assert estimator.random_state.randint(1000) == native_rng.randint(1000)
    assert isinstance(clone(estimator).random_state, int)


@needs_clone_hook
def test_flamlized_nested_xgb_random_state():
    import xgboost

    def nested():
        return xgboost.XGBClassifier(n_estimators=2, random_state=np.random.RandomState(0))

    class WithSuggestedXGB(flamlize_estimator(BaggingClassifier, "rf", "classification")):
        def suggest_hyperparams(self, X, y):
            self._feature_transformer = self._label_transformer = None
            return {"estimator": nested(), **self._params}, "rf", X, y

    X, y = load_iris(return_X_y=True)
    estimator = WithSuggestedXGB(n_estimators=2, random_state=0).fit(X, y)
    native = BaggingClassifier(estimator=nested(), n_estimators=2, random_state=0).fit(X, y)
    # the nested get_params draws a seed from the random state, fit must not call it more than bagging does
    assert estimator.estimator.random_state.randint(1000) == native.estimator.random_state.randint(1000)
    # and the suggested nested estimator must not look edited by the user
    cloned = clone(estimator)
    assert cloned.estimator is None and cloned._params == {"n_estimators": 2, "random_state": 0}


@needs_clone_hook
def test_flamlized_clone_nested_estimator():
    nested = DecisionTreeClassifier().fit([[0], [1]], [0, 1])
    estimator = flamlize_estimator(BaggingClassifier, "rf", "classification")(estimator=nested)
    estimator.set_params(estimator__max_depth=2)

    cloned = clone(estimator)
    assert cloned.estimator.max_depth == 2
    assert not hasattr(cloned.estimator, "tree_")


@needs_clone_hook
def test_flamlized_clone_keeps_metadata_request():
    from flaml.default import RandomForestClassifier

    with config_context(enable_metadata_routing=True):
        cloned = clone(RandomForestClassifier().set_fit_request(sample_weight=True))
        assert cloned.get_metadata_routing().fit.requests["sample_weight"] is True


@needs_clone_hook
def test_flamlized_clone_subclass():
    from flaml.default import RandomForestClassifier

    class SmallForest(RandomForestClassifier):
        def __init__(self, n_estimators=5):
            super().__init__(n_estimators=n_estimators)

    assert clone(SmallForest(n_estimators=7)).n_estimators == 7


def test_flamlized_grid_search():
    from flaml.default import RandomForestClassifier

    X, y = load_iris(return_X_y=True, as_frame=True)
    search = GridSearchCV(RandomForestClassifier(n_jobs=1), {"n_estimators": [2, 4]}, cv=2)
    search.fit(X, y)
    assert len(search.best_estimator_.estimators_) == search.best_params_["n_estimators"]


def test_lgbm():
    from flaml.default import LGBMClassifier, LGBMRegressor

    X_train, y_train = load_breast_cancer(return_X_y=True, as_frame=True)
    classifier = LGBMClassifier(n_jobs=1)
    classifier.fit(X_train, y_train)
    classifier.predict(X_train, pred_contrib=True)
    classifier.predict_proba(X_train)
    print(classifier.get_params())
    print(classifier)
    print(classifier.classes_)

    location = "test/default"
    X_train, y_train = fetch_california_housing(
        return_X_y=True, as_frame=True, data_home=TEST_DATA_HOME, download_if_missing=False
    )
    regressor = LGBMRegressor(default_location=location)
    regressor.fit(X_train, y_train)
    regressor.predict(X_train)
    print(regressor)


def test_xgboost():
    import numpy as np

    from flaml.default import XGBClassifier, XGBRegressor

    X_train, y_train = load_breast_cancer(return_X_y=True, as_frame=True)
    classifier = XGBClassifier(max_depth=0)
    classifier.fit(X_train[:100], y_train[:100])
    classifier.predict(X_train)
    classifier.predict_proba(X_train)
    print(classifier)
    print(classifier.classes_)

    location = "test/default"
    X_train, y_train = fetch_california_housing(
        return_X_y=True, as_frame=True, data_home=TEST_DATA_HOME, download_if_missing=False
    )
    regressor = XGBRegressor(default_location=location)
    regressor.fit(X_train[:100], y_train[:100])
    regressor.predict(X_train)
    print(regressor)

    # Test eval_set with categorical features (Issue: eval_set not preprocessed)
    np.random.seed(42)
    n = 500
    df = pd.DataFrame(
        {
            "num1": np.random.randn(n),
            "num2": np.random.rand(n) * 10,
            "cat1": np.random.choice(["A", "B", "C"], size=n),
            "cat2": np.random.choice(["X", "Y"], size=n),
            "target": np.random.choice([0, 1], size=n),
        }
    )

    X = df.drop(columns="target")
    y = df["target"]

    X_train_cat, X_valid_cat, y_train_cat, y_valid_cat = train_test_split(X, y, test_size=0.2, random_state=0)

    # Convert categorical columns to pandas 'category' dtype
    for col in X_train_cat.select_dtypes(include="object").columns:
        X_train_cat[col] = X_train_cat[col].astype("category")
        X_valid_cat[col] = X_valid_cat[col].astype("category")

    # Test XGBClassifier with eval_set
    classifier_eval = XGBClassifier(
        tree_method="hist",
        enable_categorical=True,
        eval_metric="logloss",
        use_label_encoder=False,
        early_stopping_rounds=10,
        random_state=0,
        n_estimators=10,
    )
    classifier_eval.fit(X_train_cat, y_train_cat, eval_set=[(X_valid_cat, y_valid_cat)], verbose=False)
    y_pred = classifier_eval.predict(X_valid_cat)
    assert len(y_pred) == len(y_valid_cat)

    # Test XGBRegressor with eval_set
    y_reg = df["num1"]  # Use num1 as target for regression
    X_reg = df.drop(columns=["num1", "target"])

    X_train_reg, X_valid_reg, y_train_reg, y_valid_reg = train_test_split(X_reg, y_reg, test_size=0.2, random_state=0)

    for col in X_train_reg.select_dtypes(include="object").columns:
        X_train_reg[col] = X_train_reg[col].astype("category")
        X_valid_reg[col] = X_valid_reg[col].astype("category")

    regressor_eval = XGBRegressor(
        tree_method="hist",
        enable_categorical=True,
        eval_metric="rmse",
        early_stopping_rounds=10,
        random_state=0,
        n_estimators=10,
    )
    regressor_eval.fit(X_train_reg, y_train_reg, eval_set=[(X_valid_reg, y_valid_reg)], verbose=False)
    y_pred = regressor_eval.predict(X_valid_reg)
    assert len(y_pred) == len(y_valid_reg)


def test_nobudget():
    X_train, y_train = load_breast_cancer(return_X_y=True, as_frame=True)
    automl = AutoML()
    automl.fit(
        X_train[:20],
        y_train[:20],
        estimator_list=["lgbm", "extra_tree", "rf"],
        max_iter=12,
        starting_points="data",
        log_file_name="test/default/no_budget.txt",
        log_type="all",
    )
    automl.fit(X_train[:20], y_train[:20], estimator_list=["lgbm", "extra_tree", "rf"])
    # make sure that zero-shot config out of the search space does not degnerate to low cost init config
    assert automl.best_config_per_estimator["extra_tree"]["n_estimators"] > 4
    # make sure that the zero-shot config {} is not modified
    assert "criterion" not in automl.best_config_per_estimator["rf"]


@pytest.mark.parametrize("estimator", ["rf", "extra_tree", "lgbm", "xgboost"])
@pytest.mark.parametrize("task", ["regression", "classification"])
def test_suggested_config_changes_do_not_affect_later_suggestions(estimator, task):
    X = np.arange(40).reshape(20, 2)
    y = np.arange(20) if task == "regression" else np.arange(20) % 2
    configs = suggest_config(task, X, y, estimator, k=1)
    expected = deepcopy(configs)

    configs[0]["hyperparameters"]["n_estimators"] = 1

    assert suggest_config(task, X, y, estimator, k=1) == expected


def test_suggest_config_preserves_user_predictor():
    X = np.arange(40).reshape(20, 2)
    y = np.arange(20)
    predictor = {
        "version": "1.0.2",
        "meta_feature_names": ["NumberOfInstances"],
        "preprocessing": {"center": [0], "scale": [1]},
        "neighbors": [{"features": [20], "choice": [0, 1]}],
        "portfolio": [
            {
                "class": "rf",
                "hyperparameters": {"n_estimators": 10, "FLAML_sample_size": 100, "nested": {"values": [1, 2]}},
            },
            {"class": "rf", "hyperparameters": {}},
        ],
    }
    original = deepcopy(predictor)

    configs = suggest_config("regression", X, y, predictor)

    assert predictor == original
    assert "FLAML_sample_size" not in configs[0]["hyperparameters"]
    assert configs[1] == {"class": "rf", "hyperparameters": {}}
    configs[0]["hyperparameters"]["nested"]["values"].append(3)
    configs[1]["hyperparameters"]["n_estimators"] = 1
    assert predictor == original
    assert suggest_config("regression", X, y, predictor)[0]["hyperparameters"]["nested"]["values"] == [1, 2]


@pytest.mark.parametrize("task", ["Classifier", "Regressor"])
@pytest.mark.parametrize("learner", ["RandomForest", "ExtraTrees", "LGBM", "XGB"])
def test_flamlized_estimators_can_be_persisted(learner, task, tmp_path):
    estimator_class = getattr(flaml.default, learner + task)
    if isinstance(estimator_class, ImportError):
        pytest.skip(str(estimator_class))
    load_data = load_iris if task == "Classifier" else load_diabetes
    X, y = load_data(return_X_y=True, as_frame=True)
    if task == "Classifier":
        y = y.map({0: "a", 1: "b", 2: "c"})
    assert type(pickle.loads(pickle.dumps(estimator_class()))) is estimator_class

    estimator = estimator_class(n_estimators=10, n_jobs=1).fit(X, y)
    joblib.dump(estimator, tmp_path / "estimator.joblib")
    for loaded in (pickle.loads(pickle.dumps(estimator)), joblib.load(tmp_path / "estimator.joblib")):
        assert type(loaded) is estimator_class
        np.testing.assert_array_equal(loaded.predict(X), estimator.predict(X))


def test_flamlize_estimator_without_caller_frame(monkeypatch):
    def no_frame(depth):
        raise ValueError("call stack is not deep enough")

    monkeypatch.setattr("sys._getframe", no_frame)
    estimator_class = flamlize_estimator(SklearnExtraTreesClassifier, "extra_tree", "classification")
    assert issubclass(estimator_class, SklearnExtraTreesClassifier)


def test_user_flamlized_estimator_can_be_pickled():
    X, y = load_iris(return_X_y=True, as_frame=True)
    estimator = ExtraTreesClassifier(n_estimators=10, n_jobs=1).fit(X, y)
    loaded = pickle.loads(pickle.dumps(estimator))
    assert type(loaded) is ExtraTreesClassifier
    assert ExtraTreesClassifier is not flaml.default.ExtraTreesClassifier
    np.testing.assert_array_equal(loaded.predict(X), estimator.predict(X))


if __name__ == "__main__":
    test_build_portfolio("flaml/default")


@pytest.mark.parametrize("labels", [["no", "yes"], [1, 2], [False, True], ["a", "b", "c"]])
def test_xgboost_classes_are_the_original_labels(labels):
    from flaml.default import XGBClassifier

    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.rand(90, 2), columns=["x0", "x1"])
    y = pd.Series(np.array(labels)[(X["x0"] * len(labels)).astype(int)])
    classifier = XGBClassifier(n_estimators=5)
    # a second fit must not check the encoded labels against the classes of the first one
    first_labels = ["p", "q", "r"][: len(labels)]
    classifier.fit(X, pd.Series(np.array(first_labels)[(X["x1"] * len(labels)).astype(int)]))
    assert classifier.classes_.tolist() == first_labels
    classifier.fit(X, y)
    for fitted in (classifier, pickle.loads(pickle.dumps(classifier))):
        assert fitted.classes_.tolist() == labels
        most_likely = fitted.classes_[fitted.predict_proba(X).argmax(axis=1)]
        np.testing.assert_array_equal(most_likely, fitted.predict(X))
