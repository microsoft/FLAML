import pickle
import sys
import warnings
from copy import deepcopy
from test._artifact_paths import TEST_DATA_HOME, artifact_path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import fetch_california_housing, load_breast_cancer, load_diabetes, load_iris
from sklearn.ensemble import ExtraTreesClassifier as SklearnExtraTreesClassifier
from sklearn.model_selection import train_test_split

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
    classifier.fit(X, pd.Series(np.array(["p", "q"])[(X["x1"] > 0.5).astype(int)]))
    assert classifier.classes_.tolist() == ["p", "q"]
    classifier.fit(X, y)
    for fitted in (classifier, pickle.loads(pickle.dumps(classifier))):
        assert fitted.classes_.tolist() == labels
        most_likely = fitted.classes_[fitted.predict_proba(X).argmax(axis=1)]
        np.testing.assert_array_equal(most_likely, fitted.predict(X))


def test_xgboost_can_be_calibrated_with_string_labels():
    from flaml.default import XGBClassifier

    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.rand(90, 2), columns=["x0", "x1"])
    y = pd.Series(np.where(X["x0"] > 0.5, "yes", "no"))
    calibrated = CalibratedClassifierCV(XGBClassifier(n_estimators=5), cv=3).fit(X, y)
    assert (calibrated.predict(X) == y).mean() > 0.9
