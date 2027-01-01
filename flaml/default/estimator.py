import sys
from copy import copy
from functools import wraps

import numpy as np

from flaml.automl._lightgbm_compat import patch_lightgbm_sklearn_validation
from flaml.automl.task.task import CLASSIFICATION

from .suggest import preprocess_and_suggest_hyperparams

DEFAULT_LOCATION = "default_location"


class _EstimatorSnapshot:
    """The params of a nested estimator, which can be edited in place through the reference kept to it."""

    def __init__(self, estimator):
        self.estimator = estimator
        self.params = _snapshot(estimator.get_params(deep=False))


def _snapshot(value):
    """Copy the containers in a param value, so that editing them in place can be noticed."""
    if hasattr(value, "get_params") and not isinstance(value, type):
        return _EstimatorSnapshot(value)
    if type(value) in (list, tuple):
        return type(value)(_snapshot(v) for v in value)
    if type(value) is dict:
        return {k: _snapshot(v) for k, v in value.items()}
    return value.copy() if isinstance(value, np.ndarray) else value


def _is_same(a, b):
    """Check whether two param values are the same, nan included."""
    if isinstance(b, _EstimatorSnapshot):
        return a is b.estimator and _is_same(a.get_params(deep=False), b.params)
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    if type(a) in (list, tuple):
        return len(a) == len(b) and all(map(_is_same, a, b))
    if type(a) is dict:
        return a.keys() == b.keys() and all(_is_same(v, b[k]) for k, v in a.items())
    if isinstance(a, np.ndarray):
        return a.dtype == b.dtype and a.shape == b.shape and _is_same(a.tolist(), b.tolist())
    try:
        return bool(a == b or (a != a and b != b))
    except ValueError:  # e.g. dataframes
        return False


def _get_changed(params, reference):
    return {k: v for k, v in params.items() if k not in reference or not _is_same(v, reference[k])}


def flamlize_estimator(super_class, name: str, task: str, alternatives=None):
    """Enhance an estimator class with flaml's data-dependent default hyperparameter settings.

    Example:

    ```python
    import sklearn.ensemble as ensemble
    RandomForestRegressor = flamlize_estimator(
        ensemble.RandomForestRegressor, "rf", "regression"
    )
    ```

    Args:
        super_class: an scikit-learn compatible estimator class.
        name: a str of the estimator's name.
        task: a str of the task type.
        alternatives: (Optional) a list for alternative estimator names. For example,
            ```[("max_depth", 0, "xgboost")]``` means if the "max_depth" is set to 0
            in the constructor, then look for the learned defaults for estimator "xgboost".

    To pickle the estimators, assign the returned class at the top level of the module that calls
    this function, to a variable with the same name as `super_class`. To load them from another
    script, make that call in an importable module rather than in `__main__`.
    When using `cloudpickle` to send the estimators to workers, make sure the module can be imported
    there, or call `cloudpickle.register_pickle_by_value(module)` before saving.
    """

    class EstimatorClass(super_class):
        """**Enhanced with flaml's data-dependent default hyperparameter settings.**"""

        # the params before and after the last fit (or at init), to tell its changes from the ones made by the user
        _params_before_fit = {}
        _params_after_fit = None

        @wraps(super_class.__init__)
        def __init__(self, **params):
            if DEFAULT_LOCATION in params:
                self._default_location = params.pop(DEFAULT_LOCATION)
            else:
                self._default_location = None
            self._params = params
            super().__init__(**params)
            # compare with the params at init until the first fit, to notice the attributes edited before it
            try:
                self._params_before_fit = self._read_params()
            except AttributeError:  # a subclass sets its own params after calling this
                return
            self._params_after_fit = _snapshot(self._params_before_fit)

        @wraps(super_class.set_params)
        def set_params(self, **params):
            if DEFAULT_LOCATION in params:
                self._default_location = params.pop(DEFAULT_LOCATION)
            super().set_params(**params)
            # a nested key like estimator__max_depth changes the nested estimator, not a param of this one
            self._params = {**self._params, **{k: v for k, v in params.items() if "__" not in k}}
            if self._params_after_fit is not None:
                # forget the snapshot of every param set here, the nested estimator included,
                # so that it counts as changed by the user
                changed = {k.split("__", 1)[0] for k in params}
                self._params_after_fit = {k: v for k, v in self._params_after_fit.items() if k not in changed}
            return self

        def _read_params(self):
            """Get the current params without drawing from random_state, which xgboost's get_params does."""
            if "random_state" not in vars(self):
                return self.get_params(deep=False)
            view = copy(self)
            view.random_state = None
            params = view.get_params(deep=False)
            if "random_state" in params:
                params["random_state"] = self.random_state
            return params

        def _get_own_params(self):
            """Get the params without the changes made by fit, and the ones the user changed after it."""
            params = self._read_params()
            if self._params_after_fit is None:
                return params, {}
            edited = _get_changed(params, self._params_after_fit)
            return {**self._params_before_fit, **edited}, edited

        if hasattr(super_class, "__sklearn_clone__"):  # scikit-learn >= 1.3

            def __sklearn_clone__(self):
                # the changes made by fit belong to its data
                own_params, edited = self._get_own_params()
                if isinstance(own_params.get("random_state"), (np.random.RandomState, np.random.Generator)):
                    # xgboost clones a random generator as a seed drawn from it
                    own_params["random_state"] = self.get_params(deep=False)["random_state"]
                unfitted = copy(self)
                unfitted.get_params = lambda deep=True: own_params
                cloned = super(EstimatorClass, unfitted).__sklearn_clone__()
                # clone passes every param to __init__, keep only the ones set by the user
                cloned._params = {k: v for k, v in cloned._params.items() if k in self._params or k in edited}
                cloned._default_location = self._default_location
                return cloned

        if isinstance(getattr(super_class, "classes_", None), property):
            _original_classes = None

            @property
            def classes_(self):
                """The class labels given to fit, in the order of the columns of predict_proba."""
                # xgboost is fitted with encoded labels, and reads its own classes_ to check them
                return super().classes_ if self._original_classes is None else self._original_classes

        # @classmethod
        # @wraps(super_class._get_param_names)
        # def _get_param_names(cls):
        #     return super_class._get_param_names() if hasattr(super_class, "_get_param_names") else []

        def suggest_hyperparams(self, X, y):
            """Suggest hyperparameters.

            Example:

            ```python
            from flaml.default import LGBMRegressor

            estimator = LGBMRegressor()
            hyperparams, estimator_name, X_transformed, y_transformed = estimator.fit(X_train, y_train)
            print(hyperparams)
            ```

            Args:
                X: A dataframe of training data in shape n*m.
                y: A series of labels in shape n*1.

            Returns:
                hyperparams: A dict of the hyperparameter configurations.
                estimator_name: A str of the underlying estimator name, e.g., 'xgb_limitdepth'.
                X_transformed: the preprocessed X.
                y_transformed: the preprocessed y.
            """
            estimator_name = name
            if alternatives:
                for alternative in alternatives:
                    if self._params.get(alternative[0]) == alternative[1]:
                        estimator_name = alternative[2]
                        break
            estimator_name = (
                "choose_xgb"
                if (estimator_name == "xgb_limitdepth" and "max_depth" not in self._params)
                else estimator_name
            )
            (
                hyperparams,
                estimator_class,
                X_transformed,
                y_transformed,
                self._feature_transformer,
                self._label_transformer,
            ) = preprocess_and_suggest_hyperparams(task, X, y, estimator_name, self._default_location)
            assert estimator_class == super_class
            hyperparams.update(self._params)
            return hyperparams, estimator_name, X_transformed, y_transformed

        @wraps(super_class.fit)
        def fit(self, X, y, *args, **params):
            own_params, edited = self._get_own_params()
            self._params = {**self._params, **edited}
            try:
                return self._fit_suggested(X, y, own_params, *args, **params)
            finally:
                self._params_before_fit = own_params
                self._params_after_fit = _snapshot(self._read_params())

        def _fit_suggested(self, X, y, own_params, *args, **params):
            hyperparams, estimator_name, X, y_transformed = self.suggest_hyperparams(X, y)
            # undo the changes of an earlier fit, they belong to its suggestion
            current_params = self._read_params()
            for k in current_params.keys() - own_params.keys():
                vars(self).pop(k, None)
                for extra_params in ("kwargs", "_other_params"):  # xgboost, lightgbm
                    vars(self).get(extra_params, {}).pop(k, None)
            # xgboost passes the params to the booster of the earlier fit, which is about to be replaced,
            # and it can refuse them, e.g. binary:logistic next to the base scores of a multiclass fit
            has_booster = "_Booster" in vars(self)
            booster = vars(self).pop("_Booster", None)
            try:
                super().set_params(**{**_get_changed(own_params, current_params), **hyperparams})
            finally:
                if has_booster:
                    self._Booster = booster
            self._original_classes = None

            # Transform eval_set if present
            if "eval_set" in params and params["eval_set"] is not None:
                transformed_eval_set = []
                for eval_X, eval_y in params["eval_set"]:
                    # Transform features
                    eval_X_transformed = self._feature_transformer.transform(eval_X)
                    # Transform labels if applicable
                    if self._label_transformer and estimator_name in [
                        "rf",
                        "extra_tree",
                        "xgboost",
                        "xgb_limitdepth",
                        "choose_xgb",
                    ]:
                        eval_y_transformed = self._label_transformer.transform(eval_y)
                        transformed_eval_set.append((eval_X_transformed, eval_y_transformed))
                    else:
                        transformed_eval_set.append((eval_X_transformed, eval_y))
                params["eval_set"] = transformed_eval_set

            if self._label_transformer and estimator_name in [
                "rf",
                "extra_tree",
                "xgboost",
                "xgb_limitdepth",
                "choose_xgb",
            ]:
                # rf and et have trouble in handling boolean labels; xgboost requires integer labels
                fitted = super().fit(X, y_transformed, *args, **params)
                # if hasattr(self, "_classes"):
                #     self._classes = self._label_transformer.classes_
                # else:
                try:
                    self.classes_ = self._label_transformer.classes_
                except AttributeError:
                    # xgboost 2: classes_ is a read-only property
                    if "xgb" not in estimator_name:
                        raise
                    self._original_classes = self._label_transformer.classes_
                if "xgb" not in estimator_name:
                    # rf and et would do inverse transform automatically; xgb doesn't
                    self._label_transformer = None
            else:
                # lgbm doesn't need label transformation except for non-str/num labels
                try:
                    fitted = super().fit(X, y, *args, **params)
                    self._label_transformer = None
                except ValueError:
                    # Unknown label type: 'unknown'
                    fitted = super().fit(X, y_transformed, *args, **params)
                    self._classes = self._label_transformer.classes_
            return fitted

        @wraps(super_class.predict)
        def predict(self, X, *args, **params):
            # lightgbm's classifier and sklearn's forest classifiers implement predict() by
            # calling self.predict_proba(), which already transforms X.
            if name not in ("lgbm", "rf", "extra_tree") or task not in CLASSIFICATION:
                X = self._feature_transformer.transform(X)
            y_pred = super().predict(X, *args, **params)
            if self._label_transformer and y_pred.ndim == 1:
                y_pred = self._label_transformer.inverse_transform(y_pred)
            return y_pred

        if hasattr(super_class, "predict_proba"):

            @wraps(super_class.predict_proba)
            def predict_proba(self, X, *args, **params):
                X_test = self._feature_transformer.transform(X)
                y_pred = super().predict_proba(X_test, *args, **params)
                return y_pred

    EstimatorClass.__doc__ += " " + super_class.__doc__
    EstimatorClass.__name__ = EstimatorClass.__qualname__ = super_class.__name__
    # pickle looks up the class by name in the module that calls this function, as for namedtuple
    try:
        EstimatorClass.__module__ = sys._getframe(1).f_globals.get("__name__", __name__)
    except (AttributeError, ValueError):  # no Python caller frame
        pass
    return EstimatorClass


try:
    import sklearn.ensemble as ensemble
except ImportError:
    RandomForestClassifier = RandomForestRegressor = ExtraTreesClassifier = ExtraTreesRegressor = ImportError(
        "Using flaml.default.* requires scikit-learn."
    )
else:
    RandomForestRegressor = flamlize_estimator(ensemble.RandomForestRegressor, "rf", "regression")
    RandomForestClassifier = flamlize_estimator(ensemble.RandomForestClassifier, "rf", "classification")
    ExtraTreesRegressor = flamlize_estimator(ensemble.ExtraTreesRegressor, "extra_tree", "regression")
    ExtraTreesClassifier = flamlize_estimator(ensemble.ExtraTreesClassifier, "extra_tree", "classification")

try:
    import lightgbm
except ImportError:
    LGBMRegressor = LGBMClassifier = ImportError("Using flaml.default.LGBM* requires lightgbm.")
else:
    patch_lightgbm_sklearn_validation()
    LGBMRegressor = flamlize_estimator(lightgbm.LGBMRegressor, "lgbm", "regression")
    LGBMClassifier = flamlize_estimator(lightgbm.LGBMClassifier, "lgbm", "classification")

try:
    import xgboost
except ImportError:
    XGBClassifier = XGBRegressor = ImportError("Using flaml.default.XGB* requires xgboost.")
else:
    XGBRegressor = flamlize_estimator(
        xgboost.XGBRegressor,
        "xgb_limitdepth",
        "regression",
        [("max_depth", 0, "xgboost")],
    )
    XGBClassifier = flamlize_estimator(
        xgboost.XGBClassifier,
        "xgb_limitdepth",
        "classification",
        [("max_depth", 0, "xgboost")],
    )
    # if hasattr(xgboost.XGBRegressor, "_get_param_names"):
    #     XGBRegressor._get_param_names = xgboost.XGBRegressor._get_param_names
    #     XGBClassifier._get_param_names = xgboost.XGBClassifier._get_param_names
