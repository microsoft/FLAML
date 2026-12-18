import copy
import inspect
import sys
import time
from numbers import Real
from typing import Any, Optional

import numpy as np

from flaml import tune
from flaml.automl.logger import logger
from flaml.automl.ml import compute_estimator, train_estimator
from flaml.automl.spark import DataFrame, Series, psDataFrame, psSeries
from flaml.automl.time_series.ts_data import TimeSeriesDataset

try:
    from flaml.fabric.autofe import parse_autofe_config
except ImportError:
    parse_autofe_config = None


def _bounded_logistic_c(strength, domain):
    from flaml.tune.space import sample

    if isinstance(domain, sample.Categorical):
        upper = max(domain.categories, key=lambda c: 1.0 if c == "deprecated" else c)
    elif isinstance(domain, sample.Integer):
        sampler = domain.get_sampler()
        upper = domain.upper // sampler.q * sampler.q if isinstance(sampler, sample.Quantized) else domain.upper - 1
    else:
        upper = domain.upper if isinstance(domain, sample.Float) else domain
    # The native C sentinel selects the default alpha of 1 in a C-only search.
    bound = 1.0 if upper == "deprecated" else upper
    if not isinstance(bound, Real) or not bound > 0:
        raise ValueError("Converting alpha requires a positive upper bound for C.")
    if isinstance(domain, sample.Float) and bound == np.inf and strength <= 1 / sys.float_info.max:
        raise ValueError("An unbounded C domain requires a finite reciprocal of alpha.")
    # Use the exact endpoint to avoid rounding 1 / (1 / C_max) above the bound.
    if strength <= 1.0 / bound:
        return upper
    if strength == 1 and isinstance(domain, sample.Categorical) and "deprecated" in domain.categories:
        return "deprecated"
    return _reciprocal_strength(strength, domain)


def _reciprocal_strength(value, domain):
    from flaml.tune.space import sample

    # Invert rational inputs before converting to float.
    reciprocal = float(1 / value)
    # Recover exact choices and endpoints when rounding shifts 1 / (1 / 49) above 49.
    if isinstance(domain, sample.Integer) and np.isfinite(reciprocal):
        nearest = round(reciprocal)
        if reciprocal == nearest or (nearest and 1.0 / nearest == value):
            return nearest
    else:
        choices = (
            (domain.lower, domain.upper)
            if isinstance(domain, sample.Float)
            else getattr(domain, "categories", [domain])
        )
        for choice in choices:
            if isinstance(choice, Real) and (choice == reciprocal or (choice and 1.0 / choice == value)):
                return choice
    return reciprocal


class SearchState:
    @property
    def search_space(self):
        return self._search_space_domain

    @property
    def estimated_cost4improvement(self):
        return max(
            self.time_best_found - self.time_best_found_old,
            self.total_time_used - self.time_best_found,
        )

    def valid_starting_point_one_dim(self, value_one_dim, domain_one_dim):
        from flaml.tune.space import sample

        """
            For each hp in the starting point, check the following 3 conditions:
            (1) If the type of the starting point does not match the required type in search space, return false
            (2) If the starting point is not in the required search space, return false
            (3) If the search space is a value instead of domain, and the value is not equal to the starting point
            Notice (2) include the case starting point not in user specified search space custom_hp
        """
        if isinstance(domain_one_dim, sample.Domain):
            renamed_type = list(inspect.signature(domain_one_dim.is_valid).parameters.values())[0].annotation
            type_match = (
                renamed_type is Any
                or isinstance(value_one_dim, renamed_type)
                or (renamed_type is float and isinstance(value_one_dim, int))
            )
            if not (type_match and domain_one_dim.is_valid(value_one_dim)):
                return False
        elif value_one_dim != domain_one_dim:
            return False
        return True

    def valid_starting_point(self, starting_point, search_space):
        return all(
            name in search_space and self.valid_starting_point_one_dim(value, search_space[name].get("domain"))
            for name, value in starting_point.items()
            if name != "FLAML_sample_size"
        )

    def __init__(
        self,
        learner_class,
        data,
        task,
        starting_point=None,
        period=None,
        custom_hp=None,
        max_iter=None,
        budget=None,
        featurization="off",
        estimator_name=None,
    ):
        self.init_eci = learner_class.cost_relative2lgbm() if budget >= 0 else 1
        self._search_space_domain = {}
        self.init_config = None
        self.low_cost_partial_config = {}
        self.cat_hp_cost = {}

        self.ls_ever_converged = False
        self.learner_class = learner_class
        self._budget = budget

        if task.is_ts_forecast():
            data_size = data.train_data.shape
            search_space = learner_class.search_space(data=data, task=task, pred_horizon=period)
        else:
            data_size = data.shape
            search_space = learner_class.search_space(data_size=data_size, task=task)

        self.data_size = data_size
        feature_space = {}
        if parse_autofe_config is not None:
            feature_space = parse_autofe_config(featurization, data, task, learner_class, estimator_name=estimator_name)
            search_space.update(feature_space)
        elif featurization != "off":
            raise ImportError("AutoFE is unavailable. Install flaml[autofe] to enable featurization.")

        if custom_hp is not None:
            search_space.update(custom_hp)
        logistic_alpha = False
        logistic_c = False
        logistic = False
        fixed_penalty = False
        unregularized = False
        one_shot = max_iter is not None and 0 < max_iter <= 1
        if "alpha" in search_space or "penalty" in search_space or "C" in search_space:
            from flaml.automl.model import _SKLEARN_RELEASE, LRL1Classifier, LRL2Classifier
            from flaml.config import RANDOM_SEED
            from flaml.tune.space import sample

            logistic = issubclass(learner_class, (LRL1Classifier, LRL2Classifier))
            penalty = search_space.get("penalty", {}).get("domain")
            singleton = isinstance(penalty, sample.Categorical) and len(penalty.categories) == 1
            if singleton:
                penalty = penalty.categories[0]
            fixed_penalty = logistic and _SKLEARN_RELEASE >= (1, 8) and penalty in ("l1", "l2")
            if fixed_penalty:
                search_space["penalty"] = {**search_space["penalty"], "init_value": penalty}
            supports_alpha = logistic and _SKLEARN_RELEASE >= (1, 10)
            unregularized = supports_alpha and singleton and penalty is None
            if unregularized and one_shot and starting_point:
                first = starting_point[0] if isinstance(starting_point, list) else starting_point
                unregularized = AutoMLState.sanitize(first).get("penalty") is None
            if unregularized:
                search_space["penalty"] = {**search_space["penalty"], "init_value": None}
                for name in ("C", "alpha", "l1_ratio"):
                    search_space.pop(name, None)
            c_domain = search_space.get("C", {}).get("domain")
            logistic_c = supports_alpha and c_domain is not None
            logistic_alpha = supports_alpha and search_space.get("alpha", {}).get("domain") is not None
            if logistic_alpha:
                search_space.pop("C", None)
                # Replace C's initial point so search and retraining never start with an empty config.
                alpha = search_space["alpha"].copy()
                domain = alpha["domain"]
                if not isinstance(domain, sample.Domain):
                    alpha["init_value"] = alpha["low_cost_init_value"] = domain
                elif alpha.get("init_value") is None:
                    initial = alpha.get("low_cost_init_value")
                    alpha["init_value"] = initial if initial is not None else domain.sample(random_state=RANDOM_SEED)
                search_space["alpha"] = alpha
        if not feature_space:
            search_space = {name: space for name, space in search_space.items() if not name.startswith("fe.")}
        elif featurization == "force":
            for name, space in (custom_hp or {}).items():
                if name.startswith("fe."):
                    domain = space.get("domain")
                    choices = getattr(domain, "categories", [domain])
                    if any(value is None or value == "null" for value in choices):
                        raise ValueError(f"AutoFE custom choices are incompatible with force mode: {name}")

        def normalize_starting_point(point):
            point = AutoMLState.sanitize(point)
            if (
                logistic
                and _SKLEARN_RELEASE >= (1, 10)
                and one_shot
                and point.get("l1_ratio") is not None
                and isinstance(penalty, sample.Categorical)
                and "elasticnet" in penalty.categories
            ):
                point.setdefault("penalty", "elasticnet")
            if fixed_penalty:
                point.setdefault("penalty", penalty)
                if point["penalty"] in ("l1", "l2"):
                    point.pop("l1_ratio", None)
            if unregularized and point.setdefault("penalty", None) is None:
                for name in ("C", "alpha", "l1_ratio"):
                    point.pop(name, None)
            if (logistic_alpha or (logistic_c and not one_shot)) and point.get("C") == "deprecated":
                point.pop("C")
                point.setdefault("alpha", 1)
            if logistic_alpha:
                if "C" in point:
                    c = point.pop("C")
                    if not isinstance(c, Real) or not c > 0:
                        raise ValueError("C must be positive.")
                    point.setdefault("alpha", _reciprocal_strength(c, alpha["domain"]))
                point.setdefault("alpha", alpha["init_value"])
            elif logistic_c and ("alpha" in point or point.get("C") == np.inf):
                strength = point.pop("alpha", 0.0)
                if not isinstance(strength, Real) or not 0 <= strength < np.inf:
                    raise ValueError("alpha must be finite and nonnegative.")
                point["C"] = _bounded_logistic_c(strength, c_domain)
            disabled = [name for name in point if name.startswith("fe.") and name not in search_space]
            if disabled:
                logger.warning(
                    "Ignoring unsupported AutoFE starting-point choices with featurization=%s.", featurization
                )
                point = {name: value for name, value in point.items() if name not in disabled}
            if featurization == "force":
                invalid = [
                    name
                    for name, value in point.items()
                    if name.startswith("fe.")
                    and name in search_space
                    and not self.valid_starting_point_one_dim(value, search_space[name].get("domain"))
                ]
                if invalid:
                    raise ValueError(f"AutoFE starting choices are incompatible with force mode: {invalid}")
            return point

        if isinstance(starting_point, dict):
            starting_point = normalize_starting_point(starting_point)
            if max_iter > 1 and not self.valid_starting_point(starting_point, search_space):
                # If the number of iterations is larger than 1, remove invalid point
                logger.warning(f"Starting point {starting_point} removed because it is outside of the search space")
                starting_point = None
        elif isinstance(starting_point, list):
            starting_point = [normalize_starting_point(x) for x in starting_point]
            if max_iter > len(starting_point):
                # If the number of starting points is no smaller than max iter, avoid the checking
                starting_point_len = len(starting_point)
                starting_point = [x for x in starting_point if self.valid_starting_point(x, search_space)]
                if starting_point_len > len(starting_point):
                    logger.warning(
                        "Starting points outside of the search space are removed. "
                        f"Remaining starting points for {learner_class}: {starting_point}"
                    )
                starting_point = starting_point or None

        if fixed_penalty:
            # One-shot starting points can override a fixed penalty with elastic net.
            points = starting_point if isinstance(starting_point, list) else [starting_point or {}]
            if all(point.get("penalty", penalty) in ("l1", "l2") for point in points):
                search_space.pop("l1_ratio", None)

        for name, space in search_space.items():
            assert "domain" in space, f"{name}'s domain is missing in the search space spec {space}"
            if space["domain"] is None:
                # don't search this hp
                continue
            self._search_space_domain[name] = space["domain"]

            if "low_cost_init_value" in space:
                self.low_cost_partial_config[name] = space["low_cost_init_value"]
            if "cat_hp_cost" in space:
                self.cat_hp_cost[name] = space["cat_hp_cost"]
            # if a starting point is provided, set the init config to be
            # the starting point provided
            if isinstance(starting_point, dict) and starting_point.get(name) is not None:
                if self.init_config is None:
                    self.init_config = {}
                self.init_config[name] = starting_point[name]
            elif (
                not isinstance(starting_point, list)
                and "init_value" in space
                and self.valid_starting_point_one_dim(space["init_value"], space["domain"])
            ):
                if self.init_config is None:
                    self.init_config = {}
                self.init_config[name] = space["init_value"]

        if isinstance(starting_point, list):
            for point in starting_point:
                for name, space in search_space.items():
                    if (
                        name.startswith("fe.")
                        and "init_value" in space
                        and self.valid_starting_point_one_dim(space["init_value"], space["domain"])
                    ):
                        point.setdefault(name, space["init_value"])
            self.init_config = starting_point
        else:
            if logistic and _SKLEARN_RELEASE >= (1, 8) and max_iter == 1 and starting_point:
                # As with list inputs, keep one-shot solver and penalty overrides even outside the search space.
                overrides = {k: starting_point[k] for k in ("solver", "penalty", "l1_ratio") if k in starting_point}
                if overrides:
                    self.init_config = {**(self.init_config or {}), **overrides}
            self.init_config = [] if self.init_config is None else [self.init_config]

        if logistic and _SKLEARN_RELEASE >= (1, 10) and one_shot:
            fixed = {k: v for k, v in self._search_space_domain.items() if not isinstance(v, sample.Domain)}
            if fixed:
                self.init_config = [{**fixed, **point} for point in self.init_config or [{}]]
            for point in self.init_config:
                # The penalty determines whether the learner can use a ratio.
                for name in ("penalty", "l1_ratio"):
                    if name == "l1_ratio" and point.get("penalty", "deprecated") in ("l1", "l2", None):
                        point.pop(name, None)
                        continue
                    domain = self._search_space_domain.get(name)
                    if name not in point and isinstance(domain, sample.Domain):
                        settings = search_space[name]
                        for key in ("init_value", "low_cost_init_value"):
                            if key in settings and self.valid_starting_point_one_dim(settings[key], domain):
                                point[name] = settings[key]
                                break
                        else:
                            point[name] = domain.sample(random_state=RANDOM_SEED)

        self._hp_names = list(self._search_space_domain.keys())
        self.search_alg = None
        self.best_config = None
        self.best_result = None
        self.best_loss = self.best_loss_old = np.inf
        self.total_time_used = 0
        self.total_iter = 0
        self.base_eci = None
        self.time_best_found = self.time_best_found_old = 0
        self.time2eval_best = 0
        self.time2eval_best_old = 0
        self.trained_estimator = None
        self.sample_size = None
        self.trial_time = 0

    def update(self, result, time_used, *, retain_trial_model=False):
        if result:
            config = result["config"]
            if config and "FLAML_sample_size" in config:
                self.sample_size = config["FLAML_sample_size"]
            else:
                self.sample_size = self.data_size[0]
            obj = result["val_loss"]
            metric_for_logging = result["metric_for_logging"]
            time2eval = result["time_total_s"]
            trained_estimator = result["trained_estimator"]
            del result["trained_estimator"]  # free up RAM
            n_iter = (
                trained_estimator
                and hasattr(trained_estimator, "ITER_HP")
                and trained_estimator.params.get(trained_estimator.ITER_HP)
            )
            if n_iter:
                if "ml" in config:
                    config["ml"][trained_estimator.ITER_HP] = n_iter
                else:
                    config[trained_estimator.ITER_HP] = n_iter
        else:
            obj, time2eval, trained_estimator = np.inf, 0.0, None
            metric_for_logging = config = None
        self.trial_model = trained_estimator if retain_trial_model else None
        self.trial_time = time2eval
        self.total_time_used += time_used if self._budget >= 0 else 1
        self.total_iter += 1

        if self.base_eci is None:
            self.base_eci = time_used
        if (obj is not None) and (obj < self.best_loss):
            self.best_loss_old = self.best_loss if self.best_loss < np.inf else 2 * obj
            self.best_loss = obj
            self.best_result = result
            self.time_best_found_old = self.time_best_found
            self.time_best_found = self.total_time_used
            self.iter_best_found = self.total_iter
            self.best_config = config
            self.best_config_sample_size = self.sample_size
            self.best_config_train_time = time_used
            if time2eval:
                self.time2eval_best_old = self.time2eval_best
                self.time2eval_best = time2eval
            if self.trained_estimator and trained_estimator and self.trained_estimator != trained_estimator:
                self.trained_estimator.cleanup()
            if trained_estimator:
                self.trained_estimator = trained_estimator
        elif trained_estimator and not retain_trial_model:
            trained_estimator.cleanup()
        self.metric_for_logging = metric_for_logging
        self.val_loss, self.config = obj, config

    def get_hist_config_sig(self, sample_size, config):
        config_values = tuple(config[k] for k in self._hp_names if k in config)
        config_sig = str(sample_size) + "_" + str(config_values)
        return config_sig

    def est_retrain_time(self, retrain_sample_size):
        assert self.best_config_sample_size is not None, "need to first get best_config_sample_size"
        return self.time2eval_best * retrain_sample_size / self.best_config_sample_size


class AutoMLState:
    def prepare_sample_train_data(self, sample_size: int):
        sampled_weight = groups = None
        if sample_size <= self.data_size[0]:
            if isinstance(self.X_train, TimeSeriesDataset):
                sampled_X_train = copy.copy(self.X_train)
                sampled_X_train.train_data = self.X_train.train_data.iloc[-sample_size:]
                sampled_y_train = None
            else:
                if isinstance(self.X_train, (DataFrame, psDataFrame)):
                    sampled_X_train = self.X_train.iloc[:sample_size]
                else:
                    sampled_X_train = self.X_train[:sample_size]
                if isinstance(self.y_train, (Series, psSeries)):
                    sampled_y_train = self.y_train.iloc[:sample_size]
                else:
                    sampled_y_train = self.y_train[:sample_size]
            weight = self.fit_kwargs.get(
                "sample_weight"
            )  # NOTE: _prepare_sample_train_data is before kwargs is updated to fit_kwargs_by_estimator
            if weight is not None:
                sampled_weight = (
                    weight.iloc[:sample_size] if isinstance(weight, (Series, psSeries)) else weight[:sample_size]
                )
            if self.groups is not None:
                groups = (
                    self.groups.iloc[:sample_size]
                    if isinstance(self.groups, (Series, psSeries))
                    else self.groups[:sample_size]
                )
        else:
            sampled_X_train = self.X_train_all
            sampled_y_train = self.y_train_all
            if (
                "sample_weight" in self.fit_kwargs
            ):  # NOTE: _prepare_sample_train_data is before kwargs is updated to fit_kwargs_by_estimator
                sampled_weight = self.sample_weight_all
            if self.groups is not None:
                groups = self.groups_all
        return sampled_X_train, sampled_y_train, sampled_weight, groups

    @staticmethod
    def _compute_with_config_base(
        config_w_resource: dict,
        state: "AutoMLState",
        estimator: str,
        is_report: bool = True,
    ) -> dict:
        if "FLAML_sample_size" in config_w_resource:
            sample_size = int(config_w_resource["FLAML_sample_size"])
        else:
            sample_size = state.data_size[0]

        this_estimator_kwargs = state.fit_kwargs_by_estimator.get(
            estimator
        ).copy()  # NOTE: _compute_with_config_base is after kwargs is updated to fit_kwargs_by_estimator
        (
            sampled_X_train,
            sampled_y_train,
            sampled_weight,
            groups,
        ) = state.task.prepare_sample_train_data(state, sample_size)
        if sampled_weight is not None:
            weight = this_estimator_kwargs["sample_weight"]
            this_estimator_kwargs["sample_weight"] = sampled_weight
        if groups is not None:
            this_estimator_kwargs["groups"] = groups
        config = config_w_resource.copy()
        if "FLAML_sample_size" in config:
            del config["FLAML_sample_size"]
        budget = (
            None
            if state.time_budget < 0
            else (
                state.time_budget - state.time_from_start
                if sample_size == state.data_size[0]
                else (state.time_budget - state.time_from_start) / 2 * sample_size / state.data_size[0]
            )
        )

        try:
            (
                trained_estimator,
                val_loss,
                metric_for_logging,
                _,
                pred_time,
            ) = compute_estimator(
                sampled_X_train,
                sampled_y_train,
                state.X_val,
                state.y_val,
                state.weight_val,
                state.groups_val,
                state.train_time_limit if budget is None else min(budget, state.train_time_limit or np.inf),
                state.kf,
                config,
                state.task,
                estimator,
                state.eval_method,
                state.metric,
                state.best_loss,
                state.n_jobs,
                state.learner_classes.get(estimator),
                state.cv_score_agg_func,
                state.log_training_metric,
                this_estimator_kwargs,
                state.free_mem_ratio,
            )
        except ValueError as exc:
            if parse_autofe_config is None:
                raise
            from flaml.fabric.autofe import AutoFEIncompatibleDataError

            if not isinstance(exc, AutoFEIncompatibleDataError):
                raise
            logger.warning("AutoFE candidate rejected for %s: %s", estimator, exc)
            trained_estimator, val_loss, pred_time = None, np.inf, 0.0
            metric_for_logging = {"val_loss": np.inf}
        if trained_estimator is not None and state.retrain_final and not state.model_history:
            trained_estimator.cleanup()

        result = {
            "pred_time": pred_time,
            "wall_clock_time": time.time() - state._start_time_flag,
            "metric_for_logging": metric_for_logging,
            "val_loss": val_loss,
            "trained_estimator": trained_estimator,
        }
        if sampled_weight is not None:
            this_estimator_kwargs["sample_weight"] = weight
        if is_report is True:
            tune.report(**result)
        return result

    @classmethod
    def sanitize(cls, config: dict) -> dict:
        """Make a config ready for passing to estimator."""
        config = config.get("ml", config).copy()
        config.pop("FLAML_sample_size", None)
        config.pop("learner", None)
        config.pop("_choice_", None)
        return config

    def _train_with_config(
        self,
        estimator: str,
        config_w_resource: dict,
        sample_size: Optional[int] = None,
        is_retrain: bool = False,
    ):
        if sample_size is None:
            sample_size = config_w_resource.get("FLAML_sample_size", self.data_size_full)
        config = AutoMLState.sanitize(config_w_resource)

        this_estimator_kwargs = self.fit_kwargs_by_estimator.get(
            estimator
        ).copy()  # NOTE: _train_with_config is after kwargs is updated to fit_kwargs_by_estimator
        sampling_state = self
        if isinstance(self.X_train_all, TimeSeriesDataset) and sample_size > self.data_size[0]:
            sampling_state = copy.copy(self)
            sampling_state.X_train = self.X_train_all
        (
            sampled_X_train,
            sampled_y_train,
            sampled_weight,
            groups,
        ) = self.task.prepare_sample_train_data(sampling_state, sample_size)
        if isinstance(sampled_X_train, TimeSeriesDataset):
            sampled_X_train = copy.copy(sampled_X_train)
            sampled_X_train.test_data = sampled_X_train.train_data.iloc[:0].copy()
        if sampled_weight is not None:
            weight = this_estimator_kwargs[
                "sample_weight"
            ]  # NOTE: _train_with_config is after kwargs is updated to fit_kwargs_by_estimator
            this_estimator_kwargs[
                "sample_weight"
            ] = sampled_weight  # NOTE: _train_with_config is after kwargs is updated to fit_kwargs_by_estimator
        if groups is not None:
            this_estimator_kwargs[
                "groups"
            ] = groups  # NOTE: _train_with_config is after kwargs is updated to fit_kwargs_by_estimator
        this_estimator_kwargs.update({"is_retrain": is_retrain})
        budget = None if self.time_budget < 0 else self.time_budget - self.time_from_start
        estimator, train_time = train_estimator(
            X_train=sampled_X_train,
            y_train=sampled_y_train,
            config_dic=config,
            task=self.task,
            estimator_name=estimator,
            n_jobs=self.n_jobs,
            estimator_class=self.learner_classes.get(estimator),
            budget=budget,
            fit_kwargs=this_estimator_kwargs,  # NOTE: _train_with_config is after kwargs is updated to fit_kwargs_by_estimator
            eval_metric=self.metric if hasattr(self, "metric") else "train_time",
            free_mem_ratio=self.free_mem_ratio,
        )

        if sampled_weight is not None:
            this_estimator_kwargs[
                "sample_weight"
            ] = weight  # NOTE: _train_with_config is after kwargs is updated to fit_kwargs_by_estimator

        return estimator, train_time
