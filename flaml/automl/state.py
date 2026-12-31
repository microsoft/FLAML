import copy
import inspect
import time
from typing import Any, Optional

import numpy as np

from flaml import tune
from flaml.automl.logger import logger
from flaml.automl.ml import compute_estimator, train_estimator
from flaml.automl.spark import DataFrame, Series, psDataFrame, psSeries
from flaml.automl.time_series.ts_data import TimeSeriesDataset
from flaml.tune._objectives import _is_valid_score, _metric_constraint_violations, _to_exact

try:
    from flaml.fabric.autofe import parse_autofe_config
except ImportError:
    parse_autofe_config = None


def satisfies_metric_constraints(result, metric_constraints) -> bool:
    """Whether a trial result satisfies every ``(metric, sign, threshold)`` constraint.

    The rule is the one of the search, see ``_metric_constraint_violations``. A missing or
    NaN value doesn't satisfy the constraint, unless "skip" is its fourth item.
    """
    violations = _metric_constraint_violations(result, metric_constraints or ())
    return all(violation is not None and violation <= 0 for violation in violations)


def _loss_order(feasible, loss):
    """Sorts results that satisfy the metric constraints first, then by loss.

    The losses of a custom metric can be of types that don't compare, such as Decimal and np.int32.
    """
    return not feasible, _to_exact(loss)


def _fixed_point_key(value):
    # A learner can interpret 1 as a count and 1.0 as a fraction.
    if isinstance(value, dict):
        return type(value), frozenset((_fixed_point_key(k), _fixed_point_key(v)) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return type(value), tuple(_fixed_point_key(item) for item in value)
    if type(value) is np.ndarray and not value.dtype.hasobject:
        if value.dtype.kind == "f" and np.isnan(value).any():
            value = value.copy()
            value[np.isnan(value)] = np.nan
        return np.ndarray, value.dtype, value.shape, value.tobytes()
    if isinstance(value, (float, np.floating)) and np.isnan(value):
        return (type(value),)
    if isinstance(value, (str, bytes, int, float, np.integer, np.floating, np.bool_)) or value is None:
        return type(value), value
    return object()  # Do not collapse opaque or incomparable learner parameters.


def _replace_grid_value(spec, path, value):
    # Copy only the containers on the selected path, not every unused grid option.
    if not path:
        return value
    result = spec.copy()
    result[path[0]] = _replace_grid_value(spec[path[0]], path[1:], value)
    return result


def _fixed_grid_variants(spec):
    from flaml.tune.searcher.variant_generator import parse_spec_vars

    _, sampled, grids = parse_spec_vars(spec)
    if sampled:
        raise ValueError("Fixed Spark grids cannot contain sampled domains inside grid options or starting points.")
    if not grids:
        yield spec
        return
    if any(not grid.categories for _, grid in grids):
        raise ValueError("Spark grid dimensions must contain at least one value.")
    path, grid = grids[-1]
    for value in grid.categories:
        yield from _fixed_grid_variants(_replace_grid_value(spec, path, value))


def _matches_grid_option(option, value):
    """Match a concrete start without expanding a nested Cartesian product."""
    from flaml.tune.searcher.variant_generator import _try_resolve

    resolved, domain = _try_resolve(option)
    if not resolved:
        return domain.is_grid() and any(_matches_grid_option(item, value) for item in domain.categories)
    if isinstance(option, dict):
        return (
            type(value) is type(option)
            and value.keys() == option.keys()
            and all(_matches_grid_option(item, value[key]) for key, item in option.items())
        )
    if isinstance(option, list):
        return (
            type(value) is type(option)
            and len(value) == len(option)
            and all(_matches_grid_option(item, actual) for item, actual in zip(option, value))
        )
    return _fixed_point_key(option) == _fixed_point_key(value)


def _preferred_grid_point(candidate, grids, point):
    preferred = candidate
    for path, grid in grids:
        name = path[0]
        if name not in candidate or name not in point:
            continue
        value = point[name]
        try:
            for part in path[1:]:
                value = value[part]
        except (KeyError, IndexError, TypeError):
            continue
        if any(_matches_grid_option(option, value) for option in grid.categories):
            preferred = _replace_grid_value(preferred, path, value)
    return preferred


class SearchState:
    # metric constraints of the AutoML run, set by AutoML
    metric_constraints = ()
    # whether best_result satisfies metric_constraints
    best_feasible = False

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
        preserve_fixed_points=False,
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
        if not feature_space:
            search_space = {name: space for name, space in search_space.items() if not name.startswith("fe.")}
        elif featurization == "force":
            for name, space in (custom_hp or {}).items():
                if name.startswith("fe."):
                    domain = space.get("domain")
                    if isinstance(domain, dict) and set(domain) == {"grid_search"}:
                        from flaml.tune.sample import Categorical

                        domain = Categorical(domain["grid_search"]).grid()
                        search_space[name] = dict(space, domain=domain)
                    choices = getattr(domain, "categories", [domain])
                    if any(value is None or value == "null" for value in choices):
                        raise ValueError(f"AutoFE custom choices are incompatible with force mode: {name}")

        def normalize_starting_point(point):
            point = AutoMLState.sanitize(point)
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

        self.fixed_spark = False
        if preserve_fixed_points:
            from flaml.tune.searcher.variant_generator import parse_spec_vars

            domains = {name: spec["domain"] for name, spec in search_space.items() if spec.get("domain") is not None}
            _, sampled, grids = parse_spec_vars(domains)
            self.fixed_spark = not sampled
        if self.fixed_spark:
            # Preserve complete candidates and finite grids, expanded lazily before dispatch.
            points = [starting_point] if isinstance(starting_point, dict) else starting_point
            defaults = {name: spec["init_value"] for name, spec in search_space.items() if "init_value" in spec}
            self.fixed_spark_starts = []
            seen_starts = set()
            starting_point = []
            for point in points or [{}]:
                point = normalize_starting_point(point)
                candidate = {**point, **domains}
                # AutoML supplies these arguments separately to every learner constructor.
                candidate.pop("task", None)
                candidate.pop("n_jobs", None)
                explicit = _preferred_grid_point(candidate, grids, point)
                # Shared, unresolved axes are identical for every start and may be large.
                key = _fixed_point_key({k: v for k, v in explicit.items() if k not in domains or v is not domains[k]})
                if key in seen_starts:
                    continue
                seen_starts.add(key)
                _, _, open_grids = parse_spec_vars(explicit)
                initial = _preferred_grid_point(explicit, open_grids, defaults)
                starting_point.append(initial)
                self.fixed_spark_starts.append((initial, explicit, candidate))
        elif isinstance(starting_point, dict):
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
            self.init_config = [] if self.init_config is None else [self.init_config]

        self._hp_names = list(self._search_space_domain.keys())
        self.search_alg = None
        self.best_config = None
        self.best_result = None
        # Number of iterations to retrain with if the time or memory limit stopped the training, else None.
        # It's stored separately, because the configs can't have it if it's outside of the search space.
        self.limited_iter = self.best_limited_iter = None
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
            limited_iter = getattr(trained_estimator, "limited_iter", None)
            if n_iter:
                if limited_iter:
                    domain = self._search_space_domain.get(trained_estimator.ITER_HP)
                    # keep the config in the search space, to be a valid starting point
                    allowed_iter = max(limited_iter, getattr(domain, "lower", limited_iter))
                    if self.valid_starting_point_one_dim(allowed_iter, domain):
                        n_iter = allowed_iter
                if "ml" in config:
                    config["ml"][trained_estimator.ITER_HP] = n_iter
                else:
                    config[trained_estimator.ITER_HP] = n_iter
        else:
            obj, time2eval, trained_estimator, limited_iter = np.inf, 0.0, None, None
            metric_for_logging = config = None
        self.limited_iter = limited_iter
        self.trial_model = trained_estimator if retain_trial_model else None
        self.trial_time = time2eval
        self.total_time_used += time_used if self._budget >= 0 else 1
        self.total_iter += 1

        if self.base_eci is None:
            self.base_eci = time_used
        # prefer results that satisfy the metric constraints, then a lower loss
        feasible = bool(result) and satisfies_metric_constraints(result, self.metric_constraints)
        self.metric_constraints_satisfied = feasible
        if (
            obj is not None
            and _is_valid_score(obj)
            and _loss_order(feasible, obj) < _loss_order(self.best_feasible, self.best_loss)
        ):
            first = self.best_loss == np.inf or feasible != self.best_feasible
            self.best_loss_old = 2 * obj if first else self.best_loss
            self.best_feasible = feasible
            self.best_loss = obj
            self.best_result = result
            self.time_best_found_old = self.time_best_found
            self.time_best_found = self.total_time_used
            self.iter_best_found = self.total_iter
            self.best_config = config
            self.best_limited_iter = self.limited_iter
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

    def _with_limited_iter(self, config, limited_iter):
        if not limited_iter:
            return config
        config = config.copy()
        if "ml" in config:
            config["ml"] = {**config["ml"], self.learner_class.ITER_HP: limited_iter}
        else:
            config[self.learner_class.ITER_HP] = limited_iter
        return config

    @property
    def evaluated_config(self):
        """The last config, with the number of iterations that was evaluated."""
        return self._with_limited_iter(self.config, self.limited_iter)

    @property
    def best_evaluated_config(self):
        """The best config, with the number of iterations that was evaluated."""
        return self._with_limited_iter(self.best_config, self.best_limited_iter)

    def get_hist_config_sig(self, sample_size, config):
        config_values = tuple(config[k] for k in self._hp_names if k in config)
        config_sig = str(sample_size) + "_" + str(config_values)
        return config_sig

    def est_retrain_time(self, retrain_sample_size):
        assert self.best_config_sample_size is not None, "need to first get best_config_sample_size"
        return self.time2eval_best * retrain_sample_size / self.best_config_sample_size


class AutoMLState:
    # whether the best result so far satisfies the metric constraints
    best_feasible = False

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

    # {estimator name: (training, full, validation) sample_weight} for the weights in fit_kwargs_by_estimator,
    # shuffled and split like the data
    estimator_weights = None
    weight_val = None

    def with_estimator_weight(self, estimator: str) -> "AutoMLState":
        """This state, or a copy in which the estimator's own sample_weight is the one for all estimators."""
        weights = (self.estimator_weights or {}).get(estimator)
        if weights is None:
            return self
        state = copy.copy(self)
        weight, state.sample_weight_all, state.weight_val = weights
        state.fit_kwargs = {**self.fit_kwargs, "sample_weight": weight}
        return state

    @staticmethod
    def _compute_with_config_base(
        config_w_resource: dict,
        state: "AutoMLState",
        estimator: str,
        is_report: bool = True,
    ) -> dict:
        state = state.with_estimator_weight(estimator)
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
                y_train_all=state.y_train_all,
                training_labels=getattr(state, "holdout_labels", None),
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
        sampling_state = self.with_estimator_weight(estimator)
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
