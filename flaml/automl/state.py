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
from flaml.tune import sample as _flaml_sample
from flaml.tune.searcher.blendsearch import MAX_CONSTRAINT_SAMPLES, config_constraints_violated
from flaml.tune.space import sample as _space_sample

try:
    from flaml.fabric.autofe import parse_autofe_config
except ImportError:
    parse_autofe_config = None


# With Ray installed, search spaces can hold Ray's domain classes as well as
# FLAML's bundled ones, so accept both.
_DOMAIN_TYPES = tuple({_flaml_sample.Domain, _space_sample.Domain})


def _materialize(value, rng):
    """Sample ``value`` if it is a domain, resolving nested (hierarchical) domains."""
    if isinstance(value, _DOMAIN_TYPES):
        return _materialize(value.sample(random_state=rng), rng)
    if isinstance(value, dict):
        return {name: _materialize(v, rng) for name, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_materialize(v, rng) for v in value)
    return value


def _config_distance(config: dict, reference: dict, domains: dict) -> float:
    """Squared distance between two configs, with numeric hps scaled to their range."""
    dist = 0.0
    for name, ref in reference.items():
        value = config.get(name)
        if value == ref:
            continue
        domain = domains.get(name)
        lower, upper = getattr(domain, "lower", None), getattr(domain, "upper", None)
        numeric = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (value, ref, lower, upper))
        if numeric and upper > lower:
            if "LogUniform" in type(getattr(domain, "sampler", None)).__name__ and min(value, ref, lower) > 0:
                diff = (np.log(value) - np.log(ref)) / (np.log(upper) - np.log(lower))
            else:
                diff = (value - ref) / (upper - lower)
            dist += diff * diff
        else:
            # categorical, nested or non-numeric value: count any change as 1
            dist += 1.0
    return dist


def _constraints_violated(config: dict, constraints: list) -> bool:
    """Like ``config_constraints_violated``, but a config that lacks an hp a
    constraint reads (e.g. an empty config, which trains the estimator's
    defaults) can't be shown to satisfy the constraints, so it violates them."""
    try:
        return config_constraints_violated(config, constraints)
    except KeyError:
        return True


def estimator_config_violated(learner_class, config: dict, fixed_hps: Optional[dict] = None) -> bool:
    """Whether ``config`` violates ``learner_class.config_constraints()``.

    ``config`` may be a joint-search config (nested under ``"ml"``, with
    ``learner``/``_choice_`` entries) or contain ``FLAML_sample_size``; those
    entries are removed before the constraint functions see it. ``fixed_hps``
    fills in constant hps that a searcher left out (optuna drops them).
    """
    constraints = learner_class.config_constraints() if learner_class is not None else None
    if not constraints:
        return False
    return _constraints_violated({**(fixed_hps or {}), **AutoMLState.sanitize(config)}, constraints)


def describe_config_constraints(learner_class) -> str:
    return ", ".join(
        f"{getattr(func, '__name__', func)} {sign} {threshold}"
        for func, sign, threshold in learner_class.config_constraints()
    )


def fitted_config(config: dict, trained_estimator) -> dict:
    """``config`` with the iteration hp set to the number of iterations the
    fitted model kept, which can be fewer than configured (time budget, early
    stopping)."""
    iter_hp = getattr(trained_estimator, "ITER_HP", None)
    if iter_hp is None:
        return config
    n_iter = trained_estimator.params.get(iter_hp)
    kept = getattr(getattr(trained_estimator, "_model", None), iter_hp, None)
    if isinstance(kept, (int, np.integer)) and not isinstance(kept, bool) and kept > 0:
        n_iter = kept if n_iter is None else min(n_iter, kept)
    if n_iter is None:
        return config
    config = AutoMLState.sanitize(config)
    config[iter_hp] = n_iter
    return config


class EstimatorConstraint:
    """Picklable adapter for one of an estimator's config constraints.

    The constraint function is looked up on the estimator class when called,
    so searchers (and checkpoints/pickles of them) never hold the function
    itself, which may be a lambda. The config is sanitized the same way as
    for training: ``FLAML_sample_size``, ``learner`` and ``_choice_`` are
    removed. With ``estimator`` set (joint search), configs of any other
    learner trivially satisfy the constraint.
    """

    def __init__(self, learner_class, index: int, sign: str, estimator: Optional[str] = None):
        self.learner_class = learner_class
        self.index = index
        self.sign = sign
        self.estimator = estimator

    def __call__(self, config: dict) -> float:
        if self.estimator is not None and config.get("ml", config).get("learner") != self.estimator:
            return float("-inf") if self.sign in ("<=", "<") else float("inf")
        func = self.learner_class.config_constraints()[self.index][0]
        return func(AutoMLState.sanitize(config))


def estimator_constraints(learner_class, estimator: Optional[str] = None) -> list:
    """``learner_class.config_constraints()`` as picklable searcher constraints."""
    return [
        (EstimatorConstraint(learner_class, index, sign, estimator), sign, threshold)
        for index, (_, sign, threshold) in enumerate(learner_class.config_constraints())
    ]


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

    def _feasible_near(self, point, fixed, violated, rng):
        """Return ``point`` if it is feasible, else the nearest feasible config found
        by resampling the searched hps not in ``fixed``, or None."""
        if not violated(point):
            return point
        free = [name for name, domain in self._search_space_domain.items() if name not in fixed]
        best, best_dist = None, np.inf
        for _ in range(MAX_CONSTRAINT_SAMPLES if free else 0):
            candidate = dict(point)
            for name in free:
                candidate[name] = _materialize(self._search_space_domain[name], rng)
            if violated(candidate):
                continue
            dist = _config_distance(candidate, point, self._search_space_domain)
            if dist < best_dist:
                best, best_dist = candidate, dist
        return best

    def _apply_config_constraints(self, config_constraints, search_space, starting_point, seed=None):
        """Make every starting point of the search satisfy the estimator's config constraints.

        Each starting point is completed over all searched hps (from the init
        value, else the low-cost init value, else a sample) before it is
        checked, so the constraints see the config that is actually trained.
        An infeasible default start is replaced by the nearest feasible config
        found by sampling. For a user starting point, only the hps the user did
        not set are changed; if that cannot make it feasible, it is removed, and
        if no user starting point is left the feasible default is used.
        """
        rng = np.random.RandomState(seed)

        def violated(config):
            return _constraints_violated(AutoMLState.sanitize(config), config_constraints)

        # low-cost values that are concrete values of their domain (for a
        # hierarchical choice, low_cost_init_value can be a per-choice encoding)
        low_cost = {
            name: value
            for name, value in self.low_cost_partial_config.items()
            if name in self._search_space_domain
            and self.valid_starting_point_one_dim(value, self._search_space_domain[name])
        }
        base = {}
        for name, domain in self._search_space_domain.items():
            space = search_space[name]
            if "init_value" in space and self.valid_starting_point_one_dim(space["init_value"], domain):
                # resolve domains nested in a hierarchical init value
                base[name] = _materialize(space["init_value"], rng)
            elif name in low_cost:
                base[name] = low_cost[name]
            else:
                base[name] = _materialize(domain, rng)
        default = self._feasible_near(base, (), violated, rng)
        if default is None:
            logger.warning(
                f"No config satisfying the config constraints of {self.learner_class} was found "
                "to start the search from."
            )

        if starting_point is None:
            if default is not None:
                self.init_config = [default]
        else:
            user_points = [starting_point] if isinstance(starting_point, dict) else starting_point
            feasible = []
            for completed, user_point in zip(self.init_config, user_points):
                fixed = {
                    name: _materialize(value, rng)
                    for name, value in user_point.items()
                    if name in self._search_space_domain and value is not None
                }
                # hps the user did not set come from the (repaired) default
                point = self._feasible_near({**completed, **(default or base), **fixed}, fixed, violated, rng)
                if point is not None:
                    feasible.append(point)
            if len(feasible) < len(self.init_config):
                logger.warning(
                    "Starting points that violate the config constraints are removed. "
                    f"Remaining starting points for {self.learner_class}: {feasible}"
                )
            if not feasible and default is not None:
                feasible = [default]
            self.init_config = feasible

        if low_cost and default is not None:
            repaired = self._feasible_near({**default, **low_cost}, (), violated, rng)
            if repaired is not None:
                self.low_cost_partial_config.update({name: repaired[name] for name in low_cost})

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
        seed=None,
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

        # constant hps; some searchers (optuna) leave them out of their configs
        self.fixed_hps = {
            name: value for name, value in self._search_space_domain.items() if not isinstance(value, _DOMAIN_TYPES)
        }
        config_constraints = learner_class.config_constraints()
        if config_constraints:
            self._apply_config_constraints(config_constraints, search_space, starting_point, seed)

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
        self.config_rejected = False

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
            config_rejected = bool(result.get("config_rejected"))
            if config_rejected:
                obj, metric_for_logging = np.inf, None
                if trained_estimator:
                    trained_estimator.cleanup()
                    trained_estimator = None
        else:
            obj, time2eval, trained_estimator = np.inf, 0.0, None
            metric_for_logging = config = None
            config_rejected = False
        self.config_rejected = config_rejected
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
        fixed_hps: Optional[dict] = None,
    ) -> dict:
        learner_class = state.learner_classes.get(estimator)

        def rejected():
            # The trial is marked as rejected so that it is neither selected
            # nor written to the training log, and reports an infinite loss
            # so that the searcher doesn't move towards it.
            result = {
                "pred_time": 0,
                "wall_clock_time": time.time() - state._start_time_flag,
                "metric_for_logging": None,
                "val_loss": np.inf,
                "trained_estimator": None,
                "config_rejected": True,
            }
            if is_report is True:
                tune.report(**result)
            return result

        if estimator_config_violated(learner_class, config_w_resource, fixed_hps):
            # Not every search algorithm enforces config constraints (e.g.
            # optuna), so check the estimator's constraints before training.
            return rejected()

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
        if trained_estimator is not None and estimator_config_violated(
            learner_class, fitted_config(config_w_resource, trained_estimator), fixed_hps
        ):
            # e.g. a time budget or early stopping made the estimator keep
            # fewer iterations than the constraints allow
            logger.warning(
                f"The fitted config of {estimator} violates its config constraints "
                f"({describe_config_constraints(learner_class)}); the trial is rejected."
            )
            trained_estimator.cleanup()
            if sampled_weight is not None:
                this_estimator_kwargs["sample_weight"] = weight
            return rejected()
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
        learner_class = self.learner_classes.get(estimator)
        if estimator_config_violated(learner_class, config):
            raise ValueError(
                f"The config {config} of estimator {estimator} violates its config constraints "
                f"({describe_config_constraints(learner_class)})."
            )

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

        if estimator is not None and estimator_config_violated(learner_class, fitted_config(config, estimator)):
            fitted = fitted_config(config, estimator)
            estimator.cleanup()
            raise ValueError(
                f"The trained model of config {config} kept fewer iterations ({fitted}) than the config "
                f"constraints of its estimator allow ({describe_config_constraints(learner_class)}); "
                "increase the time budget."
            )
        return estimator, train_time
