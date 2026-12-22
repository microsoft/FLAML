import unittest

from flaml import tune


class TestSearchSpaceConversion(unittest.TestCase):
    def test_tune_round_trip(self):
        from flaml.tune.space import automl_to_tune_search_space, sample, tune_to_automl_search_space

        config = {
            "rate": tune.loguniform(0.001, 0.1),
            "depth": tune.randint(1, 10),
            "choice": tune.choice(["a", "b"]),
            "constant": 0,
            "flag": False,
        }
        converted = tune_to_automl_search_space(config)
        self.assertEqual(set(converted), set(config))
        for name, value in config.items():
            if isinstance(value, sample.Domain):
                self.assertEqual(set(converted[name]), {"domain"})
                self.assertIsNot(converted[name]["domain"], value)
                self.assertIsInstance(converted[name]["domain"], type(value))
            else:
                self.assertEqual(converted[name], {"domain": value, "init_value": value})
        result = automl_to_tune_search_space(converted)
        self.assertEqual(set(result), set(config))
        for name, value in config.items():
            if isinstance(value, sample.Domain):
                self.assertIsNot(result[name], value)
                self.assertIsInstance(result[name], type(value))
            else:
                self.assertEqual(result[name], value)

    def test_automl_metadata_and_disabled_domain(self):
        from flaml.tune.space import automl_to_tune_search_space

        domain = tune.choice([1, 2])
        spec = {
            "x": {"domain": domain, "init_value": 1, "low_cost_init_value": 1, "cat_hp_cost": [1, 2]},
            "disabled": {"domain": None},
        }
        converted = automl_to_tune_search_space(spec)
        self.assertEqual(list(converted), ["x"])
        self.assertIsNot(converted["x"], domain)
        self.assertEqual(converted["x"].categories, domain.categories)
        self.assertEqual(spec["x"]["init_value"], 1)
        self.assertIn("disabled", spec)

    def test_converted_config_can_be_used_by_tune(self):
        from flaml.tune.space import automl_to_tune_search_space

        config = automl_to_tune_search_space({"x": {"domain": tune.randint(1, 5)}, "fixed": {"domain": False}})
        analysis = tune.run(
            lambda values: {"loss": values["x"]},
            config=config,
            metric="loss",
            mode="min",
            num_samples=4,
            use_ray=False,
            verbose=0,
        )
        self.assertTrue(analysis.trials)
        for trial in analysis.trials:
            self.assertIn(trial.config["x"], range(1, 5))
            self.assertIs(trial.config["fixed"], False)

    def test_invalid_and_empty_spaces(self):
        from flaml.tune.space import automl_to_tune_search_space, tune_to_automl_search_space

        self.assertEqual(automl_to_tune_search_space({}), {})
        self.assertEqual(tune_to_automl_search_space({}), {})
        with self.assertRaisesRegex(ValueError, "missing.*domain"):
            automl_to_tune_search_space({"missing": {"init_value": 1}})
        with self.assertRaisesRegex(ValueError, "null.*None"):
            tune_to_automl_search_space({"null": None})

    def test_converted_categorical_spaces_do_not_mutate_source(self):
        from flaml.tune.space import add_cost_to_space, automl_to_tune_search_space, sample, tune_to_automl_search_space

        domain = sample.choice([3, 1, 2])
        source = {"choice": {"domain": domain, "cat_hp_cost": [3, 1, 2]}}
        tune_space = automl_to_tune_search_space(source)
        add_cost_to_space(tune_space, {}, {})
        self.assertEqual(tune_space["choice"].categories, [1, 2, 3])
        self.assertEqual(domain.categories, [3, 1, 2])
        self.assertEqual(source["choice"]["cat_hp_cost"], [3, 1, 2])

        tune_domain = sample.choice([3, 1, 2])
        automl_space = tune_to_automl_search_space({"choice": tune_domain})
        add_cost_to_space({"choice": automl_space["choice"]["domain"]}, {}, {})
        self.assertEqual(tune_domain.categories, [3, 1, 2])

    def test_fixed_values_are_initial_values(self):
        from flaml.tune.space import sample, tune_to_automl_search_space

        converted = tune_to_automl_search_space(
            {"n_estimators": 17, "flag": False, "zero": 0, "choice": sample.choice([1, 2])}
        )
        self.assertEqual(converted["n_estimators"], {"domain": 17, "init_value": 17})
        self.assertIs(converted["flag"]["init_value"], False)
        self.assertEqual(converted["zero"]["init_value"], 0)
        self.assertNotIn("init_value", converted["choice"])

    def test_automl_retraining_preserves_fixed_value(self):
        from sklearn.datasets import load_diabetes

        from flaml import AutoML
        from flaml.tune.space import tune_to_automl_search_space

        X, y = load_diabetes(return_X_y=True)
        automl = AutoML()
        automl.fit(
            X_train=X,
            y_train=y,
            task="regression",
            estimator_list=["rf"],
            custom_hp={"rf": tune_to_automl_search_space({"n_estimators": 17})},
            max_iter=1,
            eval_method="holdout",
            retrain_full=True,
            verbose=0,
        )
        self.assertEqual(automl.best_config["n_estimators"], 17)
        self.assertEqual(automl.model.estimator.n_estimators, 17)

    def test_fixed_dictionary_only_initializes_resolved_values(self):
        from flaml.tune.space import sample, tune_to_automl_search_space

        weights = {0: 1, 1: 3}
        converted = tune_to_automl_search_space(
            {
                "class_weight": weights,
                "nested": {"values": [sample.choice([1, 2])]},
                "grid": {"grid_search": [1, 2]},
                "nested_grid": {"depth": {"grid_search": [2, 4]}},
            }
        )
        fixed = converted["class_weight"]
        self.assertEqual(fixed["init_value"], weights)
        fixed["init_value"][0] = 42
        self.assertEqual(weights[0], 1)
        self.assertEqual(fixed["domain"][0], 1)
        for name in ("nested", "grid", "nested_grid"):
            self.assertNotIn("init_value", converted[name])

    def test_list_initialization_requires_resolved_values(self):
        from flaml.tune.space import tune_to_automl_search_space

        sizes = [8, 16]
        converted = tune_to_automl_search_space(
            {"fixed": sizes, "choice": [tune.choice(sizes)], "grid": [{"grid_search": sizes}]}
        )
        self.assertNotIn("init_value", converted["choice"])
        self.assertNotIn("init_value", converted["grid"])
        converted["fixed"]["init_value"].append(32)
        self.assertEqual(converted["fixed"]["domain"], [8, 16])
        self.assertEqual(sizes, [8, 16])

    def test_fixed_array_starting_point_must_match_shape_and_values(self):
        import numpy as np

        from flaml.automl.state import SearchState

        state = SearchState.__new__(SearchState)
        space = {"weights": {"domain": [np.array([1, 2])]}}
        self.assertTrue(state.valid_starting_point({"weights": [np.array([1, 2])]}, space))
        self.assertFalse(state.valid_starting_point({"weights": [np.array([1, 3])]}, space))
        self.assertFalse(state.valid_starting_point({"weights": [np.array([[1, 2]])]}, space))

    def test_fixed_nan_array_survives_initialization(self):
        import numpy as np

        from flaml.automl.state import SearchState
        from flaml.tune.space import tune_to_automl_search_space

        source = np.array([1.0, np.nan])
        space = tune_to_automl_search_space({"weights": source})
        initial = space["weights"]["init_value"]
        state = SearchState.__new__(SearchState)
        self.assertTrue(state.valid_starting_point({"weights": initial}, space))
        initial[0] = 2.0
        self.assertFalse(state.valid_starting_point({"weights": initial}, space))
        self.assertEqual(source[0], 1.0)

    def test_identity_only_estimator_is_rejected(self):
        from sklearn.linear_model import LogisticRegression

        from flaml.tune.space import tune_to_automl_search_space

        with self.assertRaisesRegex(ValueError, "estimators"):
            tune_to_automl_search_space({"estimators": [("lr", LogisticRegression())]})

    def test_native_domain_is_never_a_fixed_initializer(self):
        from flaml.tune.sample import choice
        from flaml.tune.space import automl_to_tune_search_space, tune_to_automl_search_space

        domain = choice([1, 2])
        space = tune_to_automl_search_space({"x": domain})
        self.assertNotIn("init_value", space["x"])
        self.assertIsNot(space["x"]["domain"], domain)
        self.assertIsNot(automl_to_tune_search_space(space)["x"], space["x"]["domain"])

    def test_single_iteration_preserves_array_metric_weights(self):
        import numpy as np
        from sklearn.datasets import load_iris

        from flaml import AutoML
        from flaml.tune.space import tune_to_automl_search_space

        X, y = load_iris(return_X_y=True)
        weights = np.array([1.0, 2.0])
        space = tune_to_automl_search_space({"metric_params": {"w": weights}})
        weights[0] = 3.0
        automl = AutoML()
        automl.fit(
            X_train=X[:100, :2],
            y_train=y[:100],
            task="classification",
            estimator_list=["kneighbor"],
            custom_hp={"kneighbor": space},
            max_iter=1,
            eval_method="holdout",
            retrain_full=True,
            verbose=0,
        )
        model = automl.model
        assert model is not None
        np.testing.assert_array_equal(model.estimator.metric_params["w"], [1.0, 2.0])
        space["metric_params"]["init_value"]["w"][0] = 4.0
        np.testing.assert_array_equal(space["metric_params"]["domain"]["w"], [1.0, 2.0])

    def test_single_iteration_preserves_class_weights(self):
        from sklearn.datasets import load_breast_cancer

        from flaml import AutoML
        from flaml.tune.space import tune_to_automl_search_space

        X, y = load_breast_cancer(return_X_y=True)
        weights = {0: 1, 1: 3}
        automl = AutoML()
        automl.fit(
            X_train=X,
            y_train=y,
            task="classification",
            estimator_list=["rf"],
            custom_hp={"rf": tune_to_automl_search_space({"class_weight": weights})},
            max_iter=1,
            eval_method="holdout",
            retrain_full=True,
            verbose=0,
        )
        self.assertEqual(automl.model.estimator.class_weight, weights)
