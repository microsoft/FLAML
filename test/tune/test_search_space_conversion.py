import unittest

from flaml import tune


class TestSearchSpaceConversion(unittest.TestCase):
    def test_tune_round_trip(self):
        from flaml.tune.space import automl_to_tune_search_space, tune_to_automl_search_space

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
            self.assertEqual(set(converted[name]), {"domain"})
            self.assertIs(converted[name]["domain"], value)
        result = automl_to_tune_search_space(converted)
        self.assertEqual(set(result), set(config))
        for name, value in config.items():
            self.assertIs(result[name], value)

    def test_automl_metadata_and_disabled_domain(self):
        from flaml.tune.space import automl_to_tune_search_space

        domain = tune.choice([1, 2])
        spec = {
            "x": {"domain": domain, "init_value": 1, "low_cost_init_value": 1, "cat_hp_cost": [1, 2]},
            "disabled": {"domain": None},
        }
        converted = automl_to_tune_search_space(spec)
        self.assertEqual(list(converted), ["x"])
        self.assertIs(converted["x"], domain)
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
