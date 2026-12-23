"""
训练脚本配置加载测试
"""
import unittest

from qlworks.training.config import load_config, resolve_runtime_config


class TestTrainingScriptConfig(unittest.TestCase):
    def test_all_training_yaml_configs_can_be_loaded(self):
        for config_name in ("tree_2025", "linear_2025", "icir_2025"):
            config = load_config(config_name)
            self.assertIn("model_type", config)
            self.assertIn("label_names", config)

    def test_linear_yaml_loads_required_preprocess_keys(self):
        config = load_config("linear_2025")

        self.assertEqual(config["model_type"], "linear")
        self.assertTrue(config["normalize_features"])
        self.assertTrue(config["neutralize_features"])
        self.assertTrue(config["renormalize_features_after_neutralize"])
        self.assertTrue(config["normalize_labels"])
        self.assertFalse(config["neutralize_labels"])
        self.assertTrue(config["symmetric_orthogonalization"])
        self.assertEqual(config["factor_cache_names"], [])

    def test_resolve_runtime_config_defaults_to_local_config(self):
        local_config = {"model_type": "tree", "top_k_factors": 5}

        config = resolve_runtime_config(
            local_config=local_config,
            default_yaml_name="tree_2025",
        )

        self.assertEqual(config["model_type"], "tree")
        self.assertEqual(config["top_k_factors"], 5)
        self.assertIsNot(config, local_config)

    def test_resolve_runtime_config_uses_default_yaml_name_when_requested(self):
        local_config = {"model_type": "linear", "top_k_factors": 20}

        config = resolve_runtime_config(
            local_config=local_config,
            default_yaml_name="linear_2025",
            config_source="yaml",
        )

        self.assertEqual(config["model_type"], "linear")
        self.assertEqual(config["top_k_factors"], 50)
        self.assertTrue(config["normalize_features"])

    def test_resolve_runtime_config_rejects_unknown_source(self):
        with self.assertRaises(ValueError):
            resolve_runtime_config(
                local_config={"model_type": "tree"},
                default_yaml_name="tree_2025",
                config_source="unknown",
            )


if __name__ == "__main__":
    unittest.main()
