from __future__ import annotations

import unittest
from pathlib import Path

import yaml

from garden.config import validate_config


class ConfigTests(unittest.TestCase):
    def test_all_yaml_configs_are_valid_and_names_unique(self):
        names = {}
        for path in sorted(Path("configs").rglob("*.yaml")):
            with open(path, "r", encoding="utf-8") as handle:
                cfg = yaml.safe_load(handle)
            validate_config(cfg)
            name = cfg.get("experiment", {}).get("name")
            self.assertTrue(name, f"Missing experiment.name in {path}")
            self.assertNotIn(name, names, f"Duplicate experiment.name in {path} and {names.get(name)}")
            names[name] = path


if __name__ == "__main__":
    unittest.main()
