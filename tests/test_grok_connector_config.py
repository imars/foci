#!/usr/bin/env python3
"""
Unit tests for GrokConnectorConfig
"""

import unittest
import tempfile
import os
import yaml
from unittest.mock import patch
from tools.grok_connector_config import GrokConnectorConfig, DEFAULT_CONFIG

class TestGrokConnectorConfig(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.config_path = os.path.join(self.temp_dir, "test_config.yaml")

    def tearDown(self):
        import shutil
        shutil.rmtree(self.temp_dir)

    def test_default_config(self):
        config = GrokConnectorConfig(config_path="/nonexistent.yaml")
        self.assertEqual(config.get("repo_path"), ".")
        self.assertEqual(config.get("risk_thresholds")["LOW"], 2)

    def test_yaml_loading(self):
        test_config = {
            "connector": {
                "repo_path": "/custom/path",
                "risk_thresholds": {"LOW": 1, "MEDIUM": 5, "HIGH": 9}
            }
        }
        with open(self.config_path, "w") as f:
            yaml.dump(test_config, f)

        config = GrokConnectorConfig(config_path=self.config_path)
        self.assertEqual(config.get("repo_path"), "/custom/path")
        self.assertEqual(config.get("risk_thresholds")["LOW"], 1)

    @patch.dict(os.environ, {"GROK_CONNECTOR_REPO_PATH": "/env/path", "GROK_CONNECTOR_RISK_LOW": "3"})
    def test_env_overrides(self):
        config = GrokConnectorConfig(config_path="/nonexistent.yaml")
        self.assertEqual(config.get("repo_path"), "/env/path")
        self.assertEqual(config.get("risk_thresholds")["LOW"], 3)

    def test_as_dict(self):
        config = GrokConnectorConfig(config_path="/nonexistent.yaml")
        d = config.as_dict()
        self.assertIn("repo_path", d)
        self.assertIn("risk_thresholds", d)

if __name__ == "__main__":
    unittest.main()
