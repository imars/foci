#!/usr/bin/env python3
"""
GrokConnectorConfig - Configuration loader for Grok

Supports YAML + environment variable overrides.
"""

import os
import yaml
from typing import Dict, Any

DEFAULT_CONFIG = {
    "repo_path": ".",
    "allowed_repos": ["."],
    "risk_thresholds": {"LOW": 2, "MEDIUM": 6, "HIGH": 10},
    "use_grok_expert": True,
    "enable_secret_scanning": True,
    "enable_swarm_isolation": True,
}

class GrokConnectorConfig:
    def __init__(self, config_path: str = "config/grok_connector.yaml"):
        self.config = DEFAULT_CONFIG.copy()
        self._load_yaml(config_path)
        self._apply_env_overrides()

    def _load_yaml(self, path: str):
        if os.path.exists(path):
            with open(path) as f:
                yaml_config = yaml.safe_load(f) or {}
            if "connector" in yaml_config:
                self.config.update(yaml_config["connector"])

    def _apply_env_overrides(self):
        env_map = {
            "GROK_CONNECTOR_REPO_PATH": "repo_path",
            "GROK_CONNECTOR_RISK_LOW": ("risk_thresholds", "LOW"),
            "GROK_CONNECTOR_RISK_MEDIUM": ("risk_thresholds", "MEDIUM"),
            "GROK_CONNECTOR_RISK_HIGH": ("risk_thresholds", "HIGH"),
        }
        for env_var, key in env_map.items():
            value = os.getenv(env_var)
            if value:
                if isinstance(key, tuple):
                    self.config[key[0]][key[1]] = int(value)
                else:
                    self.config[key] = value

    def get(self, key: str, default=None):
        return self.config.get(key, default)

    def as_dict(self) -> Dict[str, Any]:
        return self.config.copy()

# Convenience loader
config = GrokConnectorConfig()
