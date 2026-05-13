#!/usr/bin/env python3
"""
Tests for dynamic adversarial risk scoring
"""

import unittest
import tempfile
import os
import shutil
from unittest.mock import MagicMock
from tools.git_connector import GitConnector

class TestDynamicRiskScoring(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        os.system(f"cd {self.temp_dir} && git init")
        with open(os.path.join(self.temp_dir, "goal.md"), "w") as f: f.write("version: 1.0")
        self.mock_expert = MagicMock()
        self.mock_expert.analyze.return_value = "No secrets. Low drift. No hallucination. Clean."
        self.connector = GitConnector(self.temp_dir, grok_expert=self.mock_expert, risk_thresholds={"LOW": 2, "MEDIUM": 6, "HIGH": 10})

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_dynamic_risk_scoring(self):
        result = self.connector.grok_pre_merge_safety_check("clean diff")
        self.assertEqual(result["risk_level"], "LOW")
        self.assertEqual(result["status"], "safe")

    def test_high_risk_detection(self):
        self.mock_expert.analyze.return_value = "Secret token found and goal drift detected"
        result = self.connector.grok_pre_merge_safety_check("bad diff")
        self.assertEqual(result["risk_level"], "HIGH")
        self.assertEqual(result["status"], "block")

if __name__ == "__main__":
    unittest.main()
