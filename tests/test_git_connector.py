#!/usr/bin/env python3
"""
Tests for Foci Git Connector (with multi-agent safety enhancements)
"""

import unittest
import tempfile
import os
import shutil
from unittest.mock import MagicMock
from tools.git_connector import GitConnector

class TestGitConnectorSafety(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        os.system(f"cd {self.temp_dir} && git init && git config user.email 'test@foci.ai' && git config user.name 'Foci Test'")
        with open(os.path.join(self.temp_dir, "goal.md"), "w") as f:
            f.write("# Initial Foci Goal\nversion: 1.0")
        os.system(f"cd {self.temp_dir} && git add . && git commit -m 'init'")
        self.mock_expert = MagicMock()
        self.mock_expert.analyze.return_value = "Safety report: No secrets, low risk, goal aligned."
        self.connector = GitConnector(self.temp_dir, grok_expert=self.mock_expert, allowed_repos=[self.temp_dir])

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_setup_hooks_with_secret_scan(self):
        self.connector.setup_hooks()
        hook_path = os.path.join(self.temp_dir, ".git", "hooks", "pre-commit")
        self.assertTrue(os.path.exists(hook_path))
        # Simulate hook run
        result = os.system(f"cd {self.temp_dir} && bash .git/hooks/pre-commit")
        self.assertEqual(result, 0)

    def test_grok_pre_merge_safety_check(self):
        result = self.connector.grok_pre_merge_safety_check("safe diff with no secrets")
        self.assertIn(result["status"], ["safe", "review_required"])
        self.assertIn("risk_score", result)

    def test_validate_swarm_isolation(self):
        self.assertTrue(self.connector.validate_swarm_isolation())

    def test_full_sync_with_safety(self):
        result = self.connector.full_sync("main")
        self.assertIn("sync", result)

if __name__ == "__main__":
    unittest.main()
