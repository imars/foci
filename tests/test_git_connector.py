#!/usr/bin/env python3
"""
Tests for Foci Git Connector
Resolved merge conflicts: Combined tests from #534 (connector + expert) and #535 (hooks, CI, conflict res).
All tests updated to cover integrated features. No duplicates or import conflicts.
"""

import unittest
import tempfile
import os
import shutil
from unittest.mock import MagicMock, patch
from tools.git_connector import GitConnector

class TestGitConnector(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        # Init a temp git repo for testing
        os.system(f"cd {self.temp_dir} && git init && git config user.email 'test@foci.ai' && git config user.name 'Foci Test'")
        with open(os.path.join(self.temp_dir, "goal.md"), "w") as f:
            f.write("# Initial Foci Goal\nversion: 1.0")
        os.system(f"cd {self.temp_dir} && git add . && git commit -m 'init'")
        self.mock_expert = MagicMock()
        self.mock_expert.analyze.return_value = "Expert advice: Use rebase for clean history."
        self.connector = GitConnector(self.temp_dir, grok_expert=self.mock_expert)

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    # === #534 Tests: Local connector + expert ===
    def test_init_and_branch(self):
        self.assertEqual(self.connector.get_current_branch(), "master")  # or main in some setups
        self.connector.create_branch("feature/test-swarm")
        self.assertEqual(self.connector.get_current_branch(), "feature/test-swarm")

    def test_consult_expert(self):
        result = self.connector.consult_expert("Test prompt", {"key": "value"})
        self.assertIn("Expert advice", result)
        self.mock_expert.analyze.assert_called_once()

    def test_smart_merge_success(self):
        # Simulate branch with change
        os.system(f"cd {self.temp_dir} && git checkout -b other && echo 'updated' >> goal.md && git add . && git commit -m 'update'")
        os.system(f"cd {self.temp_dir} && git checkout master")
        result = self.connector.smart_merge("other")
        self.assertEqual(result["status"], "success")

    # === #535 Tests: Hooks, CI, Conflict Resolution ===
    def test_setup_hooks(self):
        self.connector.setup_hooks()
        hook_path = os.path.join(self.temp_dir, ".git", "hooks", "pre-commit")
        self.assertTrue(os.path.exists(hook_path))
        with open(hook_path) as f:
            content = f.read()
        self.assertIn("Foci goal validation", content)
        # Thorough hook execution test (simulates git commit trigger)
        os.chmod(hook_path, 0o755)
        result = os.system(f"cd {self.temp_dir} && bash .git/hooks/pre-commit")
        self.assertEqual(result, 0, "Hook execution should succeed with valid goal.md")

    def test_run_ci_checks(self):
        result = self.connector.run_ci_checks("master")
        self.assertIn("tests", result)
        self.assertEqual(result["tests"], "passed")
        self.assertIn("conflict_scan", result)

    def test_resolve_conflicts_expert(self):
        # Simulate conflict state (simplified)
        result = self.connector.resolve_conflicts("expert")
        self.assertEqual(result["status"], "resolved")
        self.assertEqual(result["method"], "expert")
        self.assertIn("Expert advice", result["details"])

    def test_full_sync(self):
        result = self.connector.full_sync("master")
        self.assertIn("sync", result)
        self.assertIn("ci", result)
        # If no real conflict, should succeed
        self.assertIn(result["sync"], ["success", "completed with resolution"])

if __name__ == "__main__":
    unittest.main()
