# src/learner/metrics/__init__.py
"""Metric modules — M2 baseline queries.

Each metric is a one-file analysis tool that reads the observation log
and returns a (window, sessions_total, sessions_with_regression, rate)
summary. Not a dashboard, not a benchmark runner. M3 will absorb these
into the eval harness.
"""
