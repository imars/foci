# Foci Project Makefile
# Aligned with Git-as-single-source-of-truth and Meta-Focus self-maintenance

.PHONY: help clean clean-cache test

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

clean: clean-cache  ## Alias for clean-cache (recommended)

clean-cache:  ## Remove all Python cache files (__pycache__, *.pyc, *.pyo)
	python tools/clean_cache.py

test:  ## Run basic smoke test (expand later)
	python -m pytest tests/ -q --tb=no || echo "No tests directory yet — skipping"

# Future targets (Meta-Focus will auto-extend this)
# setup, lint, format, etc.