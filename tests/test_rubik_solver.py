"""Integration test for Rubik's Cube solver animation.
Ensures that clicking Scramble then Solve results in a solved state without errors.
"""

import pytest
try:
    from playwright.sync_api import sync_playwright
except ImportError:
    pytest.importorskip("playwright")

@pytest.mark.integration
def test_rubik_solver_animation():
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        # Assuming the dev server is running at localhost:7860 (as per project conventions)
        page.goto("http://localhost:7860/loki-site/showcases/rubiks/")
        page.wait_for_load_state('networkidle')
        page.wait_for_selector("#scramble-btn")
        page.click("#scramble-btn")
        # Allow scramble animation to finish
        page.wait_for_timeout(500)
        page.click("#solve-btn")
        # Wait for status to indicate solved
        page.wait_for_function(
            "document.getElementById('status').textContent.includes('Solved')",
            timeout=10000,
        )
        assert "Solved!" in page.inner_text("#status")
        browser.close()
