// Headless browser runtime + functional checker for generated HTML files.
// Usage: NODE_PATH=$(npm root -g) node scripts/check_html_runtime.js <path-to-html>
// Exit 0 = no errors, Exit 1 = errors found (JSON array on stdout).
// Requires: playwright-core + chromium browser installed.

const { chromium } = require('playwright-core');

(async () => {
  const filePath = process.argv[2];
  if (!filePath) {
    console.error('Usage: node check_html_runtime.js <html-file>');
    process.exit(2);
  }

  let browser;
  try {
    browser = await chromium.launch({ headless: true });
  } catch (e) {
    // Playwright not available — exit cleanly so caller can skip
    console.log('SKIP');
    process.exit(0);
  }

  const page = await browser.newPage();
  const errors = [];
  page.on('pageerror', err => {
    const msg = err.message || String(err);
    if (!errors.includes(msg)) errors.push(msg);
  });

  try {
    await page.goto('file://' + filePath, { waitUntil: 'networkidle', timeout: 15000 });
    // Wait for CDN scripts to load and initialize
    await page.waitForTimeout(2000);

    // --- Phase 1: Scramble ---
    const hasScramble = await page.$('#scramble-btn');
    if (hasScramble) {
      await page.click('#scramble-btn');
      // Wait for scramble animation to finish (20 moves × 100ms + buffer)
      await page.waitForTimeout(4000);
    }

    // --- Phase 2: Solve ---
    const hasSolve = await page.$('#solve-btn');
    if (hasSolve && hasScramble) {
      await page.click('#solve-btn');
      // Wait for solve animation (solutions are typically <25 moves × 150ms + buffer)
      await page.waitForTimeout(8000);

      // --- Phase 3: Verify solve correctness ---
      // Check that all cubies are back at their initial positions
      const solveResult = await page.evaluate(() => {
        if (typeof cubeGroup === 'undefined') return { skip: true };
        const cubies = cubeGroup.children;
        let misplaced = 0;
        for (let i = 0; i < cubies.length; i++) {
          const c = cubies[i];
          const ip = c.userData.initialPosition;
          if (!ip) continue;
          const dx = Math.abs(c.position.x - ip.x);
          const dy = Math.abs(c.position.y - ip.y);
          const dz = Math.abs(c.position.z - ip.z);
          if (dx > 0.1 || dy > 0.1 || dz > 0.1) misplaced++;
        }
        // Also check if animating is stuck
        const stuck = (typeof animating !== 'undefined' && animating);
        return { misplaced, stuck, total: cubies.length };
      });

      if (!solveResult.skip) {
        if (solveResult.stuck) {
          errors.push('Solve animation is stuck — animating flag never cleared. Check animation queue and tickAnimation logic.');
        }
        if (solveResult.misplaced > 0) {
          errors.push(`Solve failed: ${solveResult.misplaced}/${solveResult.total} cubies not in solved position after solve completed. The solver must return all cubies to their initial positions.`);
        }
      }
    }
  } catch (e) {
    errors.push('Page load/interaction failed: ' + e.message);
  }

  await browser.close();

  if (errors.length > 0) {
    // Deduplicate and limit to first 5 unique errors
    const unique = [...new Set(errors)].slice(0, 5);
    console.log(JSON.stringify(unique));
    process.exit(1);
  }
  console.log('NO_ERRORS');
})();
