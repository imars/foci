// Headless browser runtime error checker for generated HTML files.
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
    // Click Scramble if it exists (triggers animation code paths)
    try { await page.click('#scramble-btn', { timeout: 2000 }); } catch (_) {}
    // Wait for animation to run
    await page.waitForTimeout(3000);
  } catch (e) {
    errors.push('Page load failed: ' + e.message);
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
