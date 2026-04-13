<script>
  /** @type {{ source: string, onerror?: (msg: string) => void }} */
  let { source, onerror } = $props();

  let containerEl = $state(null);
  let compiling = $state(false);
  let compileError = $state(null);
  let pdfUrl = $state(null);

  // Cached engine instance — survives re-renders
  let engine = null;
  let engineReady = false;
  let scriptLoaded = false;

  function loadScript() {
    if (scriptLoaded) return Promise.resolve();
    return new Promise((resolve, reject) => {
      if (window.PdfTeXEngine) { scriptLoaded = true; resolve(); return; }
      const s = document.createElement('script');
      s.src = '/swiftlatex/PdfTeXEngine.js';
      s.onload = () => { scriptLoaded = true; resolve(); };
      s.onerror = () => reject(new Error('Failed to load PdfTeXEngine.js'));
      document.head.appendChild(s);
    });
  }

  async function getEngine() {
    if (engineReady && engine?.isReady()) return engine;
    await loadScript();
    engine = new window.PdfTeXEngine();
    await engine.loadEngine();
    // Note: SwiftLaTeX CDN (texlive2.swiftlatex.com) is offline/unmaintained.
    // The WASM pdfTeX engine includes article.cls and basic fonts built-in.
    // Packages like geometry, hyperref, beamer, tikz are NOT available — compilation
    // will fail for those, which is handled gracefully by the error UI.
    engineReady = true;
    return engine;
  }

  $effect(() => {
    const src = source;
    if (!src) return;

    compiling = true;
    compileError = null;

    // Revoke previous blob URL
    if (pdfUrl) {
      URL.revokeObjectURL(pdfUrl);
      pdfUrl = null;
    }

    getEngine().then(async (eng) => {
      // Strip double-escaped backslashes that some models produce
      const cleaned = src.replace(/\\\\/g, '\\');
      eng.writeMemFSFile("main.tex", cleaned);
      eng.setEngineMainFile("main.tex");

      // Timeout to prevent Chrome from hanging if WASM gets stuck
      const timeout = new Promise((_, reject) =>
        setTimeout(() => reject(new Error('Compilation timed out (15s). The document may use packages not available in the browser engine.')), 15000)
      );
      const result = await Promise.race([eng.compileLaTeX(), timeout]);

      if (result.status === 0 && result.pdf) {
        const blob = new Blob([result.pdf], { type: 'application/pdf' });
        pdfUrl = URL.createObjectURL(blob);
        compiling = false;
      } else {
        compiling = false;
        const logLines = (result.log || '').split('\n');
        const errorLines = logLines.filter(l => l.startsWith('!') || l.includes('Error') || l.includes('not found'));
        let msg = errorLines.length > 0
          ? errorLines.slice(0, 5).join('\n')
          : 'Compilation failed (see log)';
        // Hint about missing packages
        const missingPkg = logLines.find(l => l.includes('File') && l.includes('not found'));
        if (missingPkg) {
          msg += '\n\nNote: The browser LaTeX engine only supports basic article/report classes. Packages like beamer, tikz, and hyperref are not available in-browser.';
        }
        compileError = msg;
        onerror?.(msg);
      }
    }).catch(err => {
      compiling = false;
      compileError = err.message || 'Failed to initialize LaTeX engine';
      onerror?.(compileError);
    });
  });
</script>

<div class="latex-doc-wrapper">
  {#if compiling}
    <div class="flex items-center justify-center h-full text-[var(--text-muted)] text-sm">
      <div class="text-center space-y-2">
        <div class="text-2xl opacity-40">&#9881;</div>
        <p>Compiling LaTeX...</p>
        <p class="text-[10px] opacity-50">First compile may take a few seconds</p>
      </div>
    </div>
  {:else if pdfUrl}
    <embed
      src={pdfUrl}
      type="application/pdf"
      class="w-full h-full border-0"
      title="Compiled LaTeX document"
    />
  {:else if compileError}
    <div class="flex flex-col h-full">
      <div class="error-banner">Compilation failed</div>
      <pre class="error-log">{compileError}</pre>
    </div>
  {/if}
</div>

<style>
  .latex-doc-wrapper {
    width: 100%;
    height: 100%;
    overflow: hidden;
    position: relative;
  }

  .error-banner {
    padding: 0.5rem 1rem;
    background: #dc2626;
    color: white;
    font-size: 12px;
    font-weight: bold;
    font-family: var(--font-mono);
  }

  .error-log {
    flex: 1;
    margin: 0;
    padding: 1rem;
    font-size: 11px;
    line-height: 1.5;
    white-space: pre-wrap;
    word-break: break-word;
    color: var(--text-secondary);
    font-family: var(--font-mono);
    overflow: auto;
    background: var(--bg-primary);
  }
</style>
