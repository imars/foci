<script>
  /** @type {{ source: string, onerror?: (msg: string) => void }} */
  let { source, onerror } = $props();

  let compiling = $state(false);
  let compileError = $state(null);
  let pdfUrl = $state(null);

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

    fetch('/api/latex/compile', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ source: src }),
    })
      .then(r => r.json())
      .then(result => {
        if (result.status === 0 && result.pdf_base64) {
          const binary = atob(result.pdf_base64);
          const bytes = new Uint8Array(binary.length);
          for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
          const blob = new Blob([bytes], { type: 'application/pdf' });
          pdfUrl = URL.createObjectURL(blob);
          compiling = false;
        } else {
          compiling = false;
          const msg = result.log || 'Compilation failed';
          compileError = msg;
          onerror?.(msg);
        }
      })
      .catch(err => {
        compiling = false;
        compileError = err.message || 'Failed to compile LaTeX';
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
        <p class="text-[10px] opacity-50">Compiling via server</p>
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
