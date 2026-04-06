# src/agents/assistant/output_preview.py
"""OutputPreview — slide-in panel showing the latest generated file (iframe for HTML, source for code)."""
import html
from pathlib import Path
import gradio as gr


class OutputPreview:
    """Reusable Gradio component that previews the agent's output file."""

    def __init__(self, static_base: str = "http://localhost:8000", out_dir: str = "out"):
        self.static_base = static_base
        self.out_dir = Path(out_dir)
        self._current_file: str | None = None

    def _latest_output_file(self) -> str | None:
        """Auto-detect the most recently modified file in out/ directory (recursive)."""
        try:
            files = [f for f in self.out_dir.rglob("*")
                     if f.is_file() and f.suffix in ('.html', '.htm', '.py', '.js')
                     and 'research_reports' not in str(f)]
            if files:
                latest = max(files, key=lambda f: f.stat().st_mtime)
                return str(latest)
        except Exception:
            pass
        return None

    def build_preview_html(self, filepath: str | None = None) -> str:
        filepath = filepath or self._current_file or self._latest_output_file()
        if not filepath or filepath == "unknown":
            return (
                '<div style="text-align:center;padding:3rem;color:#888;font-family:sans-serif;">'
                '<p style="font-size:1.4rem;">No output file yet.</p>'
                '<p>Run a focus task to see a preview here.</p>'
                '</div>'
            )

        path = Path(filepath)
        if not path.exists():
            return (
                f'<div style="text-align:center;padding:2rem;color:#c44;">'
                f'<p>File not found: <code>{html.escape(str(path))}</code></p>'
                f'</div>'
            )

        name = path.name
        # Build URL with subfolder if file is nested under out/
        try:
            rel = path.relative_to(Path("out").resolve())
            url = f"{self.static_base}/out/{rel}"
        except ValueError:
            url = f"{self.static_base}/out/{name}"

        if name.endswith((".html", ".htm")):
            # Read the HTML file and embed it directly via srcdoc iframe
            # (Gradio blocks src= iframes but allows srcdoc)
            try:
                file_content = path.read_text(encoding="utf-8")
            except Exception:
                file_content = ""
            # Escape for srcdoc attribute (double-encode quotes and ampersands)
            srcdoc_content = (file_content
                .replace("&", "&amp;")
                .replace('"', "&quot;")
                .replace("<", "&lt;")
                .replace(">", "&gt;"))
            return (
                f'<div style="font-family:sans-serif;">'
                f'<div style="display:flex;justify-content:space-between;align-items:center;padding:0.5rem 0;">'
                f'<strong style="color:#e94560;">{html.escape(name)}</strong>'
                f'<a href="{url}" target="_blank" style="color:#0af;text-decoration:none;font-size:0.9rem;">'
                f'Open in new tab &#x2197;</a>'
                f'</div>'
                f'<iframe srcdoc="{srcdoc_content}" '
                f'style="width:100%;height:600px;border:2px solid #333;border-radius:8px;background:#fff;" '
                f'sandbox="allow-scripts allow-same-origin"></iframe>'
                f'</div>'
            )

        # Non-HTML: show source code
        try:
            content = path.read_text(encoding="utf-8")[:50_000]
        except Exception as e:
            content = f"Error reading file: {e}"

        return (
            f'<div style="font-family:sans-serif;">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;padding:0.5rem 0;">'
            f'<strong style="color:#e94560;">{html.escape(name)}</strong>'
            f'<a href="{url}" target="_blank" style="color:#0af;text-decoration:none;font-size:0.9rem;">'
            f'Open in new tab &#x2197;</a>'
            f'</div>'
            f'<pre style="background:#1a1a2e;color:#eee;padding:1rem;border-radius:8px;'
            f'overflow:auto;max-height:600px;font-size:0.85rem;line-height:1.5;">'
            f'<code>{html.escape(content)}</code></pre>'
            f'</div>'
        )

    def render_panel(self) -> dict:
        """Call inside a gr.Blocks context. Returns component refs for wiring."""
        preview_html = gr.HTML(value=self.build_preview_html(), label="Preview")
        refresh_btn = gr.Button("Refresh Preview", variant="secondary", size="sm")
        refresh_btn.click(fn=lambda: self.build_preview_html(), outputs=[preview_html])
        return {"preview_html": preview_html, "refresh_btn": refresh_btn}
