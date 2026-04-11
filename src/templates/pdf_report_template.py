#!/usr/bin/env python3
# src/templates/pdf_report_template.py
"""
Reusable PDF report template — data-driven, self-contained.

Usage:
    python pdf_report_template.py content.json
    python pdf_report_template.py  # uses inline CONTENT dict if defined

JSON schema:
{
  "title": "string",
  "subtitle": "string (optional)",
  "date_range": "string (optional)",
  "executive_summary": "string",
  "sections": [{"title": "string", "body": "string", "source_url": "string (optional)"}],
  "chart_data": [{"type": "bar|pie|line", "title": "string", "labels": [...], "values": [...]}],
  "sources": [{"title": "string", "url": "string"}]
}
"""
import json
import os
import re
import sys
import tempfile
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from fpdf import FPDF


# ---------------------------------------------------------------------------
# PDF class with header, footer, and helper methods
# ---------------------------------------------------------------------------

class ReportPDF(FPDF):
    """Professional PDF report renderer."""

    _title = "Report"
    _subtitle = ""
    _date_range = ""

    @staticmethod
    def _safe(text):
        """Sanitize text for latin-1 built-in fonts."""
        if not isinstance(text, str):
            text = str(text)
        return text.encode("latin-1", "replace").decode("latin-1")

    def header(self):
        self.set_font("Helvetica", "B", 22)
        self.set_text_color(25, 25, 112)
        self.cell(0, 12, self._safe(self._title), 0, 1, "C")
        if self._subtitle:
            self.set_font("Helvetica", "", 12)
            self.set_text_color(80, 80, 80)
            self.cell(0, 6, self._safe(self._subtitle), 0, 1, "C")
        if self._date_range:
            self.set_font("Helvetica", "I", 10)
            self.set_text_color(120, 120, 120)
            self.cell(0, 5, self._safe(self._date_range), 0, 1, "C")
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(150, 150, 150)
        self.cell(0, 5, f"Generated {datetime.now().strftime('%B %d, %Y')}", 0, 1, "C")
        self.ln(4)
        # Divider line
        self.set_draw_color(25, 25, 112)
        self.set_line_width(0.5)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(4)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(128, 128, 128)
        self.cell(0, 10, f"Page {self.page_no()}", 0, 0, "C")

    def chapter_title(self, title):
        self.set_font("Helvetica", "B", 15)
        self.set_fill_color(235, 238, 248)
        self.set_text_color(25, 25, 112)
        self.cell(0, 9, self._safe(title), 0, 1, "L", True)
        self.ln(3)

    def chapter_body(self, body):
        self.set_font("Helvetica", "", 10)
        self.set_text_color(40, 40, 40)
        self.multi_cell(0, 5, self._safe(body))
        self.ln(2)

    def source_link(self, url):
        """Render a source URL as blue text."""
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(30, 100, 200)
        self.cell(0, 4, self._safe(f"Source: {url}"), 0, 1)
        self.set_text_color(40, 40, 40)
        self.ln(2)


# ---------------------------------------------------------------------------
# Chart generators
# ---------------------------------------------------------------------------

CHART_COLORS = ["#2E86AB", "#A23B72", "#F18F01", "#C73E1D", "#3A7D44", "#6C5CE7"]


def _make_chart(chart_spec: dict) -> str:
    """Create a matplotlib chart from a spec dict, return temp PNG path."""
    chart_type = chart_spec.get("type", "bar")
    title = chart_spec.get("title", "Chart")
    labels = chart_spec.get("labels", [])
    values = chart_spec.get("values", [])

    if not labels or not values:
        return ""

    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = CHART_COLORS[: len(labels)]

    if chart_type == "pie":
        ax.pie(values, labels=labels, autopct="%1.1f%%", colors=colors, startangle=90)
        ax.axis("equal")
    elif chart_type == "line":
        ax.plot(labels, values, marker="o", linewidth=2, markersize=7, color=CHART_COLORS[0])
        ax.set_ylabel("Value")
        ax.grid(True, alpha=0.3)
    else:  # bar (default)
        x = np.arange(len(labels))
        ax.bar(x, values, color=colors)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha="right")
        ax.set_ylabel("Value")

    ax.set_title(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(tmp.name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return tmp.name


# ---------------------------------------------------------------------------
# Report renderer
# ---------------------------------------------------------------------------

def render_report(content: dict, output_filename: str = "") -> str:
    """Render a PDF from a content dict.  Returns the output filename."""

    title = content.get("title", "Report")
    subtitle = content.get("subtitle", "")
    date_range = content.get("date_range", "")
    exec_summary = content.get("executive_summary", "")
    sections = content.get("sections", [])
    chart_data = content.get("chart_data", [])
    sources = content.get("sources", [])

    if not output_filename:
        safe_title = re.sub(r"[^a-zA-Z0-9]+", "_", title).strip("_").lower()[:60]
        output_filename = f"{safe_title}_report.pdf"

    pdf = ReportPDF()
    pdf._title = title
    pdf._subtitle = subtitle
    pdf._date_range = date_range
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.add_page()

    # --- Executive Summary ---
    if exec_summary:
        pdf.chapter_title("Executive Summary")
        pdf.chapter_body(exec_summary)

    # --- Charts (placed after summary, before detailed sections) ---
    chart_paths = []
    for spec in chart_data:
        path = _make_chart(spec)
        if path:
            chart_paths.append(path)
            try:
                pdf.image(path, x=15, w=180)
                pdf.ln(4)
            except Exception as e:
                print(f"[PDFTemplate] Chart embed failed: {e}")

    # --- Detailed Sections ---
    for section in sections:
        pdf.chapter_title(section.get("title", "Section"))
        pdf.chapter_body(section.get("body", ""))
        url = section.get("source_url", "")
        if url:
            pdf.source_link(url)

    # --- Sources / References ---
    if sources:
        pdf.add_page()
        pdf.chapter_title("Sources & References")
        pdf.set_font("Helvetica", "", 9)
        for i, src in enumerate(sources, 1):
            text = f"[{i}] {src.get('title', 'Source')} - {src.get('url', '')}"
            pdf.multi_cell(0, 5, pdf._safe(text))
            pdf.ln(1)

    # --- Save ---
    pdf.output(output_filename)

    # Cleanup chart temps
    for p in chart_paths:
        try:
            os.unlink(p)
        except OSError:
            pass

    print(f"PDF generated: {output_filename}")
    return output_filename


# ---------------------------------------------------------------------------
# Content placeholder — populated by the coder agent in Step 2
# ---------------------------------------------------------------------------

CONTENT = {}


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    if len(sys.argv) > 1 and os.path.isfile(sys.argv[1]):
        with open(sys.argv[1], "r", encoding="utf-8") as f:
            data = json.load(f)
    elif CONTENT:
        data = CONTENT
    else:
        print("Usage: python pdf_report_template.py <content.json>")
        print("   or: populate the CONTENT dict in this file.")
        sys.exit(1)

    render_report(data)


if __name__ == "__main__":
    main()
