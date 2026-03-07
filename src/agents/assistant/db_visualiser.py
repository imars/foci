# src/agents/assistant/db_visualiser.py
"""
Foci Assistant — Database Visualiser Component
FIXED for Gradio 6.x:
- Removed invalid `height=` argument (use max_height or Column wrapper — here we removed for compatibility)
- Fixed lambda unpacking bug in refresh handler (*update_charts + summary)
- All other features (research summary, topic/time filters, charts, vector search) preserved exactly
Read-only, uses existing DbSkill + VectorMemory. Sandbox-safe.
"""

import gradio as gr
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Any
import plotly.express as px
import plotly.graph_objects as go

from src.skills.db_skill import get_db_skill
from src.memory.vector_memory import get_vector_memory
from src.memory.simple_memory import memory


class DatabaseVisualiser:
    """Reusable component for the DB visualisation panel (slide-in drawer)."""

    def __init__(self):
        self.db = get_db_skill()
        self.vector_mem = get_vector_memory()
        print("✅ [DatabaseVisualiser] Component ready — connected to DbSkill + VectorMemory")

    def get_db_stats(self) -> Dict:
        """Return summary statistics for all tables + LLM stats."""
        stats = self.db.get_db_stats()
        llm_stats = memory.get("llm_stats", {"calls": 0, "model": "unknown"})
        try:
            # Latest activity
            conn = __import__("sqlite3").connect(self.db.DB_PATH)
            c = conn.cursor()
            c.execute("SELECT MAX(timestamp) FROM conversations")
            latest = c.fetchone()[0] or "Never"
            conn.close()
        except Exception:
            latest = "Never"

        return {
            "tables": stats,
            "llm_calls": llm_stats.get("calls", 0),
            "latest_activity": latest,
            "vector_entries": self.vector_mem.collection.count() if hasattr(self.vector_mem, "collection") else 0,
        }

    def build_research_summary(self) -> str:
        """Auto-generated Research Summary (Top 5 facts + recent critic notes + key topics)."""
        facts = []
        try:
            conn = __import__("sqlite3").connect(self.db.DB_PATH)
            c = conn.cursor()
            c.execute("""
                SELECT subject, predicate, object, confidence, provenance, timestamp 
                FROM facts 
                ORDER BY confidence DESC, timestamp DESC LIMIT 5
            """)
            facts = c.fetchall()
            c.execute("SELECT note, confidence, topic, timestamp FROM critic_notes ORDER BY timestamp DESC LIMIT 5")
            critic_notes = c.fetchall()
            c.execute("SELECT DISTINCT topic FROM conversations WHERE topic != '' LIMIT 10")
            topics = [row[0] for row in c.fetchall() if row[0]]
            conn.close()
        except Exception:
            facts = []
            critic_notes = []
            topics = []

        summary = "### 📊 Research Summary\n\n"
        if facts:
            summary += "**Top 5 Facts** (by confidence):\n"
            for f in facts:
                summary += f"- **{f[0]}** {f[1]} **{f[2]}** (confidence: {f[3]}%) — {f[4]}\n"
        else:
            summary += "No high-confidence facts yet.\n"

        if critic_notes:
            summary += "\n**Recent Critic Notes**:\n"
            for n in critic_notes:
                summary += f"- {n[0]} (confidence: {n[1]}%) — {n[2]}\n"

        if topics:
            summary += "\n**Key Topics**: " + ", ".join(topics[:8])

        return summary

    def get_filtered_table(self, table_name: str, topic: str, start_date: str, end_date: str, min_conf: float) -> pd.DataFrame:
        """Unified filtered table for any DB table with topic/time/confidence filters."""
        try:
            conn = __import__("sqlite3").connect(self.db.DB_PATH)
            query = f"SELECT * FROM {table_name}"
            params = []
            where = []

            if topic and topic != "All":
                where.append("topic = ?")
                params.append(topic)
            if start_date:
                where.append("timestamp >= ?")
                params.append(start_date)
            if end_date:
                where.append("timestamp <= ?")
                params.append(end_date)
            if min_conf > 0 and table_name in ("facts", "critic_notes"):
                where.append("confidence >= ?")
                params.append(min_conf)

            if where:
                query += " WHERE " + " AND ".join(where)
            query += " ORDER BY timestamp DESC LIMIT 500"

            df = pd.read_sql_query(query, conn, params=params)
            conn.close()
            return df
        except Exception as e:
            print(f"⚠️ Table query failed for {table_name}: {e}")
            return pd.DataFrame({"error": [str(e)]})

    def get_topic_options(self) -> List[str]:
        """Auto-populate topic dropdown."""
        try:
            conn = __import__("sqlite3").connect(self.db.DB_PATH)
            c = conn.cursor()
            c.execute("SELECT DISTINCT topic FROM conversations WHERE topic != '' UNION SELECT DISTINCT topic FROM facts")
            topics = ["All"] + [row[0] for row in c.fetchall() if row[0]]
            conn.close()
            return topics[:50]
        except Exception:
            return ["All"]

    def render_research_db_tab(self):
        """Full Research DB tab with summary, filters, tables, and charts."""
        with gr.Column():
            gr.Markdown("## 📋 Research Database")

            # Summary cards + Research Summary
            stats = self.get_db_stats()
            with gr.Row():
                gr.Markdown(f"**Conversations**: {stats['tables'].get('conversations', 0)}")
                gr.Markdown(f"**Facts**: {stats['tables'].get('facts', 0)}")
                gr.Markdown(f"**LLM Calls**: {stats['llm_calls']}")
                gr.Markdown(f"**Latest**: {stats['latest_activity'][:19]}")

            summary_md = gr.Markdown(self.build_research_summary())

            # Filters
            with gr.Row():
                topic_dd = gr.Dropdown(choices=self.get_topic_options(), value="All", label="Topic Filter")
                start_date = gr.Textbox(
                    label="From (YYYY-MM-DD)",
                    value=(datetime.now() - timedelta(days=7)).strftime("%Y-%m-%d"),
                    placeholder="2026-03-01"
                )
                end_date = gr.Textbox(
                    label="To (YYYY-MM-DD)",
                    value=datetime.now().strftime("%Y-%m-%d"),
                    placeholder="2026-03-07"
                )
                conf_slider = gr.Slider(0, 100, value=60, label="Min Confidence %", visible=True)

            table_dd = gr.Dropdown(
                choices=["conversations", "facts", "llm_intermediates", "critic_notes", "tool_responses", "sources"],
                value="conversations",
                label="Table"
            )
            data_table = gr.DataFrame(label="Filtered Records")  # ← height removed for Gradio 6.x

            # Charts
            with gr.Row():
                timeline_plot = gr.Plot(label="Activity Timeline")
                conf_plot = gr.Plot(label="Confidence Distribution (Facts)")

            refresh_btn = gr.Button("🔄 Refresh All", variant="primary")

            # Event handlers
            def update_table(table, topic, sdate, edate, minc):
                df = self.get_filtered_table(table, topic, sdate, edate, minc)
                return df

            def update_charts(table, topic, sdate, edate, minc):
                df = self.get_filtered_table("conversations", topic, sdate, edate, 0)
                if not df.empty and "timestamp" in df.columns:
                    df["date"] = pd.to_datetime(df["timestamp"]).dt.date
                    timeline = px.line(df.groupby("date").size().reset_index(), x="date", y=0, title="Daily Activity")
                else:
                    timeline = go.Figure()

                facts_df = self.get_filtered_table("facts", topic, sdate, edate, 0)
                if not facts_df.empty and "confidence" in facts_df.columns:
                    conf_fig = px.histogram(facts_df, x="confidence", nbins=20, title="Fact Confidence Distribution")
                else:
                    conf_fig = go.Figure()

                return timeline, conf_fig

            # FIXED: Proper unpacking (*charts tuple) + summary → matches 4 outputs
            refresh_btn.click(
                fn=lambda t, top, sd, ed, mc: (
                    update_table(t, top, sd, ed, mc),
                    *update_charts(t, top, sd, ed, mc),
                    self.build_research_summary()
                ),
                inputs=[table_dd, topic_dd, start_date, end_date, conf_slider],
                outputs=[data_table, timeline_plot, conf_plot, summary_md]
            )

            # Live table update
            table_dd.change(update_table, [table_dd, topic_dd, start_date, end_date, conf_slider], data_table)
            for inp in (topic_dd, start_date, end_date, conf_slider):
                inp.change(update_table, [table_dd, topic_dd, start_date, end_date, conf_slider], data_table)

            return {
                "data_table": data_table,
                "timeline_plot": timeline_plot,
                "conf_plot": conf_plot,
                "summary_md": summary_md,
                "refresh_btn": refresh_btn,
            }

    def render_vector_store_tab(self):
        """Vector Store tab with live semantic search (separate as requested)."""
        with gr.Column():
            gr.Markdown("## 🔍 Vector Store (Chroma)")

            stats = f"Collection: **{self.vector_mem.collection_name}**  |  Entries: **{self.vector_mem.collection.count()}**  |  Model: **{self.vector_mem.embedding_model}**"
            gr.Markdown(stats)

            with gr.Row():
                search_input = gr.Textbox(label="Semantic Search Query", placeholder="What have we learned about researcher swarms?", lines=2)
                search_btn = gr.Button("🔎 Search", variant="primary")

            search_results = gr.DataFrame(label="Top Semantic Results")  # ← height removed

            with gr.Accordion("Quick Add Test Document", open=False):
                test_doc = gr.Textbox(label="Document Text", lines=3)
                add_btn = gr.Button("Add to Vector Memory", variant="secondary")

            # Live search handler
            def perform_search(query: str):
                if not query.strip():
                    return pd.DataFrame({"message": ["Enter a query"]})
                results = self.vector_mem.query(query, n_results=10, threshold=0.75)
                if not results:
                    return pd.DataFrame({"message": ["No matches above threshold"]})
                df = pd.DataFrame([{
                    "score": r["score"],
                    "text_preview": r["metadata"].get("text", "")[:200] + "...",
                    "timestamp": r["metadata"].get("timestamp", "")
                } for r in results])
                return df

            def add_test_document(text: str):
                if text.strip():
                    self.vector_mem.add([text])
                    return f"✅ Added 1 document. Total entries: {self.vector_mem.collection.count()}"
                return "Enter text first"

            search_btn.click(perform_search, search_input, search_results)
            add_btn.click(add_test_document, test_doc, search_results)

            return {
                "search_input": search_input,
                "search_btn": search_btn,
                "search_results": search_results,
                "test_doc": test_doc,
                "add_btn": add_btn,
            }

    def create_ui_component(self):
        """Returns the complete slide-in panel (call this from assistant.py)."""
        with gr.Blocks(title="Foci DB Visualiser") as demo:
            with gr.Tab("📋 Research DB"):
                self.render_research_db_tab()
            with gr.Tab("🔍 Vector Store"):
                self.render_vector_store_tab()

            gr.Button("🔄 Refresh Everything", variant="primary").click(
                lambda: (self.build_research_summary(),),
                outputs=[]
            )

        return demo