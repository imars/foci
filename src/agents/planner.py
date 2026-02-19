# src/agents/planner.py
"""
PlannerAgent — Foci MVP (stabilized on agent/focus-mvp-stabilization)
Exact match for pa_runtime.py expectations (accepts llm= injection)
BUT forces a clean synchronous ChatOpenAI with string API key.
This bypasses the bad async-key llm coming from PARuntime.__init__.
"""

import os
from typing import Dict, Any, Tuple

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser


class PlannerAgent:
    """Planner role. Accepts llm from runtime but ALWAYS uses a guaranteed sync version."""

    def __init__(self, llm=None):
        # ── FORCE SYNCHRONOUS LLM (critical for LangGraph .invoke) ──
        # Ignore whatever async-key llm PARuntime injected — recreate clean
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key or not api_key.startswith("sk-"):
            raise ValueError(
                "❌ OPENAI_API_KEY is missing or invalid.\n"
                "   Run in your terminal:\n"
                "       export OPENAI_API_KEY=sk-...\n"
                "   or create a .env file in the project root and restart."
            )

        self.llm = ChatOpenAI(
            model="gpt-4o-mini",
            api_key=api_key,          # ← plain string = sync client guaranteed
            temperature=0.2,
            max_tokens=2048,
            request_timeout=60.0,
        )

        # Prompt & chain exactly as expected by your uploaded focus manifest + runtime
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", """You are the Planner inside the Foci agent system.

Focus Manifest:
{focus_manifest}

Current conversation / state:
{messages}

Output EXACTLY in this format (nothing else):

NEXT_STEP: <one clear actionable step>
REASON: <why this step now>
ASSIGNED_ROLE: <planner|executor|reviewer|memory|bus>
NEXT_FOCUS_ID: <keep same or new UUID if branching>

Respect the loaded manifest. Be concise and actionable."""),
            MessagesPlaceholder(variable_name="messages"),
        ])

        self.chain = self.prompt | self.llm | StrOutputParser()

    def plan(self, state: Dict[str, Any], focus_manifest: str) -> Tuple[str, str]:
        """Called by pa_runtime.planner_node — matches your uploaded codebase exactly."""
        response = self.chain.invoke({
            "messages": state.get("messages", []),
            "focus_manifest": focus_manifest,
        })

        # Role extraction (preserves original logic from project files)
        next_role = "executor"
        if "ASSIGNED_ROLE:" in response:
            try:
                role_part = response.split("ASSIGNED_ROLE:")[1].strip().split()[0].lower()
                if role_part in ("planner", "executor", "reviewer", "memory", "bus"):
                    next_role = role_part
            except (IndexError, AttributeError):
                pass

        return response, next_role