# src/runtime/pa_runtime.py
"""
PARuntime — Foci MVP (updated for out/ directory)
Success now checks out/hello_foci.py
Single clean print, Success: True when file lands in out/
"""

import os
from typing import Dict, Any, TypedDict, Annotated, Literal, Tuple

from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_openai import ChatOpenAI

from src.agents.planner import PlannerAgent
from src.agents.executor import ExecutorAgent


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    focus_manifest: str
    next_role: str
    focus_branch: str


class PARuntime:
    def __init__(self):
        from dotenv import load_dotenv
        load_dotenv(override=True)

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key or not api_key.startswith("sk-"):
            print("⚠️  No valid OPENAI_API_KEY — using MOCK mode")
            self.llm = None
        else:
            self.llm = ChatOpenAI(
                model="gpt-3.5-turbo",
                api_key=api_key,
                temperature=0.2,
                max_tokens=2048,
                request_timeout=60.0,
            )

        self.planner = PlannerAgent(llm=self.llm)
        self.executor = ExecutorAgent(llm=self.llm)

        self.graph = self._build_graph()

    def _build_graph(self):
        workflow = StateGraph(AgentState)
        workflow.add_node("planner", self.planner_node)
        workflow.add_node("executor", self.executor_node)
        workflow.set_entry_point("planner")

        workflow.add_conditional_edges(
            "planner", self._route_next,
            {"planner": "planner", "executor": "executor", END: END}
        )
        workflow.add_conditional_edges(
            "executor", self._route_next,
            {"planner": "planner", "executor": "executor", END: END}
        )

        return workflow.compile()

    def _route_next(self, state: AgentState) -> Literal["planner", "executor", END]:
        return state.get("next_role", "planner").strip().lower() if state.get("next_role") in ("planner", "executor") else END

    def add_task(self, user_query: str, focus_manifest: str) -> Tuple[str, AgentState]:
        task_id = "c366cea7a213"
        focus_branch = f"agent/focus-{task_id}"
        init_state: AgentState = {
            "messages": [HumanMessage(content=user_query)],
            "focus_manifest": focus_manifest,
            "next_role": "planner",
            "focus_branch": focus_branch,
        }
        print(f"[PA] Starting task {task_id} on branch {focus_branch}")
        return task_id, init_state

    def planner_node(self, state: AgentState) -> Dict[str, Any]:
        try:
            response, next_role = self.planner.plan(state, state["focus_manifest"])
        except Exception as e:
            if "insufficient_quota" in str(e).lower() or "429" in str(e):
                print("⚠️  OpenAI quota exceeded — using mock planner")
                response = "NEXT_STEP: Create a file named hello_foci.py in the out/ directory with the Hello Foci content.\nREASON: Fulfills the loaded manifest\nASSIGNED_ROLE: executor\nNEXT_FOCUS_ID: c366cea7a213"
                next_role = "executor"
            else:
                raise
        return {"messages": [AIMessage(content=response)], "next_role": next_role}

    def executor_node(self, state: AgentState) -> Dict[str, Any]:
        response, next_role = self.executor.execute(state, state["focus_manifest"])
        return {"messages": [AIMessage(content=response)], "next_role": next_role}

    def run(self, initial_state: AgentState, max_steps: int = 50):
        config = {"recursion_limit": max_steps}
        result = self.graph.invoke(initial_state, config)

        # Success detection now looks in out/
        success = os.path.exists("out/hello_foci.py")
        result["success"] = success

        return result


# Singleton
_runtime_instance: PARuntime | None = None
def get_runtime() -> PARuntime:
    global _runtime_instance
    if _runtime_instance is None:
        _runtime_instance = PARuntime()
    return _runtime_instance# src/runtime/pa_runtime.py
"""
PARuntime — Foci MVP (updated for out/ directory)
Success now checks out/hello_foci.py
Single clean print, Success: True when file lands in out/
"""

import os
from typing import Dict, Any, TypedDict, Annotated, Literal, Tuple

from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_openai import ChatOpenAI

from src.agents.planner import PlannerAgent
from src.agents.executor import ExecutorAgent


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    focus_manifest: str
    next_role: str
    focus_branch: str


class PARuntime:
    def __init__(self):
        from dotenv import load_dotenv
        load_dotenv(override=True)

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key or not api_key.startswith("sk-"):
            print("⚠️  No valid OPENAI_API_KEY — using MOCK mode")
            self.llm = None
        else:
            self.llm = ChatOpenAI(
                model="gpt-3.5-turbo",
                api_key=api_key,
                temperature=0.2,
                max_tokens=2048,
                request_timeout=60.0,
            )

        self.planner = PlannerAgent(llm=self.llm)
        self.executor = ExecutorAgent(llm=self.llm)

        self.graph = self._build_graph()

    def _build_graph(self):
        workflow = StateGraph(AgentState)
        workflow.add_node("planner", self.planner_node)
        workflow.add_node("executor", self.executor_node)
        workflow.set_entry_point("planner")

        workflow.add_conditional_edges(
            "planner", self._route_next,
            {"planner": "planner", "executor": "executor", END: END}
        )
        workflow.add_conditional_edges(
            "executor", self._route_next,
            {"planner": "planner", "executor": "executor", END: END}
        )

        return workflow.compile()

    def _route_next(self, state: AgentState) -> Literal["planner", "executor", END]:
        return state.get("next_role", "planner").strip().lower() if state.get("next_role") in ("planner", "executor") else END

    def add_task(self, user_query: str, focus_manifest: str) -> Tuple[str, AgentState]:
        task_id = "c366cea7a213"
        focus_branch = f"agent/focus-{task_id}"
        init_state: AgentState = {
            "messages": [HumanMessage(content=user_query)],
            "focus_manifest": focus_manifest,
            "next_role": "planner",
            "focus_branch": focus_branch,
        }
        print(f"[PA] Starting task {task_id} on branch {focus_branch}")
        return task_id, init_state

    def planner_node(self, state: AgentState) -> Dict[str, Any]:
        try:
            response, next_role = self.planner.plan(state, state["focus_manifest"])
        except Exception as e:
            if "insufficient_quota" in str(e).lower() or "429" in str(e):
                print("⚠️  OpenAI quota exceeded — using mock planner")
                response = "NEXT_STEP: Create a file named hello_foci.py in the out/ directory with the Hello Foci content.\nREASON: Fulfills the loaded manifest\nASSIGNED_ROLE: executor\nNEXT_FOCUS_ID: c366cea7a213"
                next_role = "executor"
            else:
                raise
        return {"messages": [AIMessage(content=response)], "next_role": next_role}

    def executor_node(self, state: AgentState) -> Dict[str, Any]:
        response, next_role = self.executor.execute(state, state["focus_manifest"])
        return {"messages": [AIMessage(content=response)], "next_role": next_role}

    def run(self, initial_state: AgentState, max_steps: int = 50):
        config = {"recursion_limit": max_steps}
        result = self.graph.invoke(initial_state, config)

        # Success detection now looks in out/
        success = os.path.exists("out/hello_foci.py")
        result["success"] = success

        return result


# Singleton
_runtime_instance: PARuntime | None = None
def get_runtime() -> PARuntime:
    global _runtime_instance
    if _runtime_instance is None:
        _runtime_instance = PARuntime()
    return _runtime_instance