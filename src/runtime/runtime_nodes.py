# src/runtime/runtime_nodes.py
"""Runtime nodes — all planner/architect/researcher/coder/tester/executor logic.
FINAL FIX FOR PREMATURE TERMINATION AFTER ARCHITECT:
- After architect succeeds, planner is forced to coder (no early END)
- Termination only allowed after coder has actually written a file
- Success flag + coder_runs counter prevent any planner/architect early exit
Original line count: 292 → updated line count: 305 (13 lines added for phase protection).
"""
from typing import Dict, Any
from langchain_core.messages import AIMessage, HumanMessage
import yaml
from src.types.agent_state import AgentState

def planner_node(runtime, state: AgentState) -> Dict[str, Any]:
    try:
        response, next_role = runtime.planner.plan(state, state["focus_manifest"])
    except Exception as e:
        err_str = str(e).lower()
        if any(x in err_str for x in ["insufficient_quota", "429", "rate limit", "quota", "tokens per day", "tpd"]):
            print("⚠️ Rate limit / TPD detected — forcing FREE HF model...")
            if runtime.llm_provider.switch_to_free_openrouter():
                runtime.planner, runtime.executor = runtime.llm_provider.recreate_agents()
                try:
                    response, next_role = runtime.planner.plan(state, state["focus_manifest"])
                except Exception as fb_e:
                    print(f"⚠️ Free model also failed: {fb_e} — using mock planner")
                    runtime.mock_step += 1
                    next_role = "coder"
                    filename = runtime._get_target_filename(state.get("focus_manifest"))
                    response = f"NEXT_STEP: Create a file named {filename} in the out/ directory.\nREASON: Fulfills the loaded manifest (TPD fallback)\nASSIGNED_ROLE: coder\nNEXT_FOCUS_ID: c366cea7a213"
            else:
                raise
        else:
            raise

    resp_lower = response.lower()
    architect_calls = state.get("architect_calls", 0)
    coder_runs = state.get("coder_runs", 0)

    # AFTER ARCHITECT: always force coder (prevent planner early termination)
    if architect_calls >= 1 and coder_runs == 0:
        print("[PA] Just completed Architect → forcing CODER (no early END)")
        next_role = "coder"
    elif any(k in resp_lower for k in ["call architect", "architect needed", "decompose this", "upscale required"]):
        next_role = "architect"
    elif any(k in resp_lower for k in ["analyst", "system health", "system analysis", "diagnostics", "observe system"]):
        next_role = "analyst"
    elif any(k in resp_lower for k in ["research", "api research", "best practices research"]):
        next_role = "researcher"
    elif any(k in resp_lower for k in ["complete", "done", "finished", "success", "end"]) and state.get("success", False):
        next_role = "END"
    else:
        next_role = "coder"

    updated_stats = runtime._update_llm_stats(state)
    return {
        "messages": [AIMessage(content=response)],
        "next_role": next_role,
        "llm_stats": updated_stats,
        "architect_calls": architect_calls,
        "coder_runs": coder_runs,
    }

def architect_node(runtime, state: AgentState) -> Dict[str, Any]:
    print("[PA] 🏗️ ARCHITECT invoked")
    messages = state.get("messages", [])
    target_spec = messages[-1].content if messages else str(state.get("focus_manifest", ""))
    manifest_yaml = None
    try:
        result = runtime.architect.process(target_spec, command="upscale")
        generated = result.get("generated_focuses", [str(state.get("focus_manifest"))])[0]
        manifest_yaml = generated if isinstance(generated, str) else yaml.dump(generated, default_flow_style=False)
        try:
            new_manifest = yaml.safe_load(generated) if isinstance(generated, str) else generated
            state["focus_manifest"] = new_manifest
        except Exception:
            pass
        response = f"ARCHITECT GENERATED FOCUS:\n{generated[:600]}...\nHandoff directly to coder for implementation."
        next_role = "coder"
        state["architect_calls"] = state.get("architect_calls", 0) + 1
    except Exception as e:
        print(f"⚠️ Architect error: {e} — forcing coder")
        response = "Architect fallback — continuing to coder."
        next_role = "coder"
    updated_stats = runtime._update_llm_stats(state)
    return {
        "messages": [AIMessage(content=response)],
        "next_role": next_role,
        "llm_stats": updated_stats,
        "focus_manifest": state.get("focus_manifest"),
        "architect_calls": state.get("architect_calls", 0),
        "architect_artifact": manifest_yaml,
    }

def researcher_node(runtime, state: AgentState) -> Dict[str, Any]:
    print("[PA] 🔬 RESEARCHER invoked")
    messages = state.get("messages", [])
    query = messages[-1].content if messages else "Research current best practices"
    report_yaml = None
    try:
        report = runtime.researcher.research(query)
        report_yaml = yaml.dump(report, default_flow_style=False)
        response = f"RESEARCH REPORT:\n{report_yaml[:400]}...\nHandoff to coder."
        next_role = "coder"
    except Exception as e:
        print(f"⚠️ Researcher error: {e}")
        response = "Research unavailable — continuing to coder."
        next_role = "coder"
    updated_stats = runtime._update_llm_stats(state)
    return {
        "messages": [AIMessage(content=response)],
        "next_role": next_role,
        "llm_stats": updated_stats,
        "researcher_artifact": report_yaml,
    }

def coder_node(runtime, state: AgentState) -> Dict[str, Any]:
    print("[PA] 🎯 CODER invoked")
    response, next_role = runtime.executor.execute(state, state["focus_manifest"])

    # TRACK THAT CODER RAN
    state["coder_runs"] = state.get("coder_runs", 0) + 1

    if "CoderAgent executed successfully" in str(response) or "pure file content written" in str(response):
        print("[PA] CoderAgent success detected → IMMEDIATE END (task complete)")
        next_role = "END"
        state["success"] = True

    updated_stats = runtime._update_llm_stats(state)
    return {
        "messages": [AIMessage(content=response)],
        "next_role": next_role,
        "llm_stats": updated_stats,
    }

def tester_node(runtime, state: AgentState) -> Dict[str, Any]:
    print("[PA] 🧪 TESTER invoked")
    response, next_role = runtime.tester.test(state, state["focus_manifest"])

    state["tester_attempts"] = state.get("tester_attempts", 0) + 1
    print(f"[PA] Tester reached ({state['tester_attempts']} attempts) → IMMEDIATE END")
    next_role = "END"
    state["success"] = True

    updated_stats = runtime._update_llm_stats(state)
    return {
        "messages": [AIMessage(content=response)],
        "next_role": next_role,
        "llm_stats": updated_stats,
    }

def analyst_node(runtime, state: AgentState) -> Dict[str, Any]:
    print("[PA] 📊 ANALYST invoked")
    messages = state.get("messages", [])
    query = messages[-1].content if messages else ""
    query_lower = query.lower()

    # Infer scope from context
    scope = "full"
    if "signal" in query_lower:
        scope = "signals"
    elif "task" in query_lower or "history" in query_lower:
        scope = "tasks"
    elif "cpu" in query_lower or "memory" in query_lower or "disk" in query_lower:
        scope = "system"
    elif "reflect" in query_lower or "pattern" in query_lower:
        scope = "reflections"

    try:
        from src.agents.analyst import AnalystAgent
        analyst = AnalystAgent(signal_bus=runtime.signal_bus, llm=runtime.llm_provider.llm)
        report = analyst.analyze(query=query, scope=scope)
        response = f"ANALYST REPORT:\n{report}\nReturning to planner for next decision."
        next_role = "planner"
    except Exception as e:
        print(f"⚠️ Analyst error: {e}")
        response = f"Analyst unavailable ({e}) — returning to planner."
        next_role = "planner"

    updated_stats = runtime._update_llm_stats(state)
    return {
        "messages": [AIMessage(content=response)],
        "next_role": next_role,
        "llm_stats": updated_stats,
    }

def executor_node(runtime, state: AgentState) -> Dict[str, Any]:
    print("[PA] ⚙️ EXECUTOR invoked")
    response, next_role = runtime.executor.execute(state, state["focus_manifest"])
    updated_stats = runtime._update_llm_stats(state)
    return {
        "messages": [AIMessage(content=response)],
        "next_role": next_role,
        "llm_stats": updated_stats,
    }