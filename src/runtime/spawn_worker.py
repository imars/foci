# src/runtime/spawn_worker.py
"""Standalone entry point for subprocess-spawned agents.

Usage: python -m src.runtime.spawn_worker <config_path>

Reads task config from JSON file, runs a minimal agent, writes result to stdout.
Used by AgentSpawner.spawn_subprocess() for isolated execution.
"""
import json
import sys
from pathlib import Path


def main():
    if len(sys.argv) < 2:
        print(json.dumps({"success": False, "output": "", "error": "No config path provided"}))
        sys.exit(1)

    config_path = sys.argv[1]
    try:
        with open(config_path) as f:
            config = json.load(f)
    except Exception as e:
        print(json.dumps({"success": False, "output": "", "error": f"Config load failed: {e}"}))
        sys.exit(1)

    task = config.get("task", "")
    agent = config.get("agent", "coder")

    result = {"success": False, "output": "", "artifacts": {}, "error": ""}

    try:
        if agent == "coder":
            from src.agents.coder import CoderAgent
            from langchain_core.messages import HumanMessage
            from src.adapters.foci_backend_adapter import get_llm
            from src.runtime.signal_bus import get_signal_bus

            coder = CoderAgent(llm=get_llm(), signal_bus=get_signal_bus())
            import asyncio
            coder_state = {
                "messages": [HumanMessage(content=task)],
                "task_slug": config.get("task_slug", ""),
                "output_version": 0,
            }
            coder_result = asyncio.run(coder.code(coder_state))
            last_msg = coder_result.get("messages", [{}])[-1]
            result["output"] = getattr(last_msg, "content", str(last_msg))
            result["success"] = "FAILED" not in result["output"]

        elif agent == "tester":
            from src.agents.tester import TesterAgent
            from src.runtime.signal_bus import get_signal_bus
            tester = TesterAgent(signal_bus=get_signal_bus())
            test_state = config.get("state", {})
            tester_result, next_role = tester.test(test_state, {})
            result["output"] = tester_result
            result["success"] = "PASSED" in tester_result

        else:
            result["error"] = f"Unknown agent: {agent}"

    except Exception as e:
        result["error"] = str(e)

    print(json.dumps(result))
    sys.exit(0 if result["success"] else 1)


if __name__ == "__main__":
    main()
