# src/agents/developer.py
"""DeveloperAgent – a harness for OpenClaude.

Initially this agent simply forwards the given prompt to the OpenClaude CLI
(`claude` command) and returns the raw stdout. Future extensions can add
capabilities such as self‑modifying code, additional tool integration, or
custom skill loading.
"""

import subprocess
from typing import Any


def run_openclaude(prompt: str) -> str:
    """Invoke the OpenClaude CLI with the supplied prompt.

    The CLI is expected to be available in the PATH as `openclaude`. The
    function runs the command synchronously and returns its stdout as a
    string.
    """
    try:
        # Using `-` to read prompt from stdin (if the CLI supports it).
        result = subprocess.run(
            ["openclaude", "-"],
            input=prompt,
            text=True,
            capture_output=True,
            check=True,
        )
        return result.stdout
    except subprocess.CalledProcessError as e:
        # Return error output for visibility; callers can decide how to handle.
        return f"[OpenClaude error] {e.stderr or e.stdout}"


class DeveloperAgent:
    """Simple wrapper exposing OpenClaude to the Loki runtime.

    The agent can be instantiated and called with a prompt. It will return the
    raw response from the OpenClaude CLI.
    """

    def __init__(self) -> None:
        pass

    def invoke(self, prompt: str) -> str:
        """Run the prompt through OpenClaude and return the response."""
        return run_openclaude(prompt)

    # Placeholder for future methods (e.g., self‑improvement, tool loading).

    def __repr__(self) -> str:
        return "<DeveloperAgent version=0.1.1>"
