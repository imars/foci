#!/usr/bin/env python3
"""Run 3 sequential PDF+research pipeline sessions and report success/failure.
Each session gets a fresh PARuntime to avoid singleton/state bleed."""
import sys
import os
import traceback
import subprocess
import importlib
from pathlib import Path

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).parent))
os.chdir(Path(__file__).parent)

PROMPTS = [
    "Produce a polished weekly digest of the most recent advances in AGI, in PDF format",
    "Create a cloud-model PDF report summarizing breakthroughs in large language models this year",
    "Generate a professional PDF newsletter covering recent progress in AI alignment and safety research",
]


def run_session(prompt: str, session_id: int) -> dict:
    """Run a single pipeline session in a fresh subprocess, return result dict."""
    print(f"\n{'='*60}")
    print(f"SESSION {session_id} STARTING: {prompt[:60]}...")
    print(f"{'='*60}\n", flush=True)

    # Run in subprocess for clean state
    script = f"""
import sys, os, json, traceback
sys.path.insert(0, {repr(str(Path(__file__).parent))})
os.chdir({repr(str(Path(__file__).parent))})
from dotenv import load_dotenv
load_dotenv(override=True)

# Force reimport with clean singletons
import src.runtime.pa_runtime as _pa
_pa._runtime_instance = None
import src.memory.simple_memory as _sm
_sm._instance = None

from src.runtime.pa_runtime import PARuntime
runtime = PARuntime(mode="pa")
task_id, init_state = runtime.add_task({repr(prompt)})
result = runtime.run(init_state)

out = {{
    "success": result.get("success", False),
    "output_file": result.get("output_file", ""),
    "cycles": result.get("cycles", 0),
}}
print("RESULT_JSON:" + json.dumps(out))
"""
    try:
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True, text=True, timeout=1800,  # 30 min max per session
        )
        # Print subprocess output for visibility
        for line in proc.stdout.split('\n'):
            print(f"  [{session_id}] {line}")
        if proc.stderr:
            for line in proc.stderr.strip().split('\n')[-5:]:
                print(f"  [{session_id} ERR] {line}")

        # Parse result
        result_line = [l for l in proc.stdout.split('\n') if l.startswith('RESULT_JSON:')]
        if not result_line:
            return {"session_id": session_id, "prompt": prompt, "success": False,
                    "output_file": "", "cycles": 0,
                    "error": f"No RESULT_JSON in output. exit={proc.returncode}"}

        import json
        result = json.loads(result_line[0].replace('RESULT_JSON:', ''))
        success = result["success"]
        output_file = result["output_file"]
        cycles = result["cycles"]

    except subprocess.TimeoutExpired:
        return {"session_id": session_id, "prompt": prompt, "success": False,
                "output_file": "", "cycles": 0, "error": "Subprocess timed out (600s)"}
    except Exception as e:
        return {"session_id": session_id, "prompt": prompt, "success": False,
                "output_file": "", "cycles": 0, "error": str(e)}

    # Verify the output file exists
    if output_file and Path(output_file).exists():
        size = Path(output_file).stat().st_size
        print(f"SESSION {session_id} OUTPUT: {output_file} ({size} bytes)")
    else:
        success = False
        print(f"SESSION {session_id} OUTPUT: MISSING ({output_file})")

    # For PDF tasks, execute the script and check for PDF output
    if output_file and output_file.endswith(".py") and Path(output_file).exists():
        print(f"SESSION {session_id}: Executing PDF generation script...")
        out_dir = Path(output_file).parent
        exec_result = subprocess.run(
            [sys.executable, output_file],
            capture_output=True, text=True, timeout=60,
            cwd=str(out_dir)
        )
        if exec_result.returncode == 0:
            print(f"SESSION {session_id}: Script executed OK")
            print(f"  stdout: {exec_result.stdout.strip()[:200]}")
            # Search for PDFs in the output directory and its parent
            pdfs = list(out_dir.glob("*.pdf")) + list(out_dir.parent.glob("*.pdf"))
            if pdfs:
                pdf_sizes = [(p.name, p.stat().st_size) for p in pdfs]
                print(f"SESSION {session_id}: PDFs created: {pdf_sizes}")
            else:
                print(f"SESSION {session_id}: WARNING - script ran but no PDF found")
                success = False
        else:
            print(f"SESSION {session_id}: Script FAILED (exit {exec_result.returncode})")
            stderr_lines = exec_result.stderr.strip().split('\n')[-5:]
            print(f"  stderr: {'|'.join(stderr_lines)[:500]}")
            success = False

    status = "SUCCESS" if success else "FAILED"
    print(f"\n{'='*60}")
    print(f"SESSION {session_id} {status} (cycles: {cycles})")
    print(f"{'='*60}\n", flush=True)

    return {
        "session_id": session_id,
        "prompt": prompt,
        "success": success,
        "output_file": output_file,
        "cycles": cycles,
        "error": None,
    }


if __name__ == "__main__":
    print("=" * 60)
    print("RUNNING 3 SEQUENTIAL PDF+RESEARCH SESSIONS")
    print("=" * 60, flush=True)

    results = []
    for i, prompt in enumerate(PROMPTS):
        r = run_session(prompt, i + 1)
        results.append(r)

    print("\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)
    all_success = True
    for r in results:
        status = "SUCCESS" if r["success"] else "FAILED"
        print(f"  Session {r['session_id']}: {status} | cycles={r['cycles']} | {r['output_file']}")
        if r["error"]:
            print(f"    Error: {r['error']}")
        if not r["success"]:
            all_success = False

    print(f"\nOVERALL: {'ALL PASSED' if all_success else 'SOME FAILED'}")
    sys.exit(0 if all_success else 1)
