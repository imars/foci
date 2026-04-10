#!/usr/bin/env python3
"""Run 3 parallel PDF+research pipeline sessions and report success/failure."""
import sys
import os
import traceback
import multiprocessing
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
    """Run a single pipeline session, return result dict."""
    try:
        # Each subprocess needs its own imports to avoid shared state
        from dotenv import load_dotenv
        load_dotenv(override=True)
        from src.runtime.pa_runtime import PARuntime

        print(f"\n{'='*60}")
        print(f"SESSION {session_id} STARTING: {prompt[:60]}...")
        print(f"{'='*60}\n")

        runtime = PARuntime(mode="pa")
        task_id, init_state = runtime.add_task(prompt)
        result = runtime.run(init_state)

        success = result.get("success", False)
        output_file = result.get("output_file", "")
        cycles = result.get("cycles", 0)

        # Verify the output file exists and has content
        if output_file and Path(output_file).exists():
            size = Path(output_file).stat().st_size
            print(f"\nSESSION {session_id} OUTPUT: {output_file} ({size} bytes)")
        else:
            success = False
            print(f"\nSESSION {session_id} OUTPUT: MISSING")

        # For PDF tasks, verify the generated .py script can produce a PDF
        if output_file and output_file.endswith(".py") and Path(output_file).exists():
            print(f"SESSION {session_id}: Executing PDF generation script...")
            import subprocess
            exec_result = subprocess.run(
                [sys.executable, output_file],
                capture_output=True, text=True, timeout=60,
                cwd=str(Path(output_file).parent)
            )
            if exec_result.returncode == 0:
                print(f"SESSION {session_id}: PDF script executed successfully")
                print(f"  stdout: {exec_result.stdout.strip()[:200]}")
                # Check if a PDF was actually created
                pdf_dir = Path(output_file).parent
                pdfs = list(pdf_dir.glob("*.pdf"))
                if pdfs:
                    pdf_sizes = [(p.name, p.stat().st_size) for p in pdfs]
                    print(f"SESSION {session_id}: PDFs created: {pdf_sizes}")
                else:
                    print(f"SESSION {session_id}: WARNING - script ran but no PDF found in {pdf_dir}")
                    success = False
            else:
                print(f"SESSION {session_id}: PDF script FAILED (exit code {exec_result.returncode})")
                print(f"  stderr: {exec_result.stderr.strip()[:500]}")
                success = False

        status = "SUCCESS" if success else "FAILED"
        print(f"\n{'='*60}")
        print(f"SESSION {session_id} {status} (cycles: {cycles})")
        print(f"{'='*60}\n")

        return {
            "session_id": session_id,
            "prompt": prompt,
            "success": success,
            "output_file": output_file,
            "cycles": cycles,
            "error": None,
        }

    except Exception as e:
        tb = traceback.format_exc()
        print(f"\nSESSION {session_id} EXCEPTION: {e}\n{tb}")
        return {
            "session_id": session_id,
            "prompt": prompt,
            "success": False,
            "output_file": "",
            "cycles": 0,
            "error": str(e),
        }


def _worker(args):
    """Multiprocessing worker wrapper."""
    prompt, session_id = args
    return run_session(prompt, session_id)


if __name__ == "__main__":
    print("=" * 60)
    print("RUNNING 3 PARALLEL PDF+RESEARCH SESSIONS")
    print("=" * 60)

    # Use separate processes to avoid singleton issues
    with multiprocessing.Pool(processes=3) as pool:
        results = pool.map(_worker, [(p, i+1) for i, p in enumerate(PROMPTS)])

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
