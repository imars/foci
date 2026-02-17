# src/main.py (recommended replacement for the loading block)

import yaml
from pathlib import Path
from src.runtime.pa_runtime import PARuntime

def main():
    runtime = PARuntime()

    manifest_path = Path("example_focus.yaml")
    manifest = None

    if manifest_path.is_file():
        try:
            with manifest_path.open("r", encoding="utf-8") as f:
                manifest = yaml.safe_load(f)
            print(f"Loaded Focus manifest: {manifest.get('title', manifest_path.name)}")
            print(f"Goal: {manifest.get('description', '').strip()[:100]}...")
        except Exception as e:
            print(f"Error loading {manifest_path}: {e}")
            print("→ Continuing without manifest (plain query mode)")
    else:
        print(f"No manifest at {manifest_path.resolve()} → running without success criteria")

    # Use the manifest only if it loaded successfully
    user_query = (
        manifest.get("description", "")
        if manifest
        else "Create hello_foci.py that prints 'Foci v0.1 is alive!' and the current Python version (import sys; print(sys.version))"
    )

    runtime.add_task(
        user_query=user_query,
        focus_manifest=manifest
    )

if __name__ == "__main__":
    main()