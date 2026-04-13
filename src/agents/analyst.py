"""AnalystAgent — live systems analysis for Foci swarm observability.

Gathers data from signal bus, task history, reflection engine, spawner state,
system resources, and transformer models. Returns structured analysis reports.
Read-only — never modifies system state.
"""
import os
import time
import shutil
import yaml
import json
from collections import Counter
from pathlib import Path
from typing import Optional

from src.adapters.foci_backend_adapter import get_llm

BOOTSTRAP_PATH = Path(__file__).parent / "analyst.yaml"
with open(BOOTSTRAP_PATH, encoding="utf-8") as f:
    CONFIG = yaml.safe_load(f)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = PROJECT_ROOT / "models"


class AnalystAgent:
    """Read-only systems analyst for the Foci swarm."""

    def __init__(self, signal_bus=None, llm=None):
        self.signal_bus = signal_bus
        self.llm = llm
        self._start_time = time.time()
        self._transformer_cache = {}  # puzzle_id → loaded trainer
        print(f"✅ [AnalystAgent] v{CONFIG['version']} initialized")

    def analyze(self, query: str = "", scope: str = "full") -> str:
        """Run analysis and return a text report.

        Args:
            query: optional natural-language question to focus analysis
            scope: "signals" | "tasks" | "system" | "reflections" | "full"

        Returns:
            Formatted analysis report string.
        """
        sections = []

        if scope in ("signals", "full"):
            sections.append(self._analyze_signals())
        if scope in ("tasks", "full"):
            sections.append(self._analyze_tasks())
        if scope in ("system", "full"):
            sections.append(self._analyze_system())
        if scope in ("reflections", "full"):
            sections.append(self._analyze_reflections())
        if scope in ("transformers", "full"):
            sections.append(self._analyze_transformers(query))

        raw_report = "\n\n".join(s for s in sections if s)

        if not raw_report.strip():
            return "No data available for analysis."

        # For full scope with LLM available, synthesize a summary
        if scope == "full" and self.llm:
            return self._synthesize(raw_report, query)

        return raw_report

    # --- Data gatherers (no LLM, direct queries) ---

    def _analyze_signals(self) -> str:
        """Query signal bus for recent signals."""
        if not self.signal_bus:
            return "## Signals\nNo signal bus available."

        signals = self.signal_bus.get_signals()
        if not signals:
            return "## Signals\nNo signals recorded."

        # Count by type and severity
        by_type = Counter(s.signal_type for s in signals)
        by_severity = Counter(s.severity for s in signals)
        by_agent = Counter(s.source_agent for s in signals)
        systemic = [s for s in signals if s.is_systemic()]

        lines = ["## Signals"]
        lines.append(f"Total: {len(signals)} ({len(systemic)} systemic)")
        lines.append(f"By severity: {dict(by_severity)}")
        lines.append(f"By type: {dict(by_type)}")
        lines.append(f"By agent: {dict(by_agent)}")

        # Recent critical/high signals
        recent_critical = [s for s in signals
                          if s.severity in ("critical", "high")][-5:]
        if recent_critical:
            lines.append("\nRecent critical/high signals:")
            for s in recent_critical:
                ts = time.strftime('%H:%M:%S', time.localtime(s.timestamp))
                lines.append(f"  [{s.severity.upper()}] {ts} {s.source_agent}: {s.title}")

        return "\n".join(lines)

    def _analyze_tasks(self) -> str:
        """Query task history for patterns."""
        try:
            from src.memory.simple_memory import memory
            tasks = memory.get("task_history", [])
        except Exception:
            return "## Tasks\nTask history unavailable."

        if not tasks:
            return "## Tasks\nNo task history."

        total = len(tasks)
        by_status = Counter(t.get("status", "unknown") for t in tasks)
        failed = by_status.get("failed", 0)
        complete = by_status.get("complete", 0)
        failure_rate = (failed / total * 100) if total > 0 else 0

        # Parse durations
        durations = []
        for t in tasks:
            time_str = t.get("time", "")
            try:
                parts = time_str.split(":")
                if len(parts) == 3:
                    secs = int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
                    durations.append(secs)
            except (ValueError, IndexError):
                pass

        lines = ["## Tasks"]
        lines.append(f"Total: {total} (complete: {complete}, failed: {failed})")
        lines.append(f"Failure rate: {failure_rate:.1f}%")
        if durations:
            avg_dur = sum(durations) / len(durations)
            max_dur = max(durations)
            lines.append(f"Avg duration: {avg_dur:.0f}s, Max: {max_dur}s")

        # Agent usage frequency
        agent_usage = Counter()
        for t in tasks:
            agents_str = t.get("agents", "")
            for a in agents_str.replace("→", ",").split(","):
                a = a.strip().lower()
                if a:
                    agent_usage[a] += 1
        if agent_usage:
            lines.append(f"Agent usage: {dict(agent_usage.most_common(6))}")

        # Recent failures
        recent_fails = [t for t in tasks[-20:] if t.get("status") == "failed"]
        if recent_fails:
            lines.append(f"\nRecent failures ({len(recent_fails)} in last 20 tasks):")
            for t in recent_fails[-3:]:
                lines.append(f"  {t.get('id', '?')}: {t.get('prompt', '?')[:60]}")

        return "\n".join(lines)

    def _analyze_system(self) -> str:
        """Collect system metrics without psutil."""
        lines = ["## System"]

        # Uptime (of this runtime)
        uptime_s = time.time() - self._start_time
        hours, remainder = divmod(int(uptime_s), 3600)
        mins, secs = divmod(remainder, 60)
        lines.append(f"Analyst uptime: {hours}h {mins}m {secs}s")

        # CPU (load average on unix)
        try:
            load = os.getloadavg()
            cpu_count = os.cpu_count() or 1
            lines.append(f"Load avg: {load[0]:.2f} / {load[1]:.2f} / {load[2]:.2f} ({cpu_count} cores)")
            utilization = (load[0] / cpu_count) * 100
            lines.append(f"CPU utilization (1m): {utilization:.0f}%")
        except (OSError, AttributeError):
            lines.append("CPU: load average unavailable")

        # Disk
        try:
            usage = shutil.disk_usage("/")
            total_gb = usage.total / (1024**3)
            free_gb = usage.free / (1024**3)
            used_pct = ((usage.total - usage.free) / usage.total) * 100
            lines.append(f"Disk: {used_pct:.0f}% used ({free_gb:.1f}GB free / {total_gb:.0f}GB)")
        except Exception:
            lines.append("Disk: unavailable")

        # Memory (macOS /usr/bin/vm_stat or /proc/meminfo)
        try:
            import subprocess
            result = subprocess.run(
                ["vm_stat"], capture_output=True, text=True, timeout=5)
            if result.returncode == 0:
                output = result.stdout
                # Parse page size and free pages
                page_size = 16384  # default
                free_pages = 0
                active_pages = 0
                inactive_pages = 0
                wired_pages = 0
                for line in output.split("\n"):
                    if "page size" in line.lower():
                        try:
                            page_size = int(''.join(c for c in line if c.isdigit()))
                        except ValueError:
                            pass
                    if "Pages free:" in line:
                        free_pages = int(line.split(":")[1].strip().rstrip("."))
                    if "Pages active:" in line:
                        active_pages = int(line.split(":")[1].strip().rstrip("."))
                    if "Pages inactive:" in line:
                        inactive_pages = int(line.split(":")[1].strip().rstrip("."))
                    if "Pages wired" in line:
                        wired_pages = int(line.split(":")[1].strip().rstrip("."))
                total_pages = free_pages + active_pages + inactive_pages + wired_pages
                if total_pages > 0:
                    used_pct = ((active_pages + wired_pages) / total_pages) * 100
                    free_gb = (free_pages + inactive_pages) * page_size / (1024**3)
                    lines.append(f"Memory: {used_pct:.0f}% active+wired ({free_gb:.1f}GB available)")
        except Exception:
            lines.append("Memory: unavailable")

        # Spawner state
        try:
            from src.runtime.agent_spawner import get_spawner
            spawner = get_spawner()
            active_count = len(spawner._active) if hasattr(spawner, '_active') else 0
            max_in = getattr(spawner, 'max_in_process', '?')
            max_sub = getattr(spawner, 'max_subprocess', '?')
            lines.append(f"Spawner: {active_count} active (limits: {max_in} in-process, {max_sub} subprocess)")
        except Exception:
            lines.append("Spawner: unavailable")

        return "\n".join(lines)

    def _analyze_reflections(self) -> str:
        """Run the reflection engine for cross-session patterns."""
        try:
            from src.reflection.engine import analyze, format_reflections
            reflections = analyze()
            if not reflections:
                return "## Reflections\nNo patterns detected."
            formatted = format_reflections(reflections)
            return f"## Reflections\n{formatted}"
        except Exception as e:
            return f"## Reflections\nReflection engine error: {e}"

    # --- Transformer analysis ---

    def _analyze_transformers(self, query: str = "") -> str:
        """Report on registered transformer models from the model registry.

        Uses ModelRegistry for discovery and ModelHandle for inference.
        Supports all frameworks (PyTorch, Keras, TensorFlow).
        """
        lines = ["## Transformers"]

        try:
            from src.transformers.registry import get_model_registry
            registry = get_model_registry()
            models = registry.list_models()
        except Exception as e:
            lines.append(f"Registry unavailable: {e}")
            return "\n".join(lines)

        if not models:
            lines.append("No registered transformer models.")
            return "\n".join(lines)

        # Summary by status
        by_status = {}
        for m in models:
            s = m.get("status", "unknown")
            by_status[s] = by_status.get(s, 0) + 1
        lines.append(f"Registered models: {len(models)} ({by_status})")

        for m in models:
            name = m["name"]
            lines.append(f"\n### {name}")
            lines.append(f"  Domain: {m.get('domain', '?')}")
            lines.append(f"  Purpose: {m.get('purpose', '?')}")
            lines.append(f"  Framework: {m.get('framework', '?')}")
            lines.append(f"  Status: {m.get('status', '?')}")
            lines.append(f"  Architecture: d_model={m.get('d_model')}, "
                         f"nhead={m.get('nhead')}, layers={m.get('num_layers')}")

            metrics = m.get("training_metrics", {})
            if metrics:
                lines.append(f"  Training: accuracy={metrics.get('accuracy', '?')}, "
                             f"loss={metrics.get('train_loss', '?')}, "
                             f"examples={metrics.get('training_examples', '?')}")

            capabilities = m.get("capabilities", [])
            if capabilities:
                lines.append(f"  Capabilities: {', '.join(capabilities)}")

            # Try inference on promoted models
            if m.get("status") == "promoted" and m.get("domain") == "arc":
                try:
                    from src.transformers.model_handle import ModelHandle
                    handle = ModelHandle(m)
                    # Fetch puzzle data for inference test
                    from src.transformers.recursion_detector import (
                        fetch_puzzle_from_github, check_tiling_recursion)
                    import numpy as np
                    import torch

                    # Extract puzzle ID from tags
                    puzzle_ids = [t for t in m.get("tags", [])
                                  if len(t) == 8 and all(c in '0123456789abcdef' for c in t)]
                    for pid in puzzle_ids[:1]:  # test first puzzle
                        puzzle_data = fetch_puzzle_from_github(pid)
                        if not puzzle_data:
                            continue

                        features = []
                        for ex in puzzle_data['train']:
                            inp = np.array(ex['input'], dtype=np.float32).flatten()
                            out = np.array(ex['output'], dtype=np.float32).flatten()
                            features.append(np.concatenate([inp, out]))

                        data_tensor = torch.FloatTensor(np.array(features))
                        predictions = handle.predict(data_tensor)

                        for i, pred in enumerate(predictions):
                            confidence = pred[0]
                            detected = confidence > 0.5
                            tiling = check_tiling_recursion(
                                puzzle_data['train'][i]['input'],
                                puzzle_data['train'][i]['output'])
                            status = "RECURSION" if detected else "NO_RECURSION"
                            lines.append(f"  Example {i+1}: {status} "
                                         f"(confidence: {confidence:.3f}, "
                                         f"tiling_verified: {tiling})")

                        n = len(predictions)
                        avg_conf = sum(p[0] for p in predictions) / n if n else 0
                        lines.append(f"  Summary: {n}/{n} recursive, "
                                     f"avg_confidence: {avg_conf:.3f}")
                except ImportError as e:
                    lines.append(f"  Inference unavailable: {e}")
                except Exception as e:
                    lines.append(f"  Inference error: {e}")

        return "\n".join(lines)

    # --- Synthesis ---

    def _synthesize(self, raw_data: str, query: str = "") -> str:
        """Use LLM to synthesize raw data into a concise report."""
        prompt_template = CONFIG.get("summary_prompt", "Summarize:\n{raw_data}")
        prompt = prompt_template.format(raw_data=raw_data)
        if query:
            prompt = f"User question: {query}\n\n{prompt}"

        try:
            response = self.llm.invoke(prompt)
            return response.content.strip()
        except Exception as e:
            print(f"⚠️ [AnalystAgent] LLM synthesis failed: {e}")
            # Fall back to raw data
            return raw_data
