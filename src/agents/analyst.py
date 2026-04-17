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

    def propose_chips(self, session_id: str,
                       proactivity: int = 2) -> list:
        """focus_015 inc.3: scan for out-of-scope patterns and propose chips.

        Only runs at proactivity >= 2 (explicit opt-in). Returns the list
        of chips proposed (may be empty). Each chip carries file:line or
        signal evidence in its tldr so the user can audit the suggestion.
        Chips are advisory — auto-accept is never enabled.
        """
        if proactivity < 2:
            return []
        try:
            from src.memory.session_store import get_session_store
        except Exception:
            return []
        store = get_session_store()
        if store.get(session_id) is None:
            return []

        proposed: list = []
        existing = {c.get("title"): c for c in (store.list_chips(session_id) or [])}

        def _add(title: str, tldr: str, prompt: str) -> None:
            # Dedup by title so re-runs of analyze() don't pile up chips.
            if title in existing:
                return
            chip = store.add_chip(session_id, title, tldr, prompt)
            if chip is not None:
                proposed.append(chip)

        # Pattern 1: knowledge-YAML validator warnings (file:line evidence).
        try:
            from src.runtime.knowledge import validate_knowledge_files
            warns = validate_knowledge_files()
            for w in warns[:5]:
                _add(
                    title=f"Fix knowledge warning in {w.file.split('/')[-1]}",
                    tldr=f"{w.file}:{w.line} · [{w.field}] {w.message[:120]}",
                    prompt=(
                        f"The knowledge validator flagged "
                        f"{w.file}:{w.line} — {w.field}: {w.message}. "
                        f"Review the file, apply the minimal fix, and "
                        f"ensure tests/test_knowledge_validator.py still "
                        f"shows zero warnings on real project YAMLs."
                    ),
                )
        except Exception:
            pass

        # Pattern 2: accumulated systemic signals (>= 3 high/critical).
        try:
            if self.signal_bus:
                signals = self.signal_bus.get_signals()
                hi = [s for s in signals
                      if s.severity in ("critical", "high")
                      and s.is_systemic()]
                if len(hi) >= 3:
                    sample = hi[-3:]
                    summary = "; ".join(
                        f"{s.source_agent}:{s.title[:40]}" for s in sample
                    )
                    _add(
                        title=f"Triage {len(hi)} systemic signals",
                        tldr=f"Recent: {summary[:200]}",
                        prompt=(
                            f"The signal bus has accumulated {len(hi)} "
                            f"high-severity systemic signals. Most recent: "
                            f"{summary}. Investigate root causes and "
                            f"surface remediation as separate focus specs "
                            f"or knowledge YAML updates."
                        ),
                    )
        except Exception:
            pass

        # Pattern 3: reflection engine flags high-effort recurring task types.
        try:
            from src.reflection.engine import analyze as reflect_analyze
            reflections = reflect_analyze() or []
            for r in reflections[:3]:
                cat = getattr(r, "category", "unknown")
                if cat not in ("high_effort", "recurring_failure"):
                    continue
                title = f"Address recurring pattern: {cat}"
                tldr = (getattr(r, "suggestion", "") or
                        getattr(r, "evidence", "") or "")[:200]
                prompt = (
                    f"Reflection engine flagged a {cat} pattern: "
                    f"{getattr(r, 'evidence', '')}. Suggestion: "
                    f"{getattr(r, 'suggestion', '')}. Plan a focused "
                    f"remediation in a separate session."
                )
                _add(title=title, tldr=tldr, prompt=prompt)
        except Exception:
            pass

        # Emit a single low-severity signal summarising the proposal pass
        # so DashPanel can show the audit trail.
        if proposed and self.signal_bus:
            try:
                from src.types.signals import AgentSignal
                self.signal_bus.emit(AgentSignal(
                    signal_type="chips_proposed",
                    severity="low",
                    source_agent="analyst",
                    title=f"proposed {len(proposed)} chip(s)",
                    description=f"session={session_id}",
                    context={"session_id": session_id,
                             "count": len(proposed)},
                ))
            except Exception:
                pass

        return proposed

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
        if scope in ("arc_results", "full"):
            sections.append(self._analyze_arc_results())
        if scope in ("screeners", "full"):
            sections.append(self._analyze_screener_fleet())
        if scope in ("transformer_activity", "full"):
            sections.append(self._analyze_transformer_activity())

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

    # --- Transformer activity (live telemetry) ---

    def _analyze_transformer_activity(self) -> str:
        """Report on recent transformer build/train/screen/predict activity."""
        try:
            from src.transformers.telemetry import get_events, summary
        except Exception as e:
            return f"## Transformer Activity\nTelemetry unavailable: {e}"

        stats = summary()
        lines = ["## Transformer Activity"]

        if stats.get("total", 0) == 0:
            lines.append("  No recent events.")
            return "\n".join(lines)

        lines.append(f"  Total events: {stats['total']}")
        lines.append(f"  By type: {stats.get('by_type', {})}")
        if "avg_duration_s" in stats:
            lines.append(f"  Avg duration: {stats['avg_duration_s']}s "
                         f"(max {stats['max_duration_s']}s)")
        if "avg_accuracy" in stats:
            lines.append(f"  Avg training accuracy: "
                         f"{stats['avg_accuracy']:.1%}")
        if "avg_confidence" in stats:
            lines.append(f"  Avg screener confidence: "
                         f"{stats['avg_confidence']:.1%}")
        if stats.get("errors", 0) > 0:
            lines.append(f"  ⚠️ Errors: {stats['errors']}")

        # Recent build events
        builds = get_events(limit=5, event_type="build")
        if builds:
            lines.append("\n  Recent builds:")
            for e in builds:
                lines.append(f"    🔨 {e['name']}: "
                             f"d{e.get('d_model', '?')}/"
                             f"h{e.get('nhead', '?')}/"
                             f"l{e.get('num_layers', '?')}, "
                             f"{e.get('n_params', 0):,} params")

        # Recent train events
        trains = get_events(limit=5, event_type="train")
        if trains:
            lines.append("\n  Recent training:")
            for e in trains:
                acc = e.get("accuracy", 0)
                loss = e.get("train_loss", 0)
                icon = "✅" if acc >= 0.9 else "🟡" if acc >= 0.7 else "🔴"
                lines.append(f"    {icon} {e['name']}: "
                             f"acc={acc:.0%}, loss={loss:.4f}, "
                             f"{e.get('elapsed_s', 0)}s")

        # Recent screen events grouped by screener
        screens = get_events(limit=20, event_type="screen")
        if screens:
            by_name: dict = {}
            for e in screens:
                by_name.setdefault(e["name"], []).append(e)
            lines.append("\n  Screener invocations:")
            for name, events in by_name.items():
                confs = [e.get("confidence", 0) for e in events]
                avg_conf = sum(confs) / len(confs) if confs else 0
                lines.append(f"    🔍 {name}: {len(events)} calls, "
                             f"avg_conf={avg_conf:.0%}")

        # Recent predict events
        preds = get_events(limit=5, event_type="predict")
        if preds:
            lines.append("\n  Solver predictions:")
            for e in preds:
                shape = e.get("output_shape", "?")
                lines.append(f"    🧩 {e['name']}: {shape} "
                             f"({e.get('elapsed_s', 0) * 1000:.0f}ms)")

        return "\n".join(lines)

    # --- Screener fleet analysis ---

    def _analyze_screener_fleet(self) -> str:
        """Report on ARC screening transformer fleet health."""
        lines = ["## Screener Fleet"]

        # Check trained screener models in registry
        try:
            from src.transformers.registry import get_model_registry
            registry = get_model_registry()
            screener_names = ["complexity_estimator", "puzzle_type_classifier",
                              "symmetry_detector", "dimension_change_detector"]
            for name in screener_names:
                entry = registry.get(name)
                if entry:
                    metrics = entry.get("training_metrics", {})
                    status = entry.get("status", "?")
                    acc = metrics.get("accuracy", 0)
                    n = metrics.get("n_puzzles", 0)
                    lines.append(f"  {name}: {status} "
                                 f"(accuracy={acc:.1%}, trained on {n} puzzles)")
                else:
                    lines.append(f"  {name}: NOT TRAINED")
        except Exception as e:
            lines.append(f"  Registry error: {e}")

        # Check screener training results file
        results_path = PROJECT_ROOT / "data" / "screener_training_results.json"
        if results_path.exists():
            try:
                with open(results_path) as f:
                    results = json.load(f)
                lines.append(f"\nTraining results on file: {len(results)} screeners")
            except Exception:
                pass

        # Check model files on disk
        models_dir = PROJECT_ROOT / "models"
        for name in ["complexity_estimator", "puzzle_type_classifier",
                     "symmetry_detector", "dimension_change_detector"]:
            path = models_dir / f"{name}.pth"
            if path.exists():
                size_kb = path.stat().st_size / 1024
                lines.append(f"  {name}.pth: {size_kb:.0f} KB")

        return "\n".join(lines)

    # --- ARC results analysis ---

    def _analyze_arc_results(self) -> str:
        """Report on ARC solver performance from results file."""
        results_path = PROJECT_ROOT / "data" / "arc_solver_results.json"
        if not results_path.exists():
            return "## ARC Solver\nNo results file found."

        try:
            with open(results_path) as f:
                results = json.load(f)
        except Exception as e:
            return f"## ARC Solver\nCould not read results: {e}"

        if not results:
            return "## ARC Solver\nNo results recorded."

        total = len(results)
        by_status = Counter(r.get("status", "unknown") for r in results)
        correct = by_status.get("correct", 0)
        accuracy = (correct / total * 100) if total else 0

        lines = ["## ARC Solver"]
        lines.append(f"Total puzzles: {total}")
        lines.append(f"Accuracy: {correct}/{total} ({accuracy:.1f}%)")
        lines.append(f"By status: {dict(by_status)}")

        # Timing stats
        times = [r.get("elapsed_s", 0) for r in results if r.get("elapsed_s")]
        if times:
            avg_t = sum(times) / len(times)
            lines.append(f"Avg solve time: {avg_t:.1f}s "
                         f"(min: {min(times):.1f}s, max: {max(times):.1f}s)")

        # Recent failures
        failed = [r for r in results if r.get("status") != "correct"]
        if failed:
            lines.append(f"\nFailed puzzles ({len(failed)}):")
            for r in failed[:10]:
                rule_preview = r.get("rule_description", "")[:60]
                lines.append(f"  {r['puzzle_id']}: {r['status']} — {rule_preview}")

        # Strategy file status
        strategy_path = PROJECT_ROOT / "config" / "knowledge" / "arc-solver.yaml"
        if strategy_path.exists():
            try:
                import yaml as _yaml
                with open(strategy_path) as f:
                    strat = _yaml.safe_load(f)
                n_rules = len(strat.get("coder_rules", []))
                lines.append(f"\nStrategy rules: {n_rules} in arc-solver.yaml")
            except Exception:
                pass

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
