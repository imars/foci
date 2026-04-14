# src/transformers/screeners.py
"""ARC puzzle screening transformers — small classifiers that characterize
puzzles before the solver runs.

Screeners:
1. ComplexityEstimator: estimates puzzle difficulty → determines solver head count
2. PuzzleTypeClassifier: classifies transformation type (color_map, spatial, etc.)
3. SymmetryDetector: detects symmetry axes in input/output pairs
4. DimensionChangeDetector: classifies grid dimension relationships

All screeners share a common input representation: flattened, padded training
examples concatenated into a fixed-size feature vector.

The Learner trains screeners; the Analyst monitors them; solve_arc() queries them.
"""
import hashlib
import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from src.transformers.base import TransformerSpec, BaseTrainer
from src.transformers.registry import get_model_registry

PAD_SIZE = 30
MAX_TRAIN_EXAMPLES = 5  # max training pairs to include in feature vector
# Feature dim: MAX_TRAIN_EXAMPLES * 2 grids * PAD_SIZE^2 = 5 * 2 * 900 = 9000
FEATURE_DIM = MAX_TRAIN_EXAMPLES * 2 * PAD_SIZE * PAD_SIZE


# ---------------------------------------------------------------------------
# Feature extraction (shared across all screeners)
# ---------------------------------------------------------------------------

def extract_puzzle_features(puzzle_data: dict, pad_size: int = PAD_SIZE) -> np.ndarray:
    """Extract a fixed-size feature vector from a puzzle's training examples.

    Concatenates padded+flattened input and output grids for up to
    MAX_TRAIN_EXAMPLES training pairs. Zero-pads if fewer examples.
    """
    features = np.zeros(FEATURE_DIM, dtype=np.float32)
    train = puzzle_data.get("train", [])

    offset = 0
    grid_size = pad_size * pad_size
    for i, ex in enumerate(train[:MAX_TRAIN_EXAMPLES]):
        # Input grid
        inp = _pad_and_flatten(ex["input"], pad_size)
        features[offset:offset + grid_size] = inp
        offset += grid_size
        # Output grid
        out = _pad_and_flatten(ex["output"], pad_size)
        features[offset:offset + grid_size] = out
        offset += grid_size

    return features


def extract_grid_stats(puzzle_data: dict) -> Dict[str, float]:
    """Extract hand-crafted statistics from a puzzle for labeling."""
    train = puzzle_data.get("train", [])
    if not train:
        return {}

    stats = {}

    # Grid dimensions
    inp_sizes = [(len(ex["input"]), len(ex["input"][0])) for ex in train]
    out_sizes = [(len(ex["output"]), len(ex["output"][0])) for ex in train]
    stats["avg_inp_cells"] = np.mean([h * w for h, w in inp_sizes])
    stats["avg_out_cells"] = np.mean([h * w for h, w in out_sizes])
    stats["dim_changes"] = int(any(i != o for i, o in zip(inp_sizes, out_sizes)))

    # Color usage
    all_inp_colors = set()
    all_out_colors = set()
    for ex in train:
        for row in ex["input"]:
            all_inp_colors.update(row)
        for row in ex["output"]:
            all_out_colors.update(row)
    stats["n_inp_colors"] = len(all_inp_colors)
    stats["n_out_colors"] = len(all_out_colors)
    stats["new_colors"] = len(all_out_colors - all_inp_colors)

    # Symmetry checks (on first example)
    inp = np.array(train[0]["input"])
    out = np.array(train[0]["output"])
    stats["inp_h_sym"] = float(np.array_equal(inp, inp[::-1, :]))
    stats["inp_v_sym"] = float(np.array_equal(inp, inp[:, ::-1]))
    stats["out_h_sym"] = float(np.array_equal(out, out[::-1, :]))
    stats["out_v_sym"] = float(np.array_equal(out, out[:, ::-1]))

    # Size ratio
    inp_area = stats["avg_inp_cells"]
    out_area = stats["avg_out_cells"]
    stats["size_ratio"] = out_area / inp_area if inp_area > 0 else 1.0

    # Number of training examples
    stats["n_train"] = len(train)

    return stats


def _pad_and_flatten(grid: list, size: int = PAD_SIZE) -> np.ndarray:
    """Pad grid to size x size and flatten."""
    arr = np.array(grid, dtype=np.float32)
    padded = np.zeros((size, size), dtype=np.float32)
    h, w = min(arr.shape[0], size), min(arr.shape[1], size)
    padded[:h, :w] = arr[:h, :w]
    return padded.flatten()


# ---------------------------------------------------------------------------
# Label generators (heuristic — used to bootstrap screeners)
# ---------------------------------------------------------------------------

def label_complexity(puzzle_data: dict) -> int:
    """Heuristic complexity label: 0=simple, 1=medium, 2=complex.

    Based on grid size, color count, dimension changes, and example count.
    Returns integer class label.
    """
    stats = extract_grid_stats(puzzle_data)
    score = 0

    # Grid size contribution
    avg_cells = (stats.get("avg_inp_cells", 0) + stats.get("avg_out_cells", 0)) / 2
    if avg_cells > 200:
        score += 2
    elif avg_cells > 50:
        score += 1

    # Color complexity
    if stats.get("n_inp_colors", 0) > 5:
        score += 1
    if stats.get("new_colors", 0) > 0:
        score += 1

    # Dimension change
    if stats.get("dim_changes", 0):
        score += 1

    # Size ratio divergence
    ratio = stats.get("size_ratio", 1.0)
    if ratio > 2.0 or ratio < 0.5:
        score += 1

    # Map to 3 classes
    if score <= 1:
        return 0  # simple
    elif score <= 3:
        return 1  # medium
    else:
        return 2  # complex


def label_puzzle_type(puzzle_data: dict) -> int:
    """Heuristic puzzle type: 0=color_map, 1=spatial, 2=pattern_fill,
    3=object_manip, 4=extraction.

    Rough classification based on grid statistics.
    """
    stats = extract_grid_stats(puzzle_data)

    # Dimension change → likely extraction or scaling
    if stats.get("dim_changes", 0):
        ratio = stats.get("size_ratio", 1.0)
        if ratio < 0.5:
            return 4  # extraction (output smaller)
        return 1  # spatial (scaling)

    # New colors introduced → color mapping
    if stats.get("new_colors", 0) > 0:
        return 0  # color_map

    # Symmetry in output but not input → pattern fill
    if stats.get("out_h_sym", 0) or stats.get("out_v_sym", 0):
        if not (stats.get("inp_h_sym", 0) or stats.get("inp_v_sym", 0)):
            return 2  # pattern_fill

    # Default: object manipulation
    return 3  # object_manip


def label_symmetry(puzzle_data: dict) -> int:
    """Symmetry label: 0=none, 1=horizontal, 2=vertical, 3=both."""
    stats = extract_grid_stats(puzzle_data)
    h = stats.get("out_h_sym", 0) or stats.get("inp_h_sym", 0)
    v = stats.get("out_v_sym", 0) or stats.get("inp_v_sym", 0)
    if h and v:
        return 3
    if h:
        return 1
    if v:
        return 2
    return 0


def label_dim_change(puzzle_data: dict) -> int:
    """Dimension change label: 0=same, 1=shrink, 2=grow, 3=reshape."""
    stats = extract_grid_stats(puzzle_data)
    if not stats.get("dim_changes", 0):
        return 0  # same

    ratio = stats.get("size_ratio", 1.0)
    if ratio < 0.9:
        return 1  # shrink
    elif ratio > 1.1:
        return 2  # grow
    return 3  # reshape (same area, different aspect)


# ---------------------------------------------------------------------------
# Screener specs
# ---------------------------------------------------------------------------

SCREENER_CONFIGS = {
    "complexity_estimator": {
        "purpose": "Estimate ARC puzzle complexity to determine solver architecture",
        "num_classes": 3,  # simple, medium, complex
        "task_type": "multi_class",
        "labeler": label_complexity,
        "d_model": 32,
        "nhead": 2,
        "num_layers": 1,
        "capabilities": ["complexity_estimation"],
        "class_names": ["simple", "medium", "complex"],
    },
    "puzzle_type_classifier": {
        "purpose": "Classify ARC puzzle transformation type",
        "num_classes": 5,  # color_map, spatial, pattern_fill, object_manip, extraction
        "task_type": "multi_class",
        "labeler": label_puzzle_type,
        "d_model": 32,
        "nhead": 2,
        "num_layers": 1,
        "capabilities": ["puzzle_classification"],
        "class_names": ["color_map", "spatial", "pattern_fill", "object_manip", "extraction"],
    },
    "symmetry_detector": {
        "purpose": "Detect symmetry patterns in ARC puzzles",
        "num_classes": 4,  # none, horizontal, vertical, both
        "task_type": "multi_class",
        "labeler": label_symmetry,
        "d_model": 32,
        "nhead": 2,
        "num_layers": 1,
        "capabilities": ["symmetry_detection"],
        "class_names": ["none", "horizontal", "vertical", "both"],
    },
    "dimension_change_detector": {
        "purpose": "Detect grid dimension changes in ARC puzzles",
        "num_classes": 4,  # same, shrink, grow, reshape
        "task_type": "multi_class",
        "labeler": label_dim_change,
        "d_model": 32,
        "nhead": 2,
        "num_layers": 1,
        "capabilities": ["dimension_detection"],
        "class_names": ["same", "shrink", "grow", "reshape"],
    },
}


def build_screener_spec(name: str) -> TransformerSpec:
    """Build a TransformerSpec for a named screener."""
    cfg = SCREENER_CONFIGS[name]
    return TransformerSpec(
        name=name,
        purpose=cfg["purpose"],
        domain="arc",
        input_dim=FEATURE_DIM,
        d_model=cfg["d_model"],
        nhead=cfg["nhead"],
        num_layers=cfg["num_layers"],
        num_classes=cfg["num_classes"],
        task_type=cfg["task_type"],
        capabilities=cfg["capabilities"],
        tags=["arc", "screener", name],
        training_config={"epochs": 200, "batch_size": 8, "learning_rate": 0.001},
    )


# ---------------------------------------------------------------------------
# ScreenerFleet — manages all screeners
# ---------------------------------------------------------------------------

class ScreenerFleet:
    """Manages a collection of ARC screening transformers.

    Provides a unified interface for training, loading, and querying screeners.
    The Analyst monitors fleet health; the Learner adds new screeners over time.
    """

    def __init__(self):
        self._trainers: Dict[str, BaseTrainer] = {}
        self._loaded = False

    def train_all(self, puzzles: List[dict], verbose: bool = True) -> Dict[str, dict]:
        """Train all screeners on a list of puzzle data dicts.

        Args:
            puzzles: list of puzzle JSON dicts (each with 'train' and optionally 'test')

        Returns:
            dict mapping screener name → training metrics
        """
        import torch

        results = {}
        for name, cfg in SCREENER_CONFIGS.items():
            if verbose:
                print(f"\n🔧 Training screener: {name}")

            spec = build_screener_spec(name)
            labeler = cfg["labeler"]

            # Build training data
            features = []
            labels = []
            for puzzle in puzzles:
                feat = extract_puzzle_features(puzzle)
                label = labeler(puzzle)
                features.append(feat)
                labels.append(label)

            features = np.array(features, dtype=np.float32)
            labels_arr = np.array(labels, dtype=np.int64)

            if verbose:
                from collections import Counter
                dist = Counter(labels)
                class_names = cfg.get("class_names", [])
                dist_str = ", ".join(
                    f"{class_names[k] if k < len(class_names) else k}: {v}"
                    for k, v in sorted(dist.items()))
                print(f"  Data: {len(features)} puzzles, classes: {dist_str}")

            # Train
            trainer = BaseTrainer(spec)
            data_tensor = torch.FloatTensor(features)
            label_tensor = torch.LongTensor(labels_arr)

            train_result = trainer.train(data_tensor, label_tensor)

            # Evaluate on training data
            predictions = trainer.predict(data_tensor)
            correct = 0
            for pred, true_label in zip(predictions, labels):
                predicted_class = int(np.argmax(pred))
                if predicted_class == true_label:
                    correct += 1
            accuracy = correct / len(predictions) if predictions else 0.0

            # Save and register
            model_path = f"models/{name}.pth"
            trainer.save(model_path)

            registry = get_model_registry()
            registry.register(spec.to_dict(), model_path, metrics={
                "accuracy": accuracy,
                "train_loss": train_result.train_loss,
                "epochs": train_result.epochs_run,
                "n_puzzles": len(puzzles),
            })
            if accuracy >= 0.5:
                registry.validate(name, {"accuracy": accuracy})

            self._trainers[name] = trainer

            results[name] = {
                "accuracy": accuracy,
                "train_loss": train_result.train_loss,
                "epochs": train_result.epochs_run,
                "n_puzzles": len(puzzles),
            }

            if verbose:
                print(f"  ✅ {name}: accuracy={accuracy:.1%}, "
                      f"loss={train_result.train_loss:.4f}")

        self._loaded = True

        # Auto-refresh the data store cache after retraining
        try:
            from src.runtime.arc_data_store import get_store
            actions = get_store().refresh()
            if actions.get("screener_invalidated"):
                print(f"\n  🔄 Auto-refresh: invalidated "
                      f"{actions['screener_invalidated']} stale screener cache entries")
        except Exception as e:
            print(f"  ⚠️ auto-refresh failed: {e}")

        return results

    def load_all(self) -> bool:
        """Load all trained screeners from disk."""
        import torch

        all_loaded = True
        for name in SCREENER_CONFIGS:
            model_path = Path(f"models/{name}.pth")
            if not model_path.exists():
                all_loaded = False
                continue

            spec = build_screener_spec(name)
            trainer = BaseTrainer(spec)
            try:
                trainer.load(str(model_path))
                self._trainers[name] = trainer
            except Exception as e:
                print(f"⚠️ [ScreenerFleet] Failed to load {name}: {e}")
                all_loaded = False

        self._loaded = len(self._trainers) > 0
        return all_loaded

    def screen(self, puzzle_data: dict) -> Dict[str, dict]:
        """Run all loaded screeners on a puzzle. Returns a profile dict.

        Cached via ArcDataStore — same puzzle + same screener version returns
        instantly. Cache auto-invalidates when screener .pth files change.
        """
        import torch
        import time as _time
        from src.transformers.telemetry import log_event

        if not self._trainers:
            self.load_all()

        # Try the cache first (keyed by puzzle ID hash + screener version)
        puzzle_key = ""
        try:
            puzzle_str = json.dumps(puzzle_data.get("train", []),
                                    sort_keys=True)
            puzzle_key = hashlib.sha1(puzzle_str.encode()).hexdigest()[:16]
        except Exception:
            puzzle_key = ""

        if puzzle_key:
            try:
                from src.runtime.arc_data_store import get_store, ArcDataStore
                store = get_store()
                version = ArcDataStore._compute_screener_version()

                def _compute():
                    return self._screen_compute(puzzle_data)

                cached = store.get_screener_profile(
                    puzzle_key, version, _compute)
                if cached:
                    # Cached profile — log a hit and return
                    n_screeners = len(cached)
                    print(f"  🔍 [Screen] cached ({n_screeners} screeners)")
                    return cached
            except Exception as e:
                pass  # fall through to live compute

        return self._screen_compute(puzzle_data)

    def _screen_compute(self, puzzle_data: dict) -> Dict[str, dict]:
        """Live screener computation (cache miss or no caching)."""
        import torch
        import time as _time
        from src.transformers.telemetry import log_event

        features = extract_puzzle_features(puzzle_data)
        tensor = torch.FloatTensor(features).unsqueeze(0)

        profile = {}
        screen_start = _time.time()
        for name, trainer in self._trainers.items():
            t0 = _time.time()
            cfg = SCREENER_CONFIGS.get(name, {})
            class_names = cfg.get("class_names", [])

            predictions = trainer.predict(tensor)
            if not predictions:
                continue

            probs = predictions[0]
            class_id = int(np.argmax(probs))
            confidence = float(probs[class_id])
            class_name = class_names[class_id] if class_id < len(class_names) else str(class_id)

            profile[name] = {
                "class": class_name,
                "class_id": class_id,
                "confidence": round(confidence, 3),
                "probs": [round(p, 3) for p in probs],
            }

            log_event("screen", name,
                      result=class_name, confidence=round(confidence, 3),
                      elapsed_s=round(_time.time() - t0, 3))

        # Run recursion detector on training pairs
        profile.update(self._run_recursion_detector(puzzle_data))

        # Compact screener summary line
        total_ms = int((_time.time() - screen_start) * 1000)
        summary = ", ".join(
            f"{k.replace('_', '-')[:4]}={v['class']}({v['confidence']:.0%})"
            for k, v in profile.items())
        print(f"  🔍 [Screen] {total_ms}ms — {summary}")

        return profile

    def _run_recursion_detector(self, puzzle_data: dict) -> Dict[str, dict]:
        """Run the promoted recursion detector on a puzzle's training pairs."""
        try:
            from src.transformers.model_handle import ModelHandle
            registry = get_model_registry()
            entry = registry.get("recursion_detector")
            if not entry or entry.get("status") != "promoted":
                return {}

            handle = ModelHandle(entry)
            import torch

            # Score each training pair
            confidences = []
            for ex in puzzle_data.get("train", []):
                inp = np.array(ex["input"], dtype=np.float32).flatten()
                out = np.array(ex["output"], dtype=np.float32).flatten()
                # Recursion detector expects input_dim=90, so pad/truncate
                combined = np.concatenate([inp[:45], out[:45]])
                if len(combined) < 90:
                    padded = np.zeros(90, dtype=np.float32)
                    padded[:len(combined)] = combined
                    combined = padded
                elif len(combined) > 90:
                    combined = combined[:90]

                tensor = torch.FloatTensor(combined).unsqueeze(0)
                pred = handle.predict(tensor)
                if pred:
                    confidences.append(pred[0][0])

            if not confidences:
                return {}

            avg_conf = sum(confidences) / len(confidences)
            is_recursive = avg_conf > 0.5

            return {
                "recursion_detector": {
                    "class": "recursive" if is_recursive else "non_recursive",
                    "confidence": round(avg_conf, 3),
                }
            }
        except Exception as e:
            return {}

    def recommend_heads(self, puzzle_data: dict) -> int:
        """Use the complexity estimator to recommend head count for the solver.

        Maps complexity → head count:
          simple → 2 heads
          medium → 4 heads
          complex → 8 heads
        """
        profile = self.screen(puzzle_data)
        complexity = profile.get("complexity_estimator", {})
        class_name = complexity.get("class", "medium")

        head_map = {"simple": 2, "medium": 4, "complex": 8}
        return head_map.get(class_name, 4)

    def format_hints(self, puzzle_data: dict) -> str:
        """Format screener results as hints for the LLM solver prompt."""
        profile = self.screen(puzzle_data)
        if not profile:
            return ""

        lines = ["Puzzle screening results (from trained classifiers):"]
        for name, info in profile.items():
            label = name.replace("_", " ").title()
            lines.append(f"  - {label}: {info['class']} "
                         f"(confidence: {info['confidence']:.0%})")

        return "\n".join(lines)

    @property
    def is_loaded(self) -> bool:
        return self._loaded and len(self._trainers) > 0

    @property
    def screener_names(self) -> List[str]:
        return list(self._trainers.keys())


# ---------------------------------------------------------------------------
# SolverTransformer — takes screener outputs + input grid → predicts output grid
# ---------------------------------------------------------------------------

# Solver input: screener profile (num_classes per screener) + test input grid
# Profile: 3 + 5 + 4 + 4 = 16 floats (one-hot encoded screener outputs)
# Input grid: PAD_SIZE * PAD_SIZE = 900 floats
# Total: 916
SCREENER_PROFILE_DIM = sum(cfg["num_classes"] for cfg in SCREENER_CONFIGS.values())
SOLVER_INPUT_DIM = SCREENER_PROFILE_DIM + PAD_SIZE * PAD_SIZE
SOLVER_OUTPUT_DIM = PAD_SIZE * PAD_SIZE  # predict output grid


def encode_screener_profile(profile: Dict[str, dict]) -> np.ndarray:
    """Encode a screener profile dict as a one-hot feature vector."""
    parts = []
    for name, cfg in SCREENER_CONFIGS.items():
        n_classes = cfg["num_classes"]
        one_hot = np.zeros(n_classes, dtype=np.float32)
        info = profile.get(name, {})
        class_id = info.get("class_id", 0)
        if 0 <= class_id < n_classes:
            one_hot[class_id] = 1.0
        parts.append(one_hot)
    return np.concatenate(parts)


def build_solver_input(profile: Dict[str, dict],
                       input_grid: List[List[int]]) -> np.ndarray:
    """Build solver transformer input from screener profile + input grid."""
    profile_vec = encode_screener_profile(profile)
    grid_vec = _pad_and_flatten(input_grid, PAD_SIZE)
    return np.concatenate([profile_vec, grid_vec])


class SolverTransformer:
    """Transformer that takes screener outputs + input grid and predicts
    the output grid directly.

    Trained on all puzzles where the correct output is known. As more puzzles
    are solved, continually retrained to improve.
    """

    def __init__(self):
        self._trainer: Optional[BaseTrainer] = None
        self._loaded = False

    def train(self, puzzles: List[dict], fleet: 'ScreenerFleet',
              epochs: int = 300, verbose: bool = True) -> dict:
        """Train the solver on puzzle data with screener profiles.

        For each puzzle, for each training example:
          input = screener_profile(puzzle) + pad_flatten(example.input)
          target = pad_flatten(example.output)
        """
        import torch

        if verbose:
            print("\n🔧 Training SolverTransformer...")

        # Build training data from all training pairs across all puzzles
        features = []
        targets = []
        for puzzle in puzzles:
            profile = fleet.screen(puzzle)
            for ex in puzzle.get("train", []):
                inp = build_solver_input(profile, ex["input"])
                out = _pad_and_flatten(ex["output"], PAD_SIZE)
                features.append(inp)
                targets.append(out)

        features = np.array(features, dtype=np.float32)
        targets = np.array(targets, dtype=np.float32)

        if verbose:
            print(f"  Data: {len(features)} examples from {len(puzzles)} puzzles")
            print(f"  Input dim: {features.shape[1]}, Output dim: {targets.shape[1]}")

        spec = TransformerSpec(
            name="arc_solver_transformer",
            purpose="Predict ARC output grids from screener profile + input grid",
            domain="arc",
            input_dim=SOLVER_INPUT_DIM,
            d_model=32,
            nhead=2,
            num_layers=1,
            num_classes=SOLVER_OUTPUT_DIM,
            task_type="regression",
            capabilities=["grid_prediction"],
            tags=["arc", "solver"],
            training_config={"epochs": epochs, "batch_size": 16,
                             "learning_rate": 0.0005},
        )

        self._trainer = BaseTrainer(spec)
        data_tensor = torch.FloatTensor(features)
        target_tensor = torch.FloatTensor(targets)

        result = self._trainer.train(data_tensor, target_tensor)

        # Save and register
        model_path = "models/arc_solver_transformer.pth"
        self._trainer.save(model_path)

        registry = get_model_registry()
        registry.register(spec.to_dict(), model_path, metrics={
            "train_loss": result.train_loss,
            "epochs": result.epochs_run,
            "n_puzzles": len(puzzles),
            "n_examples": len(features),
        })

        self._loaded = True
        metrics = {
            "train_loss": result.train_loss,
            "epochs": result.epochs_run,
            "n_puzzles": len(puzzles),
            "n_examples": len(features),
        }

        if verbose:
            print(f"  ✅ SolverTransformer: loss={result.train_loss:.4f}, "
                  f"{len(features)} examples, {result.epochs_run} epochs")

        return metrics

    def load(self) -> bool:
        """Load trained solver from disk."""
        import torch
        model_path = Path("models/arc_solver_transformer.pth")
        if not model_path.exists():
            return False

        spec = TransformerSpec(
            name="arc_solver_transformer",
            purpose="Predict ARC output grids",
            domain="arc",
            input_dim=SOLVER_INPUT_DIM,
            d_model=32, nhead=2, num_layers=1,
            num_classes=SOLVER_OUTPUT_DIM,
            task_type="regression",
        )
        self._trainer = BaseTrainer(spec)
        try:
            self._trainer.load(str(model_path))
            self._loaded = True
            return True
        except Exception as e:
            print(f"⚠️ [SolverTransformer] Load failed: {e}")
            return False

    def predict(self, profile: Dict[str, dict],
                input_grid: List[List[int]]) -> Optional[List[List[int]]]:
        """Predict the output grid from screener profile + input grid.

        Returns a 2D grid or None if not loaded.
        """
        import torch
        import time as _time
        from src.transformers.telemetry import log_event

        if not self._loaded or not self._trainer:
            return None

        t0 = _time.time()
        inp = build_solver_input(profile, input_grid)
        tensor = torch.FloatTensor(inp).unsqueeze(0)
        predictions = self._trainer.predict(tensor)

        if not predictions:
            log_event("predict", "arc_solver_transformer", status="no_output")
            return None

        # Reshape flat prediction back to grid, round to nearest integer 0-9
        flat = np.array(predictions[0])
        flat = np.clip(np.round(flat), 0, 9).astype(int)
        grid = flat.reshape(PAD_SIZE, PAD_SIZE)

        # Trim to non-zero bounding box (remove padding)
        rows = np.any(grid > 0, axis=1)
        cols = np.any(grid > 0, axis=0)
        if rows.any() and cols.any():
            r_min, r_max = np.where(rows)[0][[0, -1]]
            c_min, c_max = np.where(cols)[0][[0, -1]]
            grid = grid[r_min:r_max + 1, c_min:c_max + 1]

        elapsed = _time.time() - t0
        h, w = grid.shape
        print(f"  🧩 [Solver] prediction: {h}x{w} grid ({elapsed * 1000:.0f}ms)")
        log_event("predict", "arc_solver_transformer",
                  output_shape=f"{h}x{w}", elapsed_s=round(elapsed, 3))

        return grid.tolist()

    @property
    def is_loaded(self) -> bool:
        return self._loaded


# Singletons
_fleet_instance: Optional[ScreenerFleet] = None
_solver_instance: Optional[SolverTransformer] = None


def get_screener_fleet() -> ScreenerFleet:
    global _fleet_instance
    if _fleet_instance is None:
        _fleet_instance = ScreenerFleet()
    return _fleet_instance


def get_solver_transformer() -> SolverTransformer:
    global _solver_instance
    if _solver_instance is None:
        _solver_instance = SolverTransformer()
    return _solver_instance
