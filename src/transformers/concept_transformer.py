# src/transformers/concept_transformer.py
"""ConceptTransformer — neural-symbolic interface for ARC puzzle reasoning.

Replaces the direct grid-prediction SolverTransformer with a learned
concept emitter. The transformer outputs a probability distribution over
a fixed vocabulary of "concept tokens" — its own domain-specific language
for describing puzzles and their transformations. The LLM consumes this
DSL string as additional context during reasoning.

Pipeline:

    (screener_profile + input_grid)
        ↓
    ConceptTransformer  →  concept probabilities over VOCAB
        ↓
    Top-K tokens formatted as text  →  injected into LLM analysis prompt

Continual training:
    Every successful solve appends (puzzle_features, extracted_concepts) to
    data/concept_training.jsonl. After N new examples, the transformer
    retrains. Concepts are extracted from the LLM's rule_description by
    keyword matching against VOCAB.
"""
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.transformers.base import TransformerSpec, BaseTrainer
from src.transformers.registry import get_model_registry
from src.transformers.screeners import (
    SCREENER_CONFIGS, PAD_SIZE, _pad_and_flatten, encode_screener_profile,
    SCREENER_PROFILE_DIM,
)

# ---------------------------------------------------------------------------
# DSL Vocabulary — the language the transformer learns to emit
# ---------------------------------------------------------------------------

# Each token is a single concept (operation, property, object, color, spatial).
# Order matters: the token at index i corresponds to output dimension i.
VOCAB: List[str] = [
    # --- Operations (15) ---
    "rotate", "reflect", "translate", "scale", "crop", "extract",
    "fill", "replace", "swap", "copy", "duplicate", "remove",
    "merge", "split", "count",

    # --- Spatial properties (10) ---
    "horizontal", "vertical", "diagonal", "symmetric", "periodic",
    "centered", "edge", "corner", "adjacent", "overlapping",

    # --- Object types (10) ---
    "rectangle", "square", "line", "point", "region", "shape",
    "cluster", "hole", "boundary", "background",

    # --- Colors (10) ---
    "black", "blue", "red", "green", "yellow", "gray",
    "magenta", "orange", "cyan", "brown",

    # --- Size relations (5) ---
    "same_size", "larger", "smaller", "scaled", "tiled",

    # --- Spatial relations (8) ---
    "above", "below", "left_of", "right_of", "inside", "outside",
    "between", "surrounds",

    # --- Quantity/structure (6) ---
    "single", "multiple", "unique", "dominant", "sparse", "dense",
]

VOCAB_SIZE = len(VOCAB)
TOKEN_TO_IDX = {tok: i for i, tok in enumerate(VOCAB)}


# Synonym map for keyword extraction from natural language rule descriptions
SYNONYMS: Dict[str, List[str]] = {
    "rotate": ["rotat", "turn", "spin"],
    "reflect": ["reflect", "mirror", "flip"],
    "translate": ["translat", "shift", "move", "slide"],
    "scale": ["scal", "resize", "shrink", "grow"],
    "crop": ["crop", "cut"],
    "extract": ["extract", "isolat", "select"],
    "fill": ["fill", "color in", "paint"],
    "replace": ["replac", "substitut"],
    "swap": ["swap", "exchang"],
    "copy": ["copy", "replicat"],
    "duplicate": ["duplicat"],
    "remove": ["remov", "delet", "eras"],
    "merge": ["merg", "combin", "join"],
    "split": ["split", "divid", "separat"],
    "count": ["count", "tally", "enumerat"],
    "horizontal": ["horizont", "row"],
    "vertical": ["vertic", "column"],
    "diagonal": ["diagon"],
    "symmetric": ["symmetr"],
    "periodic": ["period", "repeat", "tile"],
    "centered": ["center"],
    "edge": ["edge", "border"],
    "corner": ["corner"],
    "adjacent": ["adjacen", "neighbor", "next to"],
    "overlapping": ["overlap"],
    "rectangle": ["rectang"],
    "square": ["square"],
    "line": ["line", "stroke"],
    "point": ["point", "pixel", "single cell"],
    "region": ["region", "area"],
    "shape": ["shape"],
    "cluster": ["cluster", "group"],
    "hole": ["hole", "gap", "empty"],
    "boundary": ["boundar", "outline"],
    "background": ["background"],
    "black": ["black"],
    "blue": ["blue"],
    "red": ["red"],
    "green": ["green"],
    "yellow": ["yellow"],
    "gray": ["gray", "grey"],
    "magenta": ["magenta", "pink", "purple"],
    "orange": ["orange"],
    "cyan": ["cyan"],
    "brown": ["brown"],
    "same_size": ["same size", "preserv", "unchanged"],
    "larger": ["larger", "bigger"],
    "smaller": ["smaller"],
    "scaled": ["scaled"],
    "tiled": ["tiled", "tiling"],
    "above": ["above"],
    "below": ["below"],
    "left_of": ["left"],
    "right_of": ["right"],
    "inside": ["inside", "within"],
    "outside": ["outside"],
    "between": ["between"],
    "surrounds": ["surround", "enclos"],
    "single": ["single", "one"],
    "multiple": ["multipl", "several", "many"],
    "unique": ["uniqu"],
    "dominant": ["dominant", "most common", "majority"],
    "sparse": ["spars"],
    "dense": ["dense"],
}


def extract_concepts(text: str, threshold: int = 1) -> List[int]:
    """Extract concept token indices from a natural language rule description.

    Returns a list of vocab indices that appear in the text.
    Used to generate training labels from LLM-emitted rule descriptions.
    """
    if not text:
        return []
    text_lower = text.lower()
    indices = []
    for token in VOCAB:
        keywords = SYNONYMS.get(token, [token])
        for kw in keywords:
            if kw in text_lower:
                indices.append(TOKEN_TO_IDX[token])
                break
    return indices


def concepts_to_multihot(indices: List[int]) -> np.ndarray:
    """Convert a list of concept indices to a multi-hot vector."""
    vec = np.zeros(VOCAB_SIZE, dtype=np.float32)
    for i in indices:
        if 0 <= i < VOCAB_SIZE:
            vec[i] = 1.0
    return vec


# ---------------------------------------------------------------------------
# ConceptTransformer
# ---------------------------------------------------------------------------

# Input: screener profile (one-hot) + flattened input grid
CONCEPT_INPUT_DIM = SCREENER_PROFILE_DIM + PAD_SIZE * PAD_SIZE  # 16 + 900 = 916

TRAINING_DATA_PATH = Path("data/concept_training.jsonl")
MODEL_PATH = Path("models/concept_transformer.pth")


def build_concept_input(profile: Dict[str, dict],
                         input_grid: List[List[int]]) -> np.ndarray:
    """Build the input vector: screener profile + flattened input grid."""
    profile_vec = encode_screener_profile(profile)
    grid_vec = _pad_and_flatten(input_grid, PAD_SIZE)
    return np.concatenate([profile_vec, grid_vec])


class ConceptTransformer:
    """Learns to emit a DSL description of ARC puzzles for the LLM to consume.

    Multi-label classification: input is (screener profile + grid),
    output is a probability over VOCAB tokens. Top-K become the description.
    """

    def __init__(self):
        self._trainer: Optional[BaseTrainer] = None
        self._loaded = False

    def _build_spec(self) -> TransformerSpec:
        return TransformerSpec(
            name="concept_transformer",
            purpose="Emit DSL concept tokens describing ARC puzzles for LLM consumption",
            domain="arc",
            input_dim=CONCEPT_INPUT_DIM,
            d_model=64,
            nhead=4,
            num_layers=2,
            num_classes=VOCAB_SIZE,
            task_type="binary_classification",  # multi-label via sigmoid
            capabilities=["concept_emission", "dsl_description"],
            tags=["arc", "concepts", "dsl"],
            training_config={"epochs": 200, "batch_size": 16,
                             "learning_rate": 0.001},
        )

    def train(self, examples: List[Tuple[np.ndarray, np.ndarray]],
              epochs: int = 200, verbose: bool = True) -> dict:
        """Train on a list of (input_vec, multihot_label) pairs."""
        import torch
        from src.transformers.telemetry import log_event

        if not examples:
            return {"error": "no training examples"}

        if verbose:
            print(f"\n🔧 Training ConceptTransformer on {len(examples)} examples...")

        features = np.stack([e[0] for e in examples]).astype(np.float32)
        labels = np.stack([e[1] for e in examples]).astype(np.float32)

        spec = self._build_spec()
        spec.training_config["epochs"] = epochs

        build_start = time.time()
        self._trainer = BaseTrainer(spec)
        n_params = sum(p.numel() for p in self._trainer.model.parameters())

        log_event("build", "concept_transformer",
                  d_model=spec.d_model, nhead=spec.nhead,
                  num_layers=spec.num_layers, n_params=n_params,
                  input_dim=CONCEPT_INPUT_DIM, vocab_size=VOCAB_SIZE,
                  n_examples=len(examples),
                  elapsed_s=round(time.time() - build_start, 2))

        if verbose:
            print(f"  🔨 d{spec.d_model}/h{spec.nhead}/l{spec.num_layers}, "
                  f"{n_params:,} params, vocab={VOCAB_SIZE}")

        train_start = time.time()
        data_tensor = torch.FloatTensor(features)
        # For multi-label: use mean of label vectors as the BCE target
        # We'll bypass single-label BCE by training one detector per concept
        # via the sum of label dims — but BaseTrainer expects scalar labels
        # for binary_classification. Workaround: train against label_sum/VOCAB
        # then use raw model output for predictions. Simpler: train num_classes=1
        # with each sample's label being its concept "presence vector mean".
        # For our needs we can use the same multihot approach with custom loss.
        #
        # Simplest path: train per-token via reshaping is overkill; instead,
        # use task_type="regression" so the model emits a vector of size VOCAB_SIZE.
        # Switch task type and retrain.

        # Re-build with regression task (output vector of size VOCAB_SIZE)
        spec.task_type = "regression"
        self._trainer = BaseTrainer(spec)
        target_tensor = torch.FloatTensor(labels)
        result = self._trainer.train(data_tensor, target_tensor)

        train_elapsed = time.time() - train_start

        log_event("train", "concept_transformer",
                  train_loss=result.train_loss,
                  epochs=result.epochs_run,
                  n_examples=len(examples),
                  elapsed_s=round(train_elapsed, 2))

        if verbose:
            print(f"  📚 loss={result.train_loss:.4f}, "
                  f"epochs={result.epochs_run}, {train_elapsed:.1f}s")

        # Save and register
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        self._trainer.save(str(MODEL_PATH))

        registry = get_model_registry()
        registry.register(spec.to_dict(), str(MODEL_PATH), metrics={
            "train_loss": result.train_loss,
            "epochs": result.epochs_run,
            "n_examples": len(examples),
            "vocab_size": VOCAB_SIZE,
        })

        self._loaded = True
        return {
            "train_loss": result.train_loss,
            "epochs": result.epochs_run,
            "n_examples": len(examples),
        }

    def load(self) -> bool:
        """Load trained model from disk."""
        if not MODEL_PATH.exists():
            return False
        spec = self._build_spec()
        spec.task_type = "regression"
        self._trainer = BaseTrainer(spec)
        try:
            self._trainer.load(str(MODEL_PATH))
            self._loaded = True
            return True
        except Exception as e:
            print(f"⚠️ [ConceptTransformer] Load failed: {e}")
            return False

    def predict(self, profile: Dict[str, dict],
                input_grid: List[List[int]],
                top_k: int = 8,
                threshold: float = 0.4) -> List[Tuple[str, float]]:
        """Emit a list of (token, confidence) pairs for the LLM.

        Returns up to top_k tokens whose predicted score exceeds threshold,
        sorted by confidence descending.
        """
        import torch
        from src.transformers.telemetry import log_event

        if not self._loaded:
            return []

        t0 = time.time()
        inp = build_concept_input(profile, input_grid)
        tensor = torch.FloatTensor(inp).unsqueeze(0)
        predictions = self._trainer.predict(tensor)

        if not predictions:
            return []

        scores = np.array(predictions[0])
        # Scores are unbounded (regression); pass through sigmoid for probability
        probs = 1.0 / (1.0 + np.exp(-scores))

        ranked = sorted(
            enumerate(probs),
            key=lambda x: x[1], reverse=True,
        )

        result = []
        for idx, conf in ranked[:top_k]:
            if conf >= threshold:
                result.append((VOCAB[idx], float(conf)))

        log_event("predict", "concept_transformer",
                  n_concepts=len(result), top_k=top_k,
                  elapsed_s=round(time.time() - t0, 3))

        return result

    def format_for_llm(self, profile: Dict[str, dict],
                       input_grid: List[List[int]],
                       top_k: int = 8) -> str:
        """Format predicted concepts as an LLM-friendly DSL description string."""
        concepts = self.predict(profile, input_grid, top_k=top_k)
        if not concepts:
            return ""
        parts = [f"{tok}({conf:.0%})" for tok, conf in concepts]
        return ("Learned concept hints (from ConceptTransformer DSL):\n  "
                + " ".join(parts))

    @property
    def is_loaded(self) -> bool:
        return self._loaded


# ---------------------------------------------------------------------------
# Continual training: persistent dataset + retrain trigger
# ---------------------------------------------------------------------------

class ConceptDataset:
    """JSONL-backed continual training dataset for concept transformer."""

    def __init__(self, path: Path = TRAINING_DATA_PATH):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, profile: Dict[str, dict],
               input_grid: List[List[int]],
               concept_indices: List[int],
               source_text: str = "") -> None:
        """Add a new training example."""
        record = {
            "ts": time.time(),
            "profile": {k: v.get("class_id", 0) for k, v in profile.items()},
            "grid": input_grid,
            "concepts": concept_indices,
            "source": source_text[:200],
        }
        with open(self.path, "a") as f:
            f.write(json.dumps(record) + "\n")

    def load_all(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Load all examples as (input_vec, label_vec) pairs."""
        if not self.path.exists():
            return []

        examples = []
        with open(self.path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue

                # Reconstruct profile dict from class_ids
                profile = {}
                for name, class_id in rec.get("profile", {}).items():
                    profile[name] = {"class_id": class_id, "class": "", "confidence": 1.0}

                input_vec = build_concept_input(profile, rec["grid"])
                label_vec = concepts_to_multihot(rec.get("concepts", []))
                examples.append((input_vec, label_vec))

        return examples

    def count(self) -> int:
        """Return number of stored examples."""
        if not self.path.exists():
            return 0
        with open(self.path) as f:
            return sum(1 for line in f if line.strip())


# Singleton instances
_concept_tx_instance: Optional[ConceptTransformer] = None
_dataset_instance: Optional[ConceptDataset] = None


def get_concept_transformer() -> ConceptTransformer:
    global _concept_tx_instance
    if _concept_tx_instance is None:
        _concept_tx_instance = ConceptTransformer()
    return _concept_tx_instance


def get_concept_dataset() -> ConceptDataset:
    global _dataset_instance
    if _dataset_instance is None:
        _dataset_instance = ConceptDataset()
    return _dataset_instance
