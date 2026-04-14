# src/transformers/validators.py
"""Graded validators for ARC candidate outputs.

Four validators with different inductive biases. Each exposes a common
interface so they can be benchmarked head-to-head by the comparison harness.

    validator.score(predicted, train_examples, test_input) -> float in [0, 1]

1. StructuralScorer      — (re-exports structural_scorer.structural_score)
                            shape/histogram/density/colors/components similarity
                            training-free, graded, fast

2. SelfConsistencyScorer — does the test transformation match training pairs?
                            Computes input→output feature deltas and checks
                            whether (test_input → predicted) has consistent deltas
                            training-free, graded, fast

3. CellLikelihoodScorer  — tiny per-cell model: P(output_cell | input, row, col)
                            Trained once per puzzle on ~27 cell examples
                            graded, needs ~1s training per puzzle

4. EnsembleDetectorScorer — ensemble of N binary pattern detectors with
                            different seeds and negative-sample subsets
                            Mean prediction is more stable than single model
                            ~5s training per puzzle, variance gives uncertainty
"""
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.transformers.structural_scorer import structural_score
from src.transformers.augment import build_augmented_dataset


# ---------------------------------------------------------------------------
# Shared base class
# ---------------------------------------------------------------------------

class BaseValidator:
    """Common interface."""
    name = "base"

    def fit(self, train_examples: List[dict], test_input: List[List[int]]) -> None:
        """Optional training step (called once per puzzle)."""
        pass

    def score(self, predicted: List[List[int]],
              train_examples: List[dict],
              test_input: List[List[int]]) -> float:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# 1. Structural (wrapper)
# ---------------------------------------------------------------------------

class StructuralValidator(BaseValidator):
    name = "structural"

    def score(self, predicted, train_examples, test_input):
        return structural_score(predicted, train_examples, test_input)


# ---------------------------------------------------------------------------
# 2. Self-consistency — does the I/O transformation match training?
# ---------------------------------------------------------------------------

def _extract_io_features(inp: List[List[int]],
                          out: List[List[int]]) -> Dict[str, float]:
    """Characterize a single (input, output) transformation."""
    inp_arr = np.array(inp, dtype=np.int64)
    out_arr = np.array(out, dtype=np.int64)
    inp_h, inp_w = inp_arr.shape if inp_arr.ndim == 2 else (0, 0)
    out_h, out_w = out_arr.shape if out_arr.ndim == 2 else (0, 0)

    inp_colors = set(inp_arr.flatten().tolist()) if inp_arr.size else set()
    out_colors = set(out_arr.flatten().tolist()) if out_arr.size else set()

    inp_density = (
        float(np.count_nonzero(inp_arr)) / max(inp_arr.size, 1)
        if inp_arr.size else 0.0
    )
    out_density = (
        float(np.count_nonzero(out_arr)) / max(out_arr.size, 1)
        if out_arr.size else 0.0
    )

    return {
        "h_ratio": out_h / max(inp_h, 1),
        "w_ratio": out_w / max(inp_w, 1),
        "area_ratio": (out_h * out_w) / max(inp_h * inp_w, 1),
        "colors_added": float(len(out_colors - inp_colors)),
        "colors_removed": float(len(inp_colors - out_colors)),
        "colors_preserved": float(len(inp_colors & out_colors)),
        "density_delta": out_density - inp_density,
        "out_density": out_density,
        "n_inp_colors": float(len(inp_colors)),
        "n_out_colors": float(len(out_colors)),
    }


# Tolerance per feature (how much difference counts as "identical")
FEATURE_TOLERANCE = {
    "h_ratio": 0.1,
    "w_ratio": 0.1,
    "area_ratio": 0.2,
    "colors_added": 1.0,
    "colors_removed": 1.0,
    "colors_preserved": 1.0,
    "density_delta": 0.15,
    "out_density": 0.2,
    "n_inp_colors": 1.0,
    "n_out_colors": 1.0,
}


class SelfConsistencyValidator(BaseValidator):
    name = "self_consistency"

    def score(self, predicted, train_examples, test_input):
        if not predicted or not predicted[0]:
            return 0.0

        train_feats = [
            _extract_io_features(e["input"], e["output"])
            for e in train_examples
        ]
        test_feats = _extract_io_features(test_input, predicted)

        # Average training features for reference
        avg_train = {
            k: float(np.mean([tf[k] for tf in train_feats]))
            for k in test_feats
        }

        # Per-feature similarity (1 - normalized distance, clipped)
        sub_scores = []
        for key, val in test_feats.items():
            diff = abs(val - avg_train[key])
            tol = FEATURE_TOLERANCE.get(key, 1.0)
            s = max(0.0, 1.0 - diff / (tol + 1e-6))
            sub_scores.append(min(s, 1.0))

        return float(np.mean(sub_scores))


# ---------------------------------------------------------------------------
# 3. Per-cell likelihood model
# ---------------------------------------------------------------------------

PAD_SIZE_CL = 30


def _pad_grid_flat(grid, size=PAD_SIZE_CL):
    arr = np.array(grid, dtype=np.float32)
    padded = np.zeros((size, size), dtype=np.float32)
    h, w = min(arr.shape[0], size), min(arr.shape[1], size)
    padded[:h, :w] = arr[:h, :w]
    return padded.flatten()


class CellLikelihoodValidator(BaseValidator):
    """Trains an MLP to predict each output cell given input + position.

    Uses pure PyTorch without going through BaseTrainer.

    Args:
        hidden: hidden layer size (default 32 = tiny)
        n_layers: number of hidden layers (default 1)
        epochs: training epochs (default 80)
    """
    name = "cell_likelihood"

    def __init__(self, hidden: int = 32, n_layers: int = 1,
                 epochs: int = 80):
        self._model = None
        self._device = None
        self.hidden = hidden
        self.n_layers = n_layers
        self.epochs = epochs

    def fit(self, train_examples, test_input):
        import torch
        import torch.nn as nn

        self._device = torch.device("cpu")
        features = []
        labels = []
        for ex in train_examples:
            inp_flat = _pad_grid_flat(ex["input"])
            out = np.array(ex["output"], dtype=np.int64)
            h, w = out.shape
            for r in range(h):
                for c in range(w):
                    pos = np.array([r / PAD_SIZE_CL,
                                    c / PAD_SIZE_CL], dtype=np.float32)
                    features.append(np.concatenate([inp_flat, pos]))
                    labels.append(int(out[r, c]))
        if not features:
            return
        X = torch.FloatTensor(np.stack(features)).to(self._device)
        y = torch.LongTensor(labels).to(self._device)

        input_dim = X.shape[1]
        # Build configurable MLP stack
        layers = [nn.Linear(input_dim, self.hidden), nn.ReLU()]
        for _ in range(self.n_layers - 1):
            layers += [nn.Linear(self.hidden, self.hidden), nn.ReLU()]
        layers += [nn.Linear(self.hidden, 10)]
        self._model = nn.Sequential(*layers).to(self._device)

        optimizer = torch.optim.Adam(self._model.parameters(), lr=5e-3)
        criterion = nn.CrossEntropyLoss()
        for _ in range(self.epochs):
            optimizer.zero_grad()
            logits = self._model(X)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

    def score(self, predicted, train_examples, test_input):
        import torch
        import torch.nn.functional as F

        if self._model is None:
            self.fit(train_examples, test_input)
        if self._model is None or not predicted or not predicted[0]:
            return 0.0

        inp_flat = _pad_grid_flat(test_input)
        pred_arr = np.array(predicted, dtype=np.int64)
        h, w = pred_arr.shape
        if h == 0 or w == 0:
            return 0.0

        features = []
        targets = []
        for r in range(h):
            for c in range(w):
                pos = np.array([r / PAD_SIZE_CL,
                                c / PAD_SIZE_CL], dtype=np.float32)
                features.append(np.concatenate([inp_flat, pos]))
                targets.append(int(pred_arr[r, c]))

        X = torch.FloatTensor(np.stack(features)).to(self._device)
        y = torch.LongTensor(targets).to(self._device)

        self._model.eval()
        with torch.no_grad():
            logits = self._model(X)
            # Top-1 accuracy: fraction of cells where the model's argmax
            # matches the candidate's cell value. More robust than log-prob
            # (which collapses on novel colors) and naturally in [0, 1].
            preds = logits.argmax(dim=-1)
            correct = (preds == y).float().mean().item()
        return float(correct)


# ---------------------------------------------------------------------------
# 4. Ensemble of binary detectors
# ---------------------------------------------------------------------------

class EnsembleDetectorValidator(BaseValidator):
    """Trains N binary pattern detectors with different seeds.

    Mean of their predictions is the score; variance measures uncertainty.
    Reuses build_augmented_dataset (with safe color-semantic gating).

    Args:
        n_models: ensemble size (default 5)
        d_model: transformer hidden dim (default 32 = tiny)
        nhead: attention heads
        num_layers: transformer layers
        epochs: training epochs per model
    """
    name = "ensemble"

    def __init__(self, n_models: int = 5, pad_size: int = 30,
                 d_model: int = 32, nhead: int = 2, num_layers: int = 1,
                 epochs: int = 60):
        self.n_models = n_models
        self.pad_size = pad_size
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.epochs = epochs
        self._trainers = []

    def _pad(self, grid):
        arr = np.array(grid, dtype=np.float32)
        padded = np.zeros((self.pad_size, self.pad_size), dtype=np.float32)
        h, w = min(arr.shape[0], self.pad_size), min(arr.shape[1], self.pad_size)
        padded[:h, :w] = arr[:h, :w]
        return padded.flatten()

    def fit(self, train_examples, test_input):
        import torch
        from src.transformers.base import TransformerSpec, BaseTrainer

        self._trainers = []
        positives, negatives = build_augmented_dataset(
            train_examples, n_pos_per=6, n_neg_per=8, seed=42)

        features = []
        labels = []
        for inp, out in positives:
            features.append(np.concatenate([self._pad(inp), self._pad(out)]))
            labels.append(1.0)
        for inp, out in negatives:
            features.append(np.concatenate([self._pad(inp), self._pad(out)]))
            labels.append(0.0)

        X = np.array(features, dtype=np.float32)
        y = np.array(labels, dtype=np.float32)

        for i in range(self.n_models):
            np.random.seed(i * 17 + 3)
            # Shuffle per model for mini-batch diversity
            perm = np.random.permutation(len(X))
            X_i = X[perm]
            y_i = y[perm]

            spec = TransformerSpec(
                name=f"ensemble_{i}",
                purpose="pattern detection",
                domain="arc",
                input_dim=X_i.shape[1],
                d_model=self.d_model, nhead=self.nhead,
                num_layers=self.num_layers,
                training_config={"epochs": self.epochs, "batch_size": 8,
                                 "learning_rate": 0.001},
            )
            trainer = BaseTrainer(spec)
            trainer.train(torch.FloatTensor(X_i),
                          torch.FloatTensor(y_i))
            self._trainers.append(trainer)

    def score(self, predicted, train_examples, test_input):
        import torch

        if not self._trainers:
            self.fit(train_examples, test_input)
        if not predicted or not predicted[0]:
            return 0.0

        combined = np.concatenate(
            [self._pad(test_input), self._pad(predicted)])
        tensor = torch.FloatTensor(combined).unsqueeze(0)

        preds = []
        for trainer in self._trainers:
            out = trainer.predict(tensor)
            if out:
                preds.append(float(out[0][0]))
        if not preds:
            return 0.0
        return float(np.mean(preds))

    def uncertainty(self, predicted, train_examples, test_input) -> float:
        """Variance across ensemble members (higher = more uncertain)."""
        import torch
        if not self._trainers:
            self.fit(train_examples, test_input)
        if not predicted:
            return 1.0
        combined = np.concatenate(
            [self._pad(test_input), self._pad(predicted)])
        tensor = torch.FloatTensor(combined).unsqueeze(0)
        preds = []
        for trainer in self._trainers:
            out = trainer.predict(tensor)
            if out:
                preds.append(float(out[0][0]))
        return float(np.std(preds)) if preds else 1.0


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

VALIDATOR_CLASSES = {
    "structural": StructuralValidator,
    "self_consistency": SelfConsistencyValidator,
    "cell_likelihood": CellLikelihoodValidator,
    "ensemble": EnsembleDetectorValidator,
}


def get_validator(name: str) -> BaseValidator:
    if name not in VALIDATOR_CLASSES:
        raise ValueError(f"Unknown validator: {name}")
    return VALIDATOR_CLASSES[name]()
