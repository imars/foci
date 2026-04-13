# src/transformers/base.py
"""Generalized transformer base classes for the Foci learning system.

Extracts from the proven recursion_detector.py into reusable, parameterized
components. All torch imports are lazy to keep the system lightweight.
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, List, Tuple

# Lazy torch imports — resolved on first use
torch = None
nn = None
optim = None


def _ensure_torch():
    """Lazily import PyTorch. Raises ImportError if not installed."""
    global torch, nn, optim
    if torch is None:
        import torch as _torch
        import torch.nn as _nn
        import torch.optim as _optim
        torch = _torch
        nn = _nn
        optim = _optim


# ---------------------------------------------------------------------------
# TransformerSpec — the contract between designer and builder
# ---------------------------------------------------------------------------

@dataclass
class TransformerSpec:
    """Specification for a transformer model, produced by the LLM designer
    and consumed by the coder/trainer pipeline."""
    name: str
    purpose: str
    domain: str
    input_dim: int
    d_model: int = 128
    nhead: int = 4
    num_layers: int = 2
    num_classes: int = 1
    task_type: str = "binary_classification"  # or "multi_class", "regression"
    framework: str = "pytorch"  # or "keras", "tensorflow"
    data_source: Optional[dict] = None
    training_config: Optional[dict] = None
    capabilities: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)

    def validate(self) -> List[str]:
        """Validate spec fields. Returns list of error strings (empty = valid)."""
        errors = []
        if not self.name or not self.name.strip():
            errors.append("name is required")
        if self.input_dim < 1:
            errors.append("input_dim must be positive")
        if self.d_model < 8:
            errors.append("d_model must be >= 8")
        if self.nhead < 1:
            errors.append("nhead must be >= 1")
        if self.d_model % self.nhead != 0:
            errors.append(f"d_model ({self.d_model}) must be divisible by nhead ({self.nhead})")
        if self.num_layers < 1:
            errors.append("num_layers must be >= 1")
        if self.num_classes < 1:
            errors.append("num_classes must be >= 1")
        if self.task_type not in ("binary_classification", "multi_class", "regression"):
            errors.append(f"unknown task_type: {self.task_type}")
        if self.framework not in ("pytorch", "keras", "tensorflow"):
            errors.append(f"unknown framework: {self.framework}")
        if self.d_model > 512:
            errors.append("d_model capped at 512 for small models")
        if self.num_layers > 4:
            errors.append("num_layers capped at 4 for small models")
        return errors

    def to_dict(self) -> dict:
        """Serialize to dict for YAML/JSON storage."""
        return {
            "name": self.name,
            "purpose": self.purpose,
            "domain": self.domain,
            "input_dim": self.input_dim,
            "d_model": self.d_model,
            "nhead": self.nhead,
            "num_layers": self.num_layers,
            "num_classes": self.num_classes,
            "task_type": self.task_type,
            "framework": self.framework,
            "data_source": self.data_source,
            "training_config": self.training_config,
            "capabilities": self.capabilities,
            "tags": self.tags,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "TransformerSpec":
        """Deserialize from dict."""
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


# ---------------------------------------------------------------------------
# BaseDetector — parameterized nn.Module
# ---------------------------------------------------------------------------

class BaseDetector:
    """Parameterized transformer detector model.

    Wraps the proven architecture from RecursionDetector:
    input projection → TransformerEncoder → mean pool → classifier.

    Supports binary classification (sigmoid), multi-class (softmax),
    and regression (identity) output heads.
    """

    @staticmethod
    def create(spec: TransformerSpec):
        """Factory: create a PyTorch nn.Module from a TransformerSpec."""
        _ensure_torch()
        return _BaseDetectorModule(
            input_dim=spec.input_dim,
            d_model=spec.d_model,
            nhead=spec.nhead,
            num_layers=spec.num_layers,
            num_classes=spec.num_classes,
            task_type=spec.task_type,
        )


class _BaseDetectorModule:
    """Actual nn.Module — only exists after _ensure_torch()."""
    pass  # Replaced at import time


def _build_module_class():
    """Build the nn.Module subclass after torch is available."""
    _ensure_torch()

    class _Detector(nn.Module):
        def __init__(self, input_dim, d_model=128, nhead=4, num_layers=2,
                     num_classes=1, task_type="binary_classification"):
            super().__init__()
            self.task_type = task_type
            self.input_projection = nn.Linear(input_dim, d_model)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=nhead, batch_first=True)
            self.transformer_encoder = nn.TransformerEncoder(
                encoder_layer, num_layers=num_layers)
            self.classifier = nn.Linear(d_model, num_classes)

            if task_type == "binary_classification":
                self.output_activation = nn.Sigmoid()
            elif task_type == "multi_class":
                self.output_activation = nn.Softmax(dim=-1)
            else:  # regression
                self.output_activation = nn.Identity()

        def forward(self, x):
            x = self.input_projection(x)
            if x.dim() == 2:
                x = x.unsqueeze(1)
            x = self.transformer_encoder(x)
            x = x.mean(dim=1)
            x = self.classifier(x)
            x = self.output_activation(x)
            return x

    return _Detector


# ---------------------------------------------------------------------------
# BaseTrainer — generalized train/predict/save/load
# ---------------------------------------------------------------------------

@dataclass
class TrainingResult:
    """Outcome of a training run."""
    train_loss: float
    val_accuracy: Optional[float] = None
    val_loss: Optional[float] = None
    epochs_run: int = 0
    best_epoch: int = 0
    model_path: Optional[str] = None


class BaseTrainer:
    """Generalized trainer with validation, early stopping, and configurable loss.

    Usage:
        spec = TransformerSpec(name="my_detector", ...)
        trainer = BaseTrainer(spec)
        result = trainer.train(data, labels)
        predictions = trainer.predict(data)
        trainer.save("models/my_detector.pth")
    """

    def __init__(self, spec: TransformerSpec):
        _ensure_torch()
        self.spec = spec
        _Detector = _build_module_class()
        self.model = _Detector(
            input_dim=spec.input_dim,
            d_model=spec.d_model,
            nhead=spec.nhead,
            num_layers=spec.num_layers,
            num_classes=spec.num_classes,
            task_type=spec.task_type,
        )
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)

        # Loss function based on task type
        if spec.task_type == "binary_classification":
            self.criterion = nn.BCELoss()
        elif spec.task_type == "multi_class":
            self.criterion = nn.CrossEntropyLoss()
        else:  # regression
            self.criterion = nn.MSELoss()

        # Training config with defaults
        tc = spec.training_config or {}
        self.lr = tc.get("learning_rate", 0.001)
        self.epochs = tc.get("epochs", 100)
        self.batch_size = tc.get("batch_size", 2)
        self.validation_split = tc.get("validation_split", 0.0)
        self.patience = tc.get("early_stopping_patience", 0)  # 0 = disabled

        self.optimizer = optim.Adam(self.model.parameters(), lr=self.lr)

    def train(self, data, labels) -> TrainingResult:
        """Train the model. data and labels are torch tensors."""
        _ensure_torch()

        # Validation split
        n = len(data)
        val_data, val_labels = None, None
        if self.validation_split > 0 and n >= 4:
            split = max(1, int(n * self.validation_split))
            indices = torch.randperm(n)
            val_indices = indices[:split]
            train_indices = indices[split:]
            val_data = data[val_indices]
            val_labels = labels[val_indices]
            data = data[train_indices]
            labels = labels[train_indices]

        dataset = torch.utils.data.TensorDataset(data, labels)
        dataloader = torch.utils.data.DataLoader(
            dataset, batch_size=self.batch_size, shuffle=True)

        best_loss = float('inf')
        best_epoch = 0
        best_state = None
        patience_counter = 0

        self.model.train()
        for epoch in range(self.epochs):
            total_loss = 0
            for batch_data, batch_labels in dataloader:
                batch_data = batch_data.to(self.device)
                batch_labels = batch_labels.to(self.device)
                if self.spec.task_type == "binary_classification":
                    batch_labels = batch_labels.unsqueeze(1)

                self.optimizer.zero_grad()
                outputs = self.model(batch_data)
                loss = self.criterion(outputs, batch_labels)
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item()

            avg_loss = total_loss / len(dataloader)

            if (epoch + 1) % 20 == 0:
                print(f'  Epoch [{epoch+1}/{self.epochs}], Loss: {avg_loss:.4f}')

            # Early stopping on training loss (or val loss if available)
            check_loss = avg_loss
            if val_data is not None:
                check_loss = self._compute_loss(val_data, val_labels)

            if check_loss < best_loss:
                best_loss = check_loss
                best_epoch = epoch
                best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                patience_counter = 0
            elif self.patience > 0:
                patience_counter += 1
                if patience_counter >= self.patience:
                    print(f'  Early stopping at epoch {epoch+1} (patience={self.patience})')
                    break

        # Restore best state
        if best_state is not None:
            self.model.load_state_dict(best_state)
            self.model.to(self.device)

        # Compute final metrics
        result = TrainingResult(
            train_loss=best_loss,
            epochs_run=epoch + 1,
            best_epoch=best_epoch,
        )

        if val_data is not None:
            result.val_loss = self._compute_loss(val_data, val_labels)
            result.val_accuracy = self._compute_accuracy(val_data, val_labels)

        return result

    def predict(self, data) -> list:
        """Run inference. Returns list of prediction values."""
        _ensure_torch()
        self.model.eval()
        with torch.no_grad():
            data = data.to(self.device)
            outputs = self.model(data)
            return outputs.cpu().tolist()

    def save(self, path: str):
        """Save model state dict."""
        _ensure_torch()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path)

    def load(self, path: str):
        """Load model state dict."""
        _ensure_torch()
        self.model.load_state_dict(torch.load(path, weights_only=True))
        self.model.to(self.device)

    def _compute_loss(self, data, labels) -> float:
        self.model.eval()
        with torch.no_grad():
            data = data.to(self.device)
            labels = labels.to(self.device)
            if self.spec.task_type == "binary_classification":
                labels = labels.unsqueeze(1)
            outputs = self.model(data)
            return self.criterion(outputs, labels).item()

    def _compute_accuracy(self, data, labels) -> float:
        predictions = self.predict(data)
        correct = 0
        for pred, label in zip(predictions, labels.tolist()):
            if self.spec.task_type == "binary_classification":
                predicted = 1 if pred[0] > 0.5 else 0
                correct += (predicted == int(label))
            elif self.spec.task_type == "multi_class":
                import numpy as np
                predicted = int(np.argmax(pred))
                correct += (predicted == int(label))
            else:  # regression — not meaningful, return 0
                return 0.0
        return correct / len(predictions) if predictions else 0.0
