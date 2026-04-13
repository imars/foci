# src/transformers/model_handle.py
"""ModelHandle — lazy-loading wrapper for trained transformer models.

Agents receive a ModelHandle from the learner broker. They call .predict()
without worrying about loading, caching, or framework details.
"""
from pathlib import Path
from typing import Optional, List

from src.transformers.base import TransformerSpec


class ModelHandle:
    """Lazy-loading model wrapper. Loads the model on first predict() call."""

    def __init__(self, registry_entry: dict):
        self._entry = registry_entry
        self._trainer = None  # loaded on first predict()

    @property
    def name(self) -> str:
        return self._entry["name"]

    @property
    def domain(self) -> str:
        return self._entry.get("domain", "unknown")

    @property
    def framework(self) -> str:
        return self._entry.get("framework", "pytorch")

    @property
    def status(self) -> str:
        return self._entry.get("status", "unknown")

    @property
    def capabilities(self) -> List[str]:
        return self._entry.get("capabilities", [])

    def model_info(self) -> dict:
        """Return registry metadata without loading the model."""
        return dict(self._entry)

    def predict(self, data) -> list:
        """Run inference. Loads model lazily on first call.

        Args:
            data: Input tensor (PyTorch/numpy) — shape depends on model's input_dim.

        Returns:
            List of prediction values.
        """
        if self._trainer is None:
            self._load()
        return self._trainer.predict(data)

    def _load(self):
        """Load the model using the appropriate backend."""
        model_path = self._entry["model_file"]
        if not Path(model_path).exists():
            # Try relative to project root
            from src.transformers.registry import PROJECT_ROOT
            model_path = str(PROJECT_ROOT / model_path)

        spec = TransformerSpec(
            name=self._entry["name"],
            purpose=self._entry.get("purpose", ""),
            domain=self._entry.get("domain", "unknown"),
            input_dim=self._entry["input_dim"],
            d_model=self._entry.get("d_model", 128),
            nhead=self._entry.get("nhead", 4),
            num_layers=self._entry.get("num_layers", 2),
            num_classes=self._entry.get("num_classes", 1),
            task_type=self._entry.get("task_type", "binary_classification"),
            framework=self._entry.get("framework", "pytorch"),
        )

        from src.transformers.backends import get_backend
        backend = get_backend(spec.framework)
        self._trainer = backend.load(spec, model_path)
        print(f"✅ [ModelHandle] Loaded '{self.name}' ({self.framework})")

    def is_loaded(self) -> bool:
        return self._trainer is not None
