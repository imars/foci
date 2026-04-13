# src/transformers/registry.py
"""Model registry — tracks all trained transformer models with lifecycle management.

Backed by config/models/registry.yaml. Mirrors the draft/validate/promote
workflow from src/runtime/knowledge.py.
"""
import threading
import time
from pathlib import Path
from typing import Optional, List, Dict, Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
REGISTRY_DIR = PROJECT_ROOT / "config" / "models"
REGISTRY_PATH = REGISTRY_DIR / "registry.yaml"
MODELS_DIR = PROJECT_ROOT / "models"
DRAFTS_DIR = MODELS_DIR / "_drafts"

_lock = threading.Lock()


def _ensure_dirs():
    REGISTRY_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    DRAFTS_DIR.mkdir(parents=True, exist_ok=True)


class ModelRegistry:
    """Thread-safe model registry backed by YAML."""

    def __init__(self):
        _ensure_dirs()

    def _load(self) -> Dict[str, Any]:
        """Load registry from disk."""
        if not REGISTRY_PATH.exists():
            return {"models": []}
        with open(REGISTRY_PATH, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        if "models" not in data:
            data["models"] = []
        return data

    def _save(self, data: Dict[str, Any]):
        """Save registry to disk."""
        with open(REGISTRY_PATH, "w", encoding="utf-8") as f:
            yaml.dump(data, f, default_flow_style=False, sort_keys=False)

    def register(self, spec_dict: dict, model_path: str,
                 metrics: Optional[dict] = None) -> dict:
        """Register a new model as draft. Returns the registry entry."""
        with _lock:
            data = self._load()

            # Check for duplicate name
            for m in data["models"]:
                if m["name"] == spec_dict["name"]:
                    # Update existing entry
                    m.update(self._build_entry(spec_dict, model_path, metrics))
                    self._save(data)
                    return m

            entry = self._build_entry(spec_dict, model_path, metrics)
            data["models"].append(entry)
            self._save(data)
            return entry

    def _build_entry(self, spec_dict: dict, model_path: str,
                     metrics: Optional[dict] = None) -> dict:
        """Build a registry entry from spec + metrics."""
        entry = {
            "name": spec_dict["name"],
            "domain": spec_dict.get("domain", "unknown"),
            "purpose": spec_dict.get("purpose", ""),
            "capabilities": spec_dict.get("capabilities", []),
            "framework": spec_dict.get("framework", "pytorch"),
            "model_file": model_path,
            "input_dim": spec_dict.get("input_dim"),
            "d_model": spec_dict.get("d_model", 128),
            "nhead": spec_dict.get("nhead", 4),
            "num_layers": spec_dict.get("num_layers", 2),
            "num_classes": spec_dict.get("num_classes", 1),
            "task_type": spec_dict.get("task_type", "binary_classification"),
            "status": "draft",
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "tags": spec_dict.get("tags", []),
        }
        if metrics:
            entry["training_metrics"] = metrics
        return entry

    def list_models(self, domain: Optional[str] = None,
                    capability: Optional[str] = None,
                    status: Optional[str] = None) -> List[dict]:
        """Query models by domain, capability, or status."""
        data = self._load()
        results = data["models"]

        if domain:
            results = [m for m in results if m.get("domain") == domain]
        if capability:
            results = [m for m in results
                       if capability in m.get("capabilities", [])]
        if status:
            results = [m for m in results if m.get("status") == status]

        return results

    def get(self, name: str) -> Optional[dict]:
        """Get a single model entry by name."""
        data = self._load()
        for m in data["models"]:
            if m["name"] == name:
                return m
        return None

    def validate(self, name: str, metrics: dict,
                 threshold: float = 0.7) -> bool:
        """Validate a draft model. If metrics pass threshold, mark as validated.

        Args:
            name: Model name
            metrics: Dict with "accuracy" and/or "loss" keys
            threshold: Minimum accuracy to pass (default 0.7)

        Returns:
            True if validation passed and status updated.
        """
        with _lock:
            data = self._load()
            for m in data["models"]:
                if m["name"] == name:
                    m["training_metrics"] = metrics
                    accuracy = metrics.get("accuracy", 0)
                    if accuracy >= threshold:
                        m["status"] = "validated"
                        m["validated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
                        self._save(data)
                        print(f"✅ [ModelRegistry] '{name}' validated "
                              f"(accuracy: {accuracy:.3f} >= {threshold})")
                        return True
                    else:
                        print(f"⚠️ [ModelRegistry] '{name}' failed validation "
                              f"(accuracy: {accuracy:.3f} < {threshold})")
                        self._save(data)
                        return False
            print(f"⚠️ [ModelRegistry] Model '{name}' not found")
            return False

    def promote(self, name: str) -> bool:
        """Promote a validated model to production.

        Moves .pth from models/_drafts/ to models/ if applicable.
        """
        with _lock:
            data = self._load()
            for m in data["models"]:
                if m["name"] == name:
                    if m["status"] not in ("validated", "promoted"):
                        print(f"⚠️ [ModelRegistry] Cannot promote '{name}' "
                              f"(status: {m['status']}, need 'validated')")
                        return False

                    # Move from drafts to production if in drafts
                    model_path = Path(m["model_file"])
                    if "_drafts" in str(model_path):
                        prod_path = MODELS_DIR / model_path.name
                        if model_path.exists():
                            model_path.rename(prod_path)
                            m["model_file"] = str(prod_path)

                    m["status"] = "promoted"
                    m["promoted_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
                    self._save(data)
                    print(f"✅ [ModelRegistry] '{name}' promoted to production")
                    return True

            print(f"⚠️ [ModelRegistry] Model '{name}' not found")
            return False

    def remove(self, name: str) -> bool:
        """Remove a model from the registry (does not delete the .pth file)."""
        with _lock:
            data = self._load()
            before = len(data["models"])
            data["models"] = [m for m in data["models"] if m["name"] != name]
            if len(data["models"]) < before:
                self._save(data)
                return True
            return False


# Singleton
_instance: Optional[ModelRegistry] = None


def get_model_registry() -> ModelRegistry:
    """Get the singleton ModelRegistry instance."""
    global _instance
    if _instance is None:
        _instance = ModelRegistry()
    return _instance
