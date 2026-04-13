# src/transformers/backends/pytorch_backend.py
"""PyTorch backend — wraps BaseDetector + BaseTrainer.

This is the default and most proven backend, derived from the
recursion_detector.py POC.
"""
from src.transformers.base import BaseTrainer, TransformerSpec, TrainingResult

FRAMEWORK = "pytorch"
MODEL_EXTENSION = ".pth"


def create_trainer(spec: TransformerSpec) -> BaseTrainer:
    """Create a BaseTrainer from spec."""
    return BaseTrainer(spec)


def train(spec: TransformerSpec, data, labels) -> TrainingResult:
    """Train a model from spec + data. Returns TrainingResult."""
    trainer = create_trainer(spec)
    return trainer.train(data, labels)


def predict(spec: TransformerSpec, model_path: str, data) -> list:
    """Load a trained model and run inference."""
    trainer = create_trainer(spec)
    trainer.load(model_path)
    return trainer.predict(data)


def save(trainer: BaseTrainer, path: str):
    """Save trainer's model to path."""
    trainer.save(path)


def load(spec: TransformerSpec, path: str) -> BaseTrainer:
    """Load a trained model into a new trainer."""
    trainer = create_trainer(spec)
    trainer.load(path)
    return trainer
