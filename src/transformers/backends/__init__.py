# src/transformers/backends/__init__.py
"""Multi-framework backend factory for transformer models."""


def get_backend(framework: str = "pytorch"):
    """Get the appropriate backend module for the given framework.

    Args:
        framework: "pytorch" (default), "keras", or "tensorflow"

    Returns:
        Backend module with create_model, train, predict, save, load functions.
    """
    if framework == "pytorch":
        from . import pytorch_backend
        return pytorch_backend
    elif framework == "keras":
        from . import keras_backend
        return keras_backend
    elif framework == "tensorflow":
        from . import tensorflow_backend
        return tensorflow_backend
    else:
        raise ValueError(f"Unknown framework: {framework}. "
                         f"Supported: pytorch, keras, tensorflow")
