# src/transformers/backends/keras_backend.py
"""Keras/TensorFlow backend for transformer models.

Uses tf.keras API: Dense projection → MultiHeadAttention →
GlobalAveragePooling1D → Dense classifier. Lazy imports.
"""
from pathlib import Path
from typing import Optional

from src.transformers.base import TransformerSpec, TrainingResult

FRAMEWORK = "keras"
MODEL_EXTENSION = ".keras"

# Lazy imports
tf = None
keras = None


def _ensure_keras():
    global tf, keras
    if tf is None:
        import tensorflow as _tf
        tf = _tf
        keras = tf.keras


def _build_model(spec: TransformerSpec):
    """Build a Keras transformer model from spec."""
    _ensure_keras()

    inputs = keras.Input(shape=(spec.input_dim,))
    # Project to d_model and reshape for attention
    x = keras.layers.Dense(spec.d_model)(inputs)
    x = keras.layers.Reshape((1, spec.d_model))(x)

    # Transformer encoder layers
    for _ in range(spec.num_layers):
        attn_output = keras.layers.MultiHeadAttention(
            num_heads=spec.nhead,
            key_dim=spec.d_model // spec.nhead,
        )(x, x)
        x = keras.layers.Add()([x, attn_output])
        x = keras.layers.LayerNormalization()(x)
        ff = keras.layers.Dense(spec.d_model * 4, activation='relu')(x)
        ff = keras.layers.Dense(spec.d_model)(ff)
        x = keras.layers.Add()([x, ff])
        x = keras.layers.LayerNormalization()(x)

    # Pool and classify
    x = keras.layers.GlobalAveragePooling1D()(x)

    if spec.task_type == "binary_classification":
        outputs = keras.layers.Dense(spec.num_classes, activation='sigmoid')(x)
        loss = 'binary_crossentropy'
        metrics = ['accuracy']
    elif spec.task_type == "multi_class":
        outputs = keras.layers.Dense(spec.num_classes, activation='softmax')(x)
        loss = 'sparse_categorical_crossentropy'
        metrics = ['accuracy']
    else:  # regression
        outputs = keras.layers.Dense(spec.num_classes)(x)
        loss = 'mse'
        metrics = ['mae']

    model = keras.Model(inputs=inputs, outputs=outputs)

    tc = spec.training_config or {}
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=tc.get("learning_rate", 0.001)),
        loss=loss,
        metrics=metrics,
    )
    return model


class KerasTrainer:
    """Keras equivalent of BaseTrainer."""

    def __init__(self, spec: TransformerSpec):
        _ensure_keras()
        self.spec = spec
        self.model = _build_model(spec)

    def train(self, data, labels) -> TrainingResult:
        """Train the model. data/labels are numpy arrays or tensors."""
        _ensure_keras()
        import numpy as np

        tc = self.spec.training_config or {}
        epochs = tc.get("epochs", 100)
        batch_size = tc.get("batch_size", 2)
        validation_split = tc.get("validation_split", 0.0)

        # Convert torch tensors to numpy if needed
        if hasattr(data, 'numpy'):
            data = data.numpy()
        if hasattr(labels, 'numpy'):
            labels = labels.numpy()

        callbacks = []
        patience = tc.get("early_stopping_patience", 0)
        if patience > 0:
            callbacks.append(keras.callbacks.EarlyStopping(
                patience=patience, restore_best_weights=True))

        history = self.model.fit(
            data, labels,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split if validation_split > 0 else 0.0,
            verbose=0,
            callbacks=callbacks,
        )

        result = TrainingResult(
            train_loss=history.history['loss'][-1],
            epochs_run=len(history.history['loss']),
            best_epoch=int(np.argmin(history.history['loss'])),
        )

        if 'val_loss' in history.history:
            result.val_loss = history.history['val_loss'][-1]
        if 'val_accuracy' in history.history:
            result.val_accuracy = history.history['val_accuracy'][-1]

        return result

    def predict(self, data) -> list:
        _ensure_keras()
        if hasattr(data, 'numpy'):
            data = data.numpy()
        return self.model.predict(data, verbose=0).tolist()

    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.model.save(path)

    def load(self, path: str):
        _ensure_keras()
        self.model = keras.models.load_model(path)


def create_trainer(spec: TransformerSpec) -> KerasTrainer:
    return KerasTrainer(spec)


def train(spec: TransformerSpec, data, labels) -> TrainingResult:
    trainer = create_trainer(spec)
    return trainer.train(data, labels)


def predict(spec: TransformerSpec, model_path: str, data) -> list:
    trainer = create_trainer(spec)
    trainer.load(model_path)
    return trainer.predict(data)


def load(spec: TransformerSpec, path: str) -> KerasTrainer:
    trainer = create_trainer(spec)
    trainer.load(path)
    return trainer
