# src/transformers/backends/tensorflow_backend.py
"""Raw TensorFlow backend for transformer models.

For cases needing TF-specific features: TFLite export, SavedModel format,
TF Serving deployment. Uses tf.Module directly instead of Keras.
Lazy imports throughout.
"""
from pathlib import Path

from src.transformers.base import TransformerSpec, TrainingResult

FRAMEWORK = "tensorflow"
MODEL_EXTENSION = ""  # SavedModel is a directory

tf = None


def _ensure_tf():
    global tf
    if tf is None:
        import tensorflow as _tf
        tf = _tf


class TFTransformerDetector:
    """TensorFlow transformer detector using raw tf.Module.

    Architecture mirrors BaseDetector: projection → self-attention → pool → classify.
    Saves as SavedModel directory for TF Serving / TFLite compatibility.
    """

    def __init__(self, spec: TransformerSpec):
        _ensure_tf()
        self.spec = spec
        self.model = self._build(spec)

    def _build(self, spec: TransformerSpec):
        """Build a tf.keras functional model (for SavedModel export)."""
        inputs = tf.keras.Input(shape=(spec.input_dim,))
        x = tf.keras.layers.Dense(spec.d_model)(inputs)
        x = tf.keras.layers.Reshape((1, spec.d_model))(x)

        for _ in range(spec.num_layers):
            attn = tf.keras.layers.MultiHeadAttention(
                num_heads=spec.nhead,
                key_dim=spec.d_model // spec.nhead,
            )(x, x)
            x = tf.keras.layers.Add()([x, attn])
            x = tf.keras.layers.LayerNormalization()(x)
            ff = tf.keras.layers.Dense(spec.d_model * 4, activation='relu')(x)
            ff = tf.keras.layers.Dense(spec.d_model)(ff)
            x = tf.keras.layers.Add()([x, ff])
            x = tf.keras.layers.LayerNormalization()(x)

        x = tf.keras.layers.GlobalAveragePooling1D()(x)

        if spec.task_type == "binary_classification":
            outputs = tf.keras.layers.Dense(spec.num_classes, activation='sigmoid')(x)
            loss = 'binary_crossentropy'
        elif spec.task_type == "multi_class":
            outputs = tf.keras.layers.Dense(spec.num_classes, activation='softmax')(x)
            loss = 'sparse_categorical_crossentropy'
        else:
            outputs = tf.keras.layers.Dense(spec.num_classes)(x)
            loss = 'mse'

        model = tf.keras.Model(inputs=inputs, outputs=outputs)
        tc = spec.training_config or {}
        model.compile(
            optimizer=tf.keras.optimizers.Adam(
                learning_rate=tc.get("learning_rate", 0.001)),
            loss=loss,
            metrics=['accuracy'] if 'classification' in spec.task_type else ['mae'],
        )
        return model

    def train(self, data, labels) -> TrainingResult:
        _ensure_tf()
        import numpy as np

        if hasattr(data, 'numpy'):
            data = data.numpy()
        if hasattr(labels, 'numpy'):
            labels = labels.numpy()

        tc = self.spec.training_config or {}
        epochs = tc.get("epochs", 100)
        batch_size = tc.get("batch_size", 2)
        validation_split = tc.get("validation_split", 0.0)

        callbacks = []
        patience = tc.get("early_stopping_patience", 0)
        if patience > 0:
            callbacks.append(tf.keras.callbacks.EarlyStopping(
                patience=patience, restore_best_weights=True))

        history = self.model.fit(
            data, labels,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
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
        _ensure_tf()
        if hasattr(data, 'numpy'):
            data = data.numpy()
        return self.model.predict(data, verbose=0).tolist()

    def save(self, path: str):
        """Save as SavedModel directory."""
        self.model.save(path)
        print(f"  Saved TF SavedModel to {path}")

    def load(self, path: str):
        _ensure_tf()
        self.model = tf.keras.models.load_model(path)

    def export_tflite(self, path: str):
        """Export to TFLite format for edge deployment."""
        _ensure_tf()
        converter = tf.lite.TFLiteConverter.from_keras_model(self.model)
        tflite_model = converter.convert()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            f.write(tflite_model)
        print(f"  Exported TFLite model to {path}")


def create_trainer(spec: TransformerSpec) -> TFTransformerDetector:
    return TFTransformerDetector(spec)


def train(spec: TransformerSpec, data, labels) -> TrainingResult:
    trainer = create_trainer(spec)
    return trainer.train(data, labels)


def predict(spec: TransformerSpec, model_path: str, data) -> list:
    trainer = create_trainer(spec)
    trainer.load(model_path)
    return trainer.predict(data)


def load(spec: TransformerSpec, path: str) -> TFTransformerDetector:
    trainer = create_trainer(spec)
    trainer.load(path)
    return trainer
