"""The CNN: EfficientNetB3 (pretrained on ImageNet) with a new 4-class classification head.

Grayscale MRI input (IMG_SIZE x IMG_SIZE x 1, values 0-1)
    -> light augmentation (flip, rotation, zoom, contrast; active only during training)
    -> repeat to 3 channels and rescale to 0-255, the input EfficientNet expects
    -> EfficientNetB3 convolutional backbone
    -> global average pooling -> dropout 0.4 -> dense softmax over the 4 classes

This file also builds the tf.data pipelines that feed NumPy arrays to the model in batches.
"""
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

import config as C


def build_model(size=C.IMG_SIZE):
    """Return (model, backbone). The backbone starts frozen; train.py unfreezes it for fine-tuning."""
    inputs = keras.Input((size, size, 1))
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomRotation(0.05)(x)
    x = layers.RandomZoom(0.1)(x)
    x = layers.RandomContrast(0.1)(x)
    x = layers.Concatenate()([x, x, x])
    x = layers.Rescaling(255.0)(x)
    backbone = getattr(keras.applications, C.BACKBONE)(
        include_top=False, weights=None if C.WEIGHTS == "none" else C.WEIGHTS, input_shape=(size, size, 3))
    backbone.trainable = False
    x = backbone(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(C.NUM_CLASSES, activation="softmax", dtype="float32")(x)
    return keras.Model(inputs, outputs, name=f"{C.BACKBONE.lower()}_mri"), backbone


def make_dataset(X, y=None, batch=C.BATCH_SIZE, shuffle=False, one_hot=True):
    """Batches from in-memory uint8 arrays without copying them into the TensorFlow graph."""
    n = len(X)
    ds = tf.data.Dataset.range(n)
    if shuffle:
        ds = ds.shuffle(n, seed=C.SEED, reshuffle_each_iteration=True)
    ds = ds.batch(batch)

    def gather(idx):
        idx = np.sort(idx)
        xb = X[idx].astype(np.float32)[..., None] / 255.0
        yb = y[idx] if y is not None else np.zeros(len(idx), np.int64)
        return xb, yb.astype(np.int64)

    def load(idx):
        xb, yb = tf.numpy_function(gather, [idx], [tf.float32, tf.int64])
        xb.set_shape([None, X.shape[1], X.shape[2], 1])
        yb.set_shape([None])
        return (xb, tf.one_hot(yb, C.NUM_CLASSES)) if one_hot else (xb, yb)

    return ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)


def predict_probs(model, X, batch=64):
    """Class probabilities for every image in X, in order."""
    return model.predict(make_dataset(X, batch=batch, one_hot=False).map(lambda x, _: x), verbose=0)


def main():
    model, backbone = build_model()
    model.summary(line_length=100)
    print(f"\nBackbone {C.BACKBONE}: {backbone.count_params():,} parameters | "
          f"whole model: {model.count_params():,} parameters")


if __name__ == "__main__":
    main()
