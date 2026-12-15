"""Step 4: train the CNN on the SMOTE-balanced training set, using the validation set to guide training.

Training data   = the 80% training split after SMOTE (real + synthetic images).
Validation data = the 10% validation split (real scans only). Used every epoch to monitor the model, pick the
                  best epoch (early stopping) and nothing else.
Test data       = the 10% test split. NOT used here at all; evaluate.py scores it once at the end.

Two training phases:
    1. Backbone frozen, train only the new head (Adam, learning rate 1e-3, HEAD_EPOCHS epochs).
    2. Unfreeze the backbone (BatchNorm layers stay frozen) and fine-tune everything with AdamW, a cosine-decaying
       learning rate and label smoothing. Early stopping on validation accuracy restores the best epoch.

No class weights are used: SMOTE has already balanced the training classes.
"""
import json
import time

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

import config as C
from model import build_model, make_dataset
from preprocessing import load_split


def set_seeds():
    import random
    random.seed(C.SEED)
    np.random.seed(C.SEED)
    tf.random.set_seed(C.SEED)


def plot_history(hist):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(hist["accuracy"], label="training")
    ax[0].plot(hist["val_accuracy"], label="validation")
    ax[0].set_title(f"{C.BACKBONE} + SMOTE: accuracy")
    ax[1].plot(hist["loss"], label="training")
    ax[1].plot(hist["val_loss"], label="validation")
    ax[1].set_title(f"{C.BACKBONE} + SMOTE: loss (label-smoothed)")
    for a in ax:
        a.axvline(C.HEAD_EPOCHS - 0.5, color="grey", ls=":", lw=1)
        a.set_xlabel("epoch")
        a.legend()
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "training_curves.png", dpi=110)
    plt.close(fig)


def main():
    C.make_dirs()
    set_seeds()
    if tf.config.list_physical_devices("GPU"):
        keras.mixed_precision.set_global_policy("mixed_float16")

    X_tr = np.load(C.ARRAY_DIR / "train_smote_X.npy")
    y_tr = np.load(C.ARRAY_DIR / "train_smote_y.npy")
    X_val, y_val, _ = load_split("val")
    print(f"Training on {len(y_tr)} images (after SMOTE), validating on {len(y_val)} images")

    train_ds = make_dataset(X_tr, y_tr, shuffle=True)
    val_ds = make_dataset(X_val, y_val, batch=64)
    model, backbone = build_model()
    loss = keras.losses.CategoricalCrossentropy(label_smoothing=C.LABEL_SMOOTHING)
    t0 = time.time()

    # Phase 1: train the new head only
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss=loss, metrics=["accuracy"])
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=C.HEAD_EPOCHS, verbose=2)

    # Phase 2: fine-tune the whole network
    backbone.trainable = True
    for layer in backbone.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
    steps = max(1, C.FT_EPOCHS * int(np.ceil(len(y_tr) / C.BATCH_SIZE)))
    schedule = keras.optimizers.schedules.CosineDecay(C.FT_LR, decay_steps=steps, alpha=0.02)
    model.compile(optimizer=keras.optimizers.AdamW(schedule, weight_decay=1e-5), loss=loss, metrics=["accuracy"])
    h2 = model.fit(train_ds, validation_data=val_ds, epochs=C.FT_EPOCHS, verbose=2, callbacks=[
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=C.PATIENCE, restore_best_weights=True,
                                      verbose=1),
        keras.callbacks.ModelCheckpoint(str(C.MODEL_PATH), monitor="val_accuracy", save_best_only=True)])
    minutes = (time.time() - t0) / 60      # the checkpoint file holds the epoch with the best validation accuracy

    hist = {k: h1.history[k] + h2.history.get(k, []) for k in h1.history}
    pd.DataFrame(hist).rename_axis("epoch").to_csv(C.METRIC_DIR / "training_history.csv")
    plot_history(hist)
    best = int(np.argmax(hist["val_accuracy"]))
    info = {"backbone": C.BACKBONE, "img_size": C.IMG_SIZE, "train_images_after_smote": int(len(y_tr)),
            "epochs_run": len(hist["accuracy"]), "best_epoch": best + 1,
            "best_val_accuracy": float(hist["val_accuracy"][best]), "training_minutes": round(minutes, 1)}
    (C.METRIC_DIR / "training_info.json").write_text(json.dumps(info, indent=2))
    print(f"\nTrained in {minutes:.1f} min | best epoch {best + 1} | "
          f"best validation accuracy {hist['val_accuracy'][best]:.4f} | saved {C.MODEL_PATH}")


if __name__ == "__main__":
    main()
