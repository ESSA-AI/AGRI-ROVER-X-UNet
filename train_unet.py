import argparse
import gc
import glob
import json
import os
import shutil
import time

import albumentations as A
import cv2
import keras_tuner as kt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from tensorflow.keras import callbacks, layers, models


IMG_SIZE = 256
NUM_CLASSES = 4  # 0: Background, 1: Healthy, 2: early_blight, 3: late_blight
CLASS_NAMES = {
    0: "Background",
    1: "Healthy Leaf",
    2: "early_blight",
    3: "late_blight",
}

DEFAULT_DATA_DIR = "dataset_processed"
DEFAULT_BATCH_SIZE = 16
DEFAULT_EPOCHS = 250
DEFAULT_PATIENCE = 50
DEFAULT_LR_PATIENCE = 12
DEFAULT_K_FOLDS = 5
DEFAULT_TUNER_TRIALS = 30
DEFAULT_SEED = 42


def configure_runtime(seed=DEFAULT_SEED, mixed_precision=False):
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)

    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass
    print(f"Active GPUs detected: {len(gpus)}")

    if mixed_precision:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
        print("Mixed precision enabled: mixed_float16")


def get_train_transforms():
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.Affine(scale=(0.9, 1.1), translate_percent=(-0.05, 0.05), rotate=(-35, 35), p=0.5),
        A.CLAHE(clip_limit=2.0, p=0.3),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.4),
        A.RandomShadow(p=0.2),
    ])


def collect_split_pairs(split_dir):
    img_paths = sorted(glob.glob(os.path.join(split_dir, "images", "*.png")))
    msk_dir = os.path.join(split_dir, "masks")
    pairs = []
    for img_p in img_paths:
        msk_p = os.path.join(msk_dir, os.path.basename(img_p))
        if os.path.exists(msk_p):
            pairs.append((img_p, msk_p))
    return pairs


def compute_stratification_labels(pairs):
    """Assign each image a label from its mask for stratified K-fold splitting.

    0 = Healthy only / no disease, 1 = early_blight dominant, 2 = late_blight dominant.
    """
    labels = []
    for _, msk_p in pairs:
        msk = cv2.imread(msk_p, cv2.IMREAD_GRAYSCALE)
        if msk is None:
            raise FileNotFoundError(f"Failed to read mask: '{msk_p}'")
        early_px = int((msk == 2).sum())
        late_px = int((msk == 3).sum())
        if early_px == 0 and late_px == 0:
            labels.append(0)
        elif early_px >= late_px:
            labels.append(1)
        else:
            labels.append(2)
    return np.array(labels, dtype=np.int32)


def deterministic_shuffle_pairs(pairs, seed=DEFAULT_SEED):
    """Mix validation pairs deterministically so every batch contains all classes.

    Without mixing, alphabetically sorted filenames create single-class batches
    which makes batch-averaged disease IoU/F1 oscillate wildly epoch-to-epoch.
    """
    rng = np.random.RandomState(seed)
    order = rng.permutation(len(pairs))
    return [pairs[i] for i in order]


class LeafSegmentationSequence(tf.keras.utils.Sequence):
    def __init__(self, pairs, batch_size=DEFAULT_BATCH_SIZE, augment=False, shuffle=True, seed=DEFAULT_SEED):
        super().__init__()
        self.pairs = list(pairs)
        self.batch_size = batch_size
        self.augment = augment
        self.shuffle = shuffle
        self.rng = np.random.RandomState(seed)
        self.transforms = get_train_transforms() if augment else None
        self.indexes = np.arange(len(self.pairs))
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.pairs) / self.batch_size))

    def on_epoch_end(self):
        if self.shuffle:
            self.rng.shuffle(self.indexes)

    def __getitem__(self, idx):
        batch_idx = self.indexes[idx * self.batch_size:(idx + 1) * self.batch_size]
        batch_imgs = np.zeros((len(batch_idx), IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
        batch_msks = np.zeros((len(batch_idx), IMG_SIZE, IMG_SIZE), dtype=np.int32)

        for i, j in enumerate(batch_idx):
            img_p, msk_p = self.pairs[j]
            raw_img = cv2.imread(img_p)
            if raw_img is None:
                raise FileNotFoundError(f"Failed to read image: '{img_p}'")
            msk = cv2.imread(msk_p, cv2.IMREAD_GRAYSCALE)
            if msk is None:
                raise FileNotFoundError(f"Failed to read mask: '{msk_p}'")
            img = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)

            if self.transforms is not None:
                augmented = self.transforms(image=img, mask=msk)
                img, msk = augmented["image"], augmented["mask"]

            batch_imgs[i] = img.astype(np.float32) / 255.0
            batch_msks[i] = msk.astype(np.int32)

        return batch_imgs, batch_msks


def conv_block(x, filters):
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    return x


def build_unet(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    num_classes=NUM_CLASSES,
    base_filters=64,
    dropout_rate=0.25,
):
    """Build a 4-level U-Net (base_filters -> 16 * base_filters).

    When base_filters=64, this matches the original AGRI_ROVER_X_Full_UNet (64 -> 1024).
    """
    f1 = base_filters
    f2 = base_filters * 2
    f3 = base_filters * 4
    f4 = base_filters * 8
    fb = base_filters * 16

    inputs = layers.Input(shape=input_shape)

    c1 = conv_block(inputs, f1)
    p1 = layers.MaxPooling2D((2, 2))(c1)

    c2 = conv_block(p1, f2)
    p2 = layers.MaxPooling2D((2, 2))(c2)

    c3 = conv_block(p2, f3)
    p3 = layers.MaxPooling2D((2, 2))(c3)

    c4 = conv_block(p3, f4)
    p4 = layers.MaxPooling2D((2, 2))(c4)

    b = conv_block(p4, fb)
    b = layers.Dropout(dropout_rate)(b)

    u4 = layers.UpSampling2D((2, 2), interpolation="bilinear")(b)
    u4 = layers.Concatenate()([u4, c4])
    c5 = conv_block(u4, f4)

    u3 = layers.UpSampling2D((2, 2), interpolation="bilinear")(c5)
    u3 = layers.Concatenate()([u3, c3])
    c6 = conv_block(u3, f3)

    u2 = layers.UpSampling2D((2, 2), interpolation="bilinear")(c6)
    u2 = layers.Concatenate()([u2, c2])
    c7 = conv_block(u2, f2)

    u1 = layers.UpSampling2D((2, 2), interpolation="bilinear")(c7)
    u1 = layers.Concatenate()([u1, c1])
    c8 = conv_block(u1, f1)

    # Keep final softmax in float32 for numerical stability under mixed_float16
    outputs = layers.Conv2D(num_classes, (1, 1), activation="softmax", dtype="float32")(c8)
    return models.Model(inputs, outputs, name=f"AGRI_ROVER_X_UNet_f{base_filters}")


def make_combined_loss(dice_weight=1.0, disease_class_weight=2.0):
    weights = {1: 1.0, 2: float(disease_class_weight), 3: float(disease_class_weight)}
    total_w = float(sum(weights.values()))

    def combined_loss(y_true, y_pred):
        y_pred = tf.cast(y_pred, tf.float32)
        scce = tf.keras.losses.sparse_categorical_crossentropy(y_true, y_pred)
        y_true_oh = tf.one_hot(tf.cast(y_true, tf.int32), depth=NUM_CLASSES, dtype=tf.float32)

        smooth = 1e-6
        dice_losses = []
        for cls_id, w in weights.items():
            yt = y_true_oh[..., cls_id]
            yp = y_pred[..., cls_id]
            intersection = tf.reduce_sum(yt * yp, axis=[1, 2])
            union = tf.reduce_sum(yt + yp, axis=[1, 2])
            dice = (2.0 * intersection + smooth) / (union + smooth)
            dice_losses.append(w * (1.0 - tf.reduce_mean(dice)))

        weighted_dice = sum(dice_losses) / total_w
        return tf.reduce_mean(scce) + float(dice_weight) * weighted_dice

    combined_loss.__name__ = "combined_loss"
    return combined_loss


class DiseaseSegmentationMetric(tf.keras.metrics.Metric):
    """Epoch-level stateful macro-averaged disease metric over classes 2 and 3.

    Accumulates pixel-level TP, FP, and FN across the entire epoch before
    computing IoU, F1, Precision, or Recall.
    """

    VALID_KINDS = ("iou", "f1", "precision", "recall")

    def __init__(self, kind="f1", name=None, eps=1e-7, **kwargs):
        if kind not in self.VALID_KINDS:
            raise ValueError(f"Unsupported metric kind '{kind}'. Expected one of {self.VALID_KINDS}.")
        super().__init__(name=name or f"disease_{kind}", **kwargs)
        self.kind = kind
        self.eps = float(eps)
        self.tp = self.add_weight(name="tp", shape=(2,), initializer="zeros", dtype=tf.float64)
        self.fp = self.add_weight(name="fp", shape=(2,), initializer="zeros", dtype=tf.float64)
        self.fn = self.add_weight(name="fn", shape=(2,), initializer="zeros", dtype=tf.float64)

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true_cls = tf.cast(y_true, tf.int32)
        if y_true_cls.shape.rank == 4:
            y_true_cls = tf.squeeze(y_true_cls, axis=-1)
        y_pred_cls = tf.cast(tf.argmax(y_pred, axis=-1), tf.int32)

        tp_vals, fp_vals, fn_vals = [], [], []
        for cls_id in (2, 3):
            yt = tf.equal(y_true_cls, cls_id)
            yp = tf.equal(y_pred_cls, cls_id)
            tp_f = tf.cast(tf.logical_and(yt, yp), tf.float64)
            fp_f = tf.cast(tf.logical_and(tf.logical_not(yt), yp), tf.float64)
            fn_f = tf.cast(tf.logical_and(yt, tf.logical_not(yp)), tf.float64)

            if sample_weight is not None:
                sw = tf.cast(sample_weight, tf.float64)
                if sw.shape.rank is not None and tp_f.shape.rank is not None and sw.shape.rank < tp_f.shape.rank:
                    for _ in range(tp_f.shape.rank - sw.shape.rank):
                        sw = tf.expand_dims(sw, axis=-1)
                tp_f = tp_f * sw
                fp_f = fp_f * sw
                fn_f = fn_f * sw

            tp_vals.append(tf.reduce_sum(tp_f))
            fp_vals.append(tf.reduce_sum(fp_f))
            fn_vals.append(tf.reduce_sum(fn_f))

        self.tp.assign_add(tf.stack(tp_vals))
        self.fp.assign_add(tf.stack(fp_vals))
        self.fn.assign_add(tf.stack(fn_vals))

    def result(self):
        eps = tf.constant(self.eps, dtype=tf.float64)
        if self.kind == "iou":
            per_cls = self.tp / (self.tp + self.fp + self.fn + eps)
        elif self.kind == "f1":
            per_cls = (2.0 * self.tp) / (2.0 * self.tp + self.fp + self.fn + eps)
        elif self.kind == "precision":
            per_cls = self.tp / (self.tp + self.fp + eps)
        else:
            per_cls = self.tp / (self.tp + self.fn + eps)
        return tf.cast(tf.reduce_mean(per_cls), tf.float32)

    def reset_state(self):
        self.tp.assign(tf.zeros((2,), dtype=tf.float64))
        self.fp.assign(tf.zeros((2,), dtype=tf.float64))
        self.fn.assign(tf.zeros((2,), dtype=tf.float64))

    def get_config(self):
        config = super().get_config()
        config.update({
            "kind": self.kind,
            "eps": self.eps,
        })
        return config


def build_and_compile_unet(params):
    base_filters = int(params["base_filters"])
    dropout_rate = float(params["dropout_rate"])
    optimizer_name = str(params["optimizer"]).lower()
    learning_rate = float(params["learning_rate"])
    weight_decay = float(params.get("weight_decay", 0.0))
    dice_weight = float(params["dice_weight"])
    disease_class_weight = float(params["disease_class_weight"])

    model = build_unet(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        num_classes=NUM_CLASSES,
        base_filters=base_filters,
        dropout_rate=dropout_rate,
    )

    if optimizer_name == "adamw":
        optimizer = tf.keras.optimizers.AdamW(
            learning_rate=learning_rate,
            weight_decay=weight_decay,
        )
    else:
        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)

    loss_fn = make_combined_loss(
        dice_weight=dice_weight,
        disease_class_weight=disease_class_weight,
    )

    model.compile(
        optimizer=optimizer,
        loss=loss_fn,
        metrics=[
            DiseaseSegmentationMetric(kind="iou", name="disease_iou"),
            DiseaseSegmentationMetric(kind="f1", name="disease_f1"),
            DiseaseSegmentationMetric(kind="precision", name="disease_precision"),
            DiseaseSegmentationMetric(kind="recall", name="disease_recall"),
        ],
    )
    return model


class UNetHyperModel(kt.HyperModel):
    def __init__(self, lock_full_arch=False):
        self.lock_full_arch = lock_full_arch

    def build(self, hp):
        if self.lock_full_arch:
            base_filters = hp.Fixed("base_filters", value=64)
        else:
            base_filters = hp.Choice("base_filters", values=[32, 48, 64])

        dropout_rate = hp.Float("dropout_rate", min_value=0.10, max_value=0.40, step=0.05)
        optimizer_name = hp.Choice("optimizer", values=["adam", "adamw"])
        learning_rate = hp.Float("learning_rate", min_value=1e-4, max_value=3e-3, sampling="log")

        weight_decay = 0.0
        if optimizer_name == "adamw":
            weight_decay = hp.Float("weight_decay", min_value=1e-5, max_value=1e-3, sampling="log")

        dice_weight = hp.Float("dice_weight", min_value=0.5, max_value=2.0, step=0.25)
        disease_class_weight = hp.Choice("disease_class_weight", values=[1.5, 2.0, 3.0, 4.0])

        params = {
            "base_filters": base_filters,
            "dropout_rate": dropout_rate,
            "optimizer": optimizer_name,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "dice_weight": dice_weight,
            "disease_class_weight": disease_class_weight,
        }
        return build_and_compile_unet(params)


def _make_cleanup_tuner_class(base_cls):
    class CleanupTuner(base_cls):
        def on_trial_end(self, trial):
            super().on_trial_end(trial)
            tf.keras.backend.clear_session()
            gc.collect()

    return CleanupTuner


def export_tuner_trials(tuner, out_csv, out_txt):
    rows = []
    for trial_id, trial in tuner.oracle.trials.items():
        hp_values = dict(trial.hyperparameters.values) if trial.hyperparameters else {}
        score = trial.score
        row = {
            "trial_id": trial_id,
            "status": str(trial.status),
            "best_val_disease_f1": float(score) if score is not None else np.nan,
        }
        row.update(hp_values)
        rows.append(row)

    df = pd.DataFrame(rows)
    if not df.empty and "best_val_disease_f1" in df.columns:
        df = df.sort_values(by="best_val_disease_f1", ascending=False, na_position="last").reset_index(drop=True)
    df.to_csv(out_csv, index=False)

    lines = []
    hdr = "=" * 112
    lines.append(hdr)
    lines.append(f"Keras Tuner Search Summary ({len(rows)} trials, ranked by best val_disease_f1)")
    lines.append(hdr)
    if not df.empty:
        lines.append(df.to_string(index=False, float_format=lambda v: f"{v:.6g}"))
    else:
        lines.append("No completed trials found.")
    lines.append(hdr)
    txt = "\n".join(lines)
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    return df, txt


def run_keras_tuner(
    train_pairs,
    val_pairs,
    batch_size,
    max_trials,
    tuner_epochs,
    tuner_patience,
    lr_patience,
    tuner_strategy,
    tuner_dir,
    overwrite_tuner,
    lock_full_arch,
    reports_dir,
    seed=DEFAULT_SEED,
):
    print("\n" + "=" * 90)
    print(f"PHASE 1: Keras Tuner Hyperparameter Search ({tuner_strategy}, max_trials={max_trials})")
    print(f"  Tuner train/val split: {len(train_pairs)} train / {len(val_pairs)} val")
    print(f"  Max epochs per trial: {tuner_epochs} | EarlyStopping patience: {tuner_patience}")
    print("=" * 90 + "\n")

    val_mixed = deterministic_shuffle_pairs(val_pairs, seed=seed)
    train_gen = LeafSegmentationSequence(train_pairs, batch_size=batch_size, augment=True, shuffle=True, seed=seed)
    val_gen = LeafSegmentationSequence(val_mixed, batch_size=batch_size, augment=False, shuffle=False, seed=seed)

    hypermodel = UNetHyperModel(lock_full_arch=lock_full_arch)
    objective = kt.Objective("val_disease_f1", direction="max")

    if tuner_strategy == "random":
        tuner_cls = _make_cleanup_tuner_class(kt.RandomSearch)
        tuner = tuner_cls(
            hypermodel=hypermodel,
            objective=objective,
            max_trials=max_trials,
            executions_per_trial=1,
            directory=tuner_dir,
            project_name="agri_rover_unet",
            overwrite=overwrite_tuner,
            seed=seed,
        )
    else:
        tuner_cls = _make_cleanup_tuner_class(kt.BayesianOptimization)
        tuner = tuner_cls(
            hypermodel=hypermodel,
            objective=objective,
            max_trials=max_trials,
            executions_per_trial=1,
            directory=tuner_dir,
            project_name="agri_rover_unet",
            overwrite=overwrite_tuner,
            seed=seed,
        )

    tuner_callbacks = [
        callbacks.ReduceLROnPlateau(
            monitor="val_disease_f1",
            mode="max",
            factor=0.5,
            patience=lr_patience,
            min_lr=1e-7,
            verbose=1,
        ),
        callbacks.EarlyStopping(
            monitor="val_disease_f1",
            mode="max",
            patience=tuner_patience,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    t0 = time.time()
    tuner.search(
        train_gen,
        validation_data=val_gen,
        epochs=tuner_epochs,
        callbacks=tuner_callbacks,
        verbose=1,
    )
    elapsed_min = (time.time() - t0) / 60.0
    print(f"\nKeras Tuner finished in {elapsed_min:.2f} minutes.")

    best_hps = tuner.get_best_hyperparameters(num_trials=1)[0]
    best_params = {
        "base_filters": int(best_hps.get("base_filters")),
        "dropout_rate": float(best_hps.get("dropout_rate")),
        "optimizer": str(best_hps.get("optimizer")),
        "learning_rate": float(best_hps.get("learning_rate")),
        "weight_decay": float(best_hps.get("weight_decay")) if best_hps.get("optimizer") == "adamw" else 0.0,
        "dice_weight": float(best_hps.get("dice_weight")),
        "disease_class_weight": float(best_hps.get("disease_class_weight")),
    }

    best_hp_path = "best_hyperparameters.json"
    with open(best_hp_path, "w", encoding="utf-8") as f:
        json.dump(best_params, f, indent=2)

    trials_csv = os.path.join(reports_dir, "tuner_trials_summary.csv")
    trials_txt = os.path.join(reports_dir, "tuner_report.txt")
    _, summary_txt = export_tuner_trials(tuner, trials_csv, trials_txt)
    print("\n" + summary_txt)
    print(f"\nSaved best hyperparameters to '{best_hp_path}':")
    print(json.dumps(best_params, indent=2))

    tf.keras.backend.clear_session()
    gc.collect()
    return best_params


def _get_current_lr(optimizer):
    lr = optimizer.learning_rate
    if hasattr(lr, "numpy"):
        return float(lr.numpy())
    try:
        return float(tf.keras.backend.get_value(lr))
    except Exception:
        return float(lr)


class EpochMetricsTracker(callbacks.Callback):
    """Records every training and validation metric at the end of every epoch."""

    def __init__(self, fold_idx):
        super().__init__()
        self.fold_idx = fold_idx
        self.records = []
        self._epoch_start = None
        self.best_val_f1 = -np.inf
        self.best_epoch = 0

    def on_epoch_begin(self, epoch, logs=None):
        self._epoch_start = time.time()

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        elapsed = time.time() - (self._epoch_start or time.time())
        val_f1 = float(logs.get("val_disease_f1", float("nan")))
        is_best = False
        if not np.isnan(val_f1) and val_f1 > self.best_val_f1:
            self.best_val_f1 = val_f1
            self.best_epoch = epoch + 1
            is_best = True

        lr = _get_current_lr(self.model.optimizer)
        record = {
            "fold": self.fold_idx,
            "epoch": epoch + 1,
            "learning_rate": lr,
            "loss": float(logs.get("loss", float("nan"))),
            "val_loss": float(logs.get("val_loss", float("nan"))),
            "disease_iou": float(logs.get("disease_iou", float("nan"))),
            "val_disease_iou": float(logs.get("val_disease_iou", float("nan"))),
            "disease_f1": float(logs.get("disease_f1", float("nan"))),
            "val_disease_f1": val_f1,
            "disease_precision": float(logs.get("disease_precision", float("nan"))),
            "val_disease_precision": float(logs.get("val_disease_precision", float("nan"))),
            "disease_recall": float(logs.get("disease_recall", float("nan"))),
            "val_disease_recall": float(logs.get("val_disease_recall", float("nan"))),
            "epoch_time_sec": elapsed,
            "is_best_val_f1": is_best,
        }
        self.records.append(record)


def format_fold_epoch_table(fold_idx, records):
    lines = []
    hdr = "=" * 136
    lines.append(hdr)
    lines.append(f"FOLD {fold_idx} - PER-EPOCH TRAINING METRICS ({len(records)} epochs)")
    lines.append(hdr)
    lines.append(
        f"{'Ep':>4} | {'LR':>9} | {'Loss':>7} | {'ValLoss':>7} | "
        f"{'IoU':>7} | {'ValIoU':>7} | {'F1':>7} | {'ValF1':>7} | "
        f"{'Prec':>7} | {'ValPrec':>7} | {'Rec':>7} | {'ValRec':>7} | {'Time(s)':>7} | Best"
    )
    lines.append("-" * 136)

    for r in records:
        mark = " *" if r.get("is_best_val_f1") else ""
        lines.append(
            f"{int(r['epoch']):>4d} | {r['learning_rate']:>9.2e} | "
            f"{r['loss']:>7.4f} | {r['val_loss']:>7.4f} | "
            f"{r['disease_iou']:>7.4f} | {r['val_disease_iou']:>7.4f} | "
            f"{r['disease_f1']:>7.4f} | {r['val_disease_f1']:>7.4f} | "
            f"{r['disease_precision']:>7.4f} | {r['val_disease_precision']:>7.4f} | "
            f"{r['disease_recall']:>7.4f} | {r['val_disease_recall']:>7.4f} | "
            f"{r['epoch_time_sec']:>7.1f} |{mark}"
        )

    lines.append("-" * 136)
    if records:
        best_r = max(
            records,
            key=lambda x: -np.inf if np.isnan(x["val_disease_f1"]) else x["val_disease_f1"],
        )
        lines.append(
            f"Best Epoch: {int(best_r['epoch'])} | "
            f"val_disease_f1={best_r['val_disease_f1']:.4f} | "
            f"val_disease_iou={best_r['val_disease_iou']:.4f} | "
            f"val_disease_precision={best_r['val_disease_precision']:.4f} | "
            f"val_disease_recall={best_r['val_disease_recall']:.4f} | "
            f"val_loss={best_r['val_loss']:.4f}"
        )
    lines.append(hdr)
    return "\n".join(lines)


def save_fold_curves(df_fold, fold_idx, out_png):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    ep = df_fold["epoch"]

    axes[0, 0].plot(ep, df_fold["loss"], label="Train Loss")
    axes[0, 0].plot(ep, df_fold["val_loss"], label="Val Loss")
    axes[0, 0].set_title(f"Fold {fold_idx} - Loss")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)

    axes[0, 1].plot(ep, df_fold["disease_f1"], label="Train Disease F1")
    axes[0, 1].plot(ep, df_fold["val_disease_f1"], label="Val Disease F1")
    axes[0, 1].set_title(f"Fold {fold_idx} - Disease F1")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)

    axes[1, 0].plot(ep, df_fold["disease_iou"], label="Train Disease IoU")
    axes[1, 0].plot(ep, df_fold["val_disease_iou"], label="Val Disease IoU")
    axes[1, 0].set_title(f"Fold {fold_idx} - Disease IoU")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)

    axes[1, 1].plot(ep, df_fold["val_disease_precision"], label="Val Precision")
    axes[1, 1].plot(ep, df_fold["val_disease_recall"], label="Val Recall")
    axes[1, 1].set_title(f"Fold {fold_idx} - Val Precision & Recall")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_png, dpi=140)
    plt.close(fig)


def save_cv_summary_curves(all_fold_dfs, out_png):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for fold_idx, df_fold in enumerate(all_fold_dfs, start=1):
        axes[0].plot(df_fold["epoch"], df_fold["val_disease_f1"], label=f"Fold {fold_idx}", alpha=0.85)
        axes[1].plot(df_fold["epoch"], df_fold["val_loss"], label=f"Fold {fold_idx}", alpha=0.85)

    axes[0].set_title("5-Fold CV - Validation Disease F1")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("val_disease_f1")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].set_title("5-Fold CV - Validation Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("val_loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_png, dpi=140)
    plt.close(fig)


def format_metrics_table(title, tp, fp, fn, total_correct=None, total_pixels=None):
    eps = 1e-7
    lines = []
    header = "=" * 78
    lines.append(header)
    lines.append(title)
    lines.append(header)
    lines.append(f"{'Class Name':<18} | {'IoU':>10} | {'F1-Score':>10} | {'Precision':>10} | {'Recall':>10}")
    lines.append("-" * 78)

    metrics_per_cls = {}
    for c in [0, 1, 2, 3]:
        iou = tp[c] / (tp[c] + fp[c] + fn[c] + eps)
        f1 = (2 * tp[c]) / (2 * tp[c] + fp[c] + fn[c] + eps)
        prec = tp[c] / (tp[c] + fp[c] + eps)
        rec = tp[c] / (tp[c] + fn[c] + eps)
        metrics_per_cls[c] = (iou, f1, prec, rec)
        lines.append(f"{CLASS_NAMES[c]:<18} | {iou:>10.4f} | {f1:>10.4f} | {prec:>10.4f} | {rec:>10.4f}")

    lines.append("-" * 78)
    d_iou = float(np.mean([metrics_per_cls[2][0], metrics_per_cls[3][0]]))
    d_f1 = float(np.mean([metrics_per_cls[2][1], metrics_per_cls[3][1]]))
    d_prec = float(np.mean([metrics_per_cls[2][2], metrics_per_cls[3][2]]))
    d_rec = float(np.mean([metrics_per_cls[2][3], metrics_per_cls[3][3]]))
    lines.append(f"{'Mean (Diseases)':<18} | {d_iou:>10.4f} | {d_f1:>10.4f} | {d_prec:>10.4f} | {d_rec:>10.4f}")

    all_iou = float(np.mean([metrics_per_cls[c][0] for c in [1, 2, 3]]))
    all_f1 = float(np.mean([metrics_per_cls[c][1] for c in [1, 2, 3]]))
    all_prec = float(np.mean([metrics_per_cls[c][2] for c in [1, 2, 3]]))
    all_rec = float(np.mean([metrics_per_cls[c][3] for c in [1, 2, 3]]))
    lines.append(f"{'Mean (All Leaf)':<18} | {all_iou:>10.4f} | {all_f1:>10.4f} | {all_prec:>10.4f} | {all_rec:>10.4f}")

    if total_correct is None:
        total_correct = sum(tp[c] for c in [0, 1, 2, 3])
    if total_pixels is None:
        total_pixels = sum(tp[c] + fn[c] for c in [0, 1, 2, 3])
    overall_acc = 100.0 * total_correct / max(total_pixels, 1)
    lines.append(f"Overall Pixel Accuracy (4 classes): {overall_acc:.2f}%")
    lines.append(header)

    summary = {
        "disease_iou": d_iou,
        "disease_f1": d_f1,
        "disease_precision": d_prec,
        "disease_recall": d_rec,
        "all_leaf_iou": all_iou,
        "all_leaf_f1": all_f1,
        "overall_pixel_accuracy": overall_acc,
    }
    return "\n".join(lines), summary


def evaluate_full_metrics(model, test_gen, title="AGRI-ROVER X - U-Net Final Test Set Evaluation Report", report_path=None):
    tp = {c: 0 for c in [0, 1, 2, 3]}
    fp = {c: 0 for c in [0, 1, 2, 3]}
    fn = {c: 0 for c in [0, 1, 2, 3]}
    total_correct = 0
    total_pixels = 0

    for i in range(len(test_gen)):
        imgs, msks = test_gen[i]
        preds = model.predict(imgs, verbose=0)
        pred_cls = np.argmax(preds, axis=-1)
        total_correct += int((pred_cls == msks).sum())
        total_pixels += int(msks.size)

        for c in [0, 1, 2, 3]:
            yt = (msks == c)
            yp = (pred_cls == c)
            tp[c] += int(np.logical_and(yt, yp).sum())
            fp[c] += int(np.logical_and(~yt, yp).sum())
            fn[c] += int(np.logical_and(yt, ~yp).sum())

    report_text, summary = format_metrics_table(
        title, tp, fp, fn, total_correct=total_correct, total_pixels=total_pixels
    )
    if report_path:
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report_text + "\n")
    return report_text, summary


def evaluate_ensemble_metrics(ckpt_paths, best_params, test_gen, title="AGRI-ROVER X - 5-Fold Ensemble Test Set Report"):
    tp = {c: 0 for c in [0, 1, 2, 3]}
    fp = {c: 0 for c in [0, 1, 2, 3]}
    fn = {c: 0 for c in [0, 1, 2, 3]}
    total_correct = 0
    total_pixels = 0

    n_batches = len(test_gen)
    batch_prob_sums = []
    batch_masks = []
    for i in range(n_batches):
        imgs, msks = test_gen[i]
        batch_prob_sums.append(np.zeros((len(imgs), IMG_SIZE, IMG_SIZE, NUM_CLASSES), dtype=np.float32))
        batch_masks.append(msks)

    for ckpt_p in ckpt_paths:
        model = build_and_compile_unet(best_params)
        model.load_weights(ckpt_p)
        for i in range(n_batches):
            imgs, _ = test_gen[i]
            batch_prob_sums[i] += model.predict(imgs, verbose=0).astype(np.float32)
        del model
        tf.keras.backend.clear_session()
        gc.collect()

    for prob_sum, msks in zip(batch_prob_sums, batch_masks):
        pred_cls = np.argmax(prob_sum / float(len(ckpt_paths)), axis=-1)
        total_correct += int((pred_cls == msks).sum())
        total_pixels += int(msks.size)
        for c in [0, 1, 2, 3]:
            yt = (msks == c)
            yp = (pred_cls == c)
            tp[c] += int(np.logical_and(yt, yp).sum())
            fp[c] += int(np.logical_and(~yt, yp).sum())
            fn[c] += int(np.logical_and(yt, ~yp).sum())

    return format_metrics_table(
        title, tp, fp, fn, total_correct=total_correct, total_pixels=total_pixels
    )


def parse_args():
    parser = argparse.ArgumentParser(description="AGRI-ROVER X U-Net with Keras Tuner & Stratified 5-Fold CV")
    parser.add_argument("--data-dir", type=str, default=DEFAULT_DATA_DIR)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument("--lr-patience", type=int, default=DEFAULT_LR_PATIENCE)
    parser.add_argument("--k-folds", type=int, default=DEFAULT_K_FOLDS)
    parser.add_argument("--tuner-trials", type=int, default=DEFAULT_TUNER_TRIALS)
    parser.add_argument("--tuner-epochs", type=int, default=None, help="Defaults to --epochs (250)")
    parser.add_argument("--tuner-patience", type=int, default=None, help="Defaults to --patience (50)")
    parser.add_argument("--tuner-strategy", type=str, choices=["bayesian", "random"], default="bayesian")
    parser.add_argument("--tuner-dir", type=str, default="kt_tuner_results")
    parser.add_argument("--overwrite-tuner", action="store_true", help="Restart Keras Tuner from trial 0")
    parser.add_argument("--tuner-only", action="store_true", help="Run Phase 1 (Keras Tuner) only and save best_hyperparameters.json")
    parser.add_argument("--skip-tuner", action="store_true", help="Load best_hyperparameters.json instead of running Keras Tuner")
    parser.add_argument("--lock-full-arch", action="store_true", help="Fix base_filters=64 (full-capacity U-Net)")
    parser.add_argument("--mixed-precision", action="store_true", help="Enable mixed_float16 training")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


def main():
    args = parse_args()
    tuner_epochs = args.epochs if args.tuner_epochs is None else args.tuner_epochs
    tuner_patience = args.patience if args.tuner_patience is None else args.tuner_patience

    configure_runtime(seed=args.seed, mixed_precision=args.mixed_precision)

    reports_dir = "reports"
    folds_dir = "folds"
    os.makedirs(reports_dir, exist_ok=True)
    os.makedirs(folds_dir, exist_ok=True)

    # Combine train + valid into one CV pool; keep test completely held out.
    train_pairs_orig = collect_split_pairs(os.path.join(args.data_dir, "train"))
    valid_pairs_orig = collect_split_pairs(os.path.join(args.data_dir, "valid"))
    test_pairs = collect_split_pairs(os.path.join(args.data_dir, "test"))
    cv_pairs = train_pairs_orig + valid_pairs_orig

    if not cv_pairs:
        raise FileNotFoundError(f"No training/validation images found under '{args.data_dir}'.")

    print(
        f"Dataset summary: train={len(train_pairs_orig)}, valid={len(valid_pairs_orig)}, "
        f"CV pool={len(cv_pairs)}, held-out test={len(test_pairs)}"
    )

    strat_labels = compute_stratification_labels(cv_pairs)
    unique, counts = np.unique(strat_labels, return_counts=True)
    label_names = {0: "Healthy", 1: "Early Blight", 2: "Late Blight"}
    dist_str = ", ".join(f"{label_names.get(int(u), u)}={int(c)}" for u, c in zip(unique, counts))
    print(f"CV pool stratification counts: {dist_str}")

    groups = [os.path.basename(p).split(".rf.")[0] for p, _ in cv_pairs]
    _, grp_counts = np.unique(groups, return_counts=True)
    duplicate_base_id_count = int((grp_counts > 1).sum())
    duplicate_extra_count = int(len(cv_pairs) - len(grp_counts))

    if duplicate_base_id_count > 0:
        splitter_name = "StratifiedGroupKFold"
        splitter = StratifiedGroupKFold(n_splits=args.k_folds, shuffle=True, random_state=args.seed)
        splits = list(splitter.split(np.arange(len(cv_pairs)), strat_labels, groups=groups))
        print(
            f"Detected {duplicate_base_id_count} duplicate base IDs "
            f"({duplicate_extra_count} extra copies) in CV pool. "
            f"Using {splitter_name} to keep augmented copies of each leaf in the same fold."
        )
    else:
        splitter_name = "StratifiedKFold"
        splitter = StratifiedKFold(n_splits=args.k_folds, shuffle=True, random_state=args.seed)
        splits = list(splitter.split(np.arange(len(cv_pairs)), strat_labels))
        print(
            f"No duplicate base IDs found in CV pool ({len(grp_counts)} unique base IDs). "
            f"Using {splitter_name}."
        )

    # PHASE 1: Keras Tuner on Fold 1 split
    if args.skip_tuner:
        if not os.path.exists("best_hyperparameters.json"):
            raise FileNotFoundError("--skip-tuner was set, but 'best_hyperparameters.json' was not found.")
        with open("best_hyperparameters.json", "r", encoding="utf-8") as f:
            best_params = json.load(f)
        print("\nLoaded best hyperparameters from 'best_hyperparameters.json':")
        print(json.dumps(best_params, indent=2))
    else:
        tr_idx_0, va_idx_0 = splits[0]
        tuner_train_pairs = [cv_pairs[i] for i in tr_idx_0]
        tuner_val_pairs = [cv_pairs[i] for i in va_idx_0]
        best_params = run_keras_tuner(
            train_pairs=tuner_train_pairs,
            val_pairs=tuner_val_pairs,
            batch_size=args.batch_size,
            max_trials=args.tuner_trials,
            tuner_epochs=tuner_epochs,
            tuner_patience=tuner_patience,
            lr_patience=args.lr_patience,
            tuner_strategy=args.tuner_strategy,
            tuner_dir=args.tuner_dir,
            overwrite_tuner=args.overwrite_tuner,
            lock_full_arch=args.lock_full_arch,
            reports_dir=reports_dir,
            seed=args.seed,
        )

    if args.tuner_only:
        print("\n--tuner-only set: Phase 1 complete. Run again with --skip-tuner to start Phase 2 (5-fold CV).")
        return

    # PHASE 2: Stratified K-Fold Cross-Validation with best hyperparameters
    print("\n" + "=" * 90)
    print(
        f"PHASE 2: Stratified {args.k_folds}-Fold Cross-Validation "
        f"(epochs={args.epochs}, early_stopping_patience={args.patience})"
    )
    print("=" * 90)

    all_fold_dfs = []
    fold_epoch_tables = []
    fold_summaries = []
    fold_ckpts = []
    fold_test_reports = []

    test_gen = None
    if test_pairs:
        test_gen = LeafSegmentationSequence(
            test_pairs, batch_size=args.batch_size, augment=False, shuffle=False, seed=args.seed
        )

    for fold_idx, (tr_idx, va_idx) in enumerate(splits, start=1):
        print(f"\n--- Training Fold {fold_idx}/{args.k_folds} (train={len(tr_idx)}, val={len(va_idx)}) ---")
        tf.keras.backend.clear_session()
        gc.collect()
        tf.keras.utils.set_random_seed(args.seed + fold_idx)

        fold_train_pairs = [cv_pairs[i] for i in tr_idx]
        fold_val_pairs = deterministic_shuffle_pairs([cv_pairs[i] for i in va_idx], seed=args.seed + fold_idx)

        train_gen = LeafSegmentationSequence(
            fold_train_pairs, batch_size=args.batch_size, augment=True, shuffle=True, seed=args.seed + fold_idx
        )
        val_gen = LeafSegmentationSequence(
            fold_val_pairs, batch_size=args.batch_size, augment=False, shuffle=False, seed=args.seed + fold_idx
        )

        model = build_and_compile_unet(best_params)
        if fold_idx == 1:
            model.summary()

        ckpt_path = os.path.join(folds_dir, f"best_unet_fold_{fold_idx}.keras")
        tracker = EpochMetricsTracker(fold_idx=fold_idx)

        cb_list = [
            callbacks.ModelCheckpoint(
                ckpt_path,
                monitor="val_disease_f1",
                mode="max",
                save_best_only=True,
                verbose=1,
            ),
            callbacks.ReduceLROnPlateau(
                monitor="val_disease_f1",
                mode="max",
                factor=0.5,
                patience=args.lr_patience,
                min_lr=1e-7,
                verbose=1,
            ),
            callbacks.EarlyStopping(
                monitor="val_disease_f1",
                mode="max",
                patience=args.patience,
                restore_best_weights=True,
                verbose=1,
            ),
            tracker,
        ]

        model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=args.epochs,
            callbacks=cb_list,
            verbose=1,
        )

        # Save per-epoch CSV, formatted text report, and curve PNG for this fold
        df_fold = pd.DataFrame(tracker.records)
        fold_csv = os.path.join(reports_dir, f"fold_{fold_idx}_training_log.csv")
        df_fold.to_csv(fold_csv, index=False)
        all_fold_dfs.append(df_fold)

        fold_table = format_fold_epoch_table(fold_idx, tracker.records)
        fold_epoch_tables.append(fold_table)
        fold_txt = os.path.join(reports_dir, f"fold_{fold_idx}_epoch_report.txt")
        with open(fold_txt, "w", encoding="utf-8") as f:
            f.write(fold_table + "\n")

        save_fold_curves(df_fold, fold_idx, os.path.join(reports_dir, f"fold_{fold_idx}_curves.png"))

        best_r = max(
            tracker.records,
            key=lambda x: -np.inf if np.isnan(x["val_disease_f1"]) else x["val_disease_f1"],
        )
        fold_summary = {
            "fold": fold_idx,
            "epochs_run": len(tracker.records),
            "best_epoch": int(best_r["epoch"]),
            "best_val_disease_f1": float(best_r["val_disease_f1"]),
            "best_val_disease_iou": float(best_r["val_disease_iou"]),
            "best_val_disease_precision": float(best_r["val_disease_precision"]),
            "best_val_disease_recall": float(best_r["val_disease_recall"]),
            "best_val_loss": float(best_r["val_loss"]),
        }

        if test_gen is not None:
            model.load_weights(ckpt_path)
            t_txt, t_sum = evaluate_full_metrics(
                model,
                test_gen,
                title=f"AGRI-ROVER X - Fold {fold_idx} Held-Out Test Set Report",
            )
            fold_test_reports.append(t_txt)
            fold_summary["test_disease_f1"] = float(t_sum["disease_f1"])
            fold_summary["test_disease_iou"] = float(t_sum["disease_iou"])
            fold_summary["test_all_leaf_f1"] = float(t_sum["all_leaf_f1"])

        fold_summaries.append(fold_summary)
        fold_ckpts.append(ckpt_path)

        del model
        tf.keras.backend.clear_session()
        gc.collect()

    # Combine all folds into one CSV and plot CV summary curves
    df_all = pd.concat(all_fold_dfs, ignore_index=True)
    all_csv_path = os.path.join(reports_dir, "all_folds_epoch_metrics.csv")
    df_all.to_csv(all_csv_path, index=False)
    save_cv_summary_curves(all_fold_dfs, os.path.join(reports_dir, "cv_summary_curves.png"))

    # Copy best fold model & log to project root
    best_fold_info = max(fold_summaries, key=lambda x: x["best_val_disease_f1"])
    best_fold_idx = int(best_fold_info["fold"])
    best_fold_ckpt = fold_ckpts[best_fold_idx - 1]
    shutil.copy2(best_fold_ckpt, "best_unet.keras")
    shutil.copy2(os.path.join(reports_dir, f"fold_{best_fold_idx}_training_log.csv"), "training_log.csv")

    # Build final comprehensive report (including EVERY epoch of EVERY fold)
    master_lines = []
    hdr = "=" * 136
    master_lines.append(hdr)
    master_lines.append("AGRI-ROVER X - U-Net COMPLETE TRAINING REPORT (Keras Tuner + 5-Fold CV + Per-Epoch Metrics)")
    master_lines.append(hdr)
    master_lines.append(f"Dataset Pool (train+valid): {len(cv_pairs)} images | Held-out Test: {len(test_pairs)} images")
    master_lines.append(
        f"CV Splitter:                {splitter_name} | "
        f"Duplicate Base IDs in CV Pool: {duplicate_base_id_count} "
        f"({duplicate_extra_count} extra copies)"
    )
    master_lines.append(f"Stratification:             {dist_str}")
    master_lines.append(
        f"Config:                     K={args.k_folds} | Epochs={args.epochs} | "
        f"EarlyStopping patience={args.patience} | ReduceLR patience={args.lr_patience} | "
        f"BatchSize={args.batch_size} | MixedPrecision={args.mixed_precision}"
    )
    master_lines.append(f"Best Hyperparameters:       {json.dumps(best_params)}")
    master_lines.append(f"Best Single Fold Model:     Fold {best_fold_idx} -> saved to 'best_unet.keras'")
    master_lines.append("")

    tuner_report_path = os.path.join(reports_dir, "tuner_report.txt")
    if os.path.exists(tuner_report_path):
        with open(tuner_report_path, "r", encoding="utf-8") as f:
            master_lines.append(f.read().rstrip())
        master_lines.append("")

    # Per-epoch tables for every fold
    for table in fold_epoch_tables:
        master_lines.append(table)
        master_lines.append("")

    # Cross-validation summary table
    df_sum = pd.DataFrame(fold_summaries)
    master_lines.append("=" * 118)
    master_lines.append(f"{args.k_folds}-FOLD CROSS-VALIDATION SUMMARY")
    master_lines.append("=" * 118)
    master_lines.append(df_sum.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    master_lines.append("-" * 118)
    summary_cols = [
        "best_val_disease_f1",
        "best_val_disease_iou",
        "best_val_disease_precision",
        "best_val_disease_recall",
        "best_val_loss",
    ]
    for col in summary_cols:
        mean_v = float(df_sum[col].mean())
        std_v = float(df_sum[col].std(ddof=1)) if len(df_sum) > 1 else 0.0
        master_lines.append(f"  {col:<28}: {mean_v:.4f} +/- {std_v:.4f}")

    df_folds_2_plus = df_sum[df_sum["fold"] >= 2]
    if not df_folds_2_plus.empty:
        fold_range = f"Folds 2-{int(df_sum['fold'].max())}" if len(df_folds_2_plus) > 1 else "Fold 2"
        master_lines.append("-" * 118)
        master_lines.append(
            f"Summary across {fold_range} only (excluding Fold 1 used by Keras Tuner):"
        )
        for col in summary_cols:
            mean_v = float(df_folds_2_plus[col].mean())
            std_v = float(df_folds_2_plus[col].std(ddof=1)) if len(df_folds_2_plus) > 1 else 0.0
            master_lines.append(f"  {col:<28}: {mean_v:.4f} +/- {std_v:.4f}")
    master_lines.append("=" * 118)
    master_lines.append("")

    # Held-out test evaluation (best single fold + 5-fold ensemble)
    test_report_blocks = []
    if test_gen is not None:
        for r_txt in fold_test_reports:
            test_report_blocks.append(r_txt)

        best_model = build_and_compile_unet(best_params)
        best_model.load_weights("best_unet.keras")
        best_test_txt, _ = evaluate_full_metrics(
            best_model,
            test_gen,
            title=f"AGRI-ROVER X - Best Single Fold (Fold {best_fold_idx}) Final Test Report",
        )
        del best_model
        tf.keras.backend.clear_session()
        gc.collect()
        test_report_blocks.append(best_test_txt)

        ens_txt, _ = evaluate_ensemble_metrics(
            fold_ckpts,
            best_params,
            test_gen,
            title=f"AGRI-ROVER X - {args.k_folds}-Fold Ensemble Final Test Report",
        )
        test_report_blocks.append(ens_txt)

        combined_test_txt = "\n\n".join([best_test_txt, ens_txt])
        with open("test_metrics_report.txt", "w", encoding="utf-8") as f:
            f.write(combined_test_txt + "\n")

        master_lines.append("\n\n".join(test_report_blocks))
        master_lines.append("")

    master_report = "\n".join(master_lines)
    master_report_path = os.path.join(reports_dir, "training_report_per_epoch.txt")
    with open(master_report_path, "w", encoding="utf-8") as f:
        f.write(master_report + "\n")

    print("\n" + master_report)
    print(f"\nSaved master per-epoch report to '{master_report_path}'")
    print(f"Saved combined epoch CSV to '{all_csv_path}'")
    print(f"Saved best hyperparameters to 'best_hyperparameters.json'")
    print(f"Saved best single-fold model (Fold {best_fold_idx}) to 'best_unet.keras'")


if __name__ == "__main__":
    main()
