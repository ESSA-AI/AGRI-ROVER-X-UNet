import os
import glob
import cv2
import numpy as np
import albumentations as A
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

gpus = tf.config.list_physical_devices("GPU")
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)
print(f"Active GPUs detected: {len(gpus)}")

IMG_SIZE = 256
NUM_CLASSES = 4  # 0: Background, 1: Healthy, 2: early_blight, 3: late_blight
CLASS_NAMES = {
    1: "Healthy Leaf",
    2: "early_blight",
    3: "late_blight"
}
BATCH_SIZE = 16
EPOCHS = 80
DATA_DIR = "dataset_processed"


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


class LeafSegmentationSequence(tf.keras.utils.Sequence):
    def __init__(self, split_dir, batch_size=16, augment=False, shuffle=True):
        self.img_paths = sorted(glob.glob(os.path.join(split_dir, "images", "*.png")))
        self.msk_dir = os.path.join(split_dir, "masks")
        self.batch_size = batch_size
        self.augment = augment
        self.shuffle = shuffle
        self.transforms = get_train_transforms() if augment else None
        self.indexes = np.arange(len(self.img_paths))
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.img_paths) / self.batch_size))

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indexes)

    def __getitem__(self, idx):
        batch_idx = self.indexes[idx * self.batch_size:(idx + 1) * self.batch_size]
        batch_imgs = np.zeros((len(batch_idx), IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
        batch_msks = np.zeros((len(batch_idx), IMG_SIZE, IMG_SIZE), dtype=np.int32)

        for i, j in enumerate(batch_idx):
            img_p = self.img_paths[j]
            name = os.path.basename(img_p)
            msk_p = os.path.join(self.msk_dir, name)

            img = cv2.cvtColor(cv2.imread(img_p), cv2.COLOR_BGR2RGB)
            msk = cv2.imread(msk_p, cv2.IMREAD_GRAYSCALE)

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


def build_full_unet(input_shape=(IMG_SIZE, IMG_SIZE, 3), num_classes=NUM_CLASSES):
    """Full-capacity U-Net (64 -> 1024 filters) for maximum segmentation accuracy."""
    inputs = layers.Input(shape=input_shape)

    c1 = conv_block(inputs, 64)
    p1 = layers.MaxPooling2D((2, 2))(c1)

    c2 = conv_block(p1, 128)
    p2 = layers.MaxPooling2D((2, 2))(c2)

    c3 = conv_block(p2, 256)
    p3 = layers.MaxPooling2D((2, 2))(c3)

    c4 = conv_block(p3, 512)
    p4 = layers.MaxPooling2D((2, 2))(c4)

    b = conv_block(p4, 1024)
    b = layers.Dropout(0.25)(b)

    u4 = layers.UpSampling2D((2, 2), interpolation="bilinear")(b)
    u4 = layers.Concatenate()([u4, c4])
    c5 = conv_block(u4, 512)

    u3 = layers.UpSampling2D((2, 2), interpolation="bilinear")(c5)
    u3 = layers.Concatenate()([u3, c3])
    c6 = conv_block(u3, 256)

    u2 = layers.UpSampling2D((2, 2), interpolation="bilinear")(c6)
    u2 = layers.Concatenate()([u2, c2])
    c7 = conv_block(u2, 128)

    u1 = layers.UpSampling2D((2, 2), interpolation="bilinear")(c7)
    u1 = layers.Concatenate()([u1, c1])
    c8 = conv_block(u1, 64)

    outputs = layers.Conv2D(num_classes, (1, 1), activation="softmax")(c8)
    return models.Model(inputs, outputs, name="AGRI_ROVER_X_Full_UNet")


def combined_loss(y_true, y_pred):
    scce = tf.keras.losses.sparse_categorical_crossentropy(y_true, y_pred)
    y_true_oh = tf.one_hot(tf.cast(y_true, tf.int32), depth=NUM_CLASSES)

    smooth = 1e-6
    dice_losses = []
    weights = {1: 1.0, 2: 2.0, 3: 2.0}
    for cls_id, w in weights.items():
        yt = y_true_oh[..., cls_id]
        yp = y_pred[..., cls_id]
        intersection = tf.reduce_sum(yt * yp, axis=[1, 2])
        union = tf.reduce_sum(yt + yp, axis=[1, 2])
        dice = (2.0 * intersection + smooth) / (union + smooth)
        dice_losses.append(w * (1.0 - tf.reduce_mean(dice)))

    return tf.reduce_mean(scce) + (sum(dice_losses) / sum(weights.values()))


def _disease_tp_fp_fn(y_true, y_pred):
    y_true_oh = tf.one_hot(tf.cast(y_true, tf.int32), depth=NUM_CLASSES)
    y_pred_cls = tf.one_hot(tf.argmax(y_pred, axis=-1), depth=NUM_CLASSES)

    tps, fps, fns = [], [], []
    for cls_id in [2, 3]:
        yt = y_true_oh[..., cls_id]
        yp = y_pred_cls[..., cls_id]
        tps.append(tf.reduce_sum(yt * yp))
        fps.append(tf.reduce_sum((1.0 - yt) * yp))
        fns.append(tf.reduce_sum(yt * (1.0 - yp)))
    return tps, fps, fns


def disease_iou(y_true, y_pred):
    smooth = 1e-6
    tps, fps, fns = _disease_tp_fp_fn(y_true, y_pred)
    ious = [(tp + smooth) / (tp + fp + fn + smooth) for tp, fp, fn in zip(tps, fps, fns)]
    return tf.add_n(ious) / 2.0


def disease_f1(y_true, y_pred):
    smooth = 1e-6
    tps, fps, fns = _disease_tp_fp_fn(y_true, y_pred)
    f1s = [(2.0 * tp + smooth) / (2.0 * tp + fp + fn + smooth) for tp, fp, fn in zip(tps, fps, fns)]
    return tf.add_n(f1s) / 2.0


def disease_precision(y_true, y_pred):
    smooth = 1e-6
    tps, fps, _ = _disease_tp_fp_fn(y_true, y_pred)
    precs = [(tp + smooth) / (tp + fp + smooth) for tp, fp in zip(tps, fps)]
    return tf.add_n(precs) / 2.0


def disease_recall(y_true, y_pred):
    smooth = 1e-6
    tps, _, fns = _disease_tp_fp_fn(y_true, y_pred)
    recs = [(tp + smooth) / (tp + fn + smooth) for tp, fn in zip(tps, fns)]
    return tf.add_n(recs) / 2.0


def evaluate_full_metrics(model, test_gen, report_path="test_metrics_report.txt"):
    tp = {c: 0 for c in [1, 2, 3]}
    fp = {c: 0 for c in [1, 2, 3]}
    fn = {c: 0 for c in [1, 2, 3]}

    for i in range(len(test_gen)):
        imgs, msks = test_gen[i]
        preds = model.predict(imgs, verbose=0)
        pred_cls = np.argmax(preds, axis=-1)

        for c in [1, 2, 3]:
            yt = (msks == c)
            yp = (pred_cls == c)
            tp[c] += int(np.logical_and(yt, yp).sum())
            fp[c] += int(np.logical_and(~yt, yp).sum())
            fn[c] += int(np.logical_and(yt, ~yp).sum())

    eps = 1e-7
    lines = []
    header = "=" * 78
    lines.append(header)
    lines.append("AGRI-ROVER X - U-Net Final Test Set Evaluation Report")
    lines.append(header)
    lines.append(f"{'Class Name':<18} | {'IoU':>10} | {'F1-Score':>10} | {'Precision':>10} | {'Recall':>10}")
    lines.append("-" * 78)

    metrics_per_cls = {}
    for c in [1, 2, 3]:
        iou = tp[c] / (tp[c] + fp[c] + fn[c] + eps)
        f1 = (2 * tp[c]) / (2 * tp[c] + fp[c] + fn[c] + eps)
        prec = tp[c] / (tp[c] + fp[c] + eps)
        rec = tp[c] / (tp[c] + fn[c] + eps)
        metrics_per_cls[c] = (iou, f1, prec, rec)
        lines.append(f"{CLASS_NAMES[c]:<18} | {iou:>10.4f} | {f1:>10.4f} | {prec:>10.4f} | {rec:>10.4f}")

    lines.append("-" * 78)
    d_iou = np.mean([metrics_per_cls[2][0], metrics_per_cls[3][0]])
    d_f1 = np.mean([metrics_per_cls[2][1], metrics_per_cls[3][1]])
    d_prec = np.mean([metrics_per_cls[2][2], metrics_per_cls[3][2]])
    d_rec = np.mean([metrics_per_cls[2][3], metrics_per_cls[3][3]])
    lines.append(f"{'Mean (Diseases)':<18} | {d_iou:>10.4f} | {d_f1:>10.4f} | {d_prec:>10.4f} | {d_rec:>10.4f}")

    all_iou = np.mean([metrics_per_cls[c][0] for c in [1, 2, 3]])
    all_f1 = np.mean([metrics_per_cls[c][1] for c in [1, 2, 3]])
    all_prec = np.mean([metrics_per_cls[c][2] for c in [1, 2, 3]])
    all_rec = np.mean([metrics_per_cls[c][3] for c in [1, 2, 3]])
    lines.append(f"{'Mean (All Leaf)':<18} | {all_iou:>10.4f} | {all_f1:>10.4f} | {all_prec:>10.4f} | {all_rec:>10.4f}")
    lines.append(header)

    report_text = "\n".join(lines)
    print("\n" + report_text + "\n")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text + "\n")
    print(f"Saved detailed evaluation table to '{report_path}'.")


if __name__ == "__main__":
    train_gen = LeafSegmentationSequence(os.path.join(DATA_DIR, "train"), BATCH_SIZE, augment=True, shuffle=True)
    val_gen = LeafSegmentationSequence(os.path.join(DATA_DIR, "valid"), BATCH_SIZE, augment=False, shuffle=False)

    model = build_full_unet()
    model.summary()

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=combined_loss,
        metrics=[disease_iou, disease_f1, disease_precision, disease_recall]
    )

    cb_list = [
        callbacks.ModelCheckpoint("best_unet.keras", monitor="val_disease_f1", mode="max", save_best_only=True, verbose=1),
        callbacks.ReduceLROnPlateau(monitor="val_disease_f1", mode="max", factor=0.5, patience=6, min_lr=1e-6, verbose=1),
        callbacks.EarlyStopping(monitor="val_disease_f1", mode="max", patience=15, restore_best_weights=True, verbose=1),
        callbacks.CSVLogger("training_log.csv")
    ]

    model.fit(train_gen, validation_data=val_gen, epochs=EPOCHS, callbacks=cb_list)

    model.load_weights("best_unet.keras")
    test_dir = os.path.join(DATA_DIR, "test")
    if os.path.exists(test_dir):
        test_gen = LeafSegmentationSequence(test_dir, BATCH_SIZE, augment=False, shuffle=False)
        evaluate_full_metrics(model, test_gen)
