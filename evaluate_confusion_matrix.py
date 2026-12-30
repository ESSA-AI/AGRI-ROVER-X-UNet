import argparse
import glob
import os
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from test_10_images import (
    CLASS_NAMES,
    NUM_CLASSES,
    dominant_diagnosis,
    load_keras_unet,
)


IMAGE_LABELS = ["Healthy", "Early Blight", "Late Blight"]
PIXEL_LABELS = ["Background", "Healthy Leaf", "Early Blight", "Late Blight"]


def plot_confusion_matrices(cm_pixel, cm_image, out_png, n_imgs):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), gridspec_kw={"width_ratios": [1.2, 1.0]})

    # 1. Pixel-level 4x4 normalized by true class (row-normalized)
    ax = axes[0]
    row_sums = cm_pixel.sum(axis=1, keepdims=True)
    cm_pix_norm = np.divide(cm_pixel, np.maximum(row_sums, 1), dtype=np.float64) * 100.0

    im1 = ax.imshow(cm_pix_norm, interpolation="nearest", cmap="Blues", vmin=0, vmax=100)
    ax.set_title(f"Pixel-Level Confusion Matrix (All {n_imgs} Test Images)", fontsize=12, fontweight="bold", pad=12)
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(PIXEL_LABELS, rotation=20, ha="right", fontsize=10)
    ax.set_yticklabels(PIXEL_LABELS, fontsize=10)
    ax.set_ylabel("Ground Truth Class", fontsize=11, fontweight="bold")
    ax.set_xlabel("Predicted Class", fontsize=11, fontweight="bold")

    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            pct = cm_pix_norm[i, j]
            cnt = cm_pixel[i, j]
            cnt_str = f"{cnt / 1e6:.2f}M" if cnt >= 1_000_000 else (f"{cnt / 1e3:.1f}k" if cnt >= 1000 else f"{cnt}")
            color = "white" if pct > 55.0 else "black"
            ax.text(j, i, f"{pct:.2f}%\n({cnt_str})", ha="center", va="center", color=color, fontsize=9.5, fontweight="bold" if i == j else "normal")

    cbar1 = fig.colorbar(im1, ax=ax, fraction=0.046, pad=0.04)
    cbar1.set_label("Row-Normalized %", fontsize=9.5)

    # 2. Image-level 3x3 diagnosis confusion matrix
    ax2 = axes[1]
    img_row_sums = cm_image.sum(axis=1, keepdims=True)
    cm_img_norm = np.divide(cm_image, np.maximum(img_row_sums, 1), dtype=np.float64) * 100.0

    im2 = ax2.imshow(cm_img_norm, interpolation="nearest", cmap="Greens", vmin=0, vmax=100)
    total_correct = int(np.trace(cm_image))
    valid_imgs = int(cm_image.sum())
    ax2.set_title(
        f"Image-Level Diagnosis Confusion Matrix\n"
        f"(Valid-Leaf: {total_correct}/{valid_imgs} = {100.0 * total_correct / max(valid_imgs, 1):.2f}%, Total: {n_imgs})",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax2.set_xticks(range(3))
    ax2.set_yticks(range(3))
    ax2.set_xticklabels(IMAGE_LABELS, rotation=20, ha="right", fontsize=10)
    ax2.set_yticklabels(IMAGE_LABELS, fontsize=10)
    ax2.set_ylabel("Ground Truth Diagnosis", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Predicted Diagnosis", fontsize=11, fontweight="bold")

    for i in range(3):
        for j in range(3):
            pct = cm_img_norm[i, j]
            cnt = int(cm_image[i, j])
            color = "white" if pct > 55.0 else "black"
            ax2.text(j, i, f"{cnt}\n({pct:.1f}%)", ha="center", va="center", color=color, fontsize=10.5, fontweight="bold" if i == j else "normal")

    cbar2 = fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
    cbar2.set_label("Row-Normalized %", fontsize=9.5)

    plt.tight_layout()
    plt.savefig(out_png, dpi=160, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description="AGRI-ROVER X - Full Test Set Confusion Matrix Evaluation")
    parser.add_argument("--model", type=str, default="best_unet.keras", help="Path to saved Keras .keras model")
    parser.add_argument("--test-dir", type=str, default="dataset_processed/test", help="Path to processed test split")
    parser.add_argument("--out-dir", type=str, default="test_confusion_matrix", help="Output directory for plot and report")
    parser.add_argument("--batch-size", type=int, default=16, help="Inference batch size")
    return parser.parse_args()


def main():
    args = parse_args()
    test_dir = args.test_dir
    out_dir = args.out_dir
    batch_size = max(1, args.batch_size)
    os.makedirs(out_dir, exist_ok=True)

    img_paths = sorted(glob.glob(os.path.join(test_dir, "images", "*.png")))
    n_imgs = len(img_paths)
    if n_imgs == 0:
        raise FileNotFoundError(f"No test images found under '{test_dir}/images'.")
    print(f"Found {n_imgs} test images.", flush=True)

    print(f"Loading U-Net model from {args.model}...", flush=True)
    model = load_keras_unet(args.model)
    gpus = tf.config.list_physical_devices("GPU")
    print(f"Model loaded (GPUs detected: {len(gpus)}). Running batched inference...", flush=True)

    cm_pixel = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    cm_image = np.zeros((3, 3), dtype=np.int64)
    label_to_idx = {lbl: idx for idx, lbl in enumerate(IMAGE_LABELS)}

    no_leaf_gt = 0
    no_leaf_pred = 0
    both_no_leaf = 0
    valid_leaf_imgs = 0

    t0 = time.time()

    for start in range(0, n_imgs, batch_size):
        batch_paths = img_paths[start:start + batch_size]
        imgs = []
        gts = []
        for p in batch_paths:
            img_bgr = cv2.imread(p)
            if img_bgr is None:
                raise FileNotFoundError(f"Failed to read image: '{p}'")
            msk_p = os.path.join(test_dir, "masks", os.path.basename(p))
            gt_mask = cv2.imread(msk_p, cv2.IMREAD_GRAYSCALE)
            if gt_mask is None:
                raise FileNotFoundError(f"Failed to read mask: '{msk_p}'")
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            imgs.append(img_rgb.astype(np.float32) / 255.0)
            gts.append(gt_mask)

        x = np.stack(imgs, axis=0)  # (B, H, W, 3)
        preds = np.argmax(model.predict(x, verbose=0), axis=-1).astype(np.uint8)
        gts_np = np.stack(gts, axis=0).astype(np.uint8)

        flat_idx = gts_np.astype(np.int64).ravel() * NUM_CLASSES + preds.astype(np.int64).ravel()
        cm_pixel += np.bincount(flat_idx, minlength=NUM_CLASSES * NUM_CLASSES).reshape(NUM_CLASSES, NUM_CLASSES)

        for gt_m, pr_m in zip(gts_np, preds):
            gt_diag, _ = dominant_diagnosis(gt_m)
            pr_diag, _ = dominant_diagnosis(pr_m)
            if gt_diag == "No Leaf":
                no_leaf_gt += 1
            if pr_diag == "No Leaf":
                no_leaf_pred += 1

            if gt_diag in label_to_idx and pr_diag in label_to_idx:
                cm_image[label_to_idx[gt_diag], label_to_idx[pr_diag]] += 1
                valid_leaf_imgs += 1
            elif gt_diag == "No Leaf" and pr_diag == "No Leaf":
                both_no_leaf += 1

        done = min(start + batch_size, n_imgs)
        elapsed = time.time() - t0
        print(f"Processed {done}/{n_imgs} images ({elapsed:.1f}s)", flush=True)

    # Save figure
    out_png = os.path.join(out_dir, "confusion_matrix_full_test.png")
    plot_confusion_matrices(cm_pixel, cm_image, out_png, n_imgs)

    # Build detailed text report
    eps = 1e-7
    lines = []
    hdr = "=" * 90
    lines.append(hdr)
    lines.append(f"AGRI-ROVER X - Full Test Set Confusion Matrix Report ({n_imgs} images)")
    lines.append(hdr)
    lines.append("")
    gt_pred_hdr = "GT \\ Pred"
    lines.append("1) Pixel-Level Confusion Matrix (Rows = Ground Truth, Cols = Predicted) [Pixel Counts]:")
    lines.append(f"{gt_pred_hdr:<16} | " + " | ".join(f"{lbl:>13}" for lbl in PIXEL_LABELS))
    lines.append("-" * 82)
    for i, lbl in enumerate(PIXEL_LABELS):
        lines.append(f"{lbl:<16} | " + " | ".join(f"{int(cm_pixel[i, j]):>13,d}" for j in range(NUM_CLASSES)))

    lines.append("")
    lines.append("2) Pixel-Level Confusion Matrix [Row-Normalized %]:")
    lines.append(f"{gt_pred_hdr:<16} | " + " | ".join(f"{lbl:>13}" for lbl in PIXEL_LABELS))
    lines.append("-" * 82)
    for i, lbl in enumerate(PIXEL_LABELS):
        rsum = max(int(cm_pixel[i].sum()), 1)
        lines.append(f"{lbl:<16} | " + " | ".join(f"{100.0 * cm_pixel[i, j] / rsum:>12.2f}%" for j in range(NUM_CLASSES)))

    lines.append("")
    lines.append("3) Image-Level Diagnosis Confusion Matrix (Rows = Ground Truth, Cols = Predicted):")
    lines.append(f"{gt_pred_hdr:<16} | " + " | ".join(f"{lbl:>13}" for lbl in IMAGE_LABELS))
    lines.append("-" * 66)
    for i, lbl in enumerate(IMAGE_LABELS):
        lines.append(f"{lbl:<16} | " + " | ".join(f"{int(cm_image[i, j]):>13d}" for j in range(3)))

    valid_correct = int(np.trace(cm_image))
    total_correct_all = valid_correct + both_no_leaf
    img_acc_all = 100.0 * total_correct_all / max(n_imgs, 1)
    img_acc_valid = 100.0 * valid_correct / max(valid_leaf_imgs, 1)

    lines.append(f"No Leaf Cases: no_leaf_gt={no_leaf_gt}, no_leaf_pred={no_leaf_pred}, both_no_leaf={both_no_leaf}")
    lines.append(f"Valid-Leaf Image Count: {valid_leaf_imgs}/{n_imgs}")
    lines.append(f"Image-Level Accuracy (All {n_imgs} images): {total_correct_all}/{n_imgs} ({img_acc_all:.2f}%)")
    lines.append(f"Image-Level Accuracy (Valid-Leaf 3x3): {valid_correct}/{valid_leaf_imgs} ({img_acc_valid:.2f}%)")

    lines.append("")
    lines.append("Image-Level Diagnosis Classification Metrics (3x3 Matrix):")
    lines.append(f"{'Class Name':<18} | {'Precision':>10} | {'Recall':>10} | {'F1-Score':>10} | {'Support':>8}")
    lines.append("-" * 68)
    img_precs, img_recs, img_f1s = [], [], []
    for c, lbl in enumerate(IMAGE_LABELS):
        tp_i = int(cm_image[c, c])
        fp_i = int(cm_image[:, c].sum()) - tp_i
        fn_i = int(cm_image[c, :].sum()) - tp_i
        support = int(cm_image[c, :].sum())
        prec_i = tp_i / (tp_i + fp_i + eps)
        rec_i = tp_i / (tp_i + fn_i + eps)
        f1_i = (2.0 * tp_i) / (2.0 * tp_i + fp_i + fn_i + eps)
        img_precs.append(prec_i)
        img_recs.append(rec_i)
        img_f1s.append(f1_i)
        lines.append(f"{lbl:<18} | {prec_i:>10.4f} | {rec_i:>10.4f} | {f1_i:>10.4f} | {support:>8d}")
    lines.append("-" * 68)
    lines.append(
        f"{'Macro Average':<18} | {float(np.mean(img_precs)):>10.4f} | "
        f"{float(np.mean(img_recs)):>10.4f} | {float(np.mean(img_f1s)):>10.4f} | {valid_leaf_imgs:>8d}"
    )

    lines.append("")
    lines.append("4) Per-Class Pixel Segmentation Metrics (Full Test Set):")
    lines.append(f"{'Class Name':<18} | {'IoU':>10} | {'F1-Score':>10} | {'Precision':>10} | {'Recall':>10}")
    lines.append("-" * 78)
    metrics_per_cls = {}
    for c in range(NUM_CLASSES):
        tp = int(cm_pixel[c, c])
        fp = int(cm_pixel[:, c].sum()) - tp
        fn = int(cm_pixel[c, :].sum()) - tp
        iou = tp / (tp + fp + fn + eps)
        f1 = (2 * tp) / (2 * tp + fp + fn + eps)
        prec = tp / (tp + fp + eps)
        rec = tp / (tp + fn + eps)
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
    overall_acc = 100.0 * np.trace(cm_pixel) / max(int(cm_pixel.sum()), 1)
    lines.append(f"Overall Pixel Accuracy (4 classes): {overall_acc:.2f}%")
    lines.append(hdr)

    report_text = "\n".join(lines)
    print("\n" + report_text, flush=True)

    out_txt = os.path.join(out_dir, "confusion_matrix_report.txt")
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(report_text + "\n")
    print(f"\nSaved confusion matrix plot to '{out_png}' and report to '{out_txt}'.", flush=True)


if __name__ == "__main__":
    main()
