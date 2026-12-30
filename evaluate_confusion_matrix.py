import glob
import os
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from test_10_images import (
    CLASS_NAMES,
    NUM_CLASSES,
    dominant_diagnosis,
    load_keras_unet,
)


IMAGE_LABELS = ["Healthy", "Early Blight", "Late Blight"]
PIXEL_LABELS = ["Background", "Healthy Leaf", "Early Blight", "Late Blight"]


def plot_confusion_matrices(cm_pixel, cm_image, out_png):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), gridspec_kw={"width_ratios": [1.2, 1.0]})

    # 1. Pixel-level 4x4 normalized by true class (row-normalized)
    ax = axes[0]
    row_sums = cm_pixel.sum(axis=1, keepdims=True)
    cm_pix_norm = np.divide(cm_pixel, np.maximum(row_sums, 1), dtype=np.float64) * 100.0

    im1 = ax.imshow(cm_pix_norm, interpolation="nearest", cmap="Blues", vmin=0, vmax=100)
    ax.set_title("Pixel-Level Confusion Matrix (All 272 Test Images)", fontsize=12, fontweight="bold", pad=12)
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
    total_imgs = int(cm_image.sum())
    ax2.set_title(
        f"Image-Level Diagnosis Confusion Matrix\n(Accuracy: {total_correct}/{total_imgs} = {100.0 * total_correct / max(total_imgs, 1):.2f}%)",
        fontsize=12,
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


def main():
    test_dir = "dataset_processed/test"
    out_dir = "test_confusion_matrix"
    os.makedirs(out_dir, exist_ok=True)

    img_paths = sorted(glob.glob(os.path.join(test_dir, "images", "*.png")))
    n_imgs = len(img_paths)
    print(f"Found {n_imgs} test images.", flush=True)

    print("Loading U-Net model from best_unet.keras...", flush=True)
    model = load_keras_unet("best_unet.keras")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    print(f"Model loaded on {device}. Running inference...", flush=True)

    cm_pixel = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    cm_image = np.zeros((3, 3), dtype=np.int64)
    label_to_idx = {lbl: idx for idx, lbl in enumerate(IMAGE_LABELS)}

    batch_size = 16
    t0 = time.time()

    with torch.no_grad():
        for start in range(0, n_imgs, batch_size):
            batch_paths = img_paths[start:start + batch_size]
            imgs = []
            gts = []
            for p in batch_paths:
                img_rgb = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
                gt_mask = cv2.imread(
                    os.path.join(test_dir, "masks", os.path.basename(p)),
                    cv2.IMREAD_GRAYSCALE,
                )
                imgs.append((img_rgb.astype(np.float32) / 255.0).transpose(2, 0, 1))
                gts.append(gt_mask)

            x = torch.from_numpy(np.stack(imgs)).to(device)
            preds = model(x).argmax(dim=1).cpu().numpy().astype(np.uint8)
            gts_np = np.stack(gts).astype(np.uint8)

            flat_idx = gts_np.astype(np.int64).ravel() * NUM_CLASSES + preds.astype(np.int64).ravel()
            cm_pixel += np.bincount(flat_idx, minlength=NUM_CLASSES * NUM_CLASSES).reshape(NUM_CLASSES, NUM_CLASSES)

            for gt_m, pr_m in zip(gts_np, preds):
                gt_diag, _ = dominant_diagnosis(gt_m)
                pr_diag, _ = dominant_diagnosis(pr_m)
                if gt_diag in label_to_idx and pr_diag in label_to_idx:
                    cm_image[label_to_idx[gt_diag], label_to_idx[pr_diag]] += 1

            done = min(start + batch_size, n_imgs)
            elapsed = time.time() - t0
            print(f"Processed {done}/{n_imgs} images ({elapsed:.1f}s)", flush=True)

    # Save figure
    out_png = os.path.join(out_dir, "confusion_matrix_full_test.png")
    plot_confusion_matrices(cm_pixel, cm_image, out_png)

    # Build detailed text report
    eps = 1e-7
    lines = []
    hdr = "=" * 90
    lines.append(hdr)
    lines.append(f"AGRI-ROVER X - Full Test Set Confusion Matrix Report ({n_imgs} images)")
    lines.append(hdr)
    lines.append("")
    lines.append("1) Pixel-Level Confusion Matrix (Rows = Ground Truth, Cols = Predicted) [Pixel Counts]:")
    lines.append(f"{'GT \\ Pred':<16} | " + " | ".join(f"{lbl:>13}" for lbl in PIXEL_LABELS))
    lines.append("-" * 82)
    for i, lbl in enumerate(PIXEL_LABELS):
        lines.append(f"{lbl:<16} | " + " | ".join(f"{int(cm_pixel[i, j]):>13,d}" for j in range(NUM_CLASSES)))

    lines.append("")
    lines.append("2) Pixel-Level Confusion Matrix [Row-Normalized %]:")
    lines.append(f"{'GT \\ Pred':<16} | " + " | ".join(f"{lbl:>13}" for lbl in PIXEL_LABELS))
    lines.append("-" * 82)
    for i, lbl in enumerate(PIXEL_LABELS):
        rsum = max(int(cm_pixel[i].sum()), 1)
        lines.append(f"{lbl:<16} | " + " | ".join(f"{100.0 * cm_pixel[i, j] / rsum:>12.2f}%" for j in range(NUM_CLASSES)))

    lines.append("")
    lines.append("3) Image-Level Diagnosis Confusion Matrix (Rows = Ground Truth, Cols = Predicted):")
    lines.append(f"{'GT \\ Pred':<16} | " + " | ".join(f"{lbl:>13}" for lbl in IMAGE_LABELS))
    lines.append("-" * 66)
    for i, lbl in enumerate(IMAGE_LABELS):
        lines.append(f"{lbl:<16} | " + " | ".join(f"{int(cm_image[i, j]):>13d}" for j in range(3)))
    img_acc = 100.0 * np.trace(cm_image) / max(int(cm_image.sum()), 1)
    lines.append(f"Image-Level Accuracy: {int(np.trace(cm_image))}/{int(cm_image.sum())} ({img_acc:.2f}%)")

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
