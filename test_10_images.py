import io
import os
import sys
import glob
import types
import zipfile

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Allow pyfive to import cleanly when numcodecs is unavailable (Keras .h5 weights do not use Fletcher32)
if "numcodecs" not in sys.modules:
    _nc = types.ModuleType("numcodecs")
    _nc.Fletcher32 = lambda: None
    sys.modules["numcodecs"] = _nc

import pyfive


IMG_SIZE = 256
NUM_CLASSES = 4
CLASS_NAMES = {
    0: "Background",
    1: "Healthy Leaf",
    2: "early_blight",
    3: "late_blight",
}
PALETTE = np.array([
    [0, 0, 0],        # 0: Background (Black)
    [46, 204, 113],   # 1: Healthy Leaf (Green)
    [241, 196, 15],   # 2: early_blight (Yellow)
    [231, 76, 60],    # 3: late_blight (Red)
], dtype=np.uint8)


class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c, eps=1e-3)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c, eps=1e-3)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        return x


class FullUNet(nn.Module):
    """Exact PyTorch mirror of AGRI_ROVER_X_Full_UNet from train_unet.py."""

    def __init__(self):
        super().__init__()
        self.c1 = ConvBlock(3, 64)
        self.c2 = ConvBlock(64, 128)
        self.c3 = ConvBlock(128, 256)
        self.c4 = ConvBlock(256, 512)
        self.b = ConvBlock(512, 1024)
        self.c5 = ConvBlock(1024 + 512, 512)
        self.c6 = ConvBlock(512 + 256, 256)
        self.c7 = ConvBlock(256 + 128, 128)
        self.c8 = ConvBlock(128 + 64, 64)
        self.out = nn.Conv2d(64, NUM_CLASSES, 1, bias=True)

    def forward(self, x):
        c1 = self.c1(x)
        c2 = self.c2(F.max_pool2d(c1, 2))
        c3 = self.c3(F.max_pool2d(c2, 2))
        c4 = self.c4(F.max_pool2d(c3, 2))
        b = self.b(F.max_pool2d(c4, 2))

        u4 = torch.cat([F.interpolate(b, scale_factor=2, mode="bilinear", align_corners=False), c4], dim=1)
        c5 = self.c5(u4)
        u3 = torch.cat([F.interpolate(c5, scale_factor=2, mode="bilinear", align_corners=False), c3], dim=1)
        c6 = self.c6(u3)
        u2 = torch.cat([F.interpolate(c6, scale_factor=2, mode="bilinear", align_corners=False), c2], dim=1)
        c7 = self.c7(u2)
        u1 = torch.cat([F.interpolate(c7, scale_factor=2, mode="bilinear", align_corners=False), c1], dim=1)
        c8 = self.c8(u1)
        return F.softmax(self.out(c8), dim=1)


def load_keras_unet(keras_path="best_unet.keras"):
    with zipfile.ZipFile(keras_path, "r") as zf:
        h5_bytes = zf.read("model.weights.h5")

    f = pyfive.File(io.BytesIO(h5_bytes))
    layers_grp = f["layers"]

    def kname(base, idx):
        return base if idx == 0 else f"{base}_{idx}"

    def load_conv(pt_conv, keras_name):
        v = layers_grp[keras_name]["vars"]
        w = v["0"][:].transpose(3, 2, 0, 1).copy()
        pt_conv.weight.data.copy_(torch.from_numpy(w))
        if "1" in v:
            b = v["1"][:].copy()
            pt_conv.bias.data.copy_(torch.from_numpy(b))

    def load_bn(pt_bn, keras_name):
        v = layers_grp[keras_name]["vars"]
        pt_bn.weight.data.copy_(torch.from_numpy(v["0"][:].copy()))
        pt_bn.bias.data.copy_(torch.from_numpy(v["1"][:].copy()))
        pt_bn.running_mean.data.copy_(torch.from_numpy(v["2"][:].copy()))
        pt_bn.running_var.data.copy_(torch.from_numpy(v["3"][:].copy()))

    model = FullUNet()
    blocks = [model.c1, model.c2, model.c3, model.c4, model.b, model.c5, model.c6, model.c7, model.c8]
    for bi, blk in enumerate(blocks):
        load_conv(blk.conv1, kname("conv2d", 2 * bi))
        load_bn(blk.bn1, kname("batch_normalization", 2 * bi))
        load_conv(blk.conv2, kname("conv2d", 2 * bi + 1))
        load_bn(blk.bn2, kname("batch_normalization", 2 * bi + 1))
    load_conv(model.out, "conv2d_18")
    return model.eval()


def select_10_diverse_test_images(test_dir="dataset_processed/test"):
    msk_paths = sorted(glob.glob(os.path.join(test_dir, "masks", "*.png")))
    healthy, early, late = [], [], []
    for mp in msk_paths:
        m = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
        c1 = int((m == 1).sum())
        c2 = int((m == 2).sum())
        c3 = int((m == 3).sum())
        name = os.path.basename(mp)
        if c2 == 0 and c3 == 0:
            healthy.append((name, c1))
        elif c2 >= c3 and c2 > 0:
            early.append((name, c2))
        elif c3 > 0:
            late.append((name, c3))

    healthy.sort(key=lambda x: x[1])
    early.sort(key=lambda x: x[1])
    late.sort(key=lambda x: x[1])

    selected = []
    # 3 healthy (20%, 50%, 80% percentiles)
    for frac in [0.2, 0.5, 0.8]:
        selected.append(("Healthy", healthy[int(frac * (len(healthy) - 1))][0]))
    # 4 early blight (15%, 40%, 65%, 90% percentiles)
    for frac in [0.15, 0.40, 0.65, 0.90]:
        selected.append(("Early Blight", early[int(frac * (len(early) - 1))][0]))
    # 3 late blight (20%, 55%, 85% percentiles)
    for frac in [0.20, 0.55, 0.85]:
        selected.append(("Late Blight", late[int(frac * (len(late) - 1))][0]))

    return selected


def classify_severity_stage(sev_pct):
    if sev_pct < 0.5:
        return "Healthy (None)"
    if sev_pct < 10.0:
        return "Mild"
    if sev_pct <= 25.0:
        return "Moderate"
    return "Severe"


def compute_severity_stats(mask):
    n_h = int((mask == 1).sum())
    n_e = int((mask == 2).sum())
    n_l = int((mask == 3).sum())
    n_leaf = n_h + n_e + n_l
    denom = max(n_leaf, 1)
    early_pct = 100.0 * n_e / denom
    late_pct = 100.0 * n_l / denom
    total_sev = 100.0 * (n_e + n_l) / denom
    return {
        "n_h": n_h,
        "n_e": n_e,
        "n_l": n_l,
        "n_leaf": n_leaf,
        "early_pct": early_pct,
        "late_pct": late_pct,
        "sev_pct": total_sev,
        "stage": classify_severity_stage(total_sev),
    }


def dominant_diagnosis(mask):
    c1 = int((mask == 1).sum())
    c2 = int((mask == 2).sum())
    c3 = int((mask == 3).sum())
    leaf_total = c1 + c2 + c3
    if leaf_total == 0:
        return "No Leaf", 0.0
    if c2 == 0 and c3 == 0:
        return "Healthy", 0.0
    # Consider dominant disease if present (>0.5% of leaf or largest disease class)
    dis_pct = 100.0 * (c2 + c3) / leaf_total
    if dis_pct < 0.5:
        return "Healthy", dis_pct
    if c2 >= c3:
        return "Early Blight", 100.0 * c2 / leaf_total
    return "Late Blight", 100.0 * c3 / leaf_total


def main():
    test_dir = "dataset_processed/test"
    out_dir = "test_10_results"
    samples_dir = os.path.join(out_dir, "samples")
    os.makedirs(samples_dir, exist_ok=True)

    print("Loading U-Net model from best_unet.keras...")
    model = load_keras_unet("best_unet.keras")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    print(f"Model loaded successfully on {device}.")

    selected = select_10_diverse_test_images(test_dir)
    print(f"Selected {len(selected)} test images.")

    tp_tot = {c: 0 for c in [1, 2, 3]}
    fp_tot = {c: 0 for c in [1, 2, 3]}
    fn_tot = {c: 0 for c in [1, 2, 3]}
    eps = 1e-7

    report_lines = []
    header = "=" * 100
    report_lines.append(header)
    report_lines.append("AGRI-ROVER X - U-Net Evaluation on 10 Test Images (best_unet.keras)")
    report_lines.append(header)
    report_lines.append(
        f"{'#':<2} | {'GT Label':<12} | {'Pred Label':<12} | {'PixAcc':>7} | "
        f"{'LeafIoU':>7} | {'DisIoU':>7} | {'DisF1':>7} | {'GT Dis%':>7} | {'Pr Dis%':>7} | Image"
    )
    report_lines.append("-" * 100)

    vis_rows = []
    per_image_correct = 0

    with torch.no_grad():
        for idx, (gt_tag, fname) in enumerate(selected, start=1):
            img_path = os.path.join(test_dir, "images", fname)
            msk_path = os.path.join(test_dir, "masks", fname)

            img_bgr = cv2.imread(img_path)
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            gt_mask = cv2.imread(msk_path, cv2.IMREAD_GRAYSCALE)

            inp = torch.from_numpy(
                (img_rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
            ).to(device)
            probs = model(inp)[0].cpu().numpy()  # (4, H, W)
            pred_mask = np.argmax(probs, axis=0).astype(np.uint8)

            pix_acc = float((pred_mask == gt_mask).mean())

            # Leaf-wide IoU (classes 1+2+3 combined vs bg) and per-class TP/FP/FN
            yt_leaf = gt_mask > 0
            yp_leaf = pred_mask > 0
            leaf_inter = np.logical_and(yt_leaf, yp_leaf).sum()
            leaf_union = np.logical_or(yt_leaf, yp_leaf).sum()
            leaf_iou = float(leaf_inter / (leaf_union + eps))

            # Disease metrics for this image (for whichever disease is present in GT or Pred)
            yt_dis = gt_mask >= 2
            yp_dis = pred_mask >= 2
            d_tp = int(np.logical_and(yt_dis, yp_dis).sum())
            d_fp = int(np.logical_and(~yt_dis, yp_dis).sum())
            d_fn = int(np.logical_and(yt_dis, ~yp_dis).sum())
            if (d_tp + d_fp + d_fn) == 0:
                dis_iou_str = "  N/A  "
                dis_f1_str = "  N/A  "
            else:
                dis_iou = d_tp / (d_tp + d_fp + d_fn + eps)
                dis_f1 = (2 * d_tp) / (2 * d_tp + d_fp + d_fn + eps)
                dis_iou_str = f"{dis_iou:7.4f}"
                dis_f1_str = f"{dis_f1:7.4f}"

            for c in [1, 2, 3]:
                yt = gt_mask == c
                yp = pred_mask == c
                tp_tot[c] += int(np.logical_and(yt, yp).sum())
                fp_tot[c] += int(np.logical_and(~yt, yp).sum())
                fn_tot[c] += int(np.logical_and(yt, ~yp).sum())

            gt_diag, _ = dominant_diagnosis(gt_mask)
            pr_diag, _ = dominant_diagnosis(pred_mask)
            gt_sev_info = compute_severity_stats(gt_mask)
            pr_sev_info = compute_severity_stats(pred_mask)
            gt_dis_pct = gt_sev_info["sev_pct"]
            pr_dis_pct = pr_sev_info["sev_pct"]
            if gt_diag == pr_diag:
                per_image_correct += 1

            short_name = fname[:45] + "..." if len(fname) > 48 else fname
            report_lines.append(
                f"{idx:<2} | {gt_diag:<12} | {pr_diag:<12} | {pix_acc:7.4f} | "
                f"{leaf_iou:7.4f} | {dis_iou_str} | {dis_f1_str} | {gt_dis_pct:6.2f}% | {pr_dis_pct:6.2f}% | {short_name}"
            )

            gt_color = PALETTE[gt_mask]
            pr_color = PALETTE[pred_mask]
            overlay = cv2.addWeighted(img_rgb, 0.55, pr_color, 0.45, 0)

            vis_rows.append((idx, gt_diag, pr_diag, pix_acc, gt_sev_info, pr_sev_info, img_rgb, gt_color, pr_color, overlay, fname))

            # Save individual sample comparison with severity numbers on the PNG
            fig, axes = plt.subplots(1, 4, figsize=(14.5, 4.4))
            fig.suptitle(
                f"Test #{idx}  |  Predicted Severity: {pr_dis_pct:.2f}% "
                f"(Early: {pr_sev_info['early_pct']:.2f}%, Late: {pr_sev_info['late_pct']:.2f}%)  |  "
                f"GT Severity: {gt_dis_pct:.2f}%  |  Stage: {pr_sev_info['stage']}",
                fontsize=11.5,
                fontweight="bold",
                y=0.98,
            )
            titles = [
                f"Input ({gt_diag})",
                f"Ground Truth (Sev: {gt_dis_pct:.2f}%)",
                f"Prediction ({pr_diag})",
                f"Overlay (Acc: {pix_acc*100:.1f}%)",
            ]
            for p_idx, (ax, im, t) in enumerate(zip(axes, [img_rgb, gt_color, pr_color, overlay], titles)):
                ax.imshow(im)
                ax.set_title(t, fontsize=10.5, pad=6)
                ax.axis("off")
                if p_idx == 1:
                    ax.text(
                        8, 244, f"GT Sev: {gt_dis_pct:.2f}%",
                        color="white", fontsize=9.5, fontweight="bold", va="bottom",
                        bbox=dict(boxstyle="round,pad=0.25", facecolor="black", alpha=0.75, edgecolor="#cccccc", linewidth=0.8),
                    )
                elif p_idx == 2:
                    ax.text(
                        8, 244, f"Pred Sev: {pr_dis_pct:.2f}%",
                        color="#ffeb3b" if pr_dis_pct >= 0.5 else "#2ecc71",
                        fontsize=9.5, fontweight="bold", va="bottom",
                        bbox=dict(boxstyle="round,pad=0.25", facecolor="black", alpha=0.75, edgecolor="#cccccc", linewidth=0.8),
                    )
                elif p_idx == 3:
                    ax.text(
                        8, 244, f"{pr_sev_info['stage']} ({pr_dis_pct:.2f}%)",
                        color="white", fontsize=9.5, fontweight="bold", va="bottom",
                        bbox=dict(boxstyle="round,pad=0.25", facecolor="black", alpha=0.75, edgecolor="#cccccc", linewidth=0.8),
                    )

            legend_patches = [
                mpatches.Patch(color=np.array([0, 0, 0]) / 255.0, label="Background"),
                mpatches.Patch(color=np.array([46, 204, 113]) / 255.0, label="Healthy Leaf"),
                mpatches.Patch(color=np.array([241, 196, 15]) / 255.0, label="Early Blight"),
                mpatches.Patch(color=np.array([231, 76, 60]) / 255.0, label="Late Blight"),
            ]
            fig.legend(handles=legend_patches, loc="lower center", ncol=4, fontsize=9, frameon=True, bbox_to_anchor=(0.5, 0.01))
            plt.tight_layout(rect=[0.0, 0.07, 1.0, 0.92])
            plt.savefig(os.path.join(samples_dir, f"test_{idx:02d}_{gt_diag.lower().replace(' ', '_')}.png"), dpi=140, bbox_inches="tight", pad_inches=0.14)
            plt.close(fig)

    report_lines.append("-" * 100)
    report_lines.append(f"Image-Level Diagnosis Match: {per_image_correct}/10 ({per_image_correct*10:.0f}%)")
    report_lines.append("")
    report_lines.append("Aggregate Pixel-Level Metrics Across 10 Test Images:")
    report_lines.append(f"{'Class Name':<18} | {'IoU':>10} | {'F1-Score':>10} | {'Precision':>10} | {'Recall':>10}")
    report_lines.append("-" * 78)

    metrics_per_cls = {}
    for c in [1, 2, 3]:
        iou = tp_tot[c] / (tp_tot[c] + fp_tot[c] + fn_tot[c] + eps)
        f1 = (2 * tp_tot[c]) / (2 * tp_tot[c] + fp_tot[c] + fn_tot[c] + eps)
        prec = tp_tot[c] / (tp_tot[c] + fp_tot[c] + eps)
        rec = tp_tot[c] / (tp_tot[c] + fn_tot[c] + eps)
        metrics_per_cls[c] = (iou, f1, prec, rec)
        report_lines.append(f"{CLASS_NAMES[c]:<18} | {iou:>10.4f} | {f1:>10.4f} | {prec:>10.4f} | {rec:>10.4f}")

    report_lines.append("-" * 78)
    d_iou = np.mean([metrics_per_cls[2][0], metrics_per_cls[3][0]])
    d_f1 = np.mean([metrics_per_cls[2][1], metrics_per_cls[3][1]])
    d_prec = np.mean([metrics_per_cls[2][2], metrics_per_cls[3][2]])
    d_rec = np.mean([metrics_per_cls[2][3], metrics_per_cls[3][3]])
    report_lines.append(f"{'Mean (Diseases)':<18} | {d_iou:>10.4f} | {d_f1:>10.4f} | {d_prec:>10.4f} | {d_rec:>10.4f}")

    all_iou = np.mean([metrics_per_cls[c][0] for c in [1, 2, 3]])
    all_f1 = np.mean([metrics_per_cls[c][1] for c in [1, 2, 3]])
    all_prec = np.mean([metrics_per_cls[c][2] for c in [1, 2, 3]])
    all_rec = np.mean([metrics_per_cls[c][3] for c in [1, 2, 3]])
    report_lines.append(f"{'Mean (All Leaf)':<18} | {all_iou:>10.4f} | {all_f1:>10.4f} | {all_prec:>10.4f} | {all_rec:>10.4f}")
    report_lines.append(header)

    report_text = "\n".join(report_lines)
    print("\n" + report_text)

    report_path = os.path.join(out_dir, "test_10_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text + "\n")

    # Build combined 10-row summary grid
    fig, axes = plt.subplots(10, 4, figsize=(13, 28))
    col_titles = ["Input Image", "Ground Truth Mask", "U-Net Prediction", "Prediction Overlay"]
    for c_idx, ct in enumerate(col_titles):
        axes[0, c_idx].set_title(ct, fontsize=12, fontweight="bold", pad=10)

    for r_idx, (idx, gt_diag, pr_diag, pix_acc, gt_sev_info, pr_sev_info, img_rgb, gt_color, pr_color, overlay, _) in enumerate(vis_rows):
        imgs = [img_rgb, gt_color, pr_color, overlay]
        for c_idx, im in enumerate(imgs):
            ax = axes[r_idx, c_idx]
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            if c_idx == 1:
                ax.text(8, 244, f"GT Sev: {gt_sev_info['sev_pct']:.2f}%", color="white", fontsize=8.5, fontweight="bold", va="bottom",
                        bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.75))
            elif c_idx == 2:
                ax.text(8, 244, f"Pred Sev: {pr_sev_info['sev_pct']:.2f}%", color="#ffeb3b" if pr_sev_info["sev_pct"] >= 0.5 else "#2ecc71",
                        fontsize=8.5, fontweight="bold", va="bottom", bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.75))
            elif c_idx == 3:
                ax.text(8, 244, f"{pr_sev_info['stage']} ({pr_sev_info['sev_pct']:.2f}%)", color="white", fontsize=8.5, fontweight="bold", va="bottom",
                        bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.75))
        axes[r_idx, 0].set_ylabel(
            f"#{idx}\nGT: {gt_diag} ({gt_sev_info['sev_pct']:.1f}%)\nPred: {pr_diag} ({pr_sev_info['sev_pct']:.1f}%)\nStage: {pr_sev_info['stage']}\nAcc: {pix_acc*100:.1f}%",
            fontsize=8.5, rotation=0, labelpad=62, va="center"
        )

    legend_patches = [
        mpatches.Patch(color=np.array([0, 0, 0]) / 255.0, label="Background"),
        mpatches.Patch(color=np.array([46, 204, 113]) / 255.0, label="Healthy Leaf"),
        mpatches.Patch(color=np.array([241, 196, 15]) / 255.0, label="Early Blight"),
        mpatches.Patch(color=np.array([231, 76, 60]) / 255.0, label="Late Blight"),
    ]
    fig.legend(handles=legend_patches, loc="upper center", ncol=4, fontsize=11, frameon=True, bbox_to_anchor=(0.5, 0.995))
    plt.tight_layout(rect=[0.04, 0.0, 1.0, 0.985])
    grid_path = os.path.join(out_dir, "summary_10_images.png")
    plt.savefig(grid_path, dpi=140)
    plt.close(fig)
    print(f"\nSaved summary grid to '{grid_path}' and report to '{report_path}'.")


if __name__ == "__main__":
    main()
