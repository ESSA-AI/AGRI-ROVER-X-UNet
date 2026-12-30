import os
import cv2
import numpy as np
import torch

from test_10_images import (
    load_keras_unet,
    select_10_diverse_test_images,
)


def classify_severity_stage(sev_pct):
    if sev_pct < 0.5:
        return "Healthy (None)"
    if sev_pct < 10.0:
        return "Mild"
    if sev_pct <= 25.0:
        return "Moderate"
    return "Severe"


def compute_pixel_counts(mask):
    n_bg = int((mask == 0).sum())
    n_h = int((mask == 1).sum())
    n_e = int((mask == 2).sum())
    n_l = int((mask == 3).sum())
    n_leaf = n_h + n_e + n_l
    return n_bg, n_h, n_e, n_l, n_leaf


def main():
    test_dir = "dataset_processed/test"
    out_dir = "test_10_results"
    os.makedirs(out_dir, exist_ok=True)

    model = load_keras_unet("best_unet.keras")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    selected = select_10_diverse_test_images(test_dir)

    lines = []
    hdr = "=" * 124
    lines.append(hdr)
    lines.append("AGRI-ROVER X - Disease Severity Estimation on 10 Test Images")
    lines.append(hdr)
    lines.append(
        f"{'#':<2} | {'GT Label':<12} | {'LeafPx(Pr)':>10} | {'HealthyPx':>9} | {'EarlyPx':>7} | {'LatePx':>7} | "
        f"{'Early%':>6} | {'Late%':>6} | {'PredSev%':>8} | {'GTSev%':>7} | {'AbsErr':>6} | {'Stage (Pred)':<14}"
    )
    lines.append("-" * 124)

    abs_errors = []
    stage_matches = 0

    with torch.no_grad():
        for idx, (gt_tag, fname) in enumerate(selected, start=1):
            img_path = os.path.join(test_dir, "images", fname)
            msk_path = os.path.join(test_dir, "masks", fname)

            img_rgb = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
            gt_mask = cv2.imread(msk_path, cv2.IMREAD_GRAYSCALE)

            inp = torch.from_numpy(
                (img_rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
            ).to(device)
            pred_mask = model(inp)[0].argmax(dim=0).cpu().numpy().astype(np.uint8)

            _, gt_h, gt_e, gt_l, gt_leaf = compute_pixel_counts(gt_mask)
            _, pr_h, pr_e, pr_l, pr_leaf = compute_pixel_counts(pred_mask)

            gt_sev = 100.0 * (gt_e + gt_l) / max(gt_leaf, 1)
            pr_sev = 100.0 * (pr_e + pr_l) / max(pr_leaf, 1)
            pr_e_pct = 100.0 * pr_e / max(pr_leaf, 1)
            pr_l_pct = 100.0 * pr_l / max(pr_leaf, 1)
            abs_err = abs(pr_sev - gt_sev)
            abs_errors.append(abs_err)

            gt_stage = classify_severity_stage(gt_sev)
            pr_stage = classify_severity_stage(pr_sev)
            if gt_stage == pr_stage:
                stage_matches += 1

            lines.append(
                f"{idx:<2} | {gt_tag:<12} | {pr_leaf:>10,d} | {pr_h:>9,d} | {pr_e:>7,d} | {pr_l:>7,d} | "
                f"{pr_e_pct:5.2f}% | {pr_l_pct:5.2f}% | {pr_sev:7.2f}% | {gt_sev:6.2f}% | {abs_err:5.2f}% | {pr_stage:<14}"
            )

    lines.append("-" * 124)
    lines.append(f"Mean Absolute Error (MAE) of Severity %: {np.mean(abs_errors):.2f}%")
    lines.append(f"Severity Stage Agreement (Pred vs GT):   {stage_matches}/10 ({stage_matches*10}%)")
    lines.append(hdr)

    report = "\n".join(lines)
    print(report, flush=True)

    out_path = os.path.join(out_dir, "severity_10_report.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(f"Saved severity report to '{out_path}'.", flush=True)


if __name__ == "__main__":
    main()
