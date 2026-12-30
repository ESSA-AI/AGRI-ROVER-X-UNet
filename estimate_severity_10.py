import argparse
import glob
import os

import cv2
import numpy as np

from test_10_images import (
    classify_severity_stage,
    load_keras_unet,
    select_10_diverse_test_images,
)


def compute_pixel_counts(mask):
    n_bg = int((mask == 0).sum())
    n_h = int((mask == 1).sum())
    n_e = int((mask == 2).sum())
    n_l = int((mask == 3).sum())
    n_leaf = n_h + n_e + n_l
    return n_bg, n_h, n_e, n_l, n_leaf


def compute_regression_metrics(gt_sevs, pr_sevs):
    gt_arr = np.asarray(gt_sevs, dtype=np.float64)
    pr_arr = np.asarray(pr_sevs, dtype=np.float64)
    diff = pr_arr - gt_arr
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    bias = float(np.mean(diff))
    ss_res = float(np.sum(diff ** 2))
    ss_tot = float(np.sum((gt_arr - np.mean(gt_arr)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0.0 else float("nan")
    return mae, rmse, bias, r2


def parse_args():
    parser = argparse.ArgumentParser(description="AGRI-ROVER X - Disease Severity Estimation (10-Sample & Full Test Set)")
    parser.add_argument("--model", type=str, default="best_unet.keras", help="Path to saved Keras .keras model")
    parser.add_argument("--test-dir", type=str, default="dataset_processed/test", help="Path to processed test split")
    parser.add_argument("--out-dir", type=str, default="test_10_results", help="Output directory for severity reports")
    parser.add_argument("--batch-size", type=int, default=16, help="Inference batch size")
    return parser.parse_args()


def main():
    args = parse_args()
    test_dir = args.test_dir
    out_dir = args.out_dir
    batch_size = max(1, args.batch_size)
    os.makedirs(out_dir, exist_ok=True)

    img_paths = sorted(glob.glob(os.path.join(test_dir, "images", "*.png")))
    if not img_paths:
        raise FileNotFoundError(f"No test images found under '{test_dir}/images'.")

    model = load_keras_unet(args.model)

    # Batched TensorFlow NHWC inference across the entire test set
    counts_by_name = {}
    for start in range(0, len(img_paths), batch_size):
        batch_paths = img_paths[start:start + batch_size]
        imgs = []
        gt_masks = []
        names = []
        for p in batch_paths:
            name = os.path.basename(p)
            msk_p = os.path.join(test_dir, "masks", name)
            img_bgr = cv2.imread(p)
            if img_bgr is None:
                raise FileNotFoundError(f"Failed to read image: '{p}'")
            gt_mask = cv2.imread(msk_p, cv2.IMREAD_GRAYSCALE)
            if gt_mask is None:
                raise FileNotFoundError(f"Failed to read mask: '{msk_p}'")
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            imgs.append(img_rgb.astype(np.float32) / 255.0)
            gt_masks.append(gt_mask)
            names.append(name)

        x = np.stack(imgs, axis=0)  # (B, H, W, 3)
        preds = np.argmax(model.predict(x, verbose=0), axis=-1).astype(np.uint8)
        for name, gt_m, pr_m in zip(names, gt_masks, preds):
            counts_by_name[name] = (
                compute_pixel_counts(gt_m),
                compute_pixel_counts(pr_m),
            )

    # 1. 10-image diverse subset report
    selected = select_10_diverse_test_images(test_dir)
    lines_10 = []
    hdr_10 = "=" * 124
    lines_10.append(hdr_10)
    lines_10.append(f"AGRI-ROVER X - Disease Severity Estimation on {len(selected)} Test Images ({os.path.basename(args.model)})")
    lines_10.append(hdr_10)
    lines_10.append(
        f"{'#':<2} | {'GT Label':<12} | {'LeafPx(Pr)':>10} | {'HealthyPx':>9} | {'EarlyPx':>7} | {'LatePx':>7} | "
        f"{'Early%':>6} | {'Late%':>6} | {'PredSev%':>8} | {'GTSev%':>7} | {'AbsErr':>6} | {'Stage (Pred)':<14}"
    )
    lines_10.append("-" * 124)

    abs_errors_10 = []
    stage_matches_10 = 0
    no_leaf_count_10 = 0

    for idx, (gt_tag, fname) in enumerate(selected, start=1):
        if fname not in counts_by_name:
            raise FileNotFoundError(f"Selected image '{fname}' was not found in '{test_dir}/images'.")
        (_, gt_h, gt_e, gt_l, gt_leaf), (_, pr_h, pr_e, pr_l, pr_leaf) = counts_by_name[fname]

        if gt_leaf == 0:
            gt_sev_str = "   N/A "
            gt_stage = "No Leaf"
        else:
            gt_sev = 100.0 * (gt_e + gt_l) / gt_leaf
            gt_sev_str = f"{gt_sev:6.2f}%"
            gt_stage = classify_severity_stage(gt_sev)

        if pr_leaf == 0:
            pr_e_str = "  N/A "
            pr_l_str = "  N/A "
            pr_sev_str = "   N/A  "
            pr_stage = "No Leaf"
        else:
            pr_sev = 100.0 * (pr_e + pr_l) / pr_leaf
            pr_e_pct = 100.0 * pr_e / pr_leaf
            pr_l_pct = 100.0 * pr_l / pr_leaf
            pr_e_str = f"{pr_e_pct:5.2f}%"
            pr_l_str = f"{pr_l_pct:5.2f}%"
            pr_sev_str = f"{pr_sev:7.2f}%"
            pr_stage = classify_severity_stage(pr_sev)

        if gt_leaf == 0 or pr_leaf == 0:
            no_leaf_count_10 += 1
            abs_err_str = "  N/A "
        else:
            abs_err = abs(pr_sev - gt_sev)
            abs_errors_10.append(abs_err)
            abs_err_str = f"{abs_err:5.2f}%"
            if gt_stage == pr_stage:
                stage_matches_10 += 1

        lines_10.append(
            f"{idx:<2} | {gt_tag:<12} | {pr_leaf:>10,d} | {pr_h:>9,d} | {pr_e:>7,d} | {pr_l:>7,d} | "
            f"{pr_e_str} | {pr_l_str} | {pr_sev_str} | {gt_sev_str} | {abs_err_str} | {pr_stage:<14}"
        )

    valid_10 = len(abs_errors_10)
    lines_10.append("-" * 124)
    lines_10.append(f"Valid Images Evaluated:                  {valid_10}/{len(selected)} (no_leaf_count={no_leaf_count_10})")
    if valid_10 > 0:
        lines_10.append(f"Mean Absolute Error (MAE) of Severity %: {float(np.mean(abs_errors_10)):.2f}%")
        lines_10.append(
            f"Severity Stage Agreement (Pred vs GT):   {stage_matches_10}/{valid_10} "
            f"({100.0 * stage_matches_10 / valid_10:.1f}%)"
        )
    else:
        lines_10.append("Mean Absolute Error (MAE) of Severity %: N/A (no valid leaf pairs)")
        lines_10.append("Severity Stage Agreement (Pred vs GT):   N/A (no valid leaf pairs)")
    lines_10.append(hdr_10)

    report_10 = "\n".join(lines_10)
    print(report_10, flush=True)

    out_path_10 = os.path.join(out_dir, "severity_10_report.txt")
    with open(out_path_10, "w", encoding="utf-8") as f:
        f.write(report_10 + "\n")
    print(f"Saved severity report to '{out_path_10}'.", flush=True)

    # 2. Full test set severity evaluation report
    gt_sevs_full = []
    pr_sevs_full = []
    stage_matches_full = 0
    no_leaf_count_full = 0

    for name in sorted(counts_by_name.keys()):
        (_, _, gt_e, gt_l, gt_leaf), (_, _, pr_e, pr_l, pr_leaf) = counts_by_name[name]
        if gt_leaf == 0 or pr_leaf == 0:
            no_leaf_count_full += 1
            continue
        gt_sev = 100.0 * (gt_e + gt_l) / gt_leaf
        pr_sev = 100.0 * (pr_e + pr_l) / pr_leaf
        gt_sevs_full.append(gt_sev)
        pr_sevs_full.append(pr_sev)
        if classify_severity_stage(gt_sev) == classify_severity_stage(pr_sev):
            stage_matches_full += 1

    total_full = len(counts_by_name)
    valid_full = len(gt_sevs_full)
    lines_full = []
    hdr_full = "=" * 86
    lines_full.append(hdr_full)
    lines_full.append(f"AGRI-ROVER X - Full Test Set Severity Evaluation ({os.path.basename(args.model)})")
    lines_full.append(hdr_full)
    lines_full.append(f"Total Test Images:                  {total_full}")
    lines_full.append(f"Valid Images (gt_leaf>0 & pr_leaf>0): {valid_full}")
    lines_full.append(f"Excluded No-Leaf Images (no_leaf_count): {no_leaf_count_full}")
    lines_full.append("-" * 86)
    if valid_full > 0:
        mae, rmse, bias, r2 = compute_regression_metrics(gt_sevs_full, pr_sevs_full)
        stage_acc = 100.0 * stage_matches_full / valid_full
        r2_str = f"{r2:.4f}" if not np.isnan(r2) else "N/A"
        lines_full.append(f"MAE (Mean Absolute Error):          {mae:.4f}%")
        lines_full.append(f"RMSE (Root Mean Squared Error):     {rmse:.4f}%")
        lines_full.append(f"Signed Bias (mean(pred - gt)):      {bias:+.4f}%")
        lines_full.append(f"R^2 (Coefficient of Determination): {r2_str}")
        lines_full.append(f"Severity Stage Agreement Accuracy:  {stage_matches_full}/{valid_full} ({stage_acc:.2f}%)")
    else:
        lines_full.append("No valid images with non-zero leaf pixels in both GT and prediction.")
    lines_full.append(hdr_full)

    report_full = "\n".join(lines_full)
    print("\n" + report_full, flush=True)

    out_path_full = os.path.join(out_dir, "severity_full_test_report.txt")
    with open(out_path_full, "w", encoding="utf-8") as f:
        f.write(report_full + "\n")
    print(f"Saved full test severity report to '{out_path_full}'.", flush=True)


if __name__ == "__main__":
    main()
