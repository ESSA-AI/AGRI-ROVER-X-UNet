import os
import csv
import glob
import zipfile
import argparse
import requests
import cv2
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm


def download_and_extract(url, extract_dir="dataset_raw"):
    zip_path = "roboflow_dataset.zip"
    if not os.path.exists(extract_dir):
        print("[1/4] Downloading dataset from Roboflow...")
        r = requests.get(url, stream=True)
        r.raise_for_status()
        with open(zip_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
        print("[2/4] Extracting archive...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
        os.remove(zip_path)
    else:
        print("[1/4] Raw dataset folder already exists. Skipping download.")


def detect_class_ids(raw_dir):
    """Reads Roboflow _classes.csv to map pixel values accurately."""
    csv_files = glob.glob(os.path.join(raw_dir, "**", "_classes.csv"), recursive=True)
    if not csv_files:
        raise FileNotFoundError("Could not find _classes.csv in Roboflow export!")

    early_id, late_id = None, None
    with open(csv_files[0], mode="r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 2:
                continue
            val_str, name = row[0].strip(), row[1].strip().lower()
            if not val_str.isdigit():
                continue
            val = int(val_str)
            if "early" in name:
                early_id = val
            elif "late" in name:
                late_id = val

    if early_id is None or late_id is None:
        raise ValueError(f"Failed to map both diseases from _classes.csv! Found early={early_id}, late={late_id}")

    print(f"Mapped Roboflow IDs -> early_blight: {early_id}, late_blight: {late_id}")
    return early_id, late_id


def remove_shadow_pixels(img_bgr, leaf_binary, exclude_mask=None, min_shadow_area=450, min_leaf_area=100):
    """Remove exterior cast shadows and background-tinted regions without altering shadows on the leaf."""
    bg_mask = (leaf_binary == 0)
    if not np.any(bg_mask):
        return leaf_binary

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    v_channel = hsv[..., 2]
    b, g, r = cv2.split(img_bgr.astype(np.int16))
    exg = 2 * g - r - b
    chroma = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)

    # Estimate background chromaticity (a*, b*) from rembg's exterior background
    bg_a = float(np.median(lab[..., 1][bg_mask]))
    bg_b = float(np.median(lab[..., 2][bg_mask]))
    ab_dist = np.sqrt((lab[..., 1] - bg_a) ** 2 + (lab[..., 2] - bg_b) ** 2)

    # Neutral cast shadows / background pixels:
    # 1) Background-tinted low-chroma pixels (catches mid/bright grey background & shadows)
    bg_like = (ab_dist < 6.5) & (exg < 10) & (chroma <= 18) & (v_channel >= 42)
    # 2) Pitch-dark neutral cast shadows (catches very dark shadows even on tinted backgrounds)
    dark_cast = (v_channel < 42) & (exg < 15) & (chroma <= 15)

    search_region = (leaf_binary == 1)
    if exclude_mask is not None:
        search_region = search_region & (~(exclude_mask > 0))

    cand = (search_region & (bg_like | dark_cast)).astype(np.uint8)

    # Only drop large neutral regions bordering the exterior background so leaf-surface shadows stay intact
    bg_dilated = cv2.dilate(bg_mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
    n_shadow, s_labels, s_stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    remove_mask = np.zeros_like(leaf_binary, dtype=bool)
    for lbl in range(1, n_shadow):
        if s_stats[lbl, cv2.CC_STAT_AREA] >= min_shadow_area:
            comp = (s_labels == lbl)
            if np.any(comp & bg_dilated):
                remove_mask |= comp

    cleaned = np.where(remove_mask, 0, leaf_binary).astype(np.uint8)

    # Drop tiny disconnected shadow-fringe specks
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] < min_leaf_area:
            cleaned[labels == lbl] = 0

    return cleaned


def build_4class_masks(raw_dir="dataset_raw", out_dir="dataset_processed", img_size=256):
    from rembg import remove, new_session

    early_id, late_id = detect_class_ids(raw_dir)
    print("[3/4] Initializing rembg session for fast leaf extraction...")
    session = new_session("u2net")

    splits = ["train", "valid", "test"]
    for split in splits:
        split_src = os.path.join(raw_dir, split)
        if not os.path.exists(split_src):
            continue

        img_out = os.path.join(out_dir, split, "images")
        msk_out = os.path.join(out_dir, split, "masks")
        os.makedirs(img_out, exist_ok=True)
        os.makedirs(msk_out, exist_ok=True)

        image_paths = sorted(glob.glob(os.path.join(split_src, "*.jpg")) +
                             glob.glob(os.path.join(split_src, "*.png")))

        print(f"Processing split '{split}' ({len(image_paths)} images)...")
        for img_path in tqdm(image_paths):
            base_name = os.path.splitext(os.path.basename(img_path))[0]
            rf_mask_path = os.path.join(split_src, f"{base_name}_mask.png")
            if not os.path.exists(rf_mask_path):
                continue

            img_bgr = cv2.imread(img_path)
            rf_mask = cv2.imread(rf_mask_path, cv2.IMREAD_GRAYSCALE)
            if img_bgr is None or rf_mask is None:
                continue

            img_bgr = cv2.resize(img_bgr, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
            rf_mask = cv2.resize(rf_mask, (img_size, img_size), interpolation=cv2.INTER_NEAREST)

            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            leaf_alpha = remove(img_rgb, session=session, only_mask=True)
            leaf_binary = (leaf_alpha > 180).astype(np.uint8)
            any_disease = ((rf_mask == early_id) | (rf_mask == late_id)).astype(np.uint8)
            leaf_binary = remove_shadow_pixels(img_bgr, leaf_binary, exclude_mask=any_disease)
            leaf_binary = np.maximum(leaf_binary, any_disease)

            final_mask = np.zeros((img_size, img_size), dtype=np.uint8)
            final_mask[leaf_binary == 1] = 1
            final_mask[rf_mask == early_id] = 2
            final_mask[rf_mask == late_id] = 3

            cv2.imwrite(os.path.join(img_out, f"{base_name}.png"), img_bgr)
            cv2.imwrite(os.path.join(msk_out, f"{base_name}.png"), final_mask)


def run_sanity_check(out_dir="dataset_processed", check_dir="sanity_checks", num_samples=6):
    print("[4/4] Generating visual sanity checks...")
    os.makedirs(check_dir, exist_ok=True)
    img_paths = sorted(glob.glob(os.path.join(out_dir, "train", "images", "*.png")))
    if not img_paths:
        print("No processed images found for sanity check!")
        return

    indices = np.linspace(0, len(img_paths) - 1, min(num_samples, len(img_paths)), dtype=int)
    palette = np.array([
        [0, 0, 0],
        [46, 204, 113],
        [241, 196, 15],
        [231, 76, 60]
    ], dtype=np.uint8)

    all_unique = set()
    for idx_i, idx in enumerate(indices):
        img_p = img_paths[idx]
        name = os.path.basename(img_p)
        msk_p = os.path.join(out_dir, "train", "masks", name)

        img_rgb = cv2.cvtColor(cv2.imread(img_p), cv2.COLOR_BGR2RGB)
        mask = cv2.imread(msk_p, cv2.IMREAD_GRAYSCALE)
        all_unique.update(np.unique(mask).tolist())

        color_mask = palette[mask]
        overlay = cv2.addWeighted(img_rgb, 0.6, color_mask, 0.4, 0)

        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        axes[0].imshow(img_rgb)
        axes[0].set_title("Original Image")
        axes[1].imshow(color_mask)
        axes[1].set_title("Mask (G:Healthy | Y:Early | R:Late)")
        axes[2].imshow(overlay)
        axes[2].set_title("Overlay Verification")
        for ax in axes:
            ax.axis("off")

        plt.tight_layout()
        plt.savefig(os.path.join(check_dir, f"check_{idx_i+1}_{name}"), dpi=150)
        plt.close(fig)

    print(f"Sanity check complete! Verified unique pixel classes: {sorted(list(all_unique))}")
    print(f"Open '{check_dir}/' to visually inspect the 6 sample images before training.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", type=str, required=True, help="Roboflow Semantic Segmentation ZIP download URL")
    args = parser.parse_args()

    download_and_extract(args.url)
    build_4class_masks()
    run_sanity_check()
