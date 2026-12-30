import os
import csv
import glob
import hashlib
import zipfile
import argparse
from collections import defaultdict
import requests
import cv2
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm


VALID_IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def _list_raw_images(split_src):
    if not os.path.isdir(split_src):
        return []
    return sorted(
        os.path.join(split_src, fname)
        for fname in os.listdir(split_src)
        if os.path.isfile(os.path.join(split_src, fname))
        and os.path.splitext(fname)[1].lower() in VALID_IMAGE_EXTS
        and not fname.lower().endswith("_mask.png")
    )


def _file_md5(path, chunk_size=65536):
    digest = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def check_data_leakage(raw_dir="dataset_raw"):
    """Inspect raw splits for cross-split base ID overlap, MD5 duplicates, and train+valid repeats."""
    print("[2.5/4] Running data-leakage audit on raw dataset splits...")
    splits = ["train", "valid", "test"]
    split_base_ids = {}
    base_id_to_splits = defaultdict(set)
    md5_to_splits = defaultdict(set)
    train_valid_base_counts = defaultdict(int)

    for split in splits:
        split_src = os.path.join(raw_dir, split)
        img_paths = _list_raw_images(split_src)
        ids = set()
        for img_path in img_paths:
            base_id = os.path.basename(img_path).split(".rf.")[0]
            ids.add(base_id)
            base_id_to_splits[base_id].add(split)
            md5_to_splits[_file_md5(img_path)].add(split)
            if split in ("train", "valid"):
                train_valid_base_counts[base_id] += 1
        split_base_ids[split] = ids
        print(f"  Split '{split}': {len(img_paths)} raw images, {len(ids)} unique base IDs")

    cross_split_base_ids = sorted(bid for bid, sset in base_id_to_splits.items() if len(sset) > 1)
    cross_split_md5s = sorted(h for h, sset in md5_to_splits.items() if len(sset) > 1)
    train_valid_repeated_ids = sorted(bid for bid, cnt in train_valid_base_counts.items() if cnt > 1)
    train_valid_extra_copies = sum(cnt - 1 for cnt in train_valid_base_counts.values() if cnt > 1)

    print(f"  (a) Cross-split base IDs:                    {len(cross_split_base_ids)}")
    print(f"  (b) Cross-split identical files (MD5):       {len(cross_split_md5s)}")
    print(
        f"  (c) Repeated base IDs within train + valid:  {len(train_valid_repeated_ids)} "
        f"({train_valid_extra_copies} extra copies)"
    )

    if cross_split_base_ids:
        print(
            f"  [WARNING] Detected {len(cross_split_base_ids)} base ID(s) appearing across multiple splits! "
            f"Examples: {cross_split_base_ids[:5]}"
        )
    if cross_split_md5s:
        print(
            f"  [WARNING] Detected {len(cross_split_md5s)} byte-identical image file(s) (MD5) shared across splits!"
        )
    if train_valid_repeated_ids:
        print(
            f"  [WARNING] Detected {len(train_valid_repeated_ids)} repeated base ID(s) inside train + valid "
            f"(possible pre-augmented duplicates). Ensure StratifiedGroupKFold is used during CV. "
            f"Examples: {train_valid_repeated_ids[:5]}"
        )

    return {
        "cross_split_base_ids": cross_split_base_ids,
        "cross_split_md5s": cross_split_md5s,
        "train_valid_repeated_ids": train_valid_repeated_ids,
        "train_valid_extra_copies": train_valid_extra_copies,
    }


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

        image_paths = _list_raw_images(split_src)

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

            img_bgr = cv2.resize(img_bgr, (img_size, img_size), interpolation=cv2.INTER_AREA)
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
    print("[4/4] Generating visual sanity checks and inspecting all processed splits...")
    os.makedirs(check_dir, exist_ok=True)
    allowed_values = {0, 1, 2, 3}
    class_labels = {0: "Background", 1: "Healthy", 2: "early_blight", 3: "late_blight"}
    splits = ["train", "valid", "test"]
    found_any = False
    sample_split = None
    sample_img_paths = []

    for split in splits:
        img_paths = sorted(glob.glob(os.path.join(out_dir, split, "images", "*.png")))
        if not img_paths:
            continue
        found_any = True
        if sample_split is None:
            sample_split = split
            sample_img_paths = img_paths

        empty_masks = 0
        split_unique = set()
        class_pixel_counts = defaultdict(int)
        total_pixels = 0
        checked_images = 0

        for img_p in img_paths:
            name = os.path.basename(img_p)
            msk_p = os.path.join(out_dir, split, "masks", name)
            mask = cv2.imread(msk_p, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                print(f"  [WARNING] Split '{split}': failed to read mask '{msk_p}'")
                continue
            checked_images += 1
            n_leaf = int(((mask == 1) | (mask == 2) | (mask == 3)).sum())
            if n_leaf == 0:
                empty_masks += 1

            vals, cnts = np.unique(mask, return_counts=True)
            for v, c in zip(vals.tolist(), cnts.tolist()):
                split_unique.add(int(v))
                class_pixel_counts[int(v)] += int(c)
            total_pixels += int(mask.size)

        print(f"  Split '{split}': {checked_images}/{len(img_paths)} masks checked | empty masks (n_leaf==0): {empty_masks}")
        print(f"    Unique pixel values: {sorted(split_unique)}")
        unexpected = sorted(split_unique - allowed_values)
        if unexpected:
            print(f"    [WARNING] Unexpected pixel values outside {{0, 1, 2, 3}}: {unexpected}")
        if total_pixels > 0:
            dist_parts = []
            for cls_id in (0, 1, 2, 3):
                pct = 100.0 * class_pixel_counts.get(cls_id, 0) / total_pixels
                dist_parts.append(f"{cls_id}:{class_labels[cls_id]}={pct:.2f}%")
            print(f"    Pixel distribution:  " + " | ".join(dist_parts))

    if not found_any:
        print("No processed images found for sanity check!")
        return

    indices = np.linspace(0, len(sample_img_paths) - 1, min(num_samples, len(sample_img_paths)), dtype=int)
    palette = np.array([
        [0, 0, 0],
        [46, 204, 113],
        [241, 196, 15],
        [231, 76, 60]
    ], dtype=np.uint8)

    for idx_i, idx in enumerate(indices):
        img_p = sample_img_paths[idx]
        name = os.path.basename(img_p)
        msk_p = os.path.join(out_dir, sample_split, "masks", name)

        img_bgr = cv2.imread(img_p)
        mask = cv2.imread(msk_p, cv2.IMREAD_GRAYSCALE)
        if img_bgr is None or mask is None:
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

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

    print(f"Sanity check complete! Open '{check_dir}/' to visually inspect sample images from '{sample_split}' before training.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", type=str, required=True, help="Roboflow Semantic Segmentation ZIP download URL")
    args = parser.parse_args()

    download_and_extract(args.url)
    check_data_leakage()
    build_4class_masks()
    run_sanity_check()
