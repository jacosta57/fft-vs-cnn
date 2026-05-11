"""
preprocess.py — Load AI-ArtBench images, extract features, save to .npz

USAGE:
    python preprocess.py --data_dir /path/to/real-ai-art --output features.npz --max_per_class 10000

EXPECTED DIRECTORY STRUCTURE (AI-ArtBench from Kaggle):
    real-ai-art/
    ├── train/
    │   ├── art_nouveau/
    │   ├── baroque/
    │   ├── ...          (10 style folders, each has real images)
    ├── train_ai/         (or similar — AI-generated images)
    │   ├── art_nouveau/
    │   ├── baroque/
    │   ├── ...
    └── test/ ...

If your structure differs, edit the REAL_DIRS / AI_DIRS lists below.

The script auto-detects the structure by scanning for directories containing
images and asking you to confirm which are "real" and which are "AI".
Alternatively, pass --real_dirs and --ai_dirs explicitly.
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

IMG_SIZE = 64
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_image_paths(root: str) -> list[str]:
    """Recursively collect all image file paths under root."""
    paths = []
    for dirpath, _, filenames in os.walk(root):
        for f in filenames:
            if Path(f).suffix.lower() in EXTENSIONS:
                paths.append(os.path.join(dirpath, f))
    return paths


def load_and_resize(path: str, size: int = IMG_SIZE) -> np.ndarray | None:
    """Load image, convert to RGB, resize. Returns HxWx3 uint8 or None on failure."""
    try:
        img = Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR)
        return np.array(img, dtype=np.uint8)
    except Exception as e:
        print(f"  [SKIP] {path}: {e}", file=sys.stderr)
        return None


def extract_pixel_features(img_rgb: np.ndarray) -> np.ndarray:
    """Grayscale → flatten → normalize to [0,1]. Returns (4096,) float32."""
    gray = np.mean(img_rgb, axis=2).astype(np.float32) / 255.0
    return gray.flatten()


def extract_fft_features(img_rgb: np.ndarray) -> np.ndarray:
    """Grayscale → 2D FFT → log magnitude → flatten. Returns (4096,) float32."""
    gray = np.mean(img_rgb, axis=2).astype(np.float32) / 255.0
    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    magnitude = np.log1p(np.abs(fshift)).astype(np.float32)
    return magnitude.flatten()


def auto_detect_dirs(data_dir: str) -> tuple[list[str], list[str]]:
    """Try to auto-detect real vs AI directories from common AI-ArtBench layouts."""
    data = Path(data_dir)

    # Layout 1: top-level "Real" and "AI" (or similar) folders
    children = sorted([d.name for d in data.iterdir() if d.is_dir()])
    print(f"Found top-level directories: {children}")

    real_keywords = {"real", "human", "artbench", "train"}
    ai_keywords = {"ai", "fake", "generated", "synthetic", "latent", "stable", "diffusion"}

    real_dirs = []
    ai_dirs = []

    for c in children:
        lower = c.lower()
        if any(k in lower for k in ai_keywords):
            ai_dirs.append(str(data / c))
        elif any(k in lower for k in real_keywords):
            real_dirs.append(str(data / c))

    if not real_dirs or not ai_dirs:
        print("\n[!] Could not auto-detect real vs AI directories.")
        print("    Pass --real_dirs and --ai_dirs explicitly.")
        print(f"    Available: {children}")
        sys.exit(1)

    print(f"  Real dirs: {[Path(d).name for d in real_dirs]}")
    print(f"  AI dirs:   {[Path(d).name for d in ai_dirs]}")
    return real_dirs, ai_dirs


def main():
    parser = argparse.ArgumentParser(description="Preprocess AI-ArtBench for classical ML")
    parser.add_argument("--data_dir", type=str, required=True, help="Root dataset directory")
    parser.add_argument("--output", type=str, default="features.npz", help="Output .npz path")
    parser.add_argument("--max_per_class", type=int, default=10000,
                        help="Max images per class (real/AI) to keep balanced")
    parser.add_argument("--real_dirs", nargs="+", default=None,
                        help="Explicit directories containing real images")
    parser.add_argument("--ai_dirs", nargs="+", default=None,
                        help="Explicit directories containing AI images")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    np.random.seed(args.seed)

    # --- Resolve directories ---
    if args.real_dirs and args.ai_dirs:
        real_dirs, ai_dirs = args.real_dirs, args.ai_dirs
    else:
        real_dirs, ai_dirs = auto_detect_dirs(args.data_dir)

    # --- Collect paths ---
    print("\nCollecting image paths...")
    real_paths = []
    for d in real_dirs:
        real_paths.extend(collect_image_paths(d))
    ai_paths = []
    for d in ai_dirs:
        ai_paths.extend(collect_image_paths(d))

    print(f"  Found {len(real_paths)} real images, {len(ai_paths)} AI images")

    # --- Balance and subsample ---
    n = min(len(real_paths), len(ai_paths), args.max_per_class)
    print(f"  Using {n} per class ({2*n} total)")
    real_paths = list(np.random.choice(real_paths, size=n, replace=False))
    ai_paths = list(np.random.choice(ai_paths, size=n, replace=False))

    all_paths = real_paths + ai_paths
    labels = np.array([0]*n + [1]*n, dtype=np.int32)  # 0=real, 1=AI

    # --- Extract features ---
    print("\nExtracting features...")
    pixel_features = []
    fft_features = []
    rgb_images = []
    valid_labels = []
    valid_paths = []

    for i, path in enumerate(all_paths):
        if (i + 1) % 1000 == 0 or i == 0:
            print(f"  [{i+1}/{len(all_paths)}]")
        img = load_and_resize(path)
        if img is None:
            continue
        pixel_features.append(extract_pixel_features(img))
        fft_features.append(extract_fft_features(img))
        rgb_images.append(img)
        valid_labels.append(labels[i])
        valid_paths.append(path)

    X_pixel = np.array(pixel_features, dtype=np.float32)
    X_fft = np.array(fft_features, dtype=np.float32)
    X_rgb = np.array(rgb_images, dtype=np.uint8)
    y = np.array(valid_labels, dtype=np.int32)
    paths = np.array(valid_paths, dtype=object)

    print(f"\nFinal dataset: {len(y)} images")
    print(f"  X_pixel: {X_pixel.shape}")
    print(f"  X_fft:   {X_fft.shape}")
    print(f"  X_rgb:   {X_rgb.shape}")
    print(f"  y:       {y.shape} (real={np.sum(y==0)}, AI={np.sum(y==1)})")

    # --- Train/val/test split (70/15/15) ---
    X_pixel_train, X_pixel_temp, y_train, y_temp = train_test_split(
        X_pixel, y, test_size=0.30, random_state=args.seed, stratify=y
    )
    X_pixel_val, X_pixel_test, y_val, y_test = train_test_split(
        X_pixel_temp, y_temp, test_size=0.50, random_state=args.seed, stratify=y_temp
    )

    X_fft_train, X_fft_temp = train_test_split(
        X_fft, test_size=0.30, random_state=args.seed, stratify=y
    )[:2]
    X_fft_val, X_fft_test = train_test_split(
        X_fft_temp, test_size=0.50, random_state=args.seed, stratify=y_temp
    )[:2]

    X_rgb_train, X_rgb_temp = train_test_split(
        X_rgb, test_size=0.30, random_state=args.seed, stratify=y
    )[:2]
    X_rgb_val, X_rgb_test = train_test_split(
        X_rgb_temp, test_size=0.50, random_state=args.seed, stratify=y_temp
    )[:2]

    paths_train, paths_temp = train_test_split(
       paths, test_size=0.30, random_state=args.seed, stratify=y
   )[:2]
    paths_val, paths_test = train_test_split(
       paths_temp, test_size=0.50, random_state=args.seed, stratify=y_temp
   )[:2]

    print(f"\nSplits: train={len(y_train)}, val={len(y_val)}, test={len(y_test)}")

    # --- Save ---
    np.savez_compressed(
        args.output,
        X_pixel_train=X_pixel_train, X_pixel_val=X_pixel_val, X_pixel_test=X_pixel_test,
        X_fft_train=X_fft_train, X_fft_val=X_fft_val, X_fft_test=X_fft_test,
        X_rgb_train=X_rgb_train, X_rgb_val=X_rgb_val, X_rgb_test=X_rgb_test,
        y_train=y_train, y_val=y_val, y_test=y_test,
        paths_test=paths_test,
    )
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()