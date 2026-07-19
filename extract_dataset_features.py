"""
extract_dataset_features.py
----------------------------
Walks the SCUT-FBP5500 dataset (Images/ + train_N.txt/test_N.txt label
files), runs the landmark extractor on every image, and writes one row
per image to features.csv: filename, score, ratio features, and the
raw normalized landmark vector.

Usage:
    python extract_dataset_features.py \
        --images_dir /path/to/SCUT-FBP5500/Images \
        --labels_dir /path/to/SCUT-FBP5500-Database-Release-master/data/1 \
        --model_path face_landmarker.task \
        --out features.csv
"""

import argparse
import csv
import os
import sys

from features import LandmarkExtractor, compute_full_feature_vector


def load_labels(labels_dir: str) -> dict:
    """Reads train_N.txt and test_N.txt (same fold) into {filename: score}."""
    labels = {}
    for fname in os.listdir(labels_dir):
        if fname.startswith(("train_", "test_")) and fname.endswith(".txt"):
            with open(os.path.join(labels_dir, fname)) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    img_name, score = line.rsplit(" ", 1)
                    labels[img_name] = float(score)
    return labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_dir", required=True)
    ap.add_argument("--labels_dir", required=True,
                     help="folder containing train_N.txt / test_N.txt for one fold")
    ap.add_argument("--model_path", default="face_landmarker.task")
    ap.add_argument("--out", default="features.csv")
    args = ap.parse_args()

    labels = load_labels(args.labels_dir)
    print(f"Loaded {len(labels)} labeled filenames.")

    extractor = LandmarkExtractor(model_path=args.model_path)

    header_written = False
    n_ok, n_failed = 0, 0
    failed_files = []

    with open(args.out, "w", newline="") as f_out:
        writer = None
        for img_name, score in labels.items():
            img_path = os.path.join(args.images_dir, img_name)
            if not os.path.exists(img_path):
                n_failed += 1
                failed_files.append(img_name)
                continue

            landmarks = extractor.get_landmarks(img_path)
            if landmarks is None:
                n_failed += 1
                failed_files.append(img_name)
                continue

            vec, ratio_names = compute_full_feature_vector(landmarks)

            if not header_written:
                landmark_cols = [f"lm_{i}_{ax}" for i in range(468) for ax in ("x", "y")]
                cols = ["filename", "score"] + ratio_names + landmark_cols
                writer = csv.writer(f_out)
                writer.writerow(cols)
                header_written = True

            writer.writerow([img_name, score] + list(vec))
            n_ok += 1
            if n_ok % 500 == 0:
                print(f"  processed {n_ok} images...")

    extractor.close()
    print(f"\nDone. {n_ok} images written to {args.out}, {n_failed} failed/skipped.")
    if failed_files:
        with open("failed_files.txt", "w") as f:
            f.write("\n".join(failed_files))
        print(f"Failed filenames logged to failed_files.txt")


if __name__ == "__main__":
    sys.exit(main())
