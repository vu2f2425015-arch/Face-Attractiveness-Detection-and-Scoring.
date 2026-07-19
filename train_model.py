"""
train_model.py
----------------
Trains a facial-beauty-score regressor on top of the MediaPipe-derived
features produced by extract_dataset_features.py, using the official
SCUT-FBP5500 train/test split for one fold (matches the paper's
evaluation protocol: Pearson correlation, MAE, RMSE).

Trains two models for comparison:
  - "ratios": only the ~18 interpretable classical-proportion features
  - "full":   ratios + the full normalized landmark cloud (936 extra dims)

Usage:
    python train_model.py --features features.csv \
        --train_list SCUT-FBP5500-Database-Release-master/data/1/train_1.txt \
        --test_list  SCUT-FBP5500-Database-Release-master/data/1/test_1.txt
"""

import argparse

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error
import lightgbm as lgb
import joblib

RATIO_FEATURE_NAMES = [
    "third_upper_ratio", "third_middle_ratio", "third_lower_ratio",
    "eye_spacing_ratio",
    "symmetry_error_mean", "symmetry_error_max", "mouth_corner_height_diff",
    "lower_third_ratio",
    "jaw_to_cheek_ratio", "length_to_width_ratio",
    "mouth_width_ratio", "nose_width_proxy", "chin_to_face_length",
]


def load_split(list_path: str) -> set:
    names = set()
    with open(list_path) as f:
        for line in f:
            line = line.strip()
            if line:
                names.add(line.rsplit(" ", 1)[0])
    return names


def evaluate(y_true, y_pred, label: str):
    pc, _ = pearsonr(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    print(f"[{label}]  Pearson={pc:.4f}   MAE={mae:.4f}   RMSE={rmse:.4f}")
    return pc, mae, rmse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--train_list", required=True)
    ap.add_argument("--test_list", required=True)
    ap.add_argument("--out_prefix", default="model")
    args = ap.parse_args()

    df = pd.read_csv(args.features)
    train_names = load_split(args.train_list)
    test_names = load_split(args.test_list)

    train_df = df[df["filename"].isin(train_names)]
    test_df = df[df["filename"].isin(test_names)]
    print(f"Train: {len(train_df)}  Test: {len(test_df)}")

    landmark_cols = [c for c in df.columns if c.startswith("lm_")]
    full_feature_cols = RATIO_FEATURE_NAMES + landmark_cols

    results = {}
    for label, cols in [("ratios_only", RATIO_FEATURE_NAMES),
                         ("full_features", full_feature_cols)]:
        X_train, y_train = train_df[cols].values, train_df["score"].values
        X_test, y_test = test_df[cols].values, test_df["score"].values

        model = lgb.LGBMRegressor(
            n_estimators=500,
            learning_rate=0.03,
            num_leaves=31,
            min_child_samples=10,
            random_state=42,
        )
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        results[label] = evaluate(y_test, preds, label)
        joblib.dump({"model": model, "feature_cols": cols},
                     f"{args.out_prefix}_{label}.joblib")

    print("\nSaved models:",
          [f"{args.out_prefix}_{k}.joblib" for k in results])


if __name__ == "__main__":
    main()
