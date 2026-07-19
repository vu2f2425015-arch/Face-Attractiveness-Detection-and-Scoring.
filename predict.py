"""
predict.py
-----------
Run the trained model on a single new photo. Prints both:
  - the predicted score
  - a plain-language classical-proportion report (thirds, eye spacing,
    symmetry, lower-third ratio, face shape) -- descriptive, not a
    pass/fail judgment.

Usage:
    python predict.py --image someone.jpg --model model_full_features.joblib \
        --landmarker_model face_landmarker.task
"""

import argparse

import joblib
import numpy as np

from features import LandmarkExtractor, compute_ratio_features, compute_full_feature_vector


def describe(ratios: dict) -> str:
    lines = []

    u, m, lo = ratios["third_upper_ratio"], ratios["third_middle_ratio"], ratios["third_lower_ratio"]
    lines.append(
        f"Facial thirds (forehead-proxy/brow/nose/chin): "
        f"{u:.0%} / {m:.0%} / {lo:.0%} "
        f"(classical guideline is roughly even, ~33% each; note the forehead "
        f"segment uses a mesh landmark, not the true hairline, so it tends to "
        f"read shorter than the real upper third)."
    )

    es = ratios["eye_spacing_ratio"]
    lines.append(
        f"Eye spacing: inter-eye gap is {es:.2f}x average eye width "
        f"(classical guideline is ~1.0)."
    )

    sym = ratios["symmetry_error_mean"]
    lines.append(
        f"Bilateral symmetry: mean left/right landmark deviation is {sym:.3f} "
        f"(in inter-ocular-distance units; 0 = perfect mirror symmetry). "
        f"Mouth-corner height difference: {ratios['mouth_corner_height_diff']:.3f}."
    )

    lt = ratios["lower_third_ratio"]
    lines.append(
        f"Lower-third ratio (chin-to-mouth vs nose-to-mouth): {lt:.2f} "
        f"(classical guideline is ~2.0)."
    )

    jc = ratios["jaw_to_cheek_ratio"]
    lw = ratios["length_to_width_ratio"]
    if lw > 1.5:
        shape = "oblong/elongated"
    elif jc > 0.95:
        shape = "square/round (jaw close to cheekbone width)"
    elif jc < 0.8:
        shape = "heart/diamond-leaning (jaw notably narrower than cheekbones)"
    else:
        shape = "oval (moderate length-to-width, jaw somewhat narrower than cheekbones)"
    lines.append(
        f"Face shape (approximate): {shape}. "
        f"jaw-to-cheek width ratio={jc:.2f}, length-to-width ratio={lw:.2f}."
    )

    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--landmarker_model", default="face_landmarker.task")
    args = ap.parse_args()

    extractor = LandmarkExtractor(model_path=args.landmarker_model)
    landmarks = extractor.get_landmarks(args.image)
    extractor.close()

    if landmarks is None:
        print("No face detected in the image.")
        return

    ratios = compute_ratio_features(landmarks)
    print("=== Classical Proportion Report ===")
    print(describe(ratios))
    print("(Descriptive only -- not a validated measure of attractiveness; "
          "beauty standards vary by culture, era, and individual taste.)\n")

    bundle = joblib.load(args.model)
    model, feature_cols = bundle["model"], bundle["feature_cols"]

    vec, ratio_names = compute_full_feature_vector(landmarks)
    full_row = dict(zip(ratio_names, vec[: len(ratio_names)]))
    # landmark columns, in the same order features.py produced them
    from features import _normalize
    lm = _normalize(landmarks).flatten()
    for i in range(len(lm) // 2):
        full_row[f"lm_{i}_x"] = lm[2 * i]
        full_row[f"lm_{i}_y"] = lm[2 * i + 1]

    x = np.array([[full_row[c] for c in feature_cols]])
    pred = model.predict(x)[0]
    print(f"Predicted beauty score (1-5 scale, model-learned): {pred:.2f}")


if __name__ == "__main__":
    main()
