"""
features.py
------------
Turns a face photo into a fixed-length, scale/rotation-invariant feature
vector using MediaPipe's Face Landmarker (468 3D landmarks).

Two feature groups are produced:
  1. Hand-crafted classical-proportion ratios (interpretable, ~20 numbers)
  2. The full normalized landmark cloud (468 x 2 = 936 numbers), for models
     that want more signal than the hand-crafted ratios alone.

Requires the Face Landmarker model file. Download once:
    wget -O face_landmarker.task \
      https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
(URL is also on the MediaPipe docs page for Face Landmarker.)
"""

import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

# ---------------------------------------------------------------------------
# Canonical MediaPipe Face Mesh landmark indices we care about.
# Reference: https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/
#            python/solutions/face_mesh_connections.py  (468-point topology)
# ---------------------------------------------------------------------------
IDX = {
    # eyes (outer corner, inner corner) -- "left"/"right" are the SUBJECT's
    # left/right, which is mirrored in image space
    "right_eye_outer": 33,
    "right_eye_inner": 133,
    "left_eye_inner": 362,
    "left_eye_outer": 263,
    # eyebrows (mid-brow point)
    "right_brow_mid": 105,
    "left_brow_mid": 334,
    # nose
    "nose_tip": 1,
    "nose_base": 2,       # columella base, used as "eyebrow-to-nose" boundary
    "nose_bridge_top": 168,
    # mouth
    "mouth_right": 61,
    "mouth_left": 291,
    "mouth_top": 13,
    "mouth_bottom": 14,
    # chin / jaw
    "chin": 152,
    "jaw_right": 234,     # approx right cheek/jaw width point
    "jaw_left": 454,      # approx left cheek/jaw width point
    # forehead proxy (mesh does not cover the actual hairline)
    "forehead_top": 10,
    # cheekbone width proxies
    "cheek_right": 234,
    "cheek_left": 454,
}


class LandmarkExtractor:
    def __init__(self, model_path: str = "face_landmarker.task"):
        base_options = mp_python.BaseOptions(model_asset_path=model_path)
        options = mp_vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=1,
        )
        self.landmarker = mp_vision.FaceLandmarker.create_from_options(options)

    def get_landmarks(self, image_path: str):
        """Returns an (468, 3) numpy array of (x, y, z) in normalized image
        coordinates, or None if no face was detected."""
        mp_image = mp.Image.create_from_file(image_path)
        result = self.landmarker.detect(mp_image)
        if not result.face_landmarks:
            return None
        lm = result.face_landmarks[0]
        arr = np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float64)
        # FaceLandmarker returns 478 points (468 face mesh + 10 iris points).
        # This module's IDX table and flattened feature size assume the
        # standard 468-point topology, so drop the extra iris landmarks.
        return arr[:468]

    def close(self):
        self.landmarker.close()


def _normalize(landmarks: np.ndarray) -> np.ndarray:
    """Center on the inter-ocular midpoint, rotate so the eye-line is
    horizontal, and scale by inter-ocular distance. Returns (468, 2)."""
    pts = landmarks[:, :2].copy()

    r_out = pts[IDX["right_eye_outer"]]
    r_in = pts[IDX["right_eye_inner"]]
    l_in = pts[IDX["left_eye_inner"]]
    l_out = pts[IDX["left_eye_outer"]]
    right_eye_center = (r_out + r_in) / 2
    left_eye_center = (l_out + l_in) / 2

    # translate so inter-ocular midpoint is origin
    mid = (right_eye_center + left_eye_center) / 2
    pts -= mid

    # rotate so the eye line is horizontal
    delta = left_eye_center - right_eye_center
    angle = np.arctan2(delta[1], delta[0])
    c, s = np.cos(-angle), np.sin(-angle)
    rot = np.array([[c, -s], [s, c]])
    pts = pts @ rot.T

    # scale by inter-ocular distance (post-rotation, this is just x-extent)
    inter_ocular = np.linalg.norm((left_eye_center - right_eye_center))
    if inter_ocular < 1e-8:
        inter_ocular = 1e-8
    pts /= inter_ocular

    return pts


def compute_ratio_features(landmarks: np.ndarray) -> dict:
    """Computes classical-proportion-style ratios from raw landmarks.
    Returns a dict so features stay labeled/inspectable."""
    p = _normalize(landmarks)

    def d(a, b):
        return float(np.linalg.norm(p[IDX[a]] - p[IDX[b]]))

    def y(name):
        return float(p[IDX[name]][1])

    feats = {}

    # --- 1. Facial thirds (forehead is a proxy; mesh has no true hairline) ---
    top = y("forehead_top")
    brow = (y("right_brow_mid") + y("left_brow_mid")) / 2
    nose_base = y("nose_base")
    chin = y("chin")
    third1 = brow - top          # forehead proxy -> brow
    third2 = nose_base - brow    # brow -> nose base
    third3 = chin - nose_base    # nose base -> chin
    total_thirds = third1 + third2 + third3 + 1e-8
    feats["third_upper_ratio"] = third1 / total_thirds
    feats["third_middle_ratio"] = third2 / total_thirds
    feats["third_lower_ratio"] = third3 / total_thirds

    # --- 2. Eye spacing vs eye width ("one eye-width apart" guideline) ---
    eye_gap = d("right_eye_inner", "left_eye_inner")
    right_eye_width = d("right_eye_outer", "right_eye_inner")
    left_eye_width = d("left_eye_outer", "left_eye_inner")
    avg_eye_width = (right_eye_width + left_eye_width) / 2 + 1e-8
    feats["eye_spacing_ratio"] = eye_gap / avg_eye_width  # ~1.0 = classical ideal

    # --- 3. Bilateral symmetry (mirror right-side points, compare to left) ---
    # Uses the vertical midline (x=0 after normalization) as the axis.
    pairs = [
        ("right_eye_outer", "left_eye_outer"),
        ("right_eye_inner", "left_eye_inner"),
        ("right_brow_mid", "left_brow_mid"),
        ("jaw_right", "jaw_left"),
        ("cheek_right", "cheek_left"),
    ]
    sym_errors = []
    for r_key, l_key in pairs:
        rp, lp = p[IDX[r_key]], p[IDX[l_key]]
        mirrored_r = np.array([-rp[0], rp[1]])
        sym_errors.append(np.linalg.norm(mirrored_r - lp))
    feats["symmetry_error_mean"] = float(np.mean(sym_errors))
    feats["symmetry_error_max"] = float(np.max(sym_errors))

    mouth_r, mouth_l = p[IDX["mouth_right"]], p[IDX["mouth_left"]]
    feats["mouth_corner_height_diff"] = float(abs(mouth_r[1] - mouth_l[1]))

    # --- 4. Lower-third ratio: chin-to-mouth vs nose-to-mouth ---
    mouth_y = (mouth_r[1] + mouth_l[1]) / 2
    nose_to_mouth = mouth_y - nose_base
    chin_to_mouth = chin - mouth_y
    feats["lower_third_ratio"] = chin_to_mouth / (nose_to_mouth + 1e-8)  # ~2.0 classical

    # --- 5. Face-shape descriptors (jaw width, cheekbone width, face length) ---
    jaw_width = d("jaw_right", "jaw_left")
    cheek_width = d("cheek_right", "cheek_left")
    face_length = chin - top
    feats["jaw_to_cheek_ratio"] = jaw_width / (cheek_width + 1e-8)
    feats["length_to_width_ratio"] = face_length / (cheek_width + 1e-8)

    # --- extra shape signals useful for a regressor beyond the classical 5 ---
    feats["mouth_width_ratio"] = d("mouth_right", "mouth_left") / avg_eye_width
    feats["nose_width_proxy"] = d("right_eye_inner", "left_eye_inner")  # already have as eye_gap
    feats["chin_to_face_length"] = chin_to_mouth / (face_length + 1e-8)

    return feats


def compute_full_feature_vector(landmarks: np.ndarray) -> np.ndarray:
    """Ratio features + flattened normalized landmark cloud, concatenated
    into one vector for models that want the extra raw shape signal."""
    ratio_feats = compute_ratio_features(landmarks)
    ratio_vec = np.array(list(ratio_feats.values()), dtype=np.float64)
    landmark_vec = _normalize(landmarks).flatten()  # 936 values
    return np.concatenate([ratio_vec, landmark_vec]), list(ratio_feats.keys())
