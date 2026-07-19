"""
dashboard.py
-------------
Turns the raw ratio features + model prediction into a small set of
0-100 "dashboard" metrics, and draws a rounded score-card overlay
(inspired by consumer beauty-scoring apps) using only OpenCV drawing
primitives -- no extra UI framework needed.

Every metric here is backed by something we actually compute from the
landmarks (or, for skin smoothness, from pixel sharpness). Nothing is
a stand-in for a separately trained "handsomeness"/"cuteness"/"age"
model -- we don't have those, so we don't fake them.
"""

import numpy as np
import cv2


def _clamp(v, lo=0.0, hi=100.0):
    return max(lo, min(hi, v))


def compute_dashboard_metrics(ratios: dict, model_score_1to5: float, face_crop_gray=None) -> dict:
    """Returns {metric_name: (percent_0_100, short_label)} plus the overall score."""
    metrics = {}

    # Overall score: model's 1-5 prediction -> 0-100
    metrics["Overall Score"] = _clamp(model_score_1to5 / 5.0 * 100)

    # Facial symmetry: lower landmark mirror-error = higher score.
    # symmetry_error_mean is in inter-ocular-distance units; ~0.25 is a
    # loose upper bound observed across typical faces/poses.
    sym_err = ratios.get("symmetry_error_mean", 0.15)
    metrics["Facial Symmetry"] = _clamp(100 * (1 - sym_err / 0.25))

    # Proportion balance: how close the three facial thirds are to an
    # even 33/33/33 split (classical guideline).
    thirds = [ratios.get("third_upper_ratio", 1/3),
              ratios.get("third_middle_ratio", 1/3),
              ratios.get("third_lower_ratio", 1/3)]
    deviation = sum(abs(t - 1/3) for t in thirds)  # 0 = perfectly even
    metrics["Proportion Balance"] = _clamp(100 * (1 - deviation / 0.6))

    # Eye spacing: how close inter-eye gap is to one eye-width (ratio ~1.0).
    eye_ratio = ratios.get("eye_spacing_ratio", 1.0)
    metrics["Eye Spacing"] = _clamp(100 * (1 - abs(eye_ratio - 1.0) / 1.0))

    # Skin smoothness (experimental): inverse of local pixel sharpness
    # (Laplacian variance) inside the face region. Very sensitive to
    # camera quality, lighting, and compression -- treat as a rough,
    # non-medical proxy only.
    if face_crop_gray is not None and face_crop_gray.size > 0:
        lap_var = cv2.Laplacian(face_crop_gray, cv2.CV_64F).var()
        metrics["Skin Smoothness*"] = _clamp(100 * (1 - lap_var / 400))
    else:
        metrics["Skin Smoothness*"] = None

    return metrics


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

_BG = (245, 240, 235)        # card background (BGR)
_TEXT_DARK = (40, 40, 40)
_TEXT_GRAY = (120, 120, 120)
_BAR_BG = (225, 220, 215)
_ACCENT = (220, 120, 40)     # blue-purple-ish accent, BGR
_GOOD = (90, 180, 90)
_MID = (60, 170, 230)
_LOW = (60, 60, 220)


def _bar_color(pct):
    if pct is None:
        return _BAR_BG
    if pct >= 75:
        return _GOOD
    if pct >= 50:
        return _MID
    return _LOW


def _rounded_rect(img, top_left, bottom_right, color, radius=18, thickness=-1):
    x1, y1 = top_left
    x2, y2 = bottom_right
    cv2.rectangle(img, (x1 + radius, y1), (x2 - radius, y2), color, thickness)
    cv2.rectangle(img, (x1, y1 + radius), (x2, y2 - radius), color, thickness)
    for cx, cy in [(x1 + radius, y1 + radius), (x2 - radius, y1 + radius),
                   (x1 + radius, y2 - radius), (x2 - radius, y2 - radius)]:
        cv2.circle(img, (cx, cy), radius, color, thickness)


def _score_label(pct):
    if pct is None:
        return "N/A"
    if pct >= 85:
        return "Excellent"
    if pct >= 70:
        return "Very good"
    if pct >= 55:
        return "Good"
    if pct >= 40:
        return "Average"
    return "Below average"


def _card_candidates(frame_shape, face_bbox, card_size, margin):
    h, w = frame_shape[:2]
    cw, ch = card_size
    fx0, fy0, fx1, fy1 = face_bbox

    space_right = max(0, w - fx1 - margin)
    space_left = max(0, fx0 - margin)
    space_below = max(0, h - fy1 - margin)
    top_y = max(margin, min(fy0, h - ch - margin))

    return [
        ("right", space_right, (fx1 + margin, top_y), (min(cw, space_right), ch)),
        ("left", space_left, (max(margin, fx0 - margin - cw), top_y),
         (min(cw, space_left), ch)),
        ("below", space_below, (max(margin, min(fx0, w - cw - margin)), fy1 + margin),
         (min(cw, w - 2 * margin), min(ch, space_below))),
    ]


def pick_card_position(frame_shape, face_bbox, card_size=(340, 330), margin=20, min_usable=150):
    """Chooses where to place the card so it doesn't cover the detected
    face, shrinking it to fit whatever space is actually available.
    Returns (position, size) -- both should be passed to draw_dashboard.
    """
    candidates = _card_candidates(frame_shape, face_bbox, card_size, margin)
    viable = [c for c in candidates if c[1] >= min_usable]
    if viable:
        _, _, pos, size = max(viable, key=lambda c: c[1])
        return pos, size

    # No side has enough room (face fills most of the frame) -- shrink to
    # whichever side has the most space, even if tight, rather than
    # overlapping the face with a full-size card.
    _, _, pos, size = max(candidates, key=lambda c: c[1])
    size = (max(180, size[0]), max(180, size[1]))
    return pos, size


def draw_ratio_report(frame, ratios: dict, card_origin, card_size=(280, 230)):
    """Draws a styled card listing the raw classical-proportion ratios
    (not the 0-100 dashboard metrics) -- useful for the 's' report toggle."""
    x0, y0 = card_origin
    cw, ch = card_size
    x1, y1 = x0 + cw, y0 + ch

    overlay = frame.copy()
    _rounded_rect(overlay, (x0, y0), (x1, y1), _BG, radius=18)
    cv2.addWeighted(overlay, 0.90, frame, 0.10, 0, dst=frame)

    cv2.putText(frame, "Proportion Report", (x0 + 18, y0 + 32),
                cv2.FONT_HERSHEY_DUPLEX, 0.62, _TEXT_DARK, 1)
    cv2.line(frame, (x0 + 18, y0 + 42), (x1 - 18, y0 + 42), _BAR_BG, 1)

    rows = [
        ("Upper third", ratios.get("third_upper_ratio")),
        ("Middle third", ratios.get("third_middle_ratio")),
        ("Lower third", ratios.get("third_lower_ratio")),
        ("Eye spacing ratio", ratios.get("eye_spacing_ratio")),
        ("Symmetry err (mean)", ratios.get("symmetry_error_mean")),
        ("Symmetry err (max)", ratios.get("symmetry_error_max")),
        ("Mouth corner diff", ratios.get("mouth_corner_height_diff")),
        ("Lower-third ratio", ratios.get("lower_third_ratio")),
    ]

    row_y = y0 + 68
    row_gap = min(24, (ch - 80) // max(1, len(rows)))
    for label, val in rows:
        val_text = f"{val:.4f}" if val is not None else "N/A"
        cv2.putText(frame, label, (x0 + 18, row_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, _TEXT_DARK, 1)
        text_size = cv2.getTextSize(val_text, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)[0]
        cv2.putText(frame, val_text, (x1 - 18 - text_size[0], row_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, _ACCENT, 1)
        row_y += row_gap

    cv2.putText(frame, "Press 'c' to close", (x0 + 18, y1 - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.36, _TEXT_GRAY, 1)


def pick_secondary_position(frame_shape, face_bbox, primary_rect=None,
                             card_size=(280, 230), margin=20, min_usable=140):
    """Like pick_card_position, but also avoids overlapping a primary
    card rect (x0, y0, x1, y1) if one is already showing on screen.
    Tries every face-avoiding side (sorted by available space) before
    falling back to a shrunk corner placement."""
    def rects_overlap(a, b):
        ax0, ay0, ax1, ay1 = a
        bx0, by0, bx1, by1 = b
        return not (ax1 <= bx0 or ax0 >= bx1 or ay1 <= by0 or ay0 >= by1)

    candidates = _card_candidates(frame_shape, face_bbox, card_size, margin)
    candidates = sorted(candidates, key=lambda c: c[1], reverse=True)

    if primary_rect is None:
        for _, space, pos, size in candidates:
            if space >= min_usable:
                return pos, size
        _, _, pos, size = candidates[0]
        return pos, (max(180, size[0]), max(180, size[1]))

    for _, space, pos, size in candidates:
        if space < min_usable:
            continue
        rect = (pos[0], pos[1], pos[0] + size[0], pos[1] + size[1])
        if not rects_overlap(rect, primary_rect):
            return pos, size

    # nothing fits cleanly beside the face without hitting the primary
    # card -- stack below the primary card instead
    px0, py0, px1, py1 = primary_rect
    h, w = frame_shape[:2]
    cw, ch = card_size
    below_y = py1 + margin
    if below_y + min(ch, 180) <= h - margin:
        fit_h = min(ch, h - margin - below_y)
        return (max(margin, min(px0, w - cw - margin)), below_y), (cw, fit_h)

    # last resort: opposite side from the primary card, shrunk to fit
    opposite_x = margin if px0 > w // 2 else max(margin, w - cw - margin)
    return (opposite_x, margin), (min(cw, 260), min(ch, 200))


def draw_scanning_overlay(frame, elapsed, duration):
    h, w = frame.shape[:2]
    pct = max(0.0, min(1.0, elapsed / duration))
    bar_w = int(w * 0.6)
    bar_x0 = (w - bar_w) // 2
    bar_y = h - 60
    cv2.rectangle(frame, (bar_x0, bar_y), (bar_x0 + bar_w, bar_y + 14), _BAR_BG, -1)
    cv2.rectangle(frame, (bar_x0, bar_y), (bar_x0 + int(bar_w * pct), bar_y + 14), _ACCENT, -1)
    remaining = max(0, int(duration - elapsed) + 1)
    text = f"Scanning... hold still ({remaining}s)"
    text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
    cv2.putText(frame, text, ((w - text_size[0]) // 2, bar_y - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


def draw_dashboard(frame, metrics: dict, card_origin=(20, 20), card_size=(340, 330)):
    """Draws a rounded score card in the top-left (by default) of `frame`."""
    x0, y0 = card_origin
    cw, ch = card_size
    x1, y1 = x0 + cw, y0 + ch

    overlay = frame.copy()
    _rounded_rect(overlay, (x0, y0), (x1, y1), _BG, radius=20)
    cv2.addWeighted(overlay, 0.88, frame, 0.12, 0, dst=frame)

    overall = metrics.get("Overall Score")
    cv2.putText(frame, f"{overall:.0f}" if overall is not None else "--",
                (x0 + 20, y0 + 60), cv2.FONT_HERSHEY_DUPLEX, 1.6, _ACCENT, 3)
    cv2.putText(frame, _score_label(overall), (x0 + 130, y0 + 45),
                cv2.FONT_HERSHEY_DUPLEX, 0.55, _TEXT_DARK, 1)
    cv2.putText(frame, "Model Score (0-100)", (x0 + 130, y0 + 68),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, _TEXT_GRAY, 1)

    bar_y = y0 + 95
    bar_x0 = x0 + 20
    bar_w = cw - 40
    bar_h = 12
    row_gap = 42

    sub_metrics = {k: v for k, v in metrics.items() if k != "Overall Score"}
    for name, pct in sub_metrics.items():
        label = name.rstrip("*")
        cv2.putText(frame, label, (bar_x0, bar_y - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, _TEXT_DARK, 1)
        pct_text = f"{pct:.0f}%" if pct is not None else "N/A"
        text_size = cv2.getTextSize(pct_text, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)[0]
        cv2.putText(frame, pct_text, (bar_x0 + bar_w - text_size[0], bar_y - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, _TEXT_GRAY, 1)

        cv2.rectangle(frame, (bar_x0, bar_y), (bar_x0 + bar_w, bar_y + bar_h),
                      _BAR_BG, -1)
        if pct is not None:
            fill_w = int(bar_w * pct / 100)
            cv2.rectangle(frame, (bar_x0, bar_y), (bar_x0 + fill_w, bar_y + bar_h),
                          _bar_color(pct), -1)
        bar_y += row_gap

    cv2.putText(frame, "* experimental / camera-dependent",
                (x0 + 20, y0 + ch - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, _TEXT_GRAY, 1)

    return frame
