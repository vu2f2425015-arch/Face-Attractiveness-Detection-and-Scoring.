"""
live_camera.py
----------------
Opens your webcam, detects your face each frame with MediaPipe, runs the
trained model to predict a score, and shows a scan -> reveal flow with a
styled score card. Press 'r' to scan, 's' to toggle a raw-ratio report
card, 'c' to close the report card, 'q' to quit.

Usage:
    python live_camera.py --model model_full_features.joblib \
        --landmarker_model face_landmarker.task

Notes:
- Score is smoothed (rolling average) so it doesn't jitter wildly frame to
  frame -- raw single-frame predictions bounce around due to lighting,
  angle, and expression changes.
- Runs a fresh detection every frame, which uses your CPU/GPU continuously.
  If it feels laggy, use --every_n_frames 2 (or higher) to only run
  detection on every Nth frame and reuse the last result in between.
"""

import argparse
import time
from collections import deque

import cv2
import joblib
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from features import compute_ratio_features, compute_full_feature_vector, _normalize
from dashboard import (compute_dashboard_metrics, draw_dashboard, pick_card_position,
                        draw_scanning_overlay, draw_ratio_report, pick_secondary_position)


def build_feature_row(landmarks, feature_cols):
    import pandas as pd
    vec, ratio_names = compute_full_feature_vector(landmarks)
    row = dict(zip(ratio_names, vec[: len(ratio_names)]))
    lm = _normalize(landmarks).flatten()
    for i in range(len(lm) // 2):
        row[f"lm_{i}_x"] = lm[2 * i]
        row[f"lm_{i}_y"] = lm[2 * i + 1]
    return pd.DataFrame([[row[c] for c in feature_cols]], columns=feature_cols)


def draw_landmarks(frame, landmarks_px):
    for (x, y) in landmarks_px:
        cv2.circle(frame, (int(x), int(y)), 1, (0, 255, 0), -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="model_full_features.joblib")
    ap.add_argument("--landmarker_model", default="face_landmarker.task")
    ap.add_argument("--camera_index", type=int, default=0)
    ap.add_argument("--every_n_frames", type=int, default=1,
                     help="Run detection every N frames (>1 to reduce CPU load)")
    ap.add_argument("--smoothing_window", type=int, default=15,
                     help="Number of recent predictions to average for a stable score")
    ap.add_argument("--scan_duration", type=float, default=12.0,
                     help="Seconds to scan before revealing the score card")
    args = ap.parse_args()

    bundle = joblib.load(args.model)
    model, feature_cols = bundle["model"], bundle["feature_cols"]

    base_options = mp_python.BaseOptions(model_asset_path=args.landmarker_model)
    options = mp_vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_faces=1,
    )
    landmarker = mp_vision.FaceLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(args.camera_index)
    if not cap.isOpened():
        print("Could not open webcam. Try a different --camera_index (0, 1, 2...).")
        return

    STATE_IDLE, STATE_SCANNING, STATE_RESULT = "idle", "scanning", "result"
    state = STATE_IDLE

    metrics_buffer = []
    last_ratios = None
    last_face_bbox = None
    scan_start = None
    frozen_frame = None
    final_metrics = None
    final_card_pos = None
    final_card_size = None
    show_report = False

    frame_idx = 0
    start_time = time.time()

    print("Live camera started.")
    print("  'r' = start a scan (~%.0fs) and reveal your score card" % args.scan_duration)
    print("  's' = show the proportion report card, 'c' = close it")
    print("  'q' = quit")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Failed to read frame from camera.")
            break

        frame_idx += 1
        h, w = frame.shape[:2]

        if state == STATE_RESULT:
            # frame is frozen -- keep draining the camera buffer but don't
            # use new frames for display until the person rescans
            display = frozen_frame.copy()
            draw_dashboard(display, final_metrics, card_origin=final_card_pos, card_size=final_card_size)
            cv2.putText(display, "Press 'r' to scan again, 'q' to quit",
                        (20, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        else:
            display = frame.copy()
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int((time.time() - start_time) * 1000)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            if result.face_landmarks:
                lm = result.face_landmarks[0]
                landmarks = np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float64)[:468]
                ratios = compute_ratio_features(landmarks)
                last_ratios = ratios

                landmarks_px = [(p[0] * w, p[1] * h) for p in landmarks]
                draw_landmarks(display, landmarks_px)

                xs = [p[0] for p in landmarks_px]
                ys = [p[1] for p in landmarks_px]
                fx0, fx1 = max(0, int(min(xs))), min(w, int(max(xs)))
                fy0, fy1 = max(0, int(min(ys))), min(h, int(max(ys)))
                last_face_bbox = (fx0, fy0, fx1, fy1)

                if state == STATE_SCANNING:
                    x = build_feature_row(landmarks, feature_cols)
                    pred = float(model.predict(x)[0])
                    face_crop_gray = None
                    if fx1 > fx0 and fy1 > fy0:
                        face_crop_gray = cv2.cvtColor(frame[fy0:fy1, fx0:fx1], cv2.COLOR_BGR2GRAY)
                    metrics_buffer.append(compute_dashboard_metrics(ratios, pred, face_crop_gray))
            else:
                last_ratios = None
                last_face_bbox = None

            if state == STATE_IDLE:
                cv2.putText(display, "Press 'r' to scan your face (~%.0fs)" % args.scan_duration,
                            (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

            elif state == STATE_SCANNING:
                elapsed = time.time() - scan_start
                draw_scanning_overlay(display, elapsed, args.scan_duration)
                if elapsed >= args.scan_duration:
                    if metrics_buffer:
                        keys = metrics_buffer[-1].keys()
                        final_metrics = {}
                        for k in keys:
                            vals = [m[k] for m in metrics_buffer if m.get(k) is not None]
                            final_metrics[k] = sum(vals) / len(vals) if vals else None
                        frozen_frame = frame.copy()  # clean frame, no landmark dots
                        bbox = last_face_bbox or (0, 0, 0, 0)
                        final_card_pos, final_card_size = pick_card_position((h, w), bbox)
                        state = STATE_RESULT
                    else:
                        print("No face detected during scan -- try again with 'r'.")
                        state = STATE_IDLE

        if show_report and last_ratios is not None:
            bbox = last_face_bbox or (0, 0, 0, 0)
            primary_rect = None
            if state == STATE_RESULT and final_card_pos is not None:
                px0, py0 = final_card_pos
                pcw, pch = final_card_size
                primary_rect = (px0, py0, px0 + pcw, py0 + pch)
            report_pos, report_size = pick_secondary_position((h, w), bbox, primary_rect)
            draw_ratio_report(display, last_ratios, report_pos, report_size)

        cv2.imshow("Live Face Score (r=scan, s=report, c=close report, q=quit)", display)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            metrics_buffer = []
            scan_start = time.time()
            state = STATE_SCANNING
        elif key == ord("s"):
            show_report = True
        elif key == ord("c"):
            show_report = False

    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()


if __name__ == "__main__":
    main()
