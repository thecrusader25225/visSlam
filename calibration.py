#!/usr/bin/env python3
"""
Stereo calibration for a synchronized side-by-side camera.

For a near-horizontal stereo rig, the script tests the eight symmetries of the
9x9 checkerboard ordering in the RIGHT image and selects the ordering that
best agrees with the LEFT image's vertical coordinates and positive disparity.
This is a practical consistency check, not a substitute for a coded target
(ChArUco / AprilGrid) if the rig has substantial roll or the score is ambiguous.

Every accepted pair is saved to disk before calibration.
"""
import argparse
import csv
import os
from pathlib import Path

import cv2
import numpy as np


def checkerboard_symmetries(corners, rows, cols):
    """Return unique D4 reorderings for a square checkerboard."""
    grid = corners.reshape(rows, cols, 2)
    variants = []
    seen = set()
    for k in range(4):
        rotated = np.rot90(grid, k)
        for candidate in (rotated, np.fliplr(rotated)):
            arr = np.ascontiguousarray(candidate.reshape(-1, 1, 2))
            key = arr.tobytes()
            if key not in seen:
                seen.add(key)
                variants.append(arr)
    return variants


def correspondence_score(left, right):
    """
    Lower is better. Assumes a conventional, approximately level stereo rig:
    matching points should have similar y and left_x - right_x should be positive.
    """
    l = left.reshape(-1, 2)
    r = right.reshape(-1, 2)
    dy = np.abs(l[:, 1] - r[:, 1])
    disparity = l[:, 0] - r[:, 0]

    vertical = float(np.median(dy))
    disparity_mad = float(np.median(np.abs(disparity - np.median(disparity))))
    score = vertical + 0.20 * disparity_mad

    # Penalize an ordering that produces the wrong disparity direction.
    if float(np.median(disparity)) <= 0:
        score += 100.0
    return score, vertical, float(np.median(disparity)), disparity_mad


def choose_right_order(left, right, rows, cols):
    candidates = checkerboard_symmetries(right, rows, cols)
    ranked = []
    for candidate in candidates:
        score, vertical, median_disp, disp_mad = correspondence_score(left, candidate)
        ranked.append((score, vertical, median_disp, disp_mad, candidate))
    ranked.sort(key=lambda x: x[0])
    best = ranked[0]
    second_score = ranked[1][0] if len(ranked) > 1 else float("inf")
    margin = second_score - best[0]
    return best[4], best[0], best[1], best[2], margin


def main():
    p = argparse.ArgumentParser(description="Calibrate synchronized side-by-side stereo camera")
    p.add_argument("--device", default="/dev/video4")
    p.add_argument("--width", type=int, default=2560)
    p.add_argument("--height", type=int, default=800)
    p.add_argument("--fps", type=int, default=25)
    p.add_argument("--cols", type=int, default=9, help="checkerboard inner corners across")
    p.add_argument("--rows", type=int, default=9, help="checkerboard inner corners down")
    p.add_argument("--square-mm", type=float, default=18.0)
    p.add_argument("--min-pairs", type=int, default=15)
    p.add_argument("--out", default="ov9281_stereo_calibration_checked")
    p.add_argument("--max-vertical-mismatch", type=float, default=12.0,
                   help="reject a pair if median raw left/right corner y mismatch exceeds this many pixels")
    p.add_argument("--min-score-margin", type=float, default=0.5,
                   help="reject ambiguous corner-order selection if best/second score gap is smaller")
    a = p.parse_args()

    if a.rows != a.cols:
        raise SystemExit("This checkerboard symmetry check currently requires a square pattern (e.g. 9x9).")

    outdir = Path(a.out)
    pairs_dir = outdir / "captured_pairs"
    pairs_dir.mkdir(parents=True, exist_ok=True)

    pattern = (a.cols, a.rows)
    cap = cv2.VideoCapture(a.device, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {a.device}")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
    cap.set(cv2.CAP_PROP_FPS, a.fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"Camera: {w}x{h} @ {actual_fps:.1f} FPS")
    if (w, h) != (a.width, a.height) or w % 2:
        cap.release()
        raise SystemExit("Unexpected dimensions; expected side-by-side 2560x800.")

    obj = np.zeros((a.rows * a.cols, 3), np.float32)
    obj[:, :2] = np.mgrid[0:a.cols, 0:a.rows].T.reshape(-1, 2)
    obj *= a.square_mm / 1000.0

    objpoints, imgL, imgR = [], [], []
    raw_pairs = []
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-4)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE

    print(f"{a.cols}x{a.rows} INNER CORNERS.")
    print("SPACE=capture accepted pair; q=finish.")
    print("Keep cameras fixed. Move/tilt the board; cover the full image area.")
    print("Ordering check assumes a roughly level stereo rig with horizontal baseline.")
    print("If a pair is rejected as ambiguous, do not force it; change board pose.")

    cv2.namedWindow("Stereo Calibration", cv2.WINDOW_NORMAL)
    preview_size = 302

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera frame read failed.")
            break

        left, right = frame[:, :w // 2], frame[:, w // 2:]
        gl = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY) if left.ndim == 3 else left
        gr = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY) if right.ndim == 3 else right

        fl, cl = cv2.findChessboardCorners(gl, pattern, flags)
        fr, cr = cv2.findChessboardCorners(gr, pattern, flags)
        vl, vr = left.copy(), right.copy()

        if fl:
            cl = cv2.cornerSubPix(gl, cl, (11, 11), (-1, -1), criteria)
            cv2.drawChessboardCorners(vl, pattern, cl, True)
        if fr:
            cr = cv2.cornerSubPix(gr, cr, (11, 11), (-1, -1), criteria)
            cv2.drawChessboardCorners(vr, pattern, cr, True)

        ready = bool(fl and fr)
        selected = None
        score = vertical = disparity = margin = float("inf")
        if ready:
            selected, score, vertical, disparity, margin = choose_right_order(
                cl, cr, a.rows, a.cols
            )
            # Reject excessive mismatch or a genuinely ambiguous ordering.
            ready = vertical <= a.max_vertical_mismatch and margin >= a.min_score_margin
            if ready:
                cv2.drawChessboardCorners(vr, pattern, selected, True)

        small_l = cv2.resize(vl, (preview_size, preview_size), interpolation=cv2.INTER_AREA)
        small_r = cv2.resize(vr, (preview_size, preview_size), interpolation=cv2.INTER_AREA)
        preview = np.vstack((small_l, small_r))

        if not fl or not fr:
            status = f"Pairs:{len(objpoints)} L:{bool(fl)} R:{bool(fr)}"
        else:
            status = (f"Pairs:{len(objpoints)} vert:{vertical:.1f}px "
                      f"disp:{disparity:.1f}px margin:{margin:.2f}")
        color = (0, 255, 0) if ready else (0, 0, 255)
        cv2.putText(preview, status, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.34, color, 1)
        cv2.putText(preview, "SPACE capture | Q finish", (5, preview_size + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.34, color, 1)
        cv2.imshow("Stereo Calibration", preview)
        cv2.resizeWindow("Stereo Calibration", preview_size, preview_size * 2)

        key = cv2.waitKey(1) & 0xff
        if key == ord("q"):
            break
        if key == 32:
            if not (fl and fr):
                print("Rejected: checkerboard not detected in both cameras.")
                continue
            if vertical > a.max_vertical_mismatch:
                print(f"Rejected: vertical mismatch {vertical:.2f}px exceeds "
                      f"{a.max_vertical_mismatch:.2f}px.")
                continue
            if margin < a.min_score_margin:
                print(f"Rejected: corner ordering ambiguous (score margin {margin:.3f}). "
                      "Tilt/move the board and try again.")
                continue

            idx = len(objpoints) + 1
            # Save the synchronized raw halves immediately, before any calibration.
            left_path = pairs_dir / f"pair_{idx:03d}_left.png"
            right_path = pairs_dir / f"pair_{idx:03d}_right.png"
            cv2.imwrite(str(left_path), left)
            cv2.imwrite(str(right_path), right)

            objpoints.append(obj.copy())
            imgL.append(cl.copy())
            imgR.append(selected.copy())
            raw_pairs.append((left.copy(), right.copy()))
            print(f"Captured pair {idx} | vertical mismatch={vertical:.2f}px "
                  f"| disparity={disparity:.2f}px | ordering margin={margin:.2f}")

    cap.release()
    cv2.destroyAllWindows()

    if len(objpoints) < a.min_pairs:
        raise SystemExit(
            f"Only {len(objpoints)} accepted pairs; need at least {a.min_pairs}. "
            f"Captured images, if any, remain in {pairs_dir}."
        )

    size = (w // 2, h)
    print("Calibrating individual cameras...")
    rmsL, K1, D1, _, _ = cv2.calibrateCamera(objpoints, imgL, size, None, None)
    rmsR, K2, D2, _, _ = cv2.calibrateCamera(objpoints, imgR, size, None, None)

    print("Calibrating stereo pair...")
    rmsS, K1, D1, K2, D2, R, T, E, F = cv2.stereoCalibrate(
        objpoints, imgL, imgR, K1, D1, K2, D2, size,
        criteria=criteria, flags=cv2.CALIB_FIX_INTRINSIC
    )

    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        K1, D1, K2, D2, size, R, T,
        flags=cv2.CALIB_ZERO_DISPARITY, alpha=0
    )
    map1x, map1y = cv2.initUndistortRectifyMap(K1, D1, R1, P1, size, cv2.CV_32FC1)
    map2x, map2y = cv2.initUndistortRectifyMap(K2, D2, R2, P2, size, cv2.CV_32FC1)

    # Per-pair rectified vertical epipolar residuals.
    vertical_errors = []
    for i, (points_l, points_r) in enumerate(zip(imgL, imgR), start=1):
        rect_l = cv2.undistortPoints(points_l, K1, D1, R=R1, P=P1).reshape(-1, 2)
        rect_r = cv2.undistortPoints(points_r, K2, D2, R=R2, P=P2).reshape(-1, 2)
        dy = np.abs(rect_l[:, 1] - rect_r[:, 1])
        vertical_errors.append((i, float(np.sqrt(np.mean(dy ** 2))),
                                float(np.median(dy)), float(np.max(dy))))

    # Save rectified examples with horizontal guide lines.
    diagnostics_dir = outdir / "rectification_checks"
    diagnostics_dir.mkdir(parents=True, exist_ok=True)
    for i, (left_img, right_img) in enumerate(raw_pairs[:5], start=1):
        rect_l = cv2.remap(left_img, map1x, map1y, cv2.INTER_LINEAR)
        rect_r = cv2.remap(right_img, map2x, map2y, cv2.INTER_LINEAR)
        combined = np.hstack((rect_l, rect_r))
        for y in range(0, h, 40):
            cv2.line(combined, (0, y), (2 * size[0] - 1, y), (0, 255, 0), 1)
        cv2.imwrite(str(diagnostics_dir / f"rectified_pair_{i:03d}.png"), combined)

    np.savez(
        outdir / "stereo_calibration.npz",
        K1=K1, D1=D1, K2=K2, D2=D2, R=R, T=T, E=E, F=F,
        R1=R1, R2=R2, P1=P1, P2=P2, Q=Q,
        map1x=map1x, map1y=map1y, map2x=map2x, map2y=map2y,
        objpoints=np.array(objpoints, dtype=object),
        imgL=np.array(imgL, dtype=object), imgR=np.array(imgR, dtype=object),
        vertical_errors=np.array(vertical_errors, dtype=float)
    )

    csv_path = outdir / "per_pair_rectification_errors.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["pair", "vertical_rms_px", "vertical_median_px", "vertical_max_px"])
        writer.writerows(vertical_errors)

    # OpenCV convention: X_right = R * X_left + T.
    T4 = np.eye(4, dtype=np.float64)
    T4[:3, :3] = R
    T4[:3, 3] = T.reshape(3)
    yaml_path = outdir / "ov9281_stereo_calibrated.yaml"
    with yaml_path.open("w") as f:
        f.write('%YAML:1.0\n---\nFile.version: "1.0"\nCamera.type: "PinHole"\n')
        for name, K, D in (("Camera1", K1, D1), ("Camera2", K2, D2)):
            for key, val in (("fx", K[0, 0]), ("fy", K[1, 1]),
                             ("cx", K[0, 2]), ("cy", K[1, 2])):
                f.write(f"{name}.{key}: {val:.10g}\n")
            for key, val in zip(("k1", "k2", "p1", "p2", "k3"), D.reshape(-1)[:5]):
                f.write(f"{name}.{key}: {val:.10g}\n")
        f.write("Stereo.T_c1_c2: !!opencv-matrix\n   rows: 4\n   cols: 4\n   dt: f\n")
        f.write("   data: [" + ", ".join(f"{x:.10g}" for x in T4.reshape(-1)) + "]\n")
        f.write(f"Camera.width: {size[0]}\nCamera.height: {size[1]}\n")
        f.write(f"Camera.fps: {a.fps}\nCamera.RGB: 0\n")
        f.write("Stereo.ThDepth: 40.0\nORBextractor.nFeatures: 2000\n")
        f.write("ORBextractor.scaleFactor: 1.2\nORBextractor.nLevels: 8\n")
        f.write("ORBextractor.iniThFAST: 20\nORBextractor.minThFAST: 7\n")
        f.write("Viewer.KeyFrameSize: 0.05\nViewer.KeyFrameLineWidth: 1.0\n")
        f.write("Viewer.GraphLineWidth: 0.9\nViewer.PointSize: 2.0\n")
        f.write("Viewer.CameraSize: 0.08\nViewer.CameraLineWidth: 3.0\n")
        f.write("Viewer.ViewpointX: 0.0\nViewer.ViewpointY: -0.7\n")
        f.write("Viewer.ViewpointZ: -1.8\nViewer.ViewpointF: 500.0\n")

    v_rms = np.array([x[1] for x in vertical_errors])
    baseline_mm = float(np.linalg.norm(T) * 1000.0)
    print("\n=== RESULTS ===")
    print(f"Left RMS: {rmsL:.4f}px | Right RMS: {rmsR:.4f}px | Stereo RMS: {rmsS:.4f}px")
    print(f"Baseline: {baseline_mm:.2f} mm")
    print(f"Rectified vertical error: median={np.median(v_rms):.3f}px "
          f"| max pair RMS={np.max(v_rms):.3f}px")
    print(f"YAML: {yaml_path}")
    print(f"NPZ: {outdir / 'stereo_calibration.npz'}")
    print(f"Captured raw pairs: {pairs_dir}")
    print(f"Rectification previews: {diagnostics_dir}")
    print(f"Per-pair errors: {csv_path}")
    print("\nInspect the rectified previews: corresponding checkerboard corners "
          "should lie on the same horizontal guide lines.")
    print("Verify Stereo.T_c1_c2 direction against your ORB-SLAM3 Settings source "
          "before using the YAML.")


if __name__ == "__main__":
    main()
