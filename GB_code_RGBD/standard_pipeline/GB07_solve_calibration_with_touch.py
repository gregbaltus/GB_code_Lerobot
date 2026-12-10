#!/usr/bin/env python3
"""
GB07_solve_calibration_with_touch.py

Fits (camera_to_robot, hoe-tip offset) from the human-confirmed touch data
captured by GB06_capture_touch_calibration.py, using the EXACT same
alternating-least-squares + outlier-trimming solve as
GB02_solve_calibration.py (copied, not cross-imported -- matches this
project's convention of self-contained GB_code_* scripts; see e.g. the
archived GB05's own docstring for the same reasoning).

The only thing that differs from GB02 is the DATA SOURCE: instead of an
automated white-blob tip detector finding the hoe tip in a photo (fragile
near bright edges, as CALIBRATION_METHOD.md documents), each touch sample's
"camera point" is simply the pixel you clicked (known exactly, no
detection needed), and its "FK pose" was recorded at the moment you
confirmed the real tip was physically touching that spot.

Reports THREE fits so you can compare before deciding what to use:
  1. Touch data alone.
  2. The original GB01 vision-based captured_frames/ data alone (for
     reference -- same numbers GB02 already reports).
  3. Both combined.

Does NOT overwrite the live oakd_to_robot.npy / hoe_tip_offset.npy --
saves to oakd_to_robot_touch.npy / hoe_tip_offset_touch.npy (touch-only
fit) instead. Promote them manually (rename over the live files) once
you've reviewed the residuals and tried them with GB03/GB04 -- this
session can't validate them live, so it shouldn't make that call for you.

Run with: /home/gregory/miniconda3/envs/lerobot/bin/python GB07_solve_calibration_with_touch.py
"""
import os

import cv2
import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
TOUCH_DIR = os.path.join(THIS_DIR, "captured_touch_poses")
TOUCH_PIXELS_PATH = os.path.join(TOUCH_DIR, "touch_pixels.npy")
VISION_FRAMES_DIR = os.path.join(THIS_DIR, "captured_frames")

INTRINSICS_PATH = os.path.join(THIS_DIR, "oakd_intrinsics.npy")

OUTPUT_OAKD_TO_ROBOT_PATH = os.path.join(THIS_DIR, "oakd_to_robot_touch.npy")
OUTPUT_HOE_TIP_OFFSET_PATH = os.path.join(THIS_DIR, "hoe_tip_offset_touch.npy")

DEPTH_PATCH_RADIUS_PX = 4

# Same TIP_PIXELS the original vision-based dataset used (see GB02's own
# docstring for how these were found and verified) -- kept here, copied,
# so this script can report the "vision alone" and "combined" fits too.
VISION_N_FRAMES = 15
VISION_TIP_PIXELS = {
    0: (523, 287),
    1: (490, 235),
    2: (717, 195),
    3: (456, 172),
    4: (660, 136),
    5: (491, 149),
    6: (429, 160),
    7: (441, 126),
    8: (650, 100),
    9: (563, 108),
    10: (420, 109),
    11: (616, 101),
    12: (555, 79),
    13: (475, 93),
    14: (730, 310),
}


def average_depth_m(depth_frame, u, v, radius=DEPTH_PATCH_RADIUS_PX):
    h, w = depth_frame.shape
    u0, u1 = max(0, u - radius), min(w, u + radius + 1)
    v0, v1 = max(0, v - radius), min(h, v + radius + 1)
    patch = depth_frame[v0:v1, u0:u1]
    valid = patch[(patch > 0) & (patch < 65535)]
    if valid.size == 0:
        return None
    return float(np.median(valid)) / 1000.0


def pixel_depth_to_camera_point(u, v, depth_m, camera_matrix, dist_coeffs):
    pts = np.array([[[float(u), float(v)]]], dtype=np.float64)
    undistorted = cv2.undistortPoints(pts, camera_matrix, dist_coeffs)
    x_norm, y_norm = undistorted[0, 0]
    return np.array([x_norm * depth_m, y_norm * depth_m, depth_m])


def solve_rigid_transform(src_pts, dst_pts):
    """Kabsch/Procrustes: best-fit R, t minimizing sum |R @ src_i + t - dst_i|^2."""
    src_mean = src_pts.mean(axis=0)
    dst_mean = dst_pts.mean(axis=0)
    src_c = src_pts - src_mean
    dst_c = dst_pts - dst_mean
    H = src_c.T @ dst_c
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    t = dst_mean - R @ src_mean
    return R, t


def solve_offset_linear(R_list, t_list, p_list):
    """Solve R_i @ offset = p_i - t_i (least squares) for the 3-vector offset."""
    A = np.vstack(R_list)
    b = np.concatenate([p_list[i] - t_list[i] for i in range(len(R_list))])
    offset, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    return offset


def solve_with_trimming(camera_points, R_list, t_list, labels, min_poses_to_keep=8, max_trims=3):
    """Identical robust ALS solve to GB02_solve_calibration.py -- see there
    for the full derivation/comments."""
    n = len(labels)
    active_idx = list(range(n))
    trimmed = []

    for trim_round in range(max_trims + 1):
        sub_cam_points = camera_points[active_idx]
        sub_R = [R_list[i] for i in active_idx]
        sub_t = [t_list[i] for i in active_idx]
        m = len(active_idx)

        offset = np.zeros(3)
        cam_to_robot_R = np.eye(3)
        cam_to_robot_t = np.zeros(3)
        for _ in range(100):
            targets = np.array([sub_t[k] + sub_R[k] @ offset for k in range(m)])
            new_R, new_t = solve_rigid_transform(sub_cam_points, targets)
            p_list = [new_R @ sub_cam_points[k] + new_t for k in range(m)]
            new_offset = solve_offset_linear(sub_R, sub_t, p_list)
            if np.linalg.norm(new_offset - offset) < 1e-9:
                offset = new_offset
                cam_to_robot_R, cam_to_robot_t = new_R, new_t
                break
            offset = new_offset
            cam_to_robot_R, cam_to_robot_t = new_R, new_t

        residuals_mm = np.array([
            np.linalg.norm((cam_to_robot_R @ sub_cam_points[k] + cam_to_robot_t) - (sub_t[k] + sub_R[k] @ offset)) * 1000.0
            for k in range(m)
        ])

        worst_k = int(np.argmax(residuals_mm))
        worst_mm = residuals_mm[worst_k]
        median_mm = float(np.median(residuals_mm))

        if trim_round < max_trims and m > min_poses_to_keep and worst_mm > 2.5 * median_mm and worst_mm > 50.0:
            worst_label = labels[active_idx[worst_k]]
            print(f"    Trimming {worst_label} as an outlier (residual {worst_mm:.1f}mm vs median {median_mm:.1f}mm), refitting ...")
            trimmed.append(worst_label)
            del active_idx[worst_k]
            continue
        break

    cam_to_robot = np.eye(4)
    cam_to_robot[:3, :3] = cam_to_robot_R
    cam_to_robot[:3, 3] = cam_to_robot_t
    used_labels = [labels[i] for i in active_idx]
    return cam_to_robot, offset, residuals_mm, used_labels, trimmed


def load_touch_data(camera_matrix, dist_coeffs):
    if not os.path.exists(TOUCH_PIXELS_PATH):
        return [], [], [], []
    pixel_record = np.load(TOUCH_PIXELS_PATH, allow_pickle=True).item()
    camera_points, R_list, t_list, labels = [], [], [], []
    for idx, (u, v) in sorted(pixel_record.items()):
        depth_path = os.path.join(TOUCH_DIR, f"touch_{idx:03d}_depth.npy")
        pose_path = os.path.join(TOUCH_DIR, f"touch_{idx:03d}_pose.npy")
        if not (os.path.exists(depth_path) and os.path.exists(pose_path)):
            print(f"touch_{idx:03d}: missing depth/pose file, skipping")
            continue
        depth_frame = np.load(depth_path)
        depth_m = average_depth_m(depth_frame, u, v)
        if depth_m is None:
            print(f"touch_{idx:03d}: no valid depth near pixel ({u},{v}), skipping")
            continue
        cam_pt = pixel_depth_to_camera_point(u, v, depth_m, camera_matrix, dist_coeffs)
        pose = np.load(pose_path)
        camera_points.append(cam_pt)
        R_list.append(pose[:3, :3])
        t_list.append(pose[:3, 3])
        labels.append(f"touch_{idx:03d}")
        print(f"touch_{idx:03d}: pixel=({u},{v}) depth={depth_m*1000:.1f}mm cam_pt={cam_pt}")
    return camera_points, R_list, t_list, labels


def load_vision_data(camera_matrix, dist_coeffs):
    if not os.path.isdir(VISION_FRAMES_DIR):
        return [], [], [], []
    camera_points, R_list, t_list, labels = [], [], [], []
    for i in range(VISION_N_FRAMES):
        depth_path = os.path.join(VISION_FRAMES_DIR, f"frame_{i:03d}_depth.npy")
        pose_path = os.path.join(VISION_FRAMES_DIR, f"frame_{i:03d}_pose.npy")
        if not (os.path.exists(depth_path) and os.path.exists(pose_path)):
            continue
        u, v = VISION_TIP_PIXELS[i]
        depth_frame = np.load(depth_path)
        depth_m = average_depth_m(depth_frame, u, v)
        if depth_m is None:
            continue
        cam_pt = pixel_depth_to_camera_point(u, v, depth_m, camera_matrix, dist_coeffs)
        pose = np.load(pose_path)
        camera_points.append(cam_pt)
        R_list.append(pose[:3, :3])
        t_list.append(pose[:3, 3])
        labels.append(f"frame_{i:03d}")
    return camera_points, R_list, t_list, labels


def report_fit(name, camera_points, R_list, t_list, labels):
    n = len(labels)
    print(f"\n=== {name}: {n} pose(s) available ===")
    if n < 4:
        print("  Need at least 4 usable poses to solve for 6+3=9 unknowns with redundancy. Skipping.")
        return None
    cam_to_robot, offset, residuals_mm, used_labels, trimmed = solve_with_trimming(
        np.array(camera_points), R_list, t_list, labels
    )
    print(f"  offset = {offset} ({np.linalg.norm(offset)*1000:.1f} mm)")
    if trimmed:
        print(f"  Trimmed as outliers: {trimmed}")
    print(f"  Used {len(used_labels)} pose(s): {used_labels}")
    print(f"  Residual spread: mean={residuals_mm.mean():.1f}mm max={residuals_mm.max():.1f}mm")
    return {"cam_to_robot": cam_to_robot, "offset": offset, "residuals_mm": residuals_mm,
             "used_labels": used_labels, "trimmed": trimmed}


def main():
    if not os.path.exists(INTRINSICS_PATH):
        print(f"Missing {INTRINSICS_PATH}.")
        return
    intr = np.load(INTRINSICS_PATH, allow_pickle=True).item()
    camera_matrix = intr["camera_matrix"]
    dist_coeffs = intr["dist_coeffs"]

    touch_cam, touch_R, touch_t, touch_labels = load_touch_data(camera_matrix, dist_coeffs)
    if not touch_labels:
        print(f"No touch data found at {TOUCH_DIR} -- run GB06_capture_touch_calibration.py first.")
        return

    vision_cam, vision_R, vision_t, vision_labels = load_vision_data(camera_matrix, dist_coeffs)

    touch_result = report_fit("Touch data alone", touch_cam, touch_R, touch_t, touch_labels)

    if vision_labels:
        report_fit("Original vision-based data alone (reference, same as GB02)",
                    vision_cam, vision_R, vision_t, vision_labels)
        combined_cam = touch_cam + vision_cam
        combined_R = touch_R + vision_R
        combined_t = touch_t + vision_t
        combined_labels = touch_labels + vision_labels
        report_fit("Combined (touch + vision)", combined_cam, combined_R, combined_t, combined_labels)
    else:
        print(f"\n(No vision-based data found at {VISION_FRAMES_DIR} -- skipping reference/combined fits.)")

    if touch_result is not None:
        np.save(OUTPUT_OAKD_TO_ROBOT_PATH, touch_result["cam_to_robot"])
        np.save(
            OUTPUT_HOE_TIP_OFFSET_PATH,
            {
                "offset": touch_result["offset"],
                "n_poses": len(touch_result["used_labels"]),
                "residual_mean_mm": float(touch_result["residuals_mm"].mean()),
                "residual_max_mm": float(touch_result["residuals_mm"].max()),
                "trimmed": touch_result["trimmed"],
            },
            allow_pickle=True,
        )
        print(f"\nSaved the TOUCH-ONLY fit to {OUTPUT_OAKD_TO_ROBOT_PATH} and {OUTPUT_HOE_TIP_OFFSET_PATH}")
        print("(the live oakd_to_robot.npy / hoe_tip_offset.npy were NOT overwritten.")
        print(" GB03/GB04 don't currently support pointing at alternate calibration files --")
        print(" to actually test this fit on hardware, back up the live files, then copy")
        print(f" {os.path.basename(OUTPUT_OAKD_TO_ROBOT_PATH)} -> oakd_to_robot.npy and")
        print(f" {os.path.basename(OUTPUT_HOE_TIP_OFFSET_PATH)} -> hoe_tip_offset.npy once")
        print(" you're happy with the residuals above.)")


if __name__ == "__main__":
    main()
