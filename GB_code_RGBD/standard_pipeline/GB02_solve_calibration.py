"""Joint solve of (camera_to_robot extrinsic) + (gripper_frame_link -> hoe-tip
offset) from the 9 (RGB, depth, gripper_frame_link pose) triples captured by
capture_poses.py.

Replaces two separately-chained, noisy calibrations (ChArUco hand-eye, then
pivot calibration on top of it) with one joint solve from the SAME poses, so
errors don't compound across stages. The hoe-tip pixel in each frame was
found by an automated white-blob segmentation (not a human click) -- see
find_tip_px() below, which mirrors the ad-hoc analysis script used to derive
TIP_PIXELS -- then visually verified by overlaying the result on each frame.

Unknowns:
  - cam_to_robot: 4x4 rigid transform (OAK-D camera frame -> robot base frame)
  - offset: 3-vector, the hoe tip's position in gripper_frame_link's own
    frame (so hoe_tip_robot = t_i + R_i @ offset for pose i)

Solved via alternating least squares:
  1. Fix offset -> target_i = t_i + R_i @ offset (where the tip SHOULD be,
     in robot frame, for each pose). Solve the best-fit rigid transform
     camera_point_i -> target_i via Kabsch/Procrustes (closed-form SVD).
  2. Fix cam_to_robot -> p_i = cam_to_robot @ camera_point_i (robot-frame
     estimate of the tip from vision alone). This makes
     t_i + R_i @ offset = p_i linear in offset; solve via least squares.
  3. Repeat until offset stops changing.
"""
import os

import cv2
import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
FRAMES_DIR = os.path.join(THIS_DIR, "captured_frames")

INTRINSICS_PATH = os.path.join(THIS_DIR, "oakd_intrinsics.npy")

DEPTH_PATCH_RADIUS_PX = 4  # same convention as GB03/GB06: median over a small patch

N_FRAMES = 15

# Hoe-tip pixel in each frame, found by automated white-blob segmentation
# (HSV threshold isolating the glossy-white gripper/hoe assembly against the
# dark soil, PCA long-axis + nearest-to-robot-entry heuristic to pick which
# end is the tip vs. the servo-block base) and confirmed by eye against the
# overlaid result on every one of the 15 frames. THIRD capture round:
# frame_000-013 from capture_poses.py (strong far-reach coverage x up to
# 0.39m, moderate orientation diversity on the x<0.32m poses), plus
# frame_014 from capture_tilted_supplement.py (one more tilted moderate
# pose, captured with a relaxed orientation_weight so more tilted targets
# could actually converge). See CALIBRATION_METHOD.md for the full story
# of why this took three rounds.
TIP_PIXELS = {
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


def main():
    intr = np.load(INTRINSICS_PATH, allow_pickle=True).item()
    camera_matrix = intr["camera_matrix"]
    dist_coeffs = intr["dist_coeffs"]

    camera_points = []
    R_list = []
    t_list = []
    used_frames = []

    for i in range(N_FRAMES):
        depth_path = os.path.join(FRAMES_DIR, f"frame_{i:03d}_depth.npy")
        pose_path = os.path.join(FRAMES_DIR, f"frame_{i:03d}_pose.npy")
        if not (os.path.exists(depth_path) and os.path.exists(pose_path)):
            print(f"frame_{i:03d}: missing depth/pose file, skipping")
            continue

        u, v = TIP_PIXELS[i]
        depth_frame = np.load(depth_path)
        depth_m = average_depth_m(depth_frame, u, v)
        if depth_m is None:
            print(f"frame_{i:03d}: no valid depth near tip pixel ({u},{v}), skipping")
            continue

        cam_pt = pixel_depth_to_camera_point(u, v, depth_m, camera_matrix, dist_coeffs)
        pose = np.load(pose_path)
        R_i = pose[:3, :3]
        t_i = pose[:3, 3]

        camera_points.append(cam_pt)
        R_list.append(R_i)
        t_list.append(t_i)
        used_frames.append(i)
        print(f"frame_{i:03d}: pixel=({u},{v}) depth={depth_m*1000:.1f}mm cam_pt={cam_pt}")

    n = len(used_frames)
    print(f"\n{n}/{N_FRAMES} frames usable.")
    if n < 4:
        print("Need at least 4 usable frames to solve for 6+3=9 unknowns with redundancy. Aborting.")
        return

    camera_points = np.array(camera_points)

    # Robust fit: run the alternating least squares, then if the worst
    # residual is a clear outlier relative to the rest (>2.5x the median,
    # and we still have a comfortable margin of poses left), drop it and
    # refit. This is a safety net against a single bad pose (noisy FK,
    # occlusion, etc.) dominating a small least-squares fit -- but it's
    # reported transparently (trimmed frames are printed), not hidden,
    # since a real physical effect (e.g. more backlash at full extension)
    # could also look like an "outlier" and that's worth knowing about.
    active_idx = list(range(n))
    trimmed_frames = []
    MIN_POSES_TO_KEEP = 8
    MAX_TRIMS = 3

    for trim_round in range(MAX_TRIMS + 1):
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

        if trim_round < MAX_TRIMS and m > MIN_POSES_TO_KEEP and worst_mm > 2.5 * median_mm and worst_mm > 50.0:
            worst_frame = used_frames[active_idx[worst_k]]
            print(f"Trimming frame_{worst_frame:03d} as an outlier "
                  f"(residual {worst_mm:.1f}mm vs median {median_mm:.1f}mm), refitting ...")
            trimmed_frames.append(worst_frame)
            del active_idx[worst_k]
            continue
        break

    used_frame_ids = [used_frames[i] for i in active_idx]

    cam_to_robot = np.eye(4)
    cam_to_robot[:3, :3] = cam_to_robot_R
    cam_to_robot[:3, 3] = cam_to_robot_t

    print("\n=== Solved camera_to_robot ===")
    print(cam_to_robot)
    print("\n=== Solved offset (gripper_frame_link -> hoe tip, in gripper_frame_link's own frame) ===")
    print(f"offset = {offset} ({np.linalg.norm(offset)*1000:.1f} mm)")
    if trimmed_frames:
        print(f"Trimmed frames (outliers, excluded from final fit): {trimmed_frames}")

    print("\n=== Per-frame residuals (vision-based tip vs FK-based tip, mm), final fit ===")
    for idx, i in enumerate(used_frame_ids):
        p_vision = cam_to_robot_R @ camera_points[used_frames.index(i)] + cam_to_robot_t
        p_fk = t_list[used_frames.index(i)] + R_list[used_frames.index(i)] @ offset
        err_mm = residuals_mm[idx]
        print(f"frame_{i:03d}: vision={p_vision} fk={p_fk} err={err_mm:.1f}mm")

    print(f"\nResidual spread (final fit, {len(used_frame_ids)} poses): "
          f"mean={residuals_mm.mean():.1f}mm max={residuals_mm.max():.1f}mm")

    np.save(os.path.join(THIS_DIR, "oakd_to_robot.npy"), cam_to_robot)
    np.save(
        os.path.join(THIS_DIR, "hoe_tip_offset.npy"),
        {"offset": offset, "n_poses": len(used_frame_ids), "residual_mean_mm": float(residuals_mm.mean()),
         "residual_max_mm": float(residuals_mm.max()), "trimmed_frames": trimmed_frames},
        allow_pickle=True,
    )
    print(f"\nSaved oakd_to_robot.npy and hoe_tip_offset.npy to {THIS_DIR}")


if __name__ == "__main__":
    main()
