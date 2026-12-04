#!/usr/bin/env python3
"""
GB02_charuco_solve_calibration.py

Second half of OAK-D hand-eye calibration (eye-to-hand): loads the
frame_NNN.png + poses.npy + oakd_factory_intrinsics.npy captured by
GB01_charuco_capture_poses.py, detects the ChArUco board in each frame,
solves each frame's board pose using OAK-D's own factory intrinsics
(NOT self-calibrated -- see below), then solves cv2.calibrateHandEye()
to get OAK-D's fixed pose relative to the robot base.

Why factory intrinsics instead of self-calibrating from these frames:
tried cv2.calibrateCamera() first, and it's unreliable here -- with the
board always roughly facing the overhead camera, there isn't enough
viewing-angle diversity to pin down focal length. Confirmed empirically:
solved fx drifted from 543px (8 poses) to 1119px (23 poses), while
OAK-D's real factory fx is 1143px. Reading the real calibration directly
off the device (done once in GB01, which has hardware access) avoids
this failure mode entirely.

Runs in the separate `charuco_calib` env (opencv-contrib-python + numpy
only, no robot/depthai/torch) -- see README-env.txt for why.

Eye-to-hand vs eye-in-hand: cv2.calibrateHandEye() is written for a camera
mounted ON the arm (eye-in-hand). OAK-D is static/world-mounted instead
(eye-to-hand). Per OpenCV's own documentation, this is handled by
inverting the gripper2base transforms before passing them in
(base2gripper instead of gripper2base) -- the function then returns
cam2base instead of cam2gripper. Done explicitly below, not silently.

Output: oakd_to_robot.npy -- a 4x4 matrix mapping a point in OAK-D's RGB
camera frame to the SO-101 base frame. oakd_intrinsics.npy -- camera
matrix + distortion coefficients (needed to turn a pixel+depth reading
into a camera-frame 3D point before applying this transform).

Run with: /home/gregory/miniconda3/envs/charuco_calib/bin/python GB02_charuco_solve_calibration.py
"""

import glob
import os

import cv2
import numpy as np

from charuco_calib_common import invert_4x4, rt_to_4x4

# ---------------------------------------------------------------------------
# ChArUco board -- "90x90" is the OVERALL board footprint (90mm x 90mm),
# NOT the per-square size -- ruler-measured by the user (2026-11-24):
# each square is 15mm (90mm / 6 squares, exact). This was the real bug
# behind the implausible ~2.5-4m board depths seen with CHARUCO_SQUARE_M
# wrongly set to 0.090: confirmed via cross-check against OAK-D's factory
# intrinsics (read directly off the device, fx=1143px at 1280x800) that
# the bad depth was NOT a self-calibration/conditioning artifact -- with
# a trusted focal length, the only remaining variable controlling solved
# depth is this square size, and it was ~6x too large.
# CHARUCO_SQUARES_X/Y=6x6 (not 5x5) confirmed separately by counting
# squares in a zoomed capture and cross-checked by raw marker detection
# finding exactly 18 decodable IDs (=36 squares/2, right for 6x6).
# CHARUCO_MARKER_M below is now also ruler-measured (2026-11-24) -- matched
# the earlier 0.7x-of-square-size estimate exactly.
# ---------------------------------------------------------------------------
CHARUCO_SQUARES_X = 6
CHARUCO_SQUARES_Y = 6
CHARUCO_SQUARE_M = 0.015   # 15mm -- ruler-measured
CHARUCO_MARKER_M = 0.0105  # 10.5mm -- ruler-measured
CHARUCO_DICT = "DICT_5X5_50"

MIN_CORNERS_FOR_FRAME = 15  # raised from 6 -- confirmed empirically that keeping
                            # low-corner-count detections (noisier solvePnP pose
                            # per frame) was a real contributor to a bad solve:
                            # filtering to >=15 corners alone cut max consistency
                            # spread roughly in half (309.6mm -> 189.8mm at the
                            # time this was found)

HAND_EYE_METHOD = cv2.CALIB_HAND_EYE_PARK  # NOT the OpenCV default (TSAI) --
# confirmed empirically TSAI is poorly conditioned for this rig's geometry:
# on the same 23-pose dataset, TSAI gave 309.6mm max consistency spread
# (see check_board_to_gripper_consistency below) while PARK gave 88.9mm, and
# HORAUD gave almost the same 90.1mm -- combined with the corner-count
# filter above, PARK gets down to ~43mm.

CAPTURE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "charuco_capture")


def build_board():
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, CHARUCO_DICT))
    return cv2.aruco.CharucoBoard(
        (CHARUCO_SQUARES_X, CHARUCO_SQUARES_Y), CHARUCO_SQUARE_M, CHARUCO_MARKER_M, dictionary
    )


def detect_charuco(frame_bgr, board, detector):
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    charuco_corners, charuco_ids, _marker_corners, _marker_ids = detector.detectBoard(gray)
    if charuco_corners is None or len(charuco_corners) < MIN_CORNERS_FOR_FRAME:
        return None
    return charuco_corners, charuco_ids


def board_pose_in_camera(charuco_corners, charuco_ids, board, camera_matrix, dist_coeffs):
    obj_points, img_points = board.matchImagePoints(charuco_corners, charuco_ids)
    ok, rvec, tvec = cv2.solvePnP(obj_points, img_points, camera_matrix, dist_coeffs)
    if not ok:
        return None
    R, _ = cv2.Rodrigues(rvec)
    return R, tvec.reshape(3)


def main():
    print("GB02 -- OAK-D ChArUco calibration: solve")
    print("=" * 50)

    poses_path = os.path.join(CAPTURE_DIR, "poses.npy")
    if not os.path.exists(poses_path):
        print(f"{poses_path} not found -- run GB01_charuco_capture_poses.py first "
              f"(in the lerobot env).")
        return
    gripper2base_list = np.load(poses_path)

    intrinsics_path = os.path.join(CAPTURE_DIR, "oakd_factory_intrinsics.npy")
    if not os.path.exists(intrinsics_path):
        print(f"{intrinsics_path} not found -- re-run GB01_charuco_capture_poses.py "
              f"(an older capture run predates it saving factory intrinsics).")
        return
    intrinsics = np.load(intrinsics_path, allow_pickle=True).item()
    camera_matrix = intrinsics["camera_matrix"]
    dist_coeffs = intrinsics["dist_coeffs"]
    print(f"Using OAK-D factory intrinsics (fx={camera_matrix[0, 0]:.1f}px).")

    frame_paths = sorted(glob.glob(os.path.join(CAPTURE_DIR, "frame_*.png")))
    if len(frame_paths) != len(gripper2base_list):
        print(f"Mismatch: {len(frame_paths)} frames vs {len(gripper2base_list)} poses "
              f"in {CAPTURE_DIR} -- capture data looks corrupted/partial.")
        return
    if len(frame_paths) < 6:
        print(f"Only {len(frame_paths)} poses captured -- need at least ~6, ideally 15-20. "
              f"Re-run GB01 and capture more.")
        return

    board = build_board()
    detector = cv2.aruco.CharucoDetector(board)

    charuco_corners_list, charuco_ids_list = [], []
    kept_gripper2base = []

    for frame_path, gripper2base in zip(frame_paths, gripper2base_list):
        frame_bgr = cv2.imread(frame_path)
        if frame_bgr is None:
            print(f"  Could not read {frame_path} -- skipping.")
            continue

        detection = detect_charuco(frame_bgr, board, detector)
        if detection is None:
            print(f"  Board not detected in {os.path.basename(frame_path)} "
                  f"(need >= {MIN_CORNERS_FOR_FRAME} corners) -- skipping.")
            continue

        charuco_corners, charuco_ids = detection
        charuco_corners_list.append(charuco_corners)
        charuco_ids_list.append(charuco_ids)
        kept_gripper2base.append(gripper2base)
        print(f"  {os.path.basename(frame_path)}: {len(charuco_corners)} corners detected.")

    if len(kept_gripper2base) < 6:
        print(f"\nOnly {len(kept_gripper2base)} usable frames (board detected) -- need at "
              f"least ~6. Re-run GB01, check board size/visibility, and capture more.")
        return

    R_base2gripper, t_base2gripper = [], []
    R_target2cam, t_target2cam = [], []
    for gripper2base, corners, ids in zip(kept_gripper2base, charuco_corners_list, charuco_ids_list):
        pose = board_pose_in_camera(corners, ids, board, camera_matrix, dist_coeffs)
        if pose is None:
            continue
        R_tc, t_tc = pose
        R_target2cam.append(R_tc)
        t_target2cam.append(t_tc)

        # Eye-to-hand trick: invert gripper2base -> base2gripper before feeding
        # calibrateHandEye(), so the result is cam2base instead of cam2gripper.
        base2gripper = invert_4x4(gripper2base)
        R_base2gripper.append(base2gripper[:3, :3])
        t_base2gripper.append(base2gripper[:3, 3])

    print(f"\nSolving hand-eye calibration from {len(R_base2gripper)} usable poses ...")
    R_cam2base, t_cam2base = cv2.calibrateHandEye(
        R_base2gripper, t_base2gripper, R_target2cam, t_target2cam, method=HAND_EYE_METHOD
    )
    oakd_to_robot = rt_to_4x4(R_cam2base, t_cam2base.reshape(3))

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "oakd_to_robot.npy")
    np.save(out_path, oakd_to_robot)
    np.save(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "oakd_intrinsics.npy"),
        {"camera_matrix": camera_matrix, "dist_coeffs": dist_coeffs},
    )
    print(f"\nSaved {out_path}")
    print(oakd_to_robot)

    check_board_to_gripper_consistency(
        oakd_to_robot, R_base2gripper, t_base2gripper, R_target2cam, t_target2cam
    )


def check_board_to_gripper_consistency(oakd_to_robot, R_base2gripper, t_base2gripper,
                                        R_target2cam, t_target2cam):
    """Sanity check for the just-solved oakd_to_robot, BEFORE trusting it on real
    hardware. The board's pose relative to the gripper (target2gripper) is a
    FIXED, unchanging quantity -- same rigid board, same rigid mount, every
    pose. Recomputing it independently at each calibration pose
    (target2gripper_i = base2gripper_i @ oakd_to_robot @ target2cam_i) should
    therefore give nearly the SAME answer every time. A correct calibration
    scatters only by a few mm to low cm (detection/solve noise); a bad one
    (e.g. the board wasn't perfectly rigid during capture, or too few/poorly-
    conditioned poses) scatters by many cm, which is a direct, cheap way to
    catch a bad solve before ever moving the real robot -- confirmed
    necessary empirically: a prior calibration attempt looked fine by its own
    reprojection error, but scattered by 204mm here, exactly matching what
    then went wrong on real hardware."""
    offsets = []
    for R_b2g, t_b2g, R_t2c, t_t2c in zip(R_base2gripper, t_base2gripper, R_target2cam, t_target2cam):
        base2gripper = rt_to_4x4(R_b2g, t_b2g)
        target2cam = rt_to_4x4(R_t2c, t_t2c)
        target2gripper = base2gripper @ oakd_to_robot @ target2cam
        offsets.append(target2gripper[:3, 3])

    offsets = np.array(offsets)
    mean = offsets.mean(axis=0)
    spread_mm = np.linalg.norm(offsets - mean, axis=1) * 1000
    max_spread_mm = spread_mm.max()

    print(f"\nCalibration self-consistency check (board-to-gripper offset, "
          f"should be constant across all {len(offsets)} poses):")
    print(f"  mean offset (m): {mean}")
    print(f"  max spread from mean: {max_spread_mm:.1f}mm")
    if max_spread_mm > 50.0:
        print(f"  WARNING: large spread (>50mm) -- this calibration is likely unreliable. "
              f"Most common cause: the board moved slightly during capture (check it's "
              f"mounted rigidly, not just taped) -- recapture with GB01 before trusting "
              f"this on real hardware.")
    elif max_spread_mm > 20.0:
        print(f"  Borderline (20-50mm) -- probably usable, but a recapture with a more "
              f"rigid board mount would likely tighten this further.")
    else:
        print(f"  Looks good (<20mm) -- consistent with a well-conditioned solve.")


if __name__ == "__main__":
    main()
