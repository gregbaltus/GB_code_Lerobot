#!/usr/bin/env python3
"""
validate_calibration.py

Fully autonomous validation of the joint calibration solved by
solve_calibration.py (oakd_to_robot_claude.npy + hoe_tip_offset_claude.npy).
No human click -- this script supports two modes:

  --capture         Connect to OAK-D only, grab one fresh (RGB, depth) pair,
                     save to disk, exit. No robot motion.
  --move U V         Load the (RGB, depth) pair saved by --capture, convert
                     pixel (U, V) + depth into a hoe-tip target via the new
                     calibration, move the arm there (hoe tip, not
                     gripper_frame_link), capture an "after" frame, and
                     report the achieved hoe-tip position vs. the intended
                     target.

The pixel for --move is chosen by visually inspecting the image saved by
--capture (Claude reads it directly) -- this replaces the human click in
GB06, consistent with the rest of this autonomous-calibration method.

Run with: /home/gregory/miniconda3/envs/lerobot/bin/python validate_calibration.py --capture
      or: /home/gregory/miniconda3/envs/lerobot/bin/python validate_calibration.py --move U V
"""
import argparse
import os
import time
import traceback

import cv2
import depthai as dai
import numpy as np

from lerobot.model.kinematics import RobotKinematics
from lerobot.robots.so_follower.so101_follower.config_so101_follower import SO101FollowerConfig
from lerobot.robots.so_follower.so101_follower.so101_follower import SO101Follower

PORT = "/dev/ttyACM1"
ROBOT_ID = "my_awesome_follower_arm_binnette"

JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]

REST_POSITION = {
    "shoulder_pan": -4.64,
    "shoulder_lift": -84.90,
    "elbow_flex": 98.31,
    "wrist_flex": 64.90,
    "wrist_roll": -0.46,
    "gripper": 1.11,
}

TARGET_ORIENTATION = np.array([
    [-0.3786051615968537, -0.08640543470764511, 0.9215162681500553],
    [0.0072264115622886, 0.9953265873862654, 0.09629518896571843],
    [-0.9255300700615586, 0.04311711139436206, -0.3762113822266062],
])
REFERENCE_TRANSLATION = np.array([0.23408663, 0.0203741, 0.06601087])
ORIENTATION_WEIGHT = 1.0

KP = 0.15  # lowered from 0.5 -- large jumps at kp=0.5 made the arm snap fast enough to shake its mount
CONTROL_FREQ = 50
CONVERGENCE_TH = 2.0
TIMEOUT = 12.0  # raised to give the lower KP time to converge

RGB_SIZE = (1280, 800)
OAKD_FPS = 15
WARMUP_FRAMES = 15

DEPTH_PATCH_RADIUS_PX = 4

HOVER_HEIGHT_M = 0.02
SAFETY_MAX_REACH_M = 0.45
SAFETY_MIN_Z_M = -0.25

URDF_PATH = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "GB_code_classic_method", "so101_new_calib.urdf",
))
TARGET_FRAME_NAME = "gripper_frame_link"

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
OAKD_TO_ROBOT_PATH = os.path.join(THIS_DIR, "oakd_to_robot.npy")
HOE_TIP_OFFSET_PATH = os.path.join(THIS_DIR, "hoe_tip_offset.npy")
INTRINSICS_PATH = os.path.join(THIS_DIR, "oakd_intrinsics.npy")

TEST_OUTPUTS_DIR = os.path.join(THIS_DIR, "test_outputs")
os.makedirs(TEST_OUTPUTS_DIR, exist_ok=True)
VALIDATE_RGB_PATH = os.path.join(TEST_OUTPUTS_DIR, "validate_rgb.png")
VALIDATE_DEPTH_PATH = os.path.join(TEST_OUTPUTS_DIR, "validate_depth.npy")
VALIDATE_AFTER_PATH = os.path.join(TEST_OUTPUTS_DIR, "validate_after_rgb.png")


def joint_pos_deg_from_obs(obs, kinematics):
    values = [obs[f"{name}.pos"] for name in kinematics.joint_names]
    return np.array(values, dtype=np.float64)


def move_to_zero(robot, kp=KP, control_freq=CONTROL_FREQ, duration=6.0):
    print("Moving to zero position ...")
    zero = {j: 0.0 for j in JOINT_NAMES}
    dt = 1.0 / control_freq
    for _ in range(int(duration * control_freq)):
        obs = robot.get_observation()
        action = {f"{j}.pos": obs[f"{j}.pos"] + kp * (t - obs[f"{j}.pos"]) for j, t in zero.items()}
        robot.send_action(action)
        time.sleep(dt)
    print("At zero position.")


def move_to_rest(robot, kp=KP, control_freq=CONTROL_FREQ, duration=6.0):
    print("Moving to rest position ...")
    dt = 1.0 / control_freq
    for _ in range(int(duration * control_freq)):
        obs = robot.get_observation()
        action = {f"{j}.pos": obs[f"{j}.pos"] + kp * (t - obs[f"{j}.pos"]) for j, t in REST_POSITION.items()}
        robot.send_action(action)
        time.sleep(dt)
    print("At rest position.")


def p_control_to_target(robot, targets, kp=KP, kp_fine=0.45, fine_threshold_deg=15.0,
                         control_freq=CONTROL_FREQ, timeout=TIMEOUT, threshold=CONVERGENCE_TH):
    # Stay slow (kp) while error is large -- avoids the mount-shake that motivated
    # lowering KP in the first place. Switch to a faster kp_fine once close, so the
    # move actually finishes converging instead of crawling toward timeout: that
    # crawl-to-timeout (far targets need bigger joint swings, never fully settled
    # within TIMEOUT at kp=0.15) was the real cause of the reach-dependent hoe-tip
    # z-bias, not a calibration/extrinsic error -- confirmed via a pure IK/FK check
    # (no hardware) showing near-zero z-residual regardless of reach.
    dt = 1.0 / control_freq
    max_steps = int(timeout * control_freq)
    total_error = float("inf")
    for step in range(max_steps):
        obs = robot.get_observation()
        errors = {joint: target - obs[f"{joint}.pos"] for joint, target in targets.items()}
        total_error = sum(abs(e) for e in errors.values())
        if total_error < threshold:
            print(f"  Reached in {step / control_freq:.2f}s (error = {total_error:.2f} deg)")
            return
        gain = kp_fine if total_error < fine_threshold_deg else kp
        action = {f"{joint}.pos": obs[f"{joint}.pos"] + gain * e for joint, e in errors.items()}
        robot.send_action(action)
        time.sleep(dt)
    print(f"  Timeout (final error = {total_error:.2f} deg)")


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


def solve_ik_iterative(kinematics, current_joint_pos_deg, desired_ee_pose,
                        orientation_weight=0.0, max_iters=50, tol_deg=1e-3):
    q = current_joint_pos_deg
    for _ in range(max_iters):
        q_next = kinematics.inverse_kinematics(q, desired_ee_pose, orientation_weight=orientation_weight)
        if np.max(np.abs(q_next - q)) < tol_deg:
            return q_next
        q = q_next
    return q


def orientation_error_deg(R_achieved, R_target):
    R_diff = R_achieved @ R_target.T
    cos_angle = np.clip((np.trace(R_diff) - 1.0) / 2.0, -1.0, 1.0)
    return np.degrees(np.arccos(cos_angle))


def rotate_target_orientation_for(target_xyz):
    theta_reference = np.arctan2(REFERENCE_TRANSLATION[1], REFERENCE_TRANSLATION[0])
    theta_target = np.arctan2(target_xyz[1], target_xyz[0])
    delta = theta_target - theta_reference
    c, s = np.cos(delta), np.sin(delta)
    Rz = np.array([
        [c, -s, 0.0],
        [s,  c, 0.0],
        [0.0, 0.0, 1.0],
    ])
    return Rz @ TARGET_ORIENTATION


def camera_point_to_robot(point_cam, cam_to_robot):
    point_h = np.append(point_cam, 1.0)
    return (cam_to_robot @ point_h)[:3]


def hoe_tip_target_to_gripper_target(hoe_tip_xyz, orientation, offset):
    return hoe_tip_xyz - orientation @ offset


def make_oakd_pipeline():
    pipeline_ctx = dai.Pipeline(dai.Device())
    pipeline = pipeline_ctx.__enter__()
    device = pipeline.getDefaultDevice()
    print(f"OAK-D connected: {device.getDeviceName()}")

    rgb_cam = pipeline.create(dai.node.Camera)
    rgb_cam.setSensorType(dai.CameraSensorType.COLOR)
    rgb_cam.build(dai.CameraBoardSocket.CAM_A, sensorFps=OAKD_FPS)
    cap = dai.ImgFrameCapability()
    cap.size.fixed(RGB_SIZE)
    cap.fps.fixed(OAKD_FPS)
    rgb_out = rgb_cam.requestOutput(cap, True)
    rgb_queue = rgb_out.createOutputQueue(maxSize=4, blocking=False)

    left_cam = pipeline.create(dai.node.Camera)
    left_cam.setSensorType(dai.CameraSensorType.MONO)
    left_cam.build(dai.CameraBoardSocket.CAM_B, sensorFps=OAKD_FPS)
    right_cam = pipeline.create(dai.node.Camera)
    right_cam.setSensorType(dai.CameraSensorType.MONO)
    right_cam.build(dai.CameraBoardSocket.CAM_C, sensorFps=OAKD_FPS)

    stereo = pipeline.create(dai.node.StereoDepth)
    stereo.setLeftRightCheck(True)
    stereo.setSubpixel(True)
    stereo.setDepthAlign(dai.CameraBoardSocket.CAM_A)
    left_cam.requestFullResolutionOutput().link(stereo.left)
    right_cam.requestFullResolutionOutput().link(stereo.right)
    rgb_out.link(stereo.inputAlignTo)
    depth_queue = stereo.depth.createOutputQueue(maxSize=4, blocking=False)

    pipeline.start()
    print("OAK-D pipeline running.")
    return pipeline_ctx, pipeline, rgb_queue, depth_queue


def get_fresh_frame(rgb_queue, timeout_s=5.0):
    while rgb_queue.tryGet() is not None:
        pass
    frame = None
    t0 = time.time()
    while frame is None and time.time() - t0 < timeout_s:
        pkt = rgb_queue.tryGet()
        if pkt is not None:
            frame = pkt.getCvFrame()  # BGR
        else:
            time.sleep(0.01)
    return frame


def get_fresh_depth(depth_queue, timeout_s=5.0):
    while depth_queue.tryGet() is not None:
        pass
    frame = None
    t0 = time.time()
    while frame is None and time.time() - t0 < timeout_s:
        pkt = depth_queue.tryGet()
        if pkt is not None:
            frame = pkt.getCvFrame()
        else:
            time.sleep(0.01)
    return frame


def do_capture():
    pipeline_ctx, pipeline, rgb_queue, depth_queue = make_oakd_pipeline()
    try:
        print(f"Warming up ({WARMUP_FRAMES} frames) ...")
        for _ in range(WARMUP_FRAMES):
            get_fresh_frame(rgb_queue)
        rgb_frame = get_fresh_frame(rgb_queue)
        depth_frame = get_fresh_depth(depth_queue)
        cv2.imwrite(VALIDATE_RGB_PATH, rgb_frame)
        np.save(VALIDATE_DEPTH_PATH, depth_frame)
        print(f"Saved {VALIDATE_RGB_PATH} and {VALIDATE_DEPTH_PATH}")
    finally:
        pipeline.stop()
        pipeline_ctx.__exit__(None, None, None)


def do_move(u, v):
    if not os.path.exists(VALIDATE_RGB_PATH) or not os.path.exists(VALIDATE_DEPTH_PATH):
        print("Run with --capture first.")
        return

    oakd_to_robot = np.load(OAKD_TO_ROBOT_PATH)
    intrinsics = np.load(INTRINSICS_PATH, allow_pickle=True).item()
    camera_matrix = intrinsics["camera_matrix"]
    dist_coeffs = intrinsics["dist_coeffs"]
    hoe_tip_calib = np.load(HOE_TIP_OFFSET_PATH, allow_pickle=True).item()
    offset = hoe_tip_calib["offset"]
    print(f"Loaded offset {offset} (|offset|={np.linalg.norm(offset)*1000:.1f}mm, "
          f"from {hoe_tip_calib['n_poses']} poses, "
          f"solve residual mean={hoe_tip_calib['residual_mean_mm']:.1f}mm)")

    depth_frame = np.load(VALIDATE_DEPTH_PATH)
    depth_m = average_depth_m(depth_frame, u, v)
    if depth_m is None:
        print(f"No valid depth near pixel ({u},{v}). Aborting.")
        return
    point_cam = pixel_depth_to_camera_point(u, v, depth_m, camera_matrix, dist_coeffs)
    point_robot = camera_point_to_robot(point_cam, oakd_to_robot)
    hoe_tip_hover_target = point_robot + np.array([0.0, 0.0, HOVER_HEIGHT_M])

    print(f"Pixel ({u},{v})  depth={depth_m*1000:.0f}mm")
    print(f"  camera point: {point_cam}")
    print(f"  robot point:  {point_robot}")
    print(f"  hoe-tip hover target (+{HOVER_HEIGHT_M*100:.0f}cm z): {hoe_tip_hover_target}")

    if np.linalg.norm(hoe_tip_hover_target) > SAFETY_MAX_REACH_M:
        print(f"REFUSING: {np.linalg.norm(hoe_tip_hover_target):.3f}m exceeds {SAFETY_MAX_REACH_M}m safety limit.")
        return
    if hoe_tip_hover_target[2] < SAFETY_MIN_Z_M:
        print(f"REFUSING: z={hoe_tip_hover_target[2]:.3f}m at/below {SAFETY_MIN_Z_M}m safety floor.")
        return

    try:
        kinematics = RobotKinematics(URDF_PATH, TARGET_FRAME_NAME)
    except ImportError as e:
        print(f"{e}\nInstall with: pip install placo")
        return

    pipeline_ctx, pipeline, rgb_queue, depth_queue = make_oakd_pipeline()
    robot_config = SO101FollowerConfig(port=PORT, id=ROBOT_ID, cameras={})
    robot = SO101Follower(robot_config)

    try:
        robot.connect()
        print("Robot connected.")

        GRAVITY_LOADED_JOINTS = ["shoulder_lift", "elbow_flex", "wrist_flex"]
        with robot.bus.torque_disabled(GRAVITY_LOADED_JOINTS):
            for motor in GRAVITY_LOADED_JOINTS:
                robot.bus.write("P_Coefficient", motor, 32)
                robot.bus.write("I_Coefficient", motor, 16)
        print(f"Applied session-local P/I gain override to {GRAVITY_LOADED_JOINTS}.")

        move_to_zero(robot)

        target_orientation = rotate_target_orientation_for(hoe_tip_hover_target)
        gripper_target_pos = hoe_tip_target_to_gripper_target(hoe_tip_hover_target, target_orientation, offset)
        print(f"Gripper_frame_link target (offset-corrected): {gripper_target_pos} "
              f"(correction magnitude {np.linalg.norm(gripper_target_pos - hoe_tip_hover_target)*1000:.1f}mm)")

        obs = robot.get_observation()
        current_joint_pos_deg = joint_pos_deg_from_obs(obs, kinematics)
        desired_ee_pose = np.eye(4)
        desired_ee_pose[:3, :3] = target_orientation
        desired_ee_pose[:3, 3] = gripper_target_pos
        target_joint_pos_deg = solve_ik_iterative(
            kinematics, current_joint_pos_deg, desired_ee_pose, orientation_weight=ORIENTATION_WEIGHT
        )

        ik_fk_check = kinematics.forward_kinematics(target_joint_pos_deg)
        ik_residual = ik_fk_check[:3, 3] - gripper_target_pos
        print(f"IK residual: {np.linalg.norm(ik_residual)*1000:.1f}mm")

        targets = dict(zip(kinematics.joint_names, target_joint_pos_deg))
        p_control_to_target(robot, targets)

        obs_after = robot.get_observation()
        achieved_pose = kinematics.forward_kinematics(joint_pos_deg_from_obs(obs_after, kinematics))
        achieved_gripper_pos = achieved_pose[:3, 3]
        achieved_R = achieved_pose[:3, :3]
        achieved_tip_pos = achieved_gripper_pos + achieved_R @ offset
        tip_error = achieved_tip_pos - hoe_tip_hover_target

        print(f"Achieved gripper_frame_link position: {achieved_gripper_pos}")
        print(f"Achieved HOE TIP position: {achieved_tip_pos}")
        print(f"HOE TIP error vs target: {tip_error} (|error|={np.linalg.norm(tip_error)*1000:.1f}mm)")

        print("Capturing after-frame ...")
        for _ in range(5):
            get_fresh_frame(rgb_queue)
        after_frame = get_fresh_frame(rgb_queue)
        cv2.imwrite(VALIDATE_AFTER_PATH, after_frame)
        print(f"Saved {VALIDATE_AFTER_PATH}")

    except KeyboardInterrupt:
        print("Interrupted.")
    except Exception:
        traceback.print_exc()
    finally:
        print("Returning to zero, then rest, and disconnecting ...")
        try:
            move_to_zero(robot)
            move_to_rest(robot)
        except Exception:
            pass
        if robot.is_connected:
            robot.disconnect()
        pipeline.stop()
        pipeline_ctx.__exit__(None, None, None)
        print("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--move", nargs=2, type=int, metavar=("U", "V"))
    args = parser.parse_args()

    if args.capture:
        do_capture()
    elif args.move:
        do_move(args.move[0], args.move[1])
    else:
        parser.print_help()
