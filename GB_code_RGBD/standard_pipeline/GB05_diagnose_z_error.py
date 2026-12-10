#!/usr/bin/env python3
"""
diagnose_z_error.py

User-reported symptom: the hoe tip's HOVER height above the soil looks
correct for close targets (nearly touching) but noticeably too high
(~10cm clearance) for far targets, even though every click uses the same
+HOVER_HEIGHT_M command. If true, this is a systematic z-error that grows
with reach -- consistent with a small rotational error in the solved
camera_to_robot (a tiny tilt/misalignment translates into a z-error that
scales with horizontal distance from wherever that rotation is "centered",
the same way a laser pointer's dot drifts more per degree of aim error
the farther away the wall is).

This script does NOT fix anything -- it only confirms/measures the effect:
  1. Pick one CLOSE target and one FAR target (same hover convention as
     validate_calibration.py: +HOVER_HEIGHT_M above the depth-read point).
  2. Move the hoe tip to each in turn.
  3. After each move, capture BOTH the OAK-D top-down view (for reference)
     AND a /dev/video2 frame (a low, angled side view that actually shows
     the vertical gap between the hoe tip and the soil -- the OAK-D's
     straight-down view can't show height well at all).
  4. Report achieved hoe-tip z vs. intended target z numerically too.

Run with: /home/gregory/miniconda3/envs/lerobot/bin/python diagnose_z_error.py
"""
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

KP = 0.15
CONTROL_FREQ = 50
CONVERGENCE_TH = 2.0
TIMEOUT = 12.0

RGB_SIZE = (1280, 800)
OAKD_FPS = 15
WARMUP_FRAMES = 15

DOWN_CAMERA_INDEX = "/dev/video2"
DOWN_CAMERA_WIDTH = 640
DOWN_CAMERA_HEIGHT = 480
DOWN_CAMERA_FPS = 30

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


def joint_pos_deg_from_obs(obs, kinematics):
    values = [obs[f"{name}.pos"] for name in kinematics.joint_names]
    return np.array(values, dtype=np.float64)


def move_to_zero(robot, kp=KP, control_freq=CONTROL_FREQ, duration=6.0):
    zero = {j: 0.0 for j in JOINT_NAMES}
    dt = 1.0 / control_freq
    for _ in range(int(duration * control_freq)):
        obs = robot.get_observation()
        action = {f"{j}.pos": obs[f"{j}.pos"] + kp * (t - obs[f"{j}.pos"]) for j, t in zero.items()}
        robot.send_action(action)
        time.sleep(dt)


def move_to_rest(robot, kp=KP, control_freq=CONTROL_FREQ, duration=6.0):
    dt = 1.0 / control_freq
    for _ in range(int(duration * control_freq)):
        obs = robot.get_observation()
        action = {f"{j}.pos": obs[f"{j}.pos"] + kp * (t - obs[f"{j}.pos"]) for j, t in REST_POSITION.items()}
        robot.send_action(action)
        time.sleep(dt)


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


def grab_down_frame(down_cap, warmup=5):
    frame = None
    for _ in range(warmup):
        ret, frame = down_cap.read()
        if not ret:
            time.sleep(0.05)
    return frame


def run_one_target(label, u, v, robot, kinematics, rgb_queue, depth_queue, down_cap,
                    camera_matrix, dist_coeffs, oakd_to_robot, offset):
    print(f"\n=== {label}: pixel ({u},{v}) ===")
    rgb_frame = get_fresh_frame(rgb_queue)
    depth_frame = get_fresh_depth(depth_queue)
    depth_m = average_depth_m(depth_frame, u, v)
    if depth_m is None:
        print("  No valid depth here, skipping.")
        return

    point_cam = pixel_depth_to_camera_point(u, v, depth_m, camera_matrix, dist_coeffs)
    point_robot = camera_point_to_robot(point_cam, oakd_to_robot)
    hoe_tip_hover_target = point_robot + np.array([0.0, 0.0, HOVER_HEIGHT_M])
    print(f"  depth={depth_m*1000:.0f}mm  robot_point={point_robot}  "
          f"hover_target={hoe_tip_hover_target} (reach={np.linalg.norm(hoe_tip_hover_target):.3f}m)")

    if np.linalg.norm(hoe_tip_hover_target) > SAFETY_MAX_REACH_M:
        print("  REFUSING: exceeds safety reach.")
        return
    if hoe_tip_hover_target[2] < SAFETY_MIN_Z_M:
        print("  REFUSING: below safety floor.")
        return

    target_orientation = rotate_target_orientation_for(hoe_tip_hover_target)
    gripper_target_pos = hoe_tip_target_to_gripper_target(hoe_tip_hover_target, target_orientation, offset)

    obs = robot.get_observation()
    current_joint_pos_deg = joint_pos_deg_from_obs(obs, kinematics)
    desired_ee_pose = np.eye(4)
    desired_ee_pose[:3, :3] = target_orientation
    desired_ee_pose[:3, 3] = gripper_target_pos
    target_joint_pos_deg = solve_ik_iterative(
        kinematics, current_joint_pos_deg, desired_ee_pose, orientation_weight=ORIENTATION_WEIGHT
    )
    targets = dict(zip(kinematics.joint_names, target_joint_pos_deg))
    p_control_to_target(robot, targets)

    obs_after = robot.get_observation()
    achieved_pose = kinematics.forward_kinematics(joint_pos_deg_from_obs(obs_after, kinematics))
    achieved_tip_pos = achieved_pose[:3, 3] + achieved_pose[:3, :3] @ offset
    tip_error = achieved_tip_pos - hoe_tip_hover_target
    print(f"  Achieved hoe-tip z: {achieved_tip_pos[2]:.4f}m  "
          f"(target z: {hoe_tip_hover_target[2]:.4f}m, error: {tip_error[2]*1000:+.1f}mm, "
          f"|error|={np.linalg.norm(tip_error)*1000:.1f}mm)")

    time.sleep(0.5)
    top_frame = get_fresh_frame(rgb_queue)
    down_frame = grab_down_frame(down_cap)
    cv2.imwrite(os.path.join(TEST_OUTPUTS_DIR, f"zdiag_{label}_top.png"), top_frame)
    if down_frame is not None:
        cv2.imwrite(os.path.join(TEST_OUTPUTS_DIR, f"zdiag_{label}_video2.png"), down_frame)
        print(f"  Saved zdiag_{label}_top.png and zdiag_{label}_video2.png")
    else:
        print(f"  Saved zdiag_{label}_top.png (video2 capture FAILED)")


def main():
    print("diagnose_z_error -- confirming reach-dependent z error")
    print("=" * 60)

    if not (os.path.exists(OAKD_TO_ROBOT_PATH) and os.path.exists(HOE_TIP_OFFSET_PATH) and os.path.exists(INTRINSICS_PATH)):
        print("Missing calibration files -- run solve_calibration.py first.")
        return
    oakd_to_robot = np.load(OAKD_TO_ROBOT_PATH)
    intrinsics = np.load(INTRINSICS_PATH, allow_pickle=True).item()
    camera_matrix = intrinsics["camera_matrix"]
    dist_coeffs = intrinsics["dist_coeffs"]
    hoe_tip_calib = np.load(HOE_TIP_OFFSET_PATH, allow_pickle=True).item()
    offset = hoe_tip_calib["offset"]
    print(f"Loaded offset {offset} (|offset|={np.linalg.norm(offset)*1000:.1f}mm)")

    kinematics = RobotKinematics(URDF_PATH, TARGET_FRAME_NAME)

    down_cap = cv2.VideoCapture(DOWN_CAMERA_INDEX)
    down_cap.set(cv2.CAP_PROP_FRAME_WIDTH, DOWN_CAMERA_WIDTH)
    down_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, DOWN_CAMERA_HEIGHT)
    down_cap.set(cv2.CAP_PROP_FPS, DOWN_CAMERA_FPS)
    if not down_cap.isOpened():
        print(f"Could not open {DOWN_CAMERA_INDEX}.")
        return

    with dai.Pipeline(dai.Device()) as pipeline:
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

            move_to_zero(robot)
            print(f"Warming up OAK-D ({WARMUP_FRAMES} frames) ...")
            for _ in range(WARMUP_FRAMES):
                get_fresh_frame(rgb_queue)
            grab_down_frame(down_cap, warmup=10)

            # CLOSE/moderate target: the same "existing hole" point validated
            # earlier (reach ~0.31m, reported error 7.5mm, visually correct).
            run_one_target("close", 725, 275, robot, kinematics, rgb_queue, depth_queue, down_cap,
                            camera_matrix, dist_coeffs, oakd_to_robot, offset)

            move_to_zero(robot)

            # FAR target: same near-full-extension point tested earlier
            # (reach ~0.43m, reported error 25mm) -- the region the user flagged.
            run_one_target("far", 650, 110, robot, kinematics, rgb_queue, depth_queue, down_cap,
                            camera_matrix, dist_coeffs, oakd_to_robot, offset)

        except KeyboardInterrupt:
            print("\nInterrupted.")
        except Exception:
            traceback.print_exc()
        finally:
            print("\nReturning to zero, then rest, and disconnecting ...")
            try:
                move_to_zero(robot)
                move_to_rest(robot)
            except Exception:
                pass
            if robot.is_connected:
                robot.disconnect()
            down_cap.release()
            pipeline.stop()
            print("Done.")


if __name__ == "__main__":
    main()
