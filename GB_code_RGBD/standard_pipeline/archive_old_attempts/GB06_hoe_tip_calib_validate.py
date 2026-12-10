#!/usr/bin/env python3
"""
GB06_hoe_tip_calib_validate.py

Same end-to-end validation as GB03_oakd_calib_validate.py (click a point
in OAK-D's live RGB view -> depth -> 3D camera point -> oakd_to_robot ->
robot-frame point -> move there), but the point you click is now where
you want the HOE TIP to end up, not gripper_frame_link. Uses the offset
solved by GB05_hoe_tip_pivot_calibrate_manual.py (or GB04) to convert:

    gripper_frame_link_target = hoe_tip_target - R @ offset

(R is the same target orientation the hoe tip and gripper_frame_link
share, since the hoe is a rigid attachment -- only position needs
correcting, not orientation). That's the ONE new step; the IK solve,
P-control move, and all safety checks are exactly GB03's, unchanged,
just fed this corrected position instead of the raw clicked point.

After moving, reports BOTH the achieved gripper_frame_link position
(diagnostic, same as GB03) AND the achieved hoe-tip position (computed
from the post-move FK + offset) against the originally intended hoe-tip
target -- the hoe-tip error is the number that actually matters here.

This run is also the first real-world check on whether GB05's offset
(currently has a ~60mm residual spread -- see the project plan) is
accurate enough to be useful as-is, or needs another capture session.

Run with: /home/gregory/miniconda3/envs/lerobot/bin/python GB06_hoe_tip_calib_validate.py
"""

import os
import time
import traceback

import cv2
import depthai as dai
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import numpy as np

from lerobot.model.kinematics import RobotKinematics
from lerobot.robots.so_follower.so101_follower.config_so101_follower import SO101FollowerConfig
from lerobot.robots.so_follower.so101_follower.so101_follower import SO101Follower

# ---------------------------------------------------------------------------
# Robot -- same ports as every other GB_code_RGBD script. No teleop needed
# here -- targets are computed, confirmed, then driven open-loop.
# ---------------------------------------------------------------------------
PORT = "/dev/ttyACM1"
ROBOT_ID = "my_awesome_follower_arm_binnette"

JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]

# Same resting pose as GB03_oakd_calib_validate.py.
REST_POSITION = {
    "shoulder_pan": -4.64,
    "shoulder_lift": -84.90,
    "elbow_flex": 98.31,
    "wrist_flex": 64.90,
    "wrist_roll": -0.46,
    "gripper": 1.11,
}

# Same fixed target orientation + yaw-tracking scheme as GB03 -- see that
# file for the full derivation (TARGET_ORIENTATION captured once on the
# robot, re-aimed in yaw per-target by rotate_target_orientation_for()).
TARGET_ORIENTATION = np.array([
    [-0.3786051615968537, -0.08640543470764511, 0.9215162681500553],
    [0.0072264115622886, 0.9953265873862654, 0.09629518896571843],
    [-0.9255300700615586, 0.04311711139436206, -0.3762113822266062],
])
REFERENCE_TRANSLATION = np.array([0.23408663, 0.0203741, 0.06601087])
ORIENTATION_WEIGHT = 1.0

# P-controller parameters -- same as GB03_oakd_calib_validate.py.
KP = 0.5
CONTROL_FREQ = 50
CONVERGENCE_TH = 2.0
TIMEOUT = 5.0

# ---------------------------------------------------------------------------
# OAK-D RGB + depth
# ---------------------------------------------------------------------------
RGB_SIZE = (1280, 800)
OAKD_FPS = 15
WARMUP_FRAMES = 15

DEPTH_PATCH_RADIUS_PX = 4  # average depth over a (2*radius+1)^2 patch, not one pixel

# ---------------------------------------------------------------------------
# Safety -- same thresholds as GB03, applied to the clicked (hoe-tip)
# point itself; the gripper_frame_link target derived from it differs by
# only the offset's magnitude (a few cm), well within this margin.
# ---------------------------------------------------------------------------
HOVER_HEIGHT_M = 0.02
SAFETY_MAX_REACH_M = 0.45
SAFETY_MIN_Z_M = -0.25

# ---------------------------------------------------------------------------
# Kinematics + calibration files
# ---------------------------------------------------------------------------
URDF_PATH = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "GB_code_classic_method", "so101_new_calib.urdf",
))
TARGET_FRAME_NAME = "gripper_frame_link"

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
OAKD_TO_ROBOT_PATH = os.path.join(THIS_DIR, "oakd_to_robot.npy")
OAKD_INTRINSICS_PATH = os.path.join(THIS_DIR, "oakd_intrinsics.npy")
HOE_TIP_OFFSET_PATH = os.path.join(THIS_DIR, "hoe_tip_offset.npy")


def joint_pos_deg_from_obs(obs, kinematics):
    try:
        values = [obs[f"{name}.pos"] for name in kinematics.joint_names]
    except KeyError as e:
        raise RuntimeError(
            f"URDF joint name {e} not found in robot observation. "
            f"kinematics.joint_names={kinematics.joint_names}."
        ) from e
    return np.array(values, dtype=np.float64)


def move_to_zero(robot, kp=KP, control_freq=CONTROL_FREQ, duration=3.0):
    print("Moving to zero position ...")
    zero = {j: 0.0 for j in JOINT_NAMES}
    dt = 1.0 / control_freq
    for _ in range(int(duration * control_freq)):
        obs = robot.get_observation()
        action = {f"{j}.pos": obs[f"{j}.pos"] + kp * (t - obs[f"{j}.pos"]) for j, t in zero.items()}
        robot.send_action(action)
        time.sleep(dt)
    print("At zero position.")


def move_to_rest(robot, kp=KP, control_freq=CONTROL_FREQ, duration=3.0):
    print("Moving to rest position ...")
    dt = 1.0 / control_freq
    for _ in range(int(duration * control_freq)):
        obs = robot.get_observation()
        action = {f"{j}.pos": obs[f"{j}.pos"] + kp * (t - obs[f"{j}.pos"]) for j, t in REST_POSITION.items()}
        robot.send_action(action)
        time.sleep(dt)
    print("At rest position.")


def p_control_to_target(robot, targets, kp=KP, control_freq=CONTROL_FREQ, timeout=TIMEOUT, threshold=CONVERGENCE_TH):
    dt = 1.0 / control_freq
    max_steps = int(timeout * control_freq)
    total_error = float("inf")
    per_joint_error = {}
    for step in range(max_steps):
        obs = robot.get_observation()
        action = {}
        total_error = 0.0
        for joint, target in targets.items():
            current = obs[f"{joint}.pos"]
            error = target - current
            per_joint_error[joint] = error
            total_error += abs(error)
            action[f"{joint}.pos"] = current + kp * error
        robot.send_action(action)
        if total_error < threshold:
            print(f"  Reached in {(step + 1) / control_freq:.2f}s (error = {total_error:.2f} deg)")
            return
        if step > 0 and step % control_freq == 0:
            print(f"    t={step / control_freq:.0f}s  total_error={total_error:.2f} deg")
        time.sleep(dt)
    print(f"  Timeout (final error = {total_error:.2f} deg)")
    print("  Per-joint remaining error (target - current, deg):")
    for joint, error in per_joint_error.items():
        print(f"    {joint:15s} target={targets[joint]:8.2f}  error={error:+7.2f}")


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
    """FK says hoe_tip = gripper_frame_link + R @ offset, for a rigid hoe.
    Invert that: given where we want the TIP to be, find the
    gripper_frame_link position that puts it there -- the one new step
    this script adds over GB03_oakd_calib_validate.py. Orientation is
    shared unchanged (the hoe only translates relative to
    gripper_frame_link, it doesn't add its own rotation)."""
    return hoe_tip_xyz - orientation @ offset


def capture_snapshot(rgb_queue, warmup=0):
    frame = None
    seen = 0
    while seen <= warmup:
        pkt = rgb_queue.tryGet()
        if pkt is not None:
            seen += 1
            frame = cv2.cvtColor(pkt.getCvFrame(), cv2.COLOR_BGR2RGB)
        else:
            time.sleep(0.02)
    return frame


def get_fresh_frame(rgb_queue, timeout_s=5.0):
    while rgb_queue.tryGet() is not None:
        pass
    frame = None
    t0 = time.time()
    while frame is None and time.time() - t0 < timeout_s:
        pkt = rgb_queue.tryGet()
        if pkt is not None:
            frame = cv2.cvtColor(pkt.getCvFrame(), cv2.COLOR_BGR2RGB)
        else:
            time.sleep(0.01)
    return frame


def wait_for_click(frame_rgb, last_click=None):
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.imshow(frame_rgb)
    if last_click is not None:
        ax.plot(last_click[0], last_click[1], 'ro', markersize=8, markeredgecolor='white', markeredgewidth=1)
    ax.set_title("Click where the HOE TIP should go (close window / press 'q' then Enter "
                  "in the terminal to quit)", fontsize=11)
    ax.axis("off")
    pts = plt.ginput(1, timeout=0)
    plt.close(fig)
    if not pts:
        return None
    return int(round(pts[0][0])), int(round(pts[0][1]))


def main():
    print("GB06 -- hoe-tip calibration validation")
    print("=" * 50)

    if not os.path.exists(OAKD_TO_ROBOT_PATH) or not os.path.exists(OAKD_INTRINSICS_PATH):
        print(f"Missing {OAKD_TO_ROBOT_PATH} or {OAKD_INTRINSICS_PATH} -- "
              f"run GB01_charuco_capture_poses.py + GB02_charuco_solve_calibration.py first.")
        return
    oakd_to_robot = np.load(OAKD_TO_ROBOT_PATH)
    intrinsics = np.load(OAKD_INTRINSICS_PATH, allow_pickle=True).item()
    camera_matrix = intrinsics["camera_matrix"]
    dist_coeffs = intrinsics["dist_coeffs"]

    if not os.path.exists(HOE_TIP_OFFSET_PATH):
        print(f"Missing {HOE_TIP_OFFSET_PATH} -- run GB05_hoe_tip_pivot_calibrate_manual.py "
              f"(or GB04_hoe_tip_pivot_calibrate.py) first.")
        return
    hoe_tip_calib = np.load(HOE_TIP_OFFSET_PATH, allow_pickle=True).item()
    offset = hoe_tip_calib["offset"]
    print(f"Loaded hoe-tip offset: {offset}  (|offset|={np.linalg.norm(offset) * 1000:.1f}mm, "
          f"from {hoe_tip_calib['num_poses']} poses)")

    if not os.path.exists(URDF_PATH):
        print(f"URDF not found at '{URDF_PATH}'.")
        return
    try:
        kinematics = RobotKinematics(URDF_PATH, TARGET_FRAME_NAME)
    except ImportError as e:
        print(f"{e}\nInstall with: pip install placo")
        return

    with dai.Pipeline(dai.Device()) as pipeline:
        device = pipeline.getDefaultDevice()
        print(f"OAK-D connected: {device.getDeviceName()}  USB speed: {device.getUsbSpeed().name}")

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

            # Same session-local P/I gain override as GB03 -- see that
            # file for the full reasoning (zero integral gain in the
            # stock servo tuning can't hold a gravity-loaded pose).
            GRAVITY_LOADED_JOINTS = ["shoulder_lift", "elbow_flex", "wrist_flex"]
            with robot.bus.torque_disabled(GRAVITY_LOADED_JOINTS):
                for motor in GRAVITY_LOADED_JOINTS:
                    robot.bus.write("P_Coefficient", motor, 32)
                    robot.bus.write("I_Coefficient", motor, 16)
            print(f"Applied session-local P/I gain override to {GRAVITY_LOADED_JOINTS}.")

            move_to_zero(robot)

            print(f"Warming up OAK-D RGB stream ({WARMUP_FRAMES} frames) ...")
            capture_snapshot(rgb_queue, warmup=WARMUP_FRAMES)

            last_click = None
            while True:
                frame_rgb = get_fresh_frame(rgb_queue)
                click = wait_for_click(frame_rgb, last_click=last_click)
                if click is None:
                    break
                u, v = click
                last_click = click

                while depth_queue.tryGet() is not None:
                    pass
                depth_pkt = None
                t0 = time.time()
                while depth_pkt is None and time.time() - t0 < 5.0:
                    depth_pkt = depth_queue.tryGet()
                    if depth_pkt is None:
                        time.sleep(0.01)
                if depth_pkt is None:
                    print("  No depth frame available -- try again.")
                    continue
                depth_frame = depth_pkt.getCvFrame()

                depth_m = average_depth_m(depth_frame, u, v)
                if depth_m is None:
                    print(f"  No valid depth reading near pixel ({u}, {v}) -- click a different point.")
                    continue

                point_cam = pixel_depth_to_camera_point(u, v, depth_m, camera_matrix, dist_coeffs)
                point_robot = camera_point_to_robot(point_cam, oakd_to_robot)
                # This is where the HOE TIP should end up (+ hover margin),
                # not gripper_frame_link -- the key reinterpretation vs. GB03.
                hoe_tip_hover_target = point_robot + np.array([0.0, 0.0, HOVER_HEIGHT_M])

                print(f"\nClicked ({u}, {v})  depth={depth_m * 1000:.0f}mm")
                print(f"  Camera-frame point: {point_cam}")
                print(f"  Robot-frame point:  {point_robot}")
                print(f"  Hoe-tip hover target (+{HOVER_HEIGHT_M * 100:.0f}cm z): {hoe_tip_hover_target}")

                if np.linalg.norm(hoe_tip_hover_target) > SAFETY_MAX_REACH_M:
                    print(f"  REFUSING: target is {np.linalg.norm(hoe_tip_hover_target):.3f}m from the "
                          f"robot base, farther than the {SAFETY_MAX_REACH_M}m safety limit. Not moving.")
                    continue
                if hoe_tip_hover_target[2] < SAFETY_MIN_Z_M:
                    print(f"  REFUSING: target z={hoe_tip_hover_target[2]:.3f}m is at/below the "
                          f"{SAFETY_MIN_Z_M}m safety floor -- not moving.")
                    continue

                confirm = input("  Move the arm here (hoe tip to this point)? [y/N]: ").strip().lower()
                if confirm != "y":
                    print("  Skipped.")
                    continue

                target_orientation = rotate_target_orientation_for(hoe_tip_hover_target)
                gripper_target_pos = hoe_tip_target_to_gripper_target(
                    hoe_tip_hover_target, target_orientation, offset
                )
                print(f"  Gripper_frame_link target (after offset correction): {gripper_target_pos}  "
                      f"(correction magnitude: {np.linalg.norm(gripper_target_pos - hoe_tip_hover_target) * 1000:.1f}mm)")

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
                ik_orient_err = orientation_error_deg(ik_fk_check[:3, :3], target_orientation)
                print(f"  IK solution's own FK (before moving): {ik_fk_check[:3, 3]}  "
                      f"residual={ik_residual}  (|residual|={np.linalg.norm(ik_residual) * 1000:.1f}mm, "
                      f"orientation_error={ik_orient_err:.2f}deg)")
                if np.linalg.norm(ik_residual) > 0.02 or ik_orient_err > 2.0:
                    print("  NOTE: IK itself didn't converge close to the target -- likely "
                          "unreachable/awkward for this pose+orientation combination.")

                targets = dict(zip(kinematics.joint_names, target_joint_pos_deg))
                p_control_to_target(robot, targets)

                obs_after = robot.get_observation()
                achieved_pose = kinematics.forward_kinematics(joint_pos_deg_from_obs(obs_after, kinematics))
                achieved_gripper_pos = achieved_pose[:3, 3]
                achieved_R = achieved_pose[:3, :3]
                achieved_tip_pos = achieved_gripper_pos + achieved_R @ offset

                gripper_error = achieved_gripper_pos - gripper_target_pos
                tip_error = achieved_tip_pos - hoe_tip_hover_target
                achieved_orient_err = orientation_error_deg(achieved_R, target_orientation)

                print(f"  Achieved gripper_frame_link position: {achieved_gripper_pos}  "
                      f"(error vs. its own target: {np.linalg.norm(gripper_error) * 1000:.1f}mm -- diagnostic only)")
                print(f"  Achieved HOE TIP position:             {achieved_tip_pos}")
                print(f"  HOE TIP error vs. intended click target: {tip_error}  "
                      f"(|error|={np.linalg.norm(tip_error) * 1000:.1f}mm, "
                      f"orientation_error={achieved_orient_err:.2f}deg)")

        except KeyboardInterrupt:
            print("\nInterrupted.")
        except Exception as e:
            print(f"Error: {e}")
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
            pipeline.stop()
            plt.close("all")
            print("Done.")


if __name__ == "__main__":
    main()
