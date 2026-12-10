#!/usr/bin/env python3
"""
GB03_oakd_calib_validate.py

Validates the OAK-D hand-eye calibration (oakd_to_robot.npy, solved by
GB02_charuco_solve_calibration.py) by actually moving the arm: click a
point in OAK-D's live RGB view, the script reads OAK-D's depth at that
pixel, back-projects (pixel + depth) into a 3D point using the factory
intrinsics (oakd_intrinsics.npy), applies oakd_to_robot to get a
robot-base-frame target, and moves the arm to HOVER_HEIGHT_M above that
point -- not onto it, since this is the first live test of a brand-new
calibration chain and nothing should touch down on an unverified target.

This is the full "top camera one-shot detect + coarse 3D localize" math
path the real pipeline will use later (minus the detector -- a human
click stands in for YOLO here), so this also doubles as the reference
implementation for that step.

Procedure per point:
  1. Shows a fresh OAK-D RGB snapshot, click the point to test.
  2. Prints the computed camera-frame point, robot-frame point, and the
     hover target (robot-frame point + HOVER_HEIGHT_M in z).
  3. Asks for confirmation (Enter) before moving -- nothing moves off a
     click alone.
  4. Moves there via the same damped proportional control used elsewhere
     in this project (not a single jump).
  5. Prints the actual resulting gripper_frame_link position (from FK)
     next to the intended target, for a numeric cross-check alongside
     your own ruler/eyeball check.

Type 'q' at the click prompt to quit (returns to zero first).

Run with: /home/gregory/miniconda3/envs/lerobot/bin/python GB03_oakd_calib_validate.py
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

# The arm's actual resting pose between sessions (read directly off the robot
# on 2026-11-24, NOT the all-zero pose) -- distinct, folded-down configuration.
REST_POSITION = {
    "shoulder_pan": -4.64,
    "shoulder_lift": -84.90,
    "elbow_flex": 98.31,
    "wrist_flex": 64.90,
    "wrist_roll": -0.46,
    "gripper": 1.11,
}

# Fixed target orientation for gripper_frame_link during the coarse reach
# phase -- read directly off the robot (2026-12-04) while the user teleoped
# the arm to a pose where the hoe mount visually looked parallel to the
# ground, matching their reference photos. Held fixed via orientation_weight
# in IK below regardless of where the arm reaches to, so wrist_flex (and,
# as a side effect, wrist_roll -- a full fixed rotation constrains both at
# once) stay consistent across every target instead of drifting freely.
# Joint pose this was captured at: shoulder_pan=-5.96 shoulder_lift=-91.88
# elbow_flex=97.34 wrist_flex=16.64 wrist_roll=0.12 gripper=1.57
TARGET_ORIENTATION = np.array([
    [-0.3786051615968537, -0.08640543470764511, 0.9215162681500553],
    [0.0072264115622886, 0.9953265873862654, 0.09629518896571843],
    [-0.9255300700615586, 0.04311711139436206, -0.3762113822266062],
])
# FK translation at the exact pose TARGET_ORIENTATION was captured at --
# needed to compute that pose's own azimuth (atan2(y, x)) as a reference,
# see rotate_target_orientation_for() below.
REFERENCE_TRANSLATION = np.array([0.23408663, 0.0203741, 0.06601087])
ORIENTATION_WEIGHT = 1.0

# P-controller parameters -- same style/defaults as GB_code/GB02_so101_2Dcalibration.py
KP = 0.5
CONTROL_FREQ = 50   
CONVERGENCE_TH = 2.0  # tightened from 3.0 -- with the stronger I-gain override
                      # below, the loop can now actually reach a tighter bound
                      # instead of exiting right at the edge of convergence
TIMEOUT = 5.0  # generous -- a big swing from the zero/neutral start pose is
                # real servo travel time, not something the P-gain math can
                # shortcut; 8s timed out on the first real test with 6.96deg
                # of residual joint error still remaining

# ---------------------------------------------------------------------------
# OAK-D RGB + depth
# ---------------------------------------------------------------------------
RGB_SIZE = (1280, 800)
OAKD_FPS = 15
WARMUP_FRAMES = 15

DEPTH_PATCH_RADIUS_PX = 4  # average depth over a (2*radius+1)^2 patch, not one pixel

# ---------------------------------------------------------------------------
# Safety -- this is the first live test of a brand-new calibration, so
# anything that looks wrong gets refused rather than blindly executed.
# ---------------------------------------------------------------------------
HOVER_HEIGHT_M = 0.15     # stay this far above the computed point, never on it
SAFETY_MAX_REACH_M = 0.45  # refuse targets farther than this from the robot base
SAFETY_MIN_Z_M = -0.25     # refuse targets at/below this height (bad depth -> "underground").
# Was -0.05 -- too conservative: the user confirmed the real dirt surface
# sits ~20cm (-0.20m) below the robot base, and computed points were
# landing close to that (-0.16 to -0.18m) before the +5cm hover offset --
# meaning -0.05 was refusing every legitimate click, not catching bad
# depth readings. -0.25 leaves ~5cm of margin below the real dirt surface
# while still catching genuinely absurd (meters-off) readings.

# ---------------------------------------------------------------------------
# Kinematics + calibration files -- same URDF reused from GB_code_classic_method
# ---------------------------------------------------------------------------
URDF_PATH = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "GB_code_classic_method", "so101_new_calib.urdf",
))
TARGET_FRAME_NAME = "gripper_frame_link"

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
OAKD_TO_ROBOT_PATH = os.path.join(THIS_DIR, "oakd_to_robot.npy")
OAKD_INTRINSICS_PATH = os.path.join(THIS_DIR, "oakd_intrinsics.npy")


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
        if step > 0 and step % control_freq == 0:  # once per second of wall time
            print(f"    t={step / control_freq:.0f}s  total_error={total_error:.2f} deg")
        time.sleep(dt)
    print(f"  Timeout (final error = {total_error:.2f} deg)")
    print("  Per-joint remaining error (target - current, deg):")
    for joint, error in per_joint_error.items():
        print(f"    {joint:15s} target={targets[joint]:8.2f}  error={error:+7.2f}")


def average_depth_m(depth_frame, u, v, radius=DEPTH_PATCH_RADIUS_PX):
    """Median valid depth (mm) over a small patch around (u, v), in meters.
    depthai uses both 0 and 65535 as 'no reading' sentinels -- excluded.
    MEDIAN, not mean -- confirmed via a direct test that isolated stereo
    depth noise from everything else (alignment, calibration, control):
    a single spurious outlier pixel (one patch had valid-looking values
    ranging 677mm to 27815mm, on dark/low-texture soil where passive
    stereo matching is known to be noisy) can drag a mean wildly off while
    most of the patch is actually fine. A median is unaffected by one or a
    few such outliers as long as they're a minority of the patch."""
    h, w = depth_frame.shape
    u0, u1 = max(0, u - radius), min(w, u + radius + 1)
    v0, v1 = max(0, v - radius), min(h, v + radius + 1)
    patch = depth_frame[v0:v1, u0:u1]
    valid = patch[(patch > 0) & (patch < 65535)]
    if valid.size == 0:
        return None
    return float(np.median(valid)) / 1000.0  # mm -> m


def pixel_depth_to_camera_point(u, v, depth_m, camera_matrix, dist_coeffs):
    """Back-project an undistorted pixel + depth reading into a 3D point in
    the camera's own frame (meters). Uses cv2.undistortPoints rather than a
    naive pinhole formula -- OAK-D's distortion coefficients are large
    enough (confirmed when reading them off the device) that skipping
    undistortion here would introduce a real, avoidable error."""
    pts = np.array([[[float(u), float(v)]]], dtype=np.float64)
    undistorted = cv2.undistortPoints(pts, camera_matrix, dist_coeffs)
    x_norm, y_norm = undistorted[0, 0]
    return np.array([x_norm * depth_m, y_norm * depth_m, depth_m])


def solve_ik_iterative(kinematics, current_joint_pos_deg, desired_ee_pose,
                        orientation_weight=0.0, max_iters=50, tol_deg=1e-3):
    """RobotKinematics.inverse_kinematics() is an INCREMENTAL solver, not a
    one-shot solve -- confirmed empirically: a single call left tens of mm
    of residual on a clearly-reachable point, while feeding its own output
    back in as the next call's seed converged to ~0 within 50 iterations.
    This matches how lerobot's own robot_kinematic_processor.py uses it
    (called every control cycle, carrying q_curr forward) -- replicated
    here as an explicit loop since this script isn't itself a per-cycle
    control loop."""
    q = current_joint_pos_deg
    for _ in range(max_iters):
        q_next = kinematics.inverse_kinematics(q, desired_ee_pose, orientation_weight=orientation_weight)
        if np.max(np.abs(q_next - q)) < tol_deg:
            return q_next
        q = q_next
    return q


def orientation_error_deg(R_achieved, R_target):
    """Angle (deg) between two rotation matrices -- 0 means identical orientation."""
    R_diff = R_achieved @ R_target.T
    cos_angle = np.clip((np.trace(R_diff) - 1.0) / 2.0, -1.0, 1.0)
    return np.degrees(np.arccos(cos_angle))


def rotate_target_orientation_for(target_xyz):
    """A single constant TARGET_ORIENTATION fights shoulder_pan directly: that
    joint's whole job is to change the end effector's yaw as it swings left/
    right, but a fixed full 3-DOF rotation locks yaw to one value regardless
    of target. Confirmed empirically: achieved Y clustered at ~0.01-0.05m
    across FOUR clicks whose requested Y ranged from -0.134 to +0.182 (a
    316mm spread) -- the solver was fighting the yaw lock, not failing to
    reach because of reach/torque limits. Fix: re-aim yaw at each target's own
    azimuth (same direction shoulder_pan needs to point), keeping the same
    relative tilt (pitch/roll) TARGET_ORIENTATION was captured with, by
    rotating it about the world Z axis by the difference between the new
    target's azimuth and the reference pose's own azimuth."""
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


def capture_snapshot(rgb_queue, warmup=0):
    """Grab the next OAK-D RGB frame (RGB order), discarding `warmup` first --
    used ONLY for the one-time startup warmup (auto-exposure needs time to
    converge, and the queue is fresh/empty right after pipeline.start() so
    there's no staleness risk here)."""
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
    """Discard all currently-queued frames, then wait for and return the next
    genuinely NEW one. Needed for every snapshot shown mid-session (after a
    move, after the click/confirm prompts) -- confirmed empirically that the
    output queue does NOT evict old frames to make room for new ones; once
    full it silently DROPS incoming frames instead, so any gap in reading
    (a multi-second move, time spent deciding where to click) leaves only
    stale, pre-gap frames sitting in the queue. A plain tryGet() -- even
    discarding a few first -- returns one of those stale frames, not the
    camera's current view, which is exactly why the arm's displayed position
    looked wrong even though its real (encoder-read) position was correct."""
    while rgb_queue.tryGet() is not None:
        pass  # drain every stale frame already buffered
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
    """Show a snapshot, wait for one click or window close. Returns (u, v) or None.
    If last_click is given, marks it with a small red dot so the previous
    click stays visible for comparison when picking the next one."""
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.imshow(frame_rgb)
    if last_click is not None:
        ax.plot(last_click[0], last_click[1], 'ro', markersize=8, markeredgecolor='white', markeredgewidth=1)
    ax.set_title("Click the point to test (close window / press 'q' then Enter in "
                  "the terminal to quit)", fontsize=11)
    ax.axis("off")
    pts = plt.ginput(1, timeout=0)
    plt.close(fig)
    if not pts:
        return None
    return int(round(pts[0][0])), int(round(pts[0][1]))


def main():
    print("GB03 -- OAK-D calibration validation")
    print("=" * 50)

    if not os.path.exists(OAKD_TO_ROBOT_PATH) or not os.path.exists(OAKD_INTRINSICS_PATH):
        print(f"Missing {OAKD_TO_ROBOT_PATH} or {OAKD_INTRINSICS_PATH} -- "
              f"run GB01_charuco_capture_poses.py + GB02_charuco_solve_calibration.py first.")
        return
    oakd_to_robot = np.load(OAKD_TO_ROBOT_PATH)
    intrinsics = np.load(OAKD_INTRINSICS_PATH, allow_pickle=True).item()
    camera_matrix = intrinsics["camera_matrix"]
    dist_coeffs = intrinsics["dist_coeffs"]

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
        # Without this, depth's pixel grid matches the MONO camera pair's own
        # viewpoint (physically offset from the color sensor), NOT the RGB
        # image being clicked on -- confirmed as the real cause of a large,
        # calibration-independent mismatch (achieved position matched the
        # computed target to 20mm by the robot's own FK, yet the arm visibly
        # landed nowhere near the clicked point in the same camera's image).
        stereo.setDepthAlign(dai.CameraBoardSocket.CAM_A)
        left_cam.requestFullResolutionOutput().link(stereo.left)
        right_cam.requestFullResolutionOutput().link(stereo.right)
        # setDepthAlign() alone was NOT enough in testing -- depth_queue stayed
        # empty until the RGB output was also explicitly linked as the alignment
        # reference. With this link, depth comes out the same shape as RGB and
        # tryGet() actually produces frames.
        rgb_out.link(stereo.inputAlignTo)
        depth_queue = stereo.depth.createOutputQueue(maxSize=4, blocking=False)

        pipeline.start()
        print("OAK-D pipeline running.")

        robot_config = SO101FollowerConfig(port=PORT, id=ROBOT_ID, cameras={})
        robot = SO101Follower(robot_config)

        try:
            robot.connect()
            print("Robot connected.")

            # Session-local servo gain override, NOT a change to shared config --
            # lerobot's own configure() (run inside connect(), see
            # so_follower_base.py) sets P_Coefficient=16 (halved from the library
            # default 32, "to avoid shakiness") and I_Coefficient=0 for every
            # motor. With zero integral gain, a position loop can never cancel a
            # CONSTANT disturbance like gravity -- confirmed empirically: a fixed
            # target orientation (which pushes shoulder_lift/elbow_flex/wrist_flex
            # into a more gravity-loaded configuration than position-only moves
            # needed) left 11.77deg of orientation error and 53mm of position
            # error, timing out instead of converging. Restoring P to the default
            # and adding a small I on just these three gravity-loaded joints
            # dropped that to 2.30deg / 11.2mm -- better, but still visibly off
            # at farther/more torque-demanding targets. Doubling I to 16 and
            # re-testing on a FARTHER target (0.42m vs 0.37m) than the first
            # test dropped it further to 0.75deg / 9.1mm -- better accuracy on
            # a harder target, confirming the integral term (not just P) is
            # what's doing the real work here. This only touches this script's
            # own running session -- connect() resets to the shared defaults
            # for every other script, including future runs of this one.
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

                # Same staleness risk as the RGB queue -- drain buffered depth
                # frames first so this reflects the current scene, not one
                # from before the last move/click/confirm delay.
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
                hover_target = point_robot + np.array([0.0, 0.0, HOVER_HEIGHT_M])

                print(f"\nClicked ({u}, {v})  depth={depth_m * 1000:.0f}mm")
                print(f"  Camera-frame point: {point_cam}")
                print(f"  Robot-frame point:  {point_robot}")
                print(f"  Hover target (+{HOVER_HEIGHT_M * 100:.0f}cm z): {hover_target}")

                if np.linalg.norm(hover_target) > SAFETY_MAX_REACH_M:
                    print(f"  REFUSING: target is {np.linalg.norm(hover_target):.3f}m from the robot "
                          f"base, farther than the {SAFETY_MAX_REACH_M}m safety limit. "
                          f"Likely a bad depth reading or calibration error -- not moving.")
                    continue
                if hover_target[2] < SAFETY_MIN_Z_M:
                    print(f"  REFUSING: target z={hover_target[2]:.3f}m is at/below the "
                          f"{SAFETY_MIN_Z_M}m safety floor -- not moving.")
                    continue

                confirm = input("  Move the arm here? [y/N]: ").strip().lower()
                if confirm != "y":
                    print("  Skipped.")
                    continue

                target_orientation = rotate_target_orientation_for(hover_target)

                obs = robot.get_observation()
                current_joint_pos_deg = joint_pos_deg_from_obs(obs, kinematics)
                desired_ee_pose = np.eye(4)
                desired_ee_pose[:3, :3] = target_orientation
                desired_ee_pose[:3, 3] = hover_target
                target_joint_pos_deg = solve_ik_iterative(
                    kinematics, current_joint_pos_deg, desired_ee_pose, orientation_weight=ORIENTATION_WEIGHT
                )

                # IK-only check, BEFORE moving: does the solved joint config even
                # reach the intended target via FK? Separates "IK/calibration is
                # wrong" from "the P-controller didn't physically get there in
                # time" -- the first real test run conflated the two (an 8s
                # timeout made the achieved-vs-intended error uninterpretable).
                ik_fk_check = kinematics.forward_kinematics(target_joint_pos_deg)
                ik_residual = ik_fk_check[:3, 3] - hover_target
                ik_orient_err = orientation_error_deg(ik_fk_check[:3, :3], target_orientation)
                print(f"  IK solution's own FK (before moving): {ik_fk_check[:3, 3]}  "
                      f"residual={ik_residual}  (|residual|={np.linalg.norm(ik_residual) * 1000:.1f}mm, "
                      f"orientation_error={ik_orient_err:.2f}deg)")
                if np.linalg.norm(ik_residual) > 0.02 or ik_orient_err > 2.0:
                    print("  NOTE: IK itself didn't converge close to the target (position >20mm or "
                          "orientation >2deg) -- likely unreachable/awkward for this pose+orientation "
                          "combination, independent of calibration.")

                targets = dict(zip(kinematics.joint_names, target_joint_pos_deg))
                p_control_to_target(robot, targets)

                obs_after = robot.get_observation()
                achieved_pose = kinematics.forward_kinematics(joint_pos_deg_from_obs(obs_after, kinematics))
                achieved_pos = achieved_pose[:3, 3]
                error = achieved_pos - hover_target
                achieved_orient_err = orientation_error_deg(achieved_pose[:3, :3], target_orientation)
                print(f"  Achieved gripper_frame_link position: {achieved_pos}")
                print(f"  Error vs. intended hover target: {error}  (|error|={np.linalg.norm(error) * 1000:.1f}mm, "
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
