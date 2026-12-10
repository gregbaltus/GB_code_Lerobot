#!/usr/bin/env python3
"""
capture_poses.py

Fully autonomous data capture for a joint camera-extrinsic + hoe-tip-offset
calibration (no ChArUco board, no human clicking/pivoting). Drives the arm
through a predefined grid of hover points (chosen within the region already
confirmed reachable/safe/in-view during the GB06 session), and at each
point saves:
  - frame_NNN_rgb.png     -- OAK-D RGB frame
  - frame_NNN_depth.npy   -- OAK-D depth frame (mm, uint16, same convention
                             as GB03/GB06)
  - frame_NNN_pose.npy    -- the ACTUAL achieved gripper_frame_link 4x4
                             pose (FK from the live joint encoders AFTER
                             the move, not the commanded target -- robust
                             to residual IK/control error)

No human interaction needed during the run. After this, a human (here,
Claude) looks at each saved RGB frame to pick out the hoe tip's pixel
location -- that annotation step happens separately, in
solve_calibration.py, not here.

Targets are expressed as hover points in ROBOT-BASE frame (same frame
GB03/GB06 already validated against real camera clicks), not derived from
any camera at all -- this script needs zero calibration to run, since IK
only needs a desired end-effector pose in robot-base frame.

Run with: /home/gregory/miniconda3/envs/lerobot/bin/python capture_poses.py
"""

import glob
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

# Same fixed tilt + yaw-tracking convention already validated in GB06 --
# re-aims yaw at each target's own azimuth, keeps the same relative tilt.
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

SAFETY_MAX_REACH_M = 0.45
SAFETY_MIN_Z_M = -0.25

URDF_PATH = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "GB_code_classic_method", "so101_new_calib.urdf",
))
TARGET_FRAME_NAME = "gripper_frame_link"

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "captured_frames")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Hover points in ROBOT-BASE frame (x=reach, y=lateral, z=up).
#
# Round 1 (14 points, x up to 0.33, no tilt variation at all) solved an
# offset of 101.5mm, residual spread mean=36.5/max=80.9mm, and validated
# well live (<5mm) at two moderate-reach points.
#
# Round 2 (12 points, added far-reach up to x=0.39m + small +-6..8deg
# tilts on the closer points) solved a DIFFERENT offset (141.9mm) with a
# similar mean residual (31.6mm) but a worse max (93.6mm, all on the one
# far-reach pose at x=0.39). Leave-one-out analysis showed the solved
# offset swings by 40-50mm depending on which poses are included even
# though the residual stays similarly small -- a classic sign of a
# poorly-conditioned fit (multiple (rotation, offset) combinations explain
# the data almost equally well) rather than one single bad data point.
# The likely cause: the added tilts were too small/too few to meaningfully
# diversify the ROTATION part of the solve (same root cause as ChArUco's
# own early self-calibration struggling when the board always faced the
# camera the same way -- see project plan).
#
# Round 3 (this one): explicitly separate the two jobs. Far-reach points
# (x>=0.32m) keep ZERO tilt -- they already capture reliably and are
# valuable for position accuracy at distance, but have the least IK margin
# to spare for extra tilt. Moderate-reach points (x<0.32m) get BIGGER,
# more varied tilts (up to +-20deg, many more pitch/roll combinations) --
# these have margin to spare, and are the ones doing the real work of
# constraining camera_to_robot's rotation.
TARGET_POINTS = [
    # moderate reach (x < 0.32m) -- orientation diversity lives here
    (0.20, -0.10, -0.02),
    (0.20,  0.00, -0.03),
    (0.20,  0.10, -0.02),
    (0.22, -0.05, -0.035),
    (0.22,  0.05, -0.015),
    (0.24, -0.11, -0.02),
    (0.24,  0.00, -0.025),
    (0.24,  0.11, -0.02),
    (0.26, -0.03, -0.01),
    (0.26,  0.03, -0.03),
    (0.28, -0.10, -0.02),
    (0.28,  0.00, -0.025),
    (0.28,  0.10, -0.02),
    (0.30, -0.05, -0.03),
    (0.30,  0.05, -0.015),
    # far reach (x >= 0.32m) -- zero tilt, reliable position-accuracy coverage
    (0.32, -0.09, -0.02),
    (0.32,  0.00, -0.025),
    (0.32,  0.09, -0.02),
    (0.34,  0.03, -0.015),
    (0.36, -0.07, -0.02),
    (0.36,  0.00, -0.02),
    (0.36,  0.07, -0.02),
    (0.39, -0.05, -0.015),
    (0.39,  0.00, -0.02),
    (0.39,  0.05, -0.015),
]

# Additional pitch/roll tilts (degrees), applied on top of the yaw-tracking
# rotation and cycled across the moderate-reach poses by index, so the
# captured set has real orientation diversity instead of every pose sharing
# the same relative tilt. NOT applied to far-reach poses (see above).
ORIENTATION_PERTURBATIONS_DEG = [
    (0, 0),
    (18, 0),
    (-18, 0),
    (0, 18),
    (0, -18),
    (12, 12),
    (-12, -12),
    (12, -12),
    (-12, 12),
    (9, 0),
    (-9, 0),
    (0, 9),
    (0, -9),
    (18, -18),
]
FAR_REACH_NO_TILT_THRESHOLD_M = 0.32


def extra_tilt_matrix(pitch_deg, roll_deg):
    p = np.radians(pitch_deg)
    r = np.radians(roll_deg)
    Rx = np.array([
        [1.0, 0.0, 0.0],
        [0.0, np.cos(r), -np.sin(r)],
        [0.0, np.sin(r), np.cos(r)],
    ])
    Ry = np.array([
        [np.cos(p), 0.0, np.sin(p)],
        [0.0, 1.0, 0.0],
        [-np.sin(p), 0.0, np.cos(p)],
    ])
    return Ry @ Rx


def joint_pos_deg_from_obs(obs, kinematics):
    values = [obs[f"{name}.pos"] for name in kinematics.joint_names]
    return np.array(values, dtype=np.float64)


def move_to(robot, targets, kp=KP, control_freq=CONTROL_FREQ, duration=6.0):
    dt = 1.0 / control_freq
    for _ in range(int(duration * control_freq)):
        obs = robot.get_observation()
        action = {f"{j}.pos": obs[f"{j}.pos"] + kp * (t - obs[f"{j}.pos"]) for j, t in targets.items()}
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
    for step in range(max_steps):
        obs = robot.get_observation()
        errors = {joint: target - obs[f"{joint}.pos"] for joint, target in targets.items()}
        total_error = sum(abs(e) for e in errors.values())
        if total_error < threshold:
            return True
        gain = kp_fine if total_error < fine_threshold_deg else kp
        action = {f"{joint}.pos": obs[f"{joint}.pos"] + gain * e for joint, e in errors.items()}
        robot.send_action(action)
        time.sleep(dt)
    return False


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


def main():
    print("Calibration_by_Claude -- autonomous pose capture")
    print("=" * 50)

    if not os.path.exists(URDF_PATH):
        print(f"URDF not found at '{URDF_PATH}'.")
        return
    kinematics = RobotKinematics(URDF_PATH, TARGET_FRAME_NAME)

    stale = glob.glob(os.path.join(OUTPUT_DIR, "frame_*.png")) + glob.glob(os.path.join(OUTPUT_DIR, "frame_*.npy"))
    for f in stale:
        os.remove(f)
    if stale:
        print(f"Cleared {len(stale)} stale frame file(s) from a previous capture.")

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

        saved = 0
        try:
            robot.connect()
            print("Robot connected.")

            GRAVITY_LOADED_JOINTS = ["shoulder_lift", "elbow_flex", "wrist_flex"]
            with robot.bus.torque_disabled(GRAVITY_LOADED_JOINTS):
                for motor in GRAVITY_LOADED_JOINTS:
                    robot.bus.write("P_Coefficient", motor, 32)
                    robot.bus.write("I_Coefficient", motor, 16)

            move_to(robot, {j: 0.0 for j in JOINT_NAMES})
            print(f"Warming up OAK-D ({WARMUP_FRAMES} frames) ...")
            for _ in range(WARMUP_FRAMES):
                while rgb_queue.tryGet() is None:
                    time.sleep(0.02)

            for i, target_xyz in enumerate(TARGET_POINTS):
                target_xyz = np.array(target_xyz, dtype=np.float64)

                if np.linalg.norm(target_xyz) > SAFETY_MAX_REACH_M:
                    print(f"  [{i}] SKIP: {np.linalg.norm(target_xyz):.3f}m exceeds safety reach.")
                    continue
                if target_xyz[2] < SAFETY_MIN_Z_M:
                    print(f"  [{i}] SKIP: z={target_xyz[2]:.3f}m below safety floor.")
                    continue

                if target_xyz[0] >= FAR_REACH_NO_TILT_THRESHOLD_M:
                    pitch_deg, roll_deg = 0, 0
                else:
                    pitch_deg, roll_deg = ORIENTATION_PERTURBATIONS_DEG[i % len(ORIENTATION_PERTURBATIONS_DEG)]
                target_orientation = rotate_target_orientation_for(target_xyz) @ extra_tilt_matrix(pitch_deg, roll_deg)
                obs = robot.get_observation()
                current_joint_pos_deg = joint_pos_deg_from_obs(obs, kinematics)
                desired_ee_pose = np.eye(4)
                desired_ee_pose[:3, :3] = target_orientation
                desired_ee_pose[:3, 3] = target_xyz
                target_joint_pos_deg = solve_ik_iterative(
                    kinematics, current_joint_pos_deg, desired_ee_pose, orientation_weight=ORIENTATION_WEIGHT
                )

                ik_fk_check = kinematics.forward_kinematics(target_joint_pos_deg)
                ik_residual_mm = np.linalg.norm(ik_fk_check[:3, 3] - target_xyz) * 1000
                if ik_residual_mm > 25.0:
                    print(f"  [{i}] SKIP: IK residual {ik_residual_mm:.1f}mm too large (unreachable pose).")
                    continue

                targets = dict(zip(kinematics.joint_names, target_joint_pos_deg))
                reached = p_control_to_target(robot, targets)
                time.sleep(0.3)  # settle

                obs_after = robot.get_observation()
                achieved_pose = kinematics.forward_kinematics(joint_pos_deg_from_obs(obs_after, kinematics))

                rgb_frame = get_fresh_frame(rgb_queue)
                depth_frame = get_fresh_depth(depth_queue)
                if rgb_frame is None or depth_frame is None:
                    print(f"  [{i}] SKIP: no camera frame.")
                    continue

                cv2.imwrite(os.path.join(OUTPUT_DIR, f"frame_{saved:03d}_rgb.png"), rgb_frame)
                np.save(os.path.join(OUTPUT_DIR, f"frame_{saved:03d}_depth.npy"), depth_frame)
                np.save(os.path.join(OUTPUT_DIR, f"frame_{saved:03d}_pose.npy"), achieved_pose)
                print(f"  [{i}] Saved frame_{saved:03d}  target={target_xyz}  tilt=(pitch={pitch_deg},roll={roll_deg})  "
                      f"reached={reached}  achieved_pos={achieved_pose[:3, 3]}")
                saved += 1

        except KeyboardInterrupt:
            print("\nInterrupted.")
        except Exception as e:
            print(f"Error: {e}")
            traceback.print_exc()
        finally:
            print(f"\nSaved {saved} pose(s). Returning to rest ...")
            try:
                move_to(robot, {j: 0.0 for j in JOINT_NAMES})
                move_to(robot, REST_POSITION)
            except Exception:
                pass
            if robot.is_connected:
                robot.disconnect()
            pipeline.stop()
            print("Done.")


if __name__ == "__main__":
    main()
