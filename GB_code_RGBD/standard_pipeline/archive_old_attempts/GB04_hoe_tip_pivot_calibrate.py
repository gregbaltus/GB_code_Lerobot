#!/usr/bin/env python3
"""
GB04_hoe_tip_pivot_calibrate.py

Derives the fixed offset vector from `gripper_frame_link` (FK's tool frame)
to the actual physical hoe tip -- needed so a trajectory target can be
expressed as "the hoe tip must be at this point," not "gripper_frame_link
must be at this point."

Camera-free "pivot calibration" (the standard tool-tip calibration
technique, same idea as calibrating a surgical tool's tip): touch the SAME
physical point with the hoe tip from several different wrist orientations,
log gripper2base FK at each touch, then solve for the one offset vector
that explains all of them. Deliberately NOT routed through the OAK-D
camera chain -- that calibration has a confirmed ~43.7mm self-consistency
spread (see GB02_charuco_solve_calibration.py), which would bake up to
43mm of error into every future Z-target if reused here. Pivot calibration
is accurate to encoder/FK precision instead, with no camera involved at
all.

Procedure:
  1. Pick any fixed physical point that won't move during this session
     (a pushpin in a block, a notch/divot) -- its location is NEVER
     measured or needed, it's solved for as a throwaway unknown.
  2. Teleop the hoe tip to touch that same point, press RIGHT ARROW to
     capture this pose's gripper2base FK matrix.
  3. Move to a clearly different wrist orientation, touch the SAME point
     again, capture again. Repeat for at least MIN_POSES (4), ideally
     RECOMMENDED_POSES (6-8) -- the more different the orientations, the
     better conditioned the solve.
  4. ESC when done -- solves immediately (pure numpy least squares, no
     separate solve script/env needed, unlike the OAK-D calibration).

The gripper/jaw joint is LOCKED at session start, same reasoning as
GB01_charuco_capture_poses.py: the hoe is mounted on the MOVING jaw, so
its position relative to gripper_frame_link depends on jaw angle -- this
must be locked at whatever value the hoe will actually be fixed at during
real trajectories, or the "fixed" offset wouldn't be fixed at all.

Run with: /home/gregory/miniconda3/envs/lerobot/bin/python GB04_hoe_tip_pivot_calibrate.py
"""

import os
import time
import traceback

import numpy as np

from lerobot.model.kinematics import RobotKinematics
from lerobot.processor import make_default_processors
from lerobot.robots.so_follower.so101_follower.config_so101_follower import SO101FollowerConfig
from lerobot.robots.so_follower.so101_follower.so101_follower import SO101Follower
from lerobot.teleoperators.so_leader.so101_leader.config_so101_leader import SO101LeaderConfig
from lerobot.teleoperators.so_leader.so101_leader.so101_leader import SO101Leader
from lerobot.utils.control_utils import init_keyboard_listener, is_headless

# ---------------------------------------------------------------------------
# Robot / teleop -- same ports as every other GB_code_RGBD script
# ---------------------------------------------------------------------------
PORT = "/dev/ttyACM1"
ROBOT_ID = "my_awesome_follower_arm_binnette"

TELEOP_PORT = "/dev/ttyACM0"
TELEOP_ID = "my_awesome_leader_arm"

FPS = 30

# ---------------------------------------------------------------------------
# Kinematics -- same URDF/frame already used by every other GB_code_RGBD
# calibration script.
# ---------------------------------------------------------------------------
URDF_PATH = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "GB_code_classic_method", "so101_new_calib.urdf",
))
TARGET_FRAME_NAME = "gripper_frame_link"

MIN_POSES = 4          # absolute minimum for the 6-unknown least-squares solve to be
                        # non-singular (3 equations/pose); below this, refuse to solve
RECOMMENDED_POSES = 6   # not enforced, just a printed nudge -- more orientation
                        # diversity conditions the solve better

OUTPUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hoe_tip_offset.npy")

# Consistency-check thresholds, same spirit/scale as
# GB02_charuco_solve_calibration.py's check_board_to_gripper_consistency
# (PASS / borderline / WARNING bands) -- not the same physical quantity,
# just a reused reporting convention for "how well did the poses agree."
CONSISTENCY_PASS_MM = 5.0
CONSISTENCY_WARN_MM = 15.0


def joint_pos_deg_from_obs(obs, kinematics):
    """Build the FK input array by NAME, in kinematics.joint_names order --
    never assume positional order matches this project's own joint names."""
    try:
        values = [obs[f"{name}.pos"] for name in kinematics.joint_names]
    except KeyError as e:
        raise RuntimeError(
            f"URDF joint name {e} not found in robot observation. "
            f"kinematics.joint_names={kinematics.joint_names}. Check the URDF."
        ) from e
    return np.array(values, dtype=np.float64)


def solve_pivot_calibration(gripper2base_list):
    """Standard tool-tip ("pivot") calibration: the hoe tip touched the SAME
    physical point at every captured pose, so for each pose i:
        fixed_point = t_i + R_i @ offset
    (t_i, R_i are that pose's gripper2base translation/rotation, offset is
    the unknown local tip vector we want, fixed_point is the unknown world
    point we don't care about). Stacking all poses gives a linear system
    in the combined unknown x = [offset; fixed_point] (6,):
        R_i @ offset - fixed_point = -t_i
    solved by least squares across all captured poses at once.

    Returns (offset, fixed_point, residuals_mm) where residuals_mm is each
    pose's own prediction of fixed_point minus the fitted fixed_point --
    the spread of those is the calibration's own self-consistency check.
    """
    n = len(gripper2base_list)
    A = np.zeros((3 * n, 6))
    b = np.zeros(3 * n)
    for i, g2b in enumerate(gripper2base_list):
        R_i = g2b[:3, :3]
        t_i = g2b[:3, 3]
        A[3 * i:3 * i + 3, 0:3] = R_i
        A[3 * i:3 * i + 3, 3:6] = -np.eye(3)
        b[3 * i:3 * i + 3] = -t_i

    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    offset = x[0:3]
    fixed_point = x[3:6]

    residuals_mm = []
    for g2b in gripper2base_list:
        R_i = g2b[:3, :3]
        t_i = g2b[:3, 3]
        predicted = t_i + R_i @ offset
        residuals_mm.append(np.linalg.norm(predicted - fixed_point) * 1000.0)

    return offset, fixed_point, np.array(residuals_mm)


def main():
    print("GB04 -- hoe-tip pivot calibration (camera-free)")
    print("=" * 50)

    if not os.path.exists(URDF_PATH):
        print(f"URDF not found at '{URDF_PATH}'.")
        return
    try:
        kinematics = RobotKinematics(URDF_PATH, TARGET_FRAME_NAME)
    except ImportError as e:
        print(f"{e}\nInstall with: pip install placo")
        return
    print(f"URDF joint names (FK input order): {kinematics.joint_names}")

    robot_config = SO101FollowerConfig(port=PORT, id=ROBOT_ID, cameras={})
    robot = SO101Follower(robot_config)
    teleop_config = SO101LeaderConfig(port=TELEOP_PORT, id=TELEOP_ID)
    teleop = SO101Leader(teleop_config)

    teleop_action_processor, robot_action_processor, _ = make_default_processors()

    gripper2base_list = []
    listener = None

    try:
        robot.connect()
        teleop.connect()
        print("Robot + teleop connected.")

        # Lock the gripper/jaw joint for the WHOLE session -- the hoe is
        # mounted on the MOVING jaw, so its position relative to
        # gripper_frame_link depends on jaw angle. Lock it at whatever
        # value the hoe will actually be fixed at during real trajectories
        # (its current value right now), same fix as GB01_charuco_capture_
        # poses.py for the same underlying reason.
        fixed_gripper_pos = robot.get_observation()["gripper.pos"]
        print(f"Locking gripper/jaw at {fixed_gripper_pos:.2f} for the whole session.")

        listener, events = init_keyboard_listener()
        print(
            "\nPin the hoe tip against a fixed physical point (pushpin, notch, "
            "divot -- anything that won't move). Touch that SAME point from "
            "several clearly different wrist orientations.\n"
            "  RIGHT ARROW = capture this pose\n"
            "  ESC         = done, solve\n"
            f"Need at least {MIN_POSES} poses, {RECOMMENDED_POSES}+ recommended.\n"
        )

        dt = 1.0 / FPS
        while not events["stop_recording"]:
            start = time.perf_counter()

            obs = robot.get_observation()
            act = teleop.get_action()
            act_processed_teleop = teleop_action_processor((act, obs))
            robot_action_to_send = robot_action_processor((act_processed_teleop, obs))
            robot_action_to_send["gripper.pos"] = fixed_gripper_pos
            robot.send_action(robot_action_to_send)

            if events["exit_early"]:
                if events["stop_recording"]:
                    break
                elif events["rerecord_episode"]:
                    events["rerecord_episode"] = False
                    events["exit_early"] = False
                else:
                    # Right arrow: capture.
                    joint_pos_deg = joint_pos_deg_from_obs(obs, kinematics)
                    gripper2base = kinematics.forward_kinematics(joint_pos_deg)
                    gripper2base_list.append(gripper2base)
                    print(f"  Captured pose {len(gripper2base_list)}")
                    events["exit_early"] = False

            elapsed = time.perf_counter() - start
            time.sleep(max(dt - elapsed, 0.0))

    except KeyboardInterrupt:
        print("\nInterrupted.")
    except Exception as e:
        print(f"Error: {e}")
        traceback.print_exc()
    finally:
        print("\nDisconnecting ...")
        if robot.is_connected:
            robot.disconnect()
        if teleop.is_connected:
            teleop.disconnect()
        if not is_headless() and listener:
            listener.stop()

        n = len(gripper2base_list)
        if n < MIN_POSES:
            print(f"\nOnly {n} pose(s) captured -- need at least {MIN_POSES} to solve. "
                  "Nothing saved. Run again.")
            return

        offset, fixed_point, residuals_mm = solve_pivot_calibration(gripper2base_list)
        spread_mm = float(np.ptp(residuals_mm))
        max_mm = float(np.max(residuals_mm))

        print(f"\nSolved from {n} pose(s):")
        print(f"  Hoe-tip offset (gripper_frame_link local frame, m): {offset}")
        print(f"  |offset| = {np.linalg.norm(offset) * 1000.0:.1f}mm "
              f"(sanity-check this against the hoe's rough visual length)")
        print(f"  Implied fixed point (robot frame, m, informational only): {fixed_point}")
        print(f"  Per-pose residual (mm): {np.round(residuals_mm, 2)}")
        print(f"  Residual spread (max-min, mm): {spread_mm:.2f}  (max: {max_mm:.2f})")
        if max_mm < CONSISTENCY_PASS_MM:
            print("  PASS -- poses agree tightly.")
        elif max_mm < CONSISTENCY_WARN_MM:
            print("  Borderline -- usable, but consider capturing more/more-varied poses.")
        else:
            print("  WARNING -- poses disagree a lot. Likely the pivot point moved "
                  "between touches, or the gripper/jaw wasn't actually locked. "
                  "Recapture before trusting this offset.")

        if n < RECOMMENDED_POSES:
            print(f"  (Only {n} poses captured -- {RECOMMENDED_POSES}+ recommended for a "
                  "better-conditioned solve.)")

        np.save(OUTPUT_PATH, {
            "offset": offset,
            "fixed_point_robot_frame": fixed_point,
            "num_poses": n,
            "residuals_mm": residuals_mm,
        })
        print(f"\nSaved to {OUTPUT_PATH}")
        print("Done.")


if __name__ == "__main__":
    main()
