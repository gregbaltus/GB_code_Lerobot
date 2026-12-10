#!/usr/bin/env python3
"""
GB05_hoe_tip_pivot_calibrate_manual.py

Same pivot calibration as GB04_hoe_tip_pivot_calibrate.py (derives the
fixed offset from `gripper_frame_link` to the physical hoe tip -- see that
file's docstring for the full method), but positioning the arm by hand
instead of through the leader-arm teleop. Written after a real GB04
session came back with a consistency WARNING -- teleoperating precisely
enough for this (small, repeated, exact-point touches) is hard, and the
leader-arm link adds its own backlash/lag on top of whatever's actually
being measured. Direct manual guidance removes that whole source of
noise. No teleop device is connected here at all.

How this works: torque is disabled on the 5 ARM_JOINTS (everything except
"gripper") for the whole session, so you can freely move the arm by hand
-- it goes limp on those joints, you support its weight. The gripper/jaw
joint (which the hoe is mounted on) keeps torque ENABLED and pinned to its
starting value throughout, for the same reason as GB04/GB01: the hoe's
position relative to gripper_frame_link depends on jaw angle, so it must
stay fixed for the offset to mean anything.

Safety note handled here, not left as a surprise: while torque is
disabled, each loop tick re-writes every free joint's own goal position to
its own just-read present position (a no-op while limp). This keeps the
servos' internal goal-position register from going stale -- without it,
re-enabling torque at the end would make the arm lurch back toward
whatever pose it was in before you started moving it by hand, instead of
holding still exactly where you left it.

Procedure:
  1. Pick any fixed physical point that won't move (pushpin, notch/divot).
  2. By hand, hold the hoe tip against that same point, press RIGHT ARROW
     to capture this pose's gripper2base FK matrix.
  3. Move the arm (by hand) to a clearly different wrist orientation,
     touch the SAME point again, capture again. Repeat for at least
     MIN_POSES (4), ideally RECOMMENDED_POSES (6-8).
  4. ESC when done -- solves immediately and overwrites the same
     hoe_tip_offset.npy GB04 writes (whichever script you run last is the
     one whose result is used downstream).

Run with: /home/gregory/miniconda3/envs/lerobot/bin/python GB05_hoe_tip_pivot_calibrate_manual.py
"""

import os
import time
import traceback

import numpy as np

from lerobot.model.kinematics import RobotKinematics
from lerobot.robots.so_follower.so101_follower.config_so101_follower import SO101FollowerConfig
from lerobot.robots.so_follower.so101_follower.so101_follower import SO101Follower
from lerobot.utils.control_utils import init_keyboard_listener, is_headless

# ---------------------------------------------------------------------------
# Robot only -- no teleop/leader arm in this version.
# ---------------------------------------------------------------------------
PORT = "/dev/ttyACM1"
ROBOT_ID = "my_awesome_follower_arm_binnette"

FPS = 30

# Every joint except the gripper/jaw (which the hoe is mounted on) is freed
# for manual manipulation.
ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]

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

# Same output file GB04 writes -- whichever script you run last "wins" for
# anything downstream that reads it.
OUTPUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hoe_tip_offset.npy")

# Same reporting convention as GB04 / GB02_charuco_solve_calibration.py.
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
    """Identical math to GB04_hoe_tip_pivot_calibrate.py's function of the
    same name -- see there for the full derivation. Kept as a plain copy
    here rather than cross-imported, matching this project's convention of
    self-contained GB_code_* scripts."""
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
    print("GB05 -- hoe-tip pivot calibration (manual manipulation, camera-free)")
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

    gripper2base_list = []
    listener = None
    torque_free = False

    try:
        robot.connect()
        print("Robot connected.")

        # Same reasoning as GB04/GB01: the hoe sits on the MOVING jaw, so
        # its position relative to gripper_frame_link depends on jaw
        # angle. Lock it at its current value for the whole session.
        fixed_gripper_pos = robot.get_observation()["gripper.pos"]
        print(f"Locking gripper/jaw at {fixed_gripper_pos:.2f} for the whole session.")

        # Stiffen the gripper/jaw joint's own hold, same fix/reasoning as
        # the GRAVITY_LOADED_JOINTS override in GB03/GB06: the stock servo
        # tuning has I_Coefficient=0 on every motor, so a P-only position
        # loop can't fully cancel a SUSTAINED disturbance torque -- gravity
        # there, contact force here. The hoe sticks out ~10cm from the
        # gripper joint's own rotation axis (confirmed by direct
        # measurement, see the project plan), so even a small, inconsistent
        # push-back torque while pressing the tip against the pivot point
        # translates into a large, inconsistent tip displacement -- a very
        # plausible real cause of the first two GB05 attempts' large,
        # noisy residuals. Boosting P/I here makes the jaw resist contact
        # force instead of quietly deflecting under it.
        with robot.bus.torque_disabled(["gripper"]):
            robot.bus.write("P_Coefficient", "gripper", 32)
            robot.bus.write("I_Coefficient", "gripper", 16)
        print("Stiffened the gripper/jaw joint's P/I gains to resist contact-force deflection.")

        print(f"Disabling torque on {ARM_JOINTS} -- the arm will go limp on "
              "these joints. Support its weight by hand.")
        robot.bus.disable_torque(ARM_JOINTS)
        torque_free = True

        listener, events = init_keyboard_listener()
        print(
            "\nBy hand, hold the hoe tip against a fixed physical point (pushpin, "
            "notch, divot -- anything that won't move). Touch GENTLY -- just enough "
            "for repeatable contact, not a firm press, since pressing hard loads the "
            "gripper/jaw joint itself (which the hoe is mounted on) and can deflect "
            "it slightly, moving the tip. Touch that SAME point from several clearly "
            "different wrist orientations -- vary mainly wrist_flex/wrist_roll, keep "
            "shoulder_pan/shoulder_lift/elbow_flex as still as the geometry allows "
            "(those have the longest lever arm to the tip, so their own backlash "
            "matters most).\n"
            "  RIGHT ARROW = capture this pose\n"
            "  ESC         = done, solve\n"
            f"Need at least {MIN_POSES} poses, {RECOMMENDED_POSES}+ recommended.\n"
        )

        dt = 1.0 / FPS
        while not events["stop_recording"]:
            start = time.perf_counter()

            obs = robot.get_observation()
            # Shadow-write each free joint's goal position to its own
            # current reading (a no-op while torque is off) so the
            # servo's goal-position register never goes stale -- without
            # this, re-enabling torque at the end would snap the arm back
            # toward whatever it was commanded to before this session
            # instead of holding still where you left it. Also re-send
            # the gripper's fixed value every cycle, same as GB04.
            action = {f"{j}.pos": obs[f"{j}.pos"] for j in ARM_JOINTS}
            action["gripper.pos"] = fixed_gripper_pos
            robot.send_action(action)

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
        if torque_free and robot.is_connected:
            # Goal position was continuously shadowed to present position
            # every loop tick above, so this re-enable holds in place --
            # no snap back to a stale pre-session target.
            print("\nRe-enabling torque (arm will hold its current pose) ...")
            robot.bus.enable_torque(ARM_JOINTS)

        print("Disconnecting ...")
        if robot.is_connected:
            robot.disconnect()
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
