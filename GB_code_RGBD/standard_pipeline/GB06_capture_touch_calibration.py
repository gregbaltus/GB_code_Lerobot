#!/usr/bin/env python3
"""
GB06_capture_touch_calibration.py

User's idea (2026-12-10): instead of trusting automated vision to find the
hoe tip in a photo (GB01's approach -- fragile near bright edges, picks
wrong blobs sometimes, see CALIBRATION_METHOD.md), let a HUMAN be the tip
detector. For each point: click a target pixel in the live OAK-D view (the
same click-a-pixel convention used everywhere else in this project), then
hand-position the arm until the real hoe tip is visibly touching that
exact spot, then press a key to record.

This produces exactly the same data shape GB02_solve_calibration.py
already consumes -- a (camera-frame point, achieved gripper_frame_link FK
pose) pair per sample -- just from a different, higher-quality source:
  - No automated image segmentation needed at all (you ARE the detector).
  - Because you're confirming REAL physical contact, whatever backlash/
    compliance the arm has at that exact configuration is already baked
    into the recorded FK pose, not estimated after the fact.
Caveat (see CALIBRATION_METHOD.md / the project plan): the solve still
fits a single RIGID offset + extrinsic. If the real error varies with
reach/pose, this will shrink it, not eliminate reach-dependence -- that's
what the planned video2 closed-loop servo is for. This is a cheap way to
make the servo's job easier, not a replacement for it.

How this works, mirroring the archived GB05_hoe_tip_pivot_calibrate_manual.py
pattern (hand positioning was more precise there than leader-arm teleop,
which had its own backlash/lag):
  - Torque is disabled on the 5 ARM_JOINTS for the WHOLE session -- the arm
    goes limp on those joints, you support its weight by hand. The
    gripper/jaw joint (hoe mount) keeps torque ENABLED and PINNED to its
    starting value throughout (same reasoning as every other script here:
    the hoe sits on the moving jaw, so its position relative to
    gripper_frame_link depends on jaw angle, and must stay fixed).
  - Each loop tick shadow-writes every free joint's goal position to its
    own current reading (a no-op while limp) so the servos' goal-position
    register never goes stale -- without this, re-enabling torque at the
    very end would snap the arm back toward a stale pre-session target
    instead of holding still where you left it.

Per-point workflow:
  1. A live OAK-D view pops up -- click where you want the hoe tip to end
     up. (Close the window / press 'q' then Enter in the terminal to
     finish the whole session instead of clicking.)
  2. The script prints a PROVISIONAL target computed from the CURRENT
     calibration -- just a hint/reference for where to aim, not assumed
     accurate (improving on that number is the whole point of this data).
  3. By hand, move the arm until the real hoe tip is touching that exact
     spot. Touch gently -- press lightly, not hard (pressing hard can
     deflect the gripper/jaw joint itself under load, same lesson as the
     archived pivot calibration).
       RIGHT ARROW = capture this point
       LEFT ARROW  = skip -- discard, pick a new target instead
       ESC         = finish the whole session
  4. Repeat. Aim for good coverage across near/mid/far reach and a few
     different areas of the bin -- this is exactly the kind of data that
     could also reveal whether a reach-dependent correction is worth
     adding later (the earlier attempt to detect that from noisy
     vision-based data was inconclusive; this cleaner data might not be).

Run with: /home/gregory/miniconda3/envs/lerobot/bin/python GB06_capture_touch_calibration.py

After capturing, run GB07_solve_calibration_with_touch.py to fit a new
calibration from this data (saved to NEW files, not overwriting the live
oakd_to_robot.npy/hoe_tip_offset.npy -- promote them manually once you've
reviewed the residuals, since this session can't validate them live).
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
from lerobot.utils.control_utils import init_keyboard_listener, is_headless

PORT = "/dev/ttyACM1"
ROBOT_ID = "my_awesome_follower_arm_binnette"

# Every joint except the gripper/jaw (which the hoe is mounted on) is freed
# for manual manipulation -- same convention as the archived GB05.
ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]

FPS = 30

RGB_SIZE = (1280, 800)
OAKD_FPS = 15
WARMUP_FRAMES = 15

DEPTH_PATCH_RADIUS_PX = 4

URDF_PATH = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "GB_code_classic_method", "so101_new_calib.urdf",
))
TARGET_FRAME_NAME = "gripper_frame_link"

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
OAKD_TO_ROBOT_PATH = os.path.join(THIS_DIR, "oakd_to_robot.npy")
HOE_TIP_OFFSET_PATH = os.path.join(THIS_DIR, "hoe_tip_offset.npy")
INTRINSICS_PATH = os.path.join(THIS_DIR, "oakd_intrinsics.npy")

OUTPUT_DIR = os.path.join(THIS_DIR, "captured_touch_poses")
PIXELS_PATH = os.path.join(OUTPUT_DIR, "touch_pixels.npy")


def joint_pos_deg_from_obs(obs, kinematics):
    values = [obs[f"{name}.pos"] for name in kinematics.joint_names]
    return np.array(values, dtype=np.float64)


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


def camera_point_to_robot(point_cam, cam_to_robot):
    point_h = np.append(point_cam, 1.0)
    return (cam_to_robot @ point_h)[:3]


def get_fresh_frame_bgr(rgb_queue, timeout_s=5.0):
    """Raw BGR, matching GB01's save convention (cv2.imwrite expects BGR)."""
    while rgb_queue.tryGet() is not None:
        pass
    frame = None
    t0 = time.time()
    while frame is None and time.time() - t0 < timeout_s:
        pkt = rgb_queue.tryGet()
        if pkt is not None:
            frame = pkt.getCvFrame()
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


def wait_for_click(frame_bgr):
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.imshow(frame_rgb)
    ax.set_title("Click where the HOE TIP should touch (close window / press 'q' "
                  "then Enter in the terminal to finish the session)", fontsize=11)
    ax.axis("off")
    pts = plt.ginput(1, timeout=0)
    plt.close(fig)
    if not pts:
        return None
    return int(round(pts[0][0])), int(round(pts[0][1]))


def hold_until_keypress(robot, events, arm_joints, fixed_gripper_pos, fps=FPS):
    """Shadow-write to hold position while torque-free; blocks until the
    user presses right arrow (capture), left arrow (skip), or esc (quit).
    Returns ('capture'|'skip'|'quit', obs_at_keypress)."""
    dt = 1.0 / fps
    while True:
        start = time.perf_counter()
        obs = robot.get_observation()
        action = {f"{j}.pos": obs[f"{j}.pos"] for j in arm_joints}
        action["gripper.pos"] = fixed_gripper_pos
        robot.send_action(action)

        if events["exit_early"]:
            if events["stop_recording"]:
                events["exit_early"] = False
                return "quit", obs
            elif events["rerecord_episode"]:
                events["rerecord_episode"] = False
                events["exit_early"] = False
                return "skip", obs
            else:
                events["exit_early"] = False
                return "capture", obs

        elapsed = time.perf_counter() - start
        time.sleep(max(dt - elapsed, 0.0))


def main():
    print("GB06 -- human-touch calibration data capture")
    print("=" * 60)

    if not (os.path.exists(OAKD_TO_ROBOT_PATH) and os.path.exists(HOE_TIP_OFFSET_PATH) and os.path.exists(INTRINSICS_PATH)):
        print("Missing current calibration files -- the provisional-target preview needs them, "
              "but you can still capture without trusting that preview. Continuing.")
    oakd_to_robot = np.load(OAKD_TO_ROBOT_PATH) if os.path.exists(OAKD_TO_ROBOT_PATH) else None
    intrinsics = np.load(INTRINSICS_PATH, allow_pickle=True).item()
    camera_matrix = intrinsics["camera_matrix"]
    dist_coeffs = intrinsics["dist_coeffs"]

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    try:
        kinematics = RobotKinematics(URDF_PATH, TARGET_FRAME_NAME)
    except ImportError as e:
        print(f"{e}\nInstall with: pip install placo")
        return

    robot_config = SO101FollowerConfig(port=PORT, id=ROBOT_ID, cameras={})
    robot = SO101Follower(robot_config)

    listener = None
    torque_free = False
    pixel_record = {}
    point_idx = 0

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

        try:
            robot.connect()
            print("Robot connected.")

            print(f"Warming up OAK-D ({WARMUP_FRAMES} frames) ...")
            for _ in range(WARMUP_FRAMES):
                get_fresh_frame_bgr(rgb_queue)

            fixed_gripper_pos = robot.get_observation()["gripper.pos"]
            print(f"Locking gripper/jaw at {fixed_gripper_pos:.2f} for the whole session.")

            # Same reasoning as the archived GB05: stiffen the jaw's own
            # P/I gains so it resists deflecting under the (gentle) contact
            # force of touching, rather than quietly bending and moving the
            # tip without the encoder seeing it.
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
                "\nReady. For each point:\n"
                "  1. Click where the hoe tip should touch in the pop-up window.\n"
                "  2. Hand-position the arm (gently!) until the tip is really there.\n"
                "  3. RIGHT ARROW = capture   LEFT ARROW = skip/reclick   ESC = finish\n"
            )

            while True:
                print(f"\n--- Point {point_idx}: click a target ---")
                frame_bgr = get_fresh_frame_bgr(rgb_queue)
                click = wait_for_click(frame_bgr)
                if click is None:
                    print("No click -- finishing session.")
                    break
                u, v = click

                depth_frame = get_fresh_depth(depth_queue)
                depth_m = average_depth_m(depth_frame, u, v)
                if depth_m is None:
                    print("  No valid depth at that pixel -- click a different point.")
                    continue

                print(f"  Clicked ({u},{v})  depth={depth_m * 1000:.0f}mm")
                if oakd_to_robot is not None:
                    point_cam_hint = pixel_depth_to_camera_point(u, v, depth_m, camera_matrix, dist_coeffs)
                    point_robot_hint = camera_point_to_robot(point_cam_hint, oakd_to_robot)
                    print(f"  Provisional target (current calibration, reference only): {point_robot_hint}")

                print("  Hand-position the arm now -- touch GENTLY, not firmly.")
                print("  RIGHT ARROW = capture   LEFT ARROW = skip/reclick   ESC = finish")

                result, obs = hold_until_keypress(robot, events, ARM_JOINTS, fixed_gripper_pos)
                if result == "quit":
                    print("Finishing session.")
                    break
                if result == "skip":
                    print("  Skipped -- pick a new target.")
                    continue

                # result == "capture": record fresh RGB+depth at the SAME
                # clicked pixel (the correspondence must stay the pixel
                # you aimed at), plus the FK pose at the moment of contact.
                joint_pos_deg = joint_pos_deg_from_obs(obs, kinematics)
                achieved_pose = kinematics.forward_kinematics(joint_pos_deg)

                rgb_capture = get_fresh_frame_bgr(rgb_queue)
                depth_capture = get_fresh_depth(depth_queue)
                depth_m_capture = average_depth_m(depth_capture, u, v)
                if depth_m_capture is None:
                    print("  No valid depth at capture time -- discarding this point, try again.")
                    continue

                cv2.imwrite(os.path.join(OUTPUT_DIR, f"touch_{point_idx:03d}_rgb.png"), rgb_capture)
                np.save(os.path.join(OUTPUT_DIR, f"touch_{point_idx:03d}_depth.npy"), depth_capture)
                np.save(os.path.join(OUTPUT_DIR, f"touch_{point_idx:03d}_pose.npy"), achieved_pose)
                pixel_record[point_idx] = (u, v)
                print(f"  Captured touch_{point_idx:03d}  pixel=({u},{v})  depth={depth_m_capture * 1000:.0f}mm "
                      f"({point_idx + 1} point(s) so far)")
                point_idx += 1

        except KeyboardInterrupt:
            print("\nInterrupted.")
        except Exception:
            traceback.print_exc()
        finally:
            if torque_free and robot.is_connected:
                print("\nRe-enabling torque (arm will hold its current pose) ...")
                robot.bus.enable_torque(ARM_JOINTS)
            print("Disconnecting ...")
            if robot.is_connected:
                robot.disconnect()
            if not is_headless() and listener:
                listener.stop()
            pipeline.stop()

    if pixel_record:
        np.save(PIXELS_PATH, pixel_record, allow_pickle=True)
        print(f"\nCaptured {len(pixel_record)} point(s). Saved to {OUTPUT_DIR} and {PIXELS_PATH}.")
        print("Next: run GB07_solve_calibration_with_touch.py to fit a calibration from this data.")
    else:
        print("\nNo points captured. Nothing saved.")


if __name__ == "__main__":
    main()
