#!/usr/bin/env python3
"""
GB03_oakd_record_dataset.py

Records teleoperated demonstrations for the RGBD IL pipeline: 3 image
streams (oakd_rgb, oakd_depth_encoded, video2) per step, with a crosshair
burned into BOTH oakd_rgb and video2 (not the depth stream -- drawing on
it would corrupt real metric distance values, see the project plan).
Each episode is seeded by running YOLO + numbered operator-selection on
BOTH cameras separately, since there's no calibrated geometric link
between them in this pivot -- correspondence is operator-confirmed (2
selections), not inferred automatically.

This merges patterns from three existing, separately-proven scripts
rather than copying any one of them wholesale:
  - GB_code_permabot_labo/GB01_record_click_permabot.py: the dataset
    creation / episode-loop / save_episode / push_to_hub structure.
  - GB02_oakd_weed_select_test.py (this folder): the two-camera
    YOLO-detect + numbered-select UX -- imports find_plant_blobs_yolo(),
    show_detections_for_selection(), and the two MODEL_DIR constants
    directly from there rather than duplicating them. select_one_camera()/
    select_weed_on_both_cameras() below are a GB03-specific variant of
    GB02's select_weed_on_camera(): retaking ('r') restarts BOTH cameras
    from scratch, not just the one being retaken (user preference).
  - GB01_oakd_two_camera_teleop.py (this folder): the OAK-D merge-loop
    pattern -- imports encode_depth_as_image() directly from there.

Why a HAND-ROLLED loop instead of lerobot's own record_loop(): record_loop()
pulls camera frames via robot.get_observation(), which only knows about
cameras wired into SO101FollowerConfig (OpenCVCameraConfig/v4l2 devices).
OAK-D isn't one of those (depthai SDK, not v4l2), so its frames have to be
pulled separately and merged in by hand -- same reasoning already used in
GB01_oakd_two_camera_teleop.py. record_loop_with_oakd() below is copied
from record_loop()'s own source (lerobot/scripts/lerobot_record.py) so the
dataset actually written is structurally identical to what record_loop()
would produce, with the OAK-D merge step added in.

robot.observation_features (used to build dataset_features) only knows
about `video2`, the one real SO101FollowerConfig camera here -- oakd_rgb
and oakd_depth_encoded are added to that features dict by hand before
building dataset_features, same shape convention as a real camera entry
((height, width, 3)).

All parameters are constants below -- edit them before each recording
session, same convention as GB01_record_click_permabot.py.

Run with: /home/gregory/miniconda3/envs/lerobot/bin/python GB03_oakd_record_dataset.py
"""

import time

import cv2
import depthai as dai
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from ultralytics import YOLO

from click_target_processor import ClickTargetOverlayStep, make_robot_observation_processor_with_click_targets
from GB01_oakd_two_camera_teleop import encode_depth_as_image
from GB02_oakd_weed_select_test import TOP_MODEL_DIR, DOWN_MODEL_DIR, find_plant_blobs_yolo, show_detections_for_selection

from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.pipeline_features import aggregate_pipeline_dataset_features, create_initial_features
from lerobot.datasets.utils import build_dataset_frame, combine_feature_dicts
from lerobot.datasets.video_utils import VideoEncodingManager
from lerobot.processor import make_default_processors
from lerobot.robots.so_follower.so101_follower.so101_follower import SO101Follower
from lerobot.robots.so_follower.so101_follower.config_so101_follower import SO101FollowerConfig
from lerobot.teleoperators.so_leader.so101_leader.so101_leader import SO101Leader
from lerobot.teleoperators.so_leader.so101_leader.config_so101_leader import SO101LeaderConfig
from lerobot.utils.constants import ACTION, OBS_STR
from lerobot.utils.control_utils import (
    init_keyboard_listener,
    is_headless,
    sanity_check_dataset_robot_compatibility,
)
from lerobot.utils.robot_utils import precise_sleep
from lerobot.utils.utils import log_say
from lerobot.utils.visualization_utils import init_rerun, log_rerun_data

# ---------------------------------------------------------------------------
# Robot / teleop
# ---------------------------------------------------------------------------
PORT = "/dev/ttyACM1"
ROBOT_ID = "my_awesome_follower_arm_binnette"
TELEOP_PORT = "/dev/ttyACM0"
TELEOP_ID = "my_awesome_leader_arm"

# ---------------------------------------------------------------------------
# OAK-D (top) -- not wired into SO101FollowerConfig, pulled + merged by hand
# ---------------------------------------------------------------------------
TOP_IMAGE_KEY = "oakd_rgb"
DEPTH_IMAGE_KEY = "oakd_depth_encoded"
RGB_SIZE = (1280, 800)
OAKD_FPS = 15

# ---------------------------------------------------------------------------
# video2 (down) -- real SO101FollowerConfig camera, same constants as every
# other GB_code_RGBD script
# ---------------------------------------------------------------------------
DOWN_IMAGE_KEY = "video2"
DOWN_CAMERA_INDEX = "/dev/video2"
DOWN_CAMERA_WIDTH = 640
DOWN_CAMERA_HEIGHT = 480
DOWN_CAMERA_FPS = 30

# ---------------------------------------------------------------------------
# Dataset / task
# ---------------------------------------------------------------------------
DATASET_REPO_ID = "Greynar/PermaBotLaboRGBD_v1_quicktest"   # <- edit before each new session
SINGLE_TASK = "Remove the weed marked with a crosshair"
NUM_EPISODES = 10
FPS = 30
EPISODE_TIME_S = 60
RESET_TIME_S = 60
PUSH_TO_HUB = False
DISPLAY_DATA = True
RESUME = False  # True = append new episodes to the existing DATASET_REPO_ID dataset

# Defers video encoding (ffmpeg) to every Nth episode instead of synchronously
# after EVERY episode (lerobot's own default, batch_encoding_size=1) -- this is
# almost certainly the "huge pause after reset" the user hit: 2 of the 3 image
# streams here are large 1280x800 OAK-D frames, vs. the small 640x480 webcams
# this default was presumably fine for elsewhere. VideoEncodingManager (already
# used below) correctly flushes any remaining un-encoded episodes on exit, so
# this doesn't risk losing the tail end of a session.
VIDEO_BATCH_ENCODING_SIZE = 10

CROSSHAIR_COLOR = (255, 0, 0)  # RED -- matches GB01_record_click_permabot.py's convention
CROSSHAIR_THICKNESS = 2


def select_one_camera(camera_label, grab_frame_bgr, model):
    """Like GB02_oakd_weed_select_test.select_weed_on_camera(), except an
    explicit 'r' at the weed-number prompt returns the string "retake"
    instead of silently looping within this same camera -- lets the caller
    (select_weed_on_both_cameras below) treat that as "restart the WHOLE
    two-camera flow", per the user's preference. A zero-weeds-detected frame
    still retries the SAME camera internally first, same as GB02's original
    -- that's an automatic retry the operator didn't ask for, not a 'retake'."""
    while True:
        input(f"[{camera_label}] Press Enter to detect (or 'q' + Enter to quit)... ")
        frame_bgr = grab_frame_bgr()
        detections = find_plant_blobs_yolo(frame_bgr, model)

        weed_count = sum(1 for d in detections if "weed" in d["classification"].lower())
        if weed_count == 0:
            print(f"  [{camera_label}] No weeds detected. Try again.\n")
            continue

        fig, numbered = show_detections_for_selection(frame_bgr, detections, camera_label)

        while True:
            choice = input(f"  [{camera_label}] Which weed? [1-{len(numbered)}] "
                            f"(or 'r' to retake both cameras, 'q' to quit): ").strip().lower()
            if choice == 'q':
                plt.close(fig)
                return None
            if choice == 'r':
                plt.close(fig)
                return "retake"
            if choice.isdigit() and 1 <= int(choice) <= len(numbered):
                chosen = numbered[int(choice) - 1]
                plt.close(fig)
                print(f"  [{camera_label}] Selected weed at {chosen['center']} "
                      f"(conf={chosen['confidence']:.2f})")
                return frame_bgr, chosen
            print(f"  Invalid choice '{choice}'.")


def select_weed_on_both_cameras(top_grab, top_model, down_grab, down_model):
    """Runs the two-camera weed selection, restarting BOTH cameras from
    scratch whenever the operator retakes at either one's number-prompt --
    per the user's preference, 'r' always means "start over fully", not
    "just redo this one camera". Returns (top_result, down_result), each
    (frame_bgr, chosen), or None if the operator quit."""
    while True:
        top_result = select_one_camera("top/OAK-D", top_grab, top_model)
        if top_result is None:
            return None
        if top_result == "retake":
            print("Retaking -- restarting from the top camera.\n")
            continue

        down_result = select_one_camera("down/video2", down_grab, down_model)
        if down_result is None:
            return None
        if down_result == "retake":
            print("Retaking -- restarting from the top camera.\n")
            continue

        return top_result, down_result


def main():
    print("GB03 -- RGBD IL pipeline: RECORD")
    print("=" * 60)

    print("Loading YOLO models ...")
    top_model = YOLO(f"{TOP_MODEL_DIR}/weights/best.pt")
    down_model = YOLO(f"{DOWN_MODEL_DIR}/weights/best.pt")
    print(f"  top/OAK-D classes:   {top_model.names}")
    print(f"  down/video2 classes: {down_model.names}")

    with dai.Pipeline(dai.Device()) as pipeline:
        device = pipeline.getDefaultDevice()
        print(f"OAK-D connected: {device.getDeviceName()}  USB speed: {device.getUsbSpeed().name}")

        rgb_cam = pipeline.create(dai.node.Camera)
        rgb_cam.setSensorType(dai.CameraSensorType.COLOR)
        rgb_cam.build(dai.CameraBoardSocket.CAM_A, sensorFps=OAKD_FPS)
        cap = dai.ImgFrameCapability()
        cap.size.fixed(RGB_SIZE)
        cap.fps.fixed(OAKD_FPS)
        rgb_queue = rgb_cam.requestOutput(cap, True).createOutputQueue(maxSize=4, blocking=False)

        left_cam = pipeline.create(dai.node.Camera)
        left_cam.setSensorType(dai.CameraSensorType.MONO)
        left_cam.build(dai.CameraBoardSocket.CAM_B, sensorFps=OAKD_FPS)
        right_cam = pipeline.create(dai.node.Camera)
        right_cam.setSensorType(dai.CameraSensorType.MONO)
        right_cam.build(dai.CameraBoardSocket.CAM_C, sensorFps=OAKD_FPS)
        stereo = pipeline.create(dai.node.StereoDepth)
        stereo.setLeftRightCheck(True)
        stereo.setSubpixel(True)
        left_cam.requestFullResolutionOutput().link(stereo.left)
        right_cam.requestFullResolutionOutput().link(stereo.right)
        depth_queue = stereo.depth.createOutputQueue(maxSize=4, blocking=False)

        pipeline.start()
        print("OAK-D pipeline running.")

        cameras = {
            DOWN_IMAGE_KEY: OpenCVCameraConfig(
                index_or_path=DOWN_CAMERA_INDEX,
                width=DOWN_CAMERA_WIDTH, height=DOWN_CAMERA_HEIGHT, fps=DOWN_CAMERA_FPS,
            ),
        }
        robot_config = SO101FollowerConfig(port=PORT, id=ROBOT_ID, cameras=cameras)
        robot = SO101Follower(robot_config)
        teleop_config = SO101LeaderConfig(port=TELEOP_PORT, id=TELEOP_ID)
        teleop = SO101Leader(teleop_config)

        top_overlay_step = ClickTargetOverlayStep(
            image_key=TOP_IMAGE_KEY, color=CROSSHAIR_COLOR, thickness=CROSSHAIR_THICKNESS
        )
        down_overlay_step = ClickTargetOverlayStep(
            image_key=DOWN_IMAGE_KEY, color=CROSSHAIR_COLOR, thickness=CROSSHAIR_THICKNESS
        )

        teleop_action_processor, robot_action_processor, _ = make_default_processors()
        robot_observation_processor = make_robot_observation_processor_with_click_targets(
            [top_overlay_step, down_overlay_step]
        )

        # OAK-D isn't a real SO101FollowerConfig camera, so robot.observation_features
        # doesn't know about oakd_rgb/oakd_depth_encoded -- add them by hand, same
        # (height, width, 3) shape convention SO101Follower itself uses for cameras.
        observation_features = dict(robot.observation_features)
        observation_features[TOP_IMAGE_KEY] = (RGB_SIZE[1], RGB_SIZE[0], 3)
        observation_features[DEPTH_IMAGE_KEY] = (RGB_SIZE[1], RGB_SIZE[0], 3)

        dataset_features = combine_feature_dicts(
            aggregate_pipeline_dataset_features(
                pipeline=teleop_action_processor,
                initial_features=create_initial_features(action=robot.action_features),
            ),
            aggregate_pipeline_dataset_features(
                pipeline=robot_observation_processor,
                initial_features=create_initial_features(observation=observation_features),
            ),
        )

        n_image_streams = len(cameras) + 2  # video2 + oakd_rgb + oakd_depth_encoded
        if RESUME:
            dataset = LeRobotDataset(DATASET_REPO_ID, batch_encoding_size=VIDEO_BATCH_ENCODING_SIZE)
            dataset.start_image_writer(num_processes=0, num_threads=4 * n_image_streams)
            sanity_check_dataset_robot_compatibility(dataset, robot, FPS, dataset_features)
        else:
            dataset = LeRobotDataset.create(
                DATASET_REPO_ID, FPS, robot_type=robot.name, features=dataset_features,
                use_videos=True, image_writer_processes=0, image_writer_threads=4 * n_image_streams,
                batch_encoding_size=VIDEO_BATCH_ENCODING_SIZE,
            )

        if DISPLAY_DATA:
            init_rerun(session_name="recording_rgbd")

        last_rgb = None
        last_depth_encoded = None

        def get_merged_observation():
            nonlocal last_rgb, last_depth_encoded
            obs = robot.get_observation()
            rgb_pkt = rgb_queue.tryGet()
            if rgb_pkt is not None:
                last_rgb = cv2.cvtColor(rgb_pkt.getCvFrame(), cv2.COLOR_BGR2RGB)
            depth_pkt = depth_queue.tryGet()
            if depth_pkt is not None:
                last_depth_encoded = encode_depth_as_image(depth_pkt.getCvFrame())
            if last_rgb is not None:
                obs[TOP_IMAGE_KEY] = last_rgb
            if last_depth_encoded is not None:
                obs[DEPTH_IMAGE_KEY] = last_depth_encoded
            return obs

        def grab_top_frame_bgr():
            return cv2.cvtColor(get_merged_observation()[TOP_IMAGE_KEY], cv2.COLOR_RGB2BGR)

        def grab_down_frame_bgr():
            return cv2.cvtColor(get_merged_observation()[DOWN_IMAGE_KEY], cv2.COLOR_RGB2BGR)

        listener = None
        try:
            robot.connect()
            teleop.connect()
            print("Robot + teleop connected.")

            listener, events = init_keyboard_listener()

            print("Warming up OAK-D RGB/depth streams ...")
            t0 = time.time()
            while (last_rgb is None or last_depth_encoded is None) and time.time() - t0 < 10:
                get_merged_observation()
                time.sleep(0.05)

            def record_loop_with_oakd(control_time_s, dataset_to_write):
                """Hand-rolled replica of lerobot.scripts.lerobot_record.record_loop(),
                with OAK-D frames merged into the observation each step -- see this
                file's module docstring for why record_loop() itself can't be used."""
                timestamp = 0
                start_episode_t = time.perf_counter()
                while timestamp < control_time_s:
                    start_loop_t = time.perf_counter()
                    if events["exit_early"]:
                        events["exit_early"] = False
                        break

                    obs = get_merged_observation()
                    obs_processed = robot_observation_processor(obs)

                    if dataset_to_write is not None:
                        observation_frame = build_dataset_frame(
                            dataset_to_write.features, obs_processed, prefix=OBS_STR
                        )

                    act = teleop.get_action()
                    act_processed_teleop = teleop_action_processor((act, obs))
                    robot_action_to_send = robot_action_processor((act_processed_teleop, obs))
                    robot.send_action(robot_action_to_send)

                    if dataset_to_write is not None:
                        action_frame = build_dataset_frame(
                            dataset_to_write.features, act_processed_teleop, prefix=ACTION
                        )
                        frame = {**observation_frame, **action_frame, "task": SINGLE_TASK}
                        dataset_to_write.add_frame(frame)

                    if DISPLAY_DATA:
                        log_rerun_data(observation=obs_processed, action=act_processed_teleop)

                    dt_s = time.perf_counter() - start_loop_t
                    precise_sleep(max(1 / FPS - dt_s, 0.0))
                    timestamp = time.perf_counter() - start_episode_t

            with VideoEncodingManager(dataset):
                recorded_episodes = 0
                while recorded_episodes < NUM_EPISODES and not events["stop_recording"]:
                    print(f"\n--- Episode {recorded_episodes + 1}/{NUM_EPISODES} ---")

                    selection = select_weed_on_both_cameras(
                        grab_top_frame_bgr, top_model, grab_down_frame_bgr, down_model
                    )
                    if selection is None:
                        print("Quit during weed selection -- stopping.")
                        break
                    top_result, down_result = selection

                    _, top_chosen = top_result
                    _, down_chosen = down_result
                    top_overlay_step.set_target(*top_chosen["center"])
                    down_overlay_step.set_target(*down_chosen["center"])
                    print(f"  Top crosshair at {top_overlay_step.target_uv}, "
                          f"down crosshair at {down_overlay_step.target_uv}")

                    log_say(f"Recording episode {dataset.num_episodes}", True)
                    record_loop_with_oakd(EPISODE_TIME_S, dataset)

                    if not events["stop_recording"] and (
                        (recorded_episodes < NUM_EPISODES - 1) or events["rerecord_episode"]
                    ):
                        log_say("Reset the environment", True)
                        top_overlay_step.target_uv = None
                        down_overlay_step.target_uv = None
                        record_loop_with_oakd(RESET_TIME_S, None)

                    if events["rerecord_episode"]:
                        print("Re-recording episode ...")
                        events["rerecord_episode"] = False
                        events["exit_early"] = False
                        dataset.clear_episode_buffer()
                        continue

                    dataset.save_episode()
                    recorded_episodes += 1

        finally:
            print("\nFinalizing ...")
            if 'dataset' in locals() and dataset is not None:
                dataset.finalize()
            if robot.is_connected:
                robot.disconnect()
            if teleop.is_connected:
                teleop.disconnect()
            if not is_headless() and listener:
                listener.stop()
            pipeline.stop()
            if PUSH_TO_HUB and 'dataset' in locals() and dataset is not None:
                dataset.push_to_hub()
            print("Done.")


if __name__ == "__main__":
    main()
