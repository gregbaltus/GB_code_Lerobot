#!/usr/bin/env python3
"""
GB04_oakd_eval_act.py

Runs a trained ACT policy on the RGBD IL pipeline and records the eval
episodes: same 3 image streams (oakd_rgb, oakd_depth_encoded, video2) and
crosshair-burning as GB03_oakd_record_dataset.py, except the POLICY drives
each episode instead of teleop -- teleop stays connected only for the
between-episode reset phase, same convention as
GB_code_permabot_labo/GB01_eval_click_permabot.py.

Reused directly (not duplicated):
  - select_weed_on_both_cameras() from GB03_oakd_record_dataset.py -- same
    two-camera YOLO-select UX, including the "retake restarts both
    cameras" behavior already fixed there.
  - encode_depth_as_image() from GB01_oakd_two_camera_teleop.py.
  - ClickTargetOverlayStep / make_robot_observation_processor_with_click_targets
    from this folder's click_target_processor.py.

Same hand-rolled loop as GB03 (OAK-D can't go through record_loop(), see
that file's docstring for why), extended with record_loop()'s POLICY
branch (predict_action() + make_robot_action() when a policy is driving,
falling back to the teleop branch during the reset phase) -- copied from
lerobot/scripts/lerobot_record.py's own record_loop() body, same as GB03's
teleop-only version was.

Same VIDEO_BATCH_ENCODING_SIZE fix as GB03 for the same reason: eval also
writes an episode dataset, so it has the same synchronous-video-encoding
pause risk after every episode.

Run with: /home/gregory/miniconda3/envs/lerobot/bin/python GB04_oakd_eval_act.py
"""

import time

import cv2
import depthai as dai

from click_target_processor import ClickTargetOverlayStep, make_robot_observation_processor_with_click_targets
from GB01_oakd_two_camera_teleop import encode_depth_as_image
from GB02_oakd_weed_select_test import TOP_MODEL_DIR, DOWN_MODEL_DIR
from GB03_oakd_record_dataset import select_weed_on_both_cameras
from ultralytics import YOLO

from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.pipeline_features import aggregate_pipeline_dataset_features, create_initial_features
from lerobot.datasets.utils import build_dataset_frame, combine_feature_dicts
from lerobot.datasets.video_utils import VideoEncodingManager
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.policies.utils import make_robot_action
from lerobot.processor import make_default_processors
from lerobot.processor.rename_processor import rename_stats
from lerobot.robots.so_follower.so101_follower.so101_follower import SO101Follower
from lerobot.robots.so_follower.so101_follower.config_so101_follower import SO101FollowerConfig
from lerobot.teleoperators.so_leader.so101_leader.so101_leader import SO101Leader
from lerobot.teleoperators.so_leader.so101_leader.config_so101_leader import SO101LeaderConfig
from lerobot.utils.constants import ACTION, OBS_STR
from lerobot.utils.control_utils import (
    init_keyboard_listener,
    is_headless,
    predict_action,
    sanity_check_dataset_robot_compatibility,
)
from lerobot.utils.robot_utils import precise_sleep
from lerobot.utils.utils import get_safe_torch_device, log_say
from lerobot.utils.visualization_utils import init_rerun, log_rerun_data

# ---------------------------------------------------------------------------
# Robot / teleop -- teleop only drives the between-episode reset phase here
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
# Policy / dataset / task
# ---------------------------------------------------------------------------
POLICY_PATH = "Greynar/act_PermaBotLaboRGBD_v1"       # <- edit to the policy you're evaluating
DATASET_REPO_ID = "Greynar/eval_act_PermaBotLaboRGBD_v1"
SINGLE_TASK = "Remove the weed marked with a crosshair"
NUM_EPISODES = 5
FPS = 30
EPISODE_TIME_S = 90
RESET_TIME_S = 60
PUSH_TO_HUB = True
DISPLAY_DATA = True
RESUME = True

# Same fix as GB03_oakd_record_dataset.py, same reason: eval also writes an
# episode dataset via save_episode(), so it has the same synchronous video
# encoding pause after every episode otherwise. See that file for details.
VIDEO_BATCH_ENCODING_SIZE = 10

# Maps our dataset's real camera names to whatever POLICY_PATH was actually
# trained with. Defaults to {} since POLICY_PATH is expected to be trained
# directly from GB03_oakd_record_dataset.py's output in this same folder,
# which already uses the native oakd_rgb/oakd_depth_encoded/video2 names --
# no renaming needed if so. Before evaluating any OTHER policy, check ITS
# OWN train_config.json ("rename_map") rather than assuming {} still applies.
RENAME_MAP = {}

CROSSHAIR_COLOR = (255, 0, 0)  # RED -- matches GB03_oakd_record_dataset.py's convention
CROSSHAIR_THICKNESS = 2


def main():
    print("GB04 -- RGBD IL pipeline: EVAL")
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

        print(f"Loading policy '{POLICY_PATH}' ...")
        policy_cfg = PreTrainedConfig.from_pretrained(POLICY_PATH)
        policy_cfg.pretrained_path = POLICY_PATH
        policy = make_policy(policy_cfg, ds_meta=dataset.meta, rename_map=RENAME_MAP)
        preprocessor, postprocessor = make_pre_post_processors(
            policy_cfg=policy_cfg,
            pretrained_path=policy_cfg.pretrained_path,
            dataset_stats=rename_stats(dataset.meta.stats, RENAME_MAP),
            preprocessor_overrides={
                "device_processor": {"device": policy_cfg.device},
                "rename_observations_processor": {"rename_map": RENAME_MAP},
            },
        )
        print("Policy ready.\n")

        if DISPLAY_DATA:
            init_rerun(session_name="eval_rgbd")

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

            def record_loop_with_oakd(control_time_s, dataset_to_write, use_policy):
                """Hand-rolled replica of lerobot.scripts.lerobot_record.record_loop(),
                with OAK-D frames merged in each step (see module docstring) AND
                record_loop()'s own policy-vs-teleop branching, so the same loop
                drives both the policy-controlled episodes and the teleop reset
                phase."""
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

                    if use_policy:
                        action_values = predict_action(
                            observation=observation_frame,
                            policy=policy,
                            device=get_safe_torch_device(policy.config.device),
                            preprocessor=preprocessor,
                            postprocessor=postprocessor,
                            use_amp=policy.config.use_amp,
                            task=SINGLE_TASK,
                            robot_type=robot.robot_type,
                        )
                        act_for_dataset = make_robot_action(action_values, dataset_to_write.features)
                        robot_action_to_send = robot_action_processor((act_for_dataset, obs))
                    else:
                        act = teleop.get_action()
                        act_for_dataset = teleop_action_processor((act, obs))
                        robot_action_to_send = robot_action_processor((act_for_dataset, obs))

                    robot.send_action(robot_action_to_send)

                    if dataset_to_write is not None:
                        action_frame = build_dataset_frame(
                            dataset_to_write.features, act_for_dataset, prefix=ACTION
                        )
                        frame = {**observation_frame, **action_frame, "task": SINGLE_TASK}
                        dataset_to_write.add_frame(frame)

                    if DISPLAY_DATA:
                        log_rerun_data(observation=obs_processed, action=act_for_dataset)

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
                    record_loop_with_oakd(EPISODE_TIME_S, dataset, use_policy=True)

                    if not events["stop_recording"] and (
                        (recorded_episodes < NUM_EPISODES - 1) or events["rerecord_episode"]
                    ):
                        log_say("Reset the environment", True)
                        top_overlay_step.target_uv = None
                        down_overlay_step.target_uv = None
                        record_loop_with_oakd(RESET_TIME_S, None, use_policy=False)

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
