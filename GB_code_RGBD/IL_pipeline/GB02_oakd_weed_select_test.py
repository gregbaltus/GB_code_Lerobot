#!/usr/bin/env python3
"""
GB02_oakd_weed_select_test.py

Standalone test of the two-camera weed-selection flow this track's IL
pipeline needs: YOLO-detect on BOTH cameras (OAK-D top + video2 down, each
with its own fine-tuned model), let the operator pick the SAME physical
weed on each view separately (2 selections, not 1 -- there's no calibrated
geometric link between the two cameras in this pivot, see the project plan),
then burn a crosshair into each selected frame and display the result.

No robot motion, no dataset recording -- this only verifies detection +
selection + crosshair burn-in work live on both cameras before wiring the
same logic into the real recording script (GB03).

Reused as-is from GB_code_permabot_labo (copied, not cross-imported --
this project's GB_code_* folders are self-contained):
  - find_plant_blobs_yolo()          (GB02_see_weeds_yolo.py)
  - show_detections_for_selection()  (GB03_see_weeds_preprocess.py)
  - crosshair style (RED, thickness 2, full-width/height lines) matches
    click_target_processor.ClickTargetOverlayStep's convention, drawn
    directly here with a plain function since there's no robot
    observation-processor pipeline in this standalone test.

Usage: press Enter to run one selection round on both cameras, 'q' to quit.
Run with: /home/gregory/miniconda3/envs/lerobot/bin/python GB02_oakd_weed_select_test.py
"""

import os
import time

import cv2
import depthai as dai
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# Models -- each camera has its own fine-tuned weed detector (confirmed
# different training resolutions: down camera at 640x480, top at native
# OAK-D resolution -- see project plan).
# ---------------------------------------------------------------------------
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
TOP_MODEL_DIR = os.path.join(THIS_DIR, "..", "yolo_PermaBotLaboWeedDetection_oakd_v1")
DOWN_MODEL_DIR = os.path.join(THIS_DIR, "..", "yolo_PermaBotLaboWeedDetection_pretest")

CONFIDENCE_THRESHOLD = 0.25  # Ultralytics' own default, same as GB_code_permabot_labo

# ---------------------------------------------------------------------------
# OAK-D (top) -- RGB only, no depth needed for this test
# ---------------------------------------------------------------------------
RGB_SIZE = (1280, 800)
OAKD_FPS = 15
OAKD_WARMUP_FRAMES = 15

# ---------------------------------------------------------------------------
# video2 (down) -- same constants as GB_code_permabot_labo/GB02_see_weeds_yolo.py
# ---------------------------------------------------------------------------
DOWN_CAMERA_INDEX = "/dev/video2"
DOWN_CAMERA_WIDTH = 640
DOWN_CAMERA_HEIGHT = 480
DOWN_CAMERA_FPS = 30
DOWN_WARMUP_FRAMES = 5

CROSSHAIR_COLOR = (255, 0, 0)  # RED, RGB -- matches GB01_record_click_permabot.py's convention
CROSSHAIR_THICKNESS = 2


def find_plant_blobs_yolo(frame_bgr, model):
    """Run YOLO on frame_bgr, return {"center", "bbox", "classification",
    "confidence"} dicts -- copied from GB_code_permabot_labo/GB02_see_weeds_yolo.py."""
    results = model.predict(source=frame_bgr, conf=CONFIDENCE_THRESHOLD, verbose=False)[0]

    detections = []
    for box in results.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        classification = model.names[class_id]

        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)

        detections.append({
            "center": (cx, cy),
            "bbox": (x1, y1, x2 - x1, y2 - y1),
            "classification": classification,
            "confidence": confidence,
        })

    return detections


def show_detections_for_selection(frame_bgr, detections, title_prefix):
    """Non-blocking matplotlib display, numbers only the 'weed' detections --
    copied from GB_code_permabot_labo/GB03_see_weeds_preprocess.py, title
    prefixed with which camera this is so the two windows aren't confused."""
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.imshow(frame_rgb)

    numbered = []
    for d in detections:
        x, y, w, h = d["bbox"]
        is_weed = "weed" in d["classification"].lower()
        color = "red" if is_weed else "deepskyblue"
        ax.add_patch(patches.Rectangle((x, y), w, h,
                     linewidth=2, edgecolor=color, facecolor='none'))

        if is_weed:
            numbered.append(d)
            label = f"#{len(numbered)} {d['classification']} {d['confidence']:.2f}"
        else:
            label = f"{d['classification']} {d['confidence']:.2f}"
        ax.text(x, y - 6, label, color=color, fontsize=9, fontweight='bold',
                bbox=dict(facecolor='white', alpha=0.7, pad=1, edgecolor='none'))

    ax.set_title(f"[{title_prefix}] {len(numbered)} weed(s) found -- pick a number in the terminal",
                 fontsize=12)
    ax.axis('off')

    plt.show(block=False)
    plt.pause(0.1)
    return fig, numbered


def draw_crosshair(frame_rgb, u, v, color=CROSSHAIR_COLOR, thickness=CROSSHAIR_THICKNESS):
    """Full-width/height crosshair through (u, v) -- same visual convention as
    click_target_processor.ClickTargetOverlayStep, drawn directly here since
    this standalone test has no robot observation-processor pipeline."""
    frame = frame_rgb.copy()
    h, w = frame.shape[:2]
    u = max(0, min(w - 1, int(round(u))))
    v = max(0, min(h - 1, int(round(v))))
    cv2.line(frame, (u, 0), (u, h - 1), color, thickness)
    cv2.line(frame, (0, v), (w - 1, v), color, thickness)
    return frame


def select_weed_on_camera(camera_label, grab_frame_bgr, model):
    """Repeat detect -> show -> prompt until the operator picks a weed, retakes
    ('r'), or quits ('q'). Returns (frame_bgr, chosen_detection) or None if quit.
    Mirrors GB_code_permabot_labo/GB03_see_weeds_preprocess.py's per-camera
    inner loop, generalized to be called once per camera."""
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
                            f"(or 'r' to retake, 'q' to quit): ").strip().lower()
            if choice == 'q':
                plt.close(fig)
                return None
            if choice == 'r':
                plt.close(fig)
                break
            if choice.isdigit() and 1 <= int(choice) <= len(numbered):
                chosen = numbered[int(choice) - 1]
                plt.close(fig)
                print(f"  [{camera_label}] Selected weed at {chosen['center']} "
                      f"(conf={chosen['confidence']:.2f})")
                return frame_bgr, chosen
            print(f"  Invalid choice '{choice}'.")


def main():
    print("GB02 -- OAK-D + video2 weed selection test")
    print("=" * 50)

    for label, model_dir in [("top/OAK-D", TOP_MODEL_DIR), ("down/video2", DOWN_MODEL_DIR)]:
        checkpoint_path = os.path.join(model_dir, "weights", "best.pt")
        if not os.path.exists(checkpoint_path):
            print(f"No checkpoint found at {checkpoint_path} ({label}) -- check the model folder.")
            return

    print("Loading YOLO models ...")
    top_model = YOLO(os.path.join(TOP_MODEL_DIR, "weights", "best.pt"))
    down_model = YOLO(os.path.join(DOWN_MODEL_DIR, "weights", "best.pt"))
    print(f"  top/OAK-D classes:   {top_model.names}")
    print(f"  down/video2 classes: {down_model.names}")

    down_cap = cv2.VideoCapture(DOWN_CAMERA_INDEX)
    down_cap.set(cv2.CAP_PROP_FRAME_WIDTH, DOWN_CAMERA_WIDTH)
    down_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, DOWN_CAMERA_HEIGHT)
    down_cap.set(cv2.CAP_PROP_FPS, DOWN_CAMERA_FPS)
    if not down_cap.isOpened():
        print(f"Cannot open down camera {DOWN_CAMERA_INDEX}.")
        return

    def grab_down_frame_bgr():
        for _ in range(DOWN_WARMUP_FRAMES):
            down_cap.read()
        ok, frame = down_cap.read()
        if not ok:
            raise RuntimeError("Failed to read frame from down camera.")
        return frame

    try:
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

            pipeline.start()
            print(f"OAK-D pipeline running. Warming up ({OAKD_WARMUP_FRAMES} frames) ...")

            def grab_top_frame_bgr():
                frame = None
                seen = 0
                while seen <= 0:
                    pkt = rgb_queue.tryGet()
                    if pkt is not None:
                        seen += 1
                        frame = pkt.getCvFrame()  # BGR
                    else:
                        time.sleep(0.02)
                return frame

            # one-time warmup, same convention as every other GB_code_* OAK-D script
            for _ in range(OAKD_WARMUP_FRAMES):
                while rgb_queue.tryGet() is None:
                    time.sleep(0.02)

            print("\nPress Enter at each prompt to run detection on that camera. "
                  "'q' quits the whole round.\n")

            while True:
                cmd = input("Run a selection round? [Enter / 'q' to quit]: ").strip().lower()
                if cmd == 'q':
                    break

                top_result = select_weed_on_camera("top/OAK-D", grab_top_frame_bgr, top_model)
                if top_result is None:
                    print("Quit during top-camera selection.\n")
                    continue
                down_result = select_weed_on_camera("down/video2", grab_down_frame_bgr, down_model)
                if down_result is None:
                    print("Quit during down-camera selection.\n")
                    continue

                top_frame_bgr, top_chosen = top_result
                down_frame_bgr, down_chosen = down_result

                top_rgb = cv2.cvtColor(top_frame_bgr, cv2.COLOR_BGR2RGB)
                down_rgb = cv2.cvtColor(down_frame_bgr, cv2.COLOR_BGR2RGB)
                top_marked = draw_crosshair(top_rgb, *top_chosen["center"])
                down_marked = draw_crosshair(down_rgb, *down_chosen["center"])

                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
                ax1.imshow(top_marked)
                ax1.set_title("top/OAK-D -- crosshair burned in")
                ax1.axis('off')
                ax2.imshow(down_marked)
                ax2.set_title("down/video2 -- crosshair burned in")
                ax2.axis('off')
                plt.show()
                plt.close(fig)
                print()

            pipeline.stop()
    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        down_cap.release()
        plt.close('all')
        print("Done.")


if __name__ == "__main__":
    main()
