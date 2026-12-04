#!/usr/bin/env python3
"""
click_target_processor.py

Copied from GB_code_permabot_labo/click_target_processor.py (this project's
GB_code_* folders are self-contained, not cross-imported), with one addition:
make_robot_observation_processor_with_click_targets() for MULTIPLE overlay
steps at once -- needed here because this track's IL pipeline burns a
crosshair into TWO image keys (oakd_rgb and video2), not just one.

Idea: instead of the imitation-learning pipeline seeing the raw camera
frame(s), the target pixel for each marked camera is set once per episode,
and a crosshair (one vertical + one horizontal line) is burned into that
image at that pixel before the frame reaches the dataset writer / the
policy.

Implemented as ObservationProcessorStep(s), inserted into
robot_observation_processor. That object is applied unconditionally inside
the per-step loop (whether hand-rolled, as in this track, or lerobot's own
record_loop()) -- before the frame is handed to the dataset writer or
predict_action(). So the exact same step(s), used at both record time and
eval time, guarantee the annotation is identical between recorded training
data and live inference -- there's no separate code path to keep in sync.
"""

import cv2
import numpy as np

from lerobot.processor import ObservationProcessorStep, RobotProcessorPipeline
from lerobot.processor.converters import observation_to_transition, transition_to_observation


class ClickTargetOverlayStep(ObservationProcessorStep):
    """
    Draws a crosshair at self.target_uv on the observation image keyed by
    self.image_key. Call set_target(u, v) before each episode -- the same
    target is then used for every frame of that episode until changed.
    If target_uv is None, the observation passes through unchanged.
    """

    def __init__(self, image_key="top", color=(0, 255, 0), thickness=2):
        self.image_key = image_key
        self.color = color  # (0, 255, 0) = green, same value in RGB and BGR ordering
        self.thickness = thickness
        self.target_uv = None

    def set_target(self, u, v):
        self.target_uv = (int(round(u)), int(round(v)))

    def observation(self, observation: dict) -> dict:
        if self.target_uv is None or self.image_key not in observation:
            return observation

        frame = np.array(observation[self.image_key], copy=True)
        h, w = frame.shape[:2]
        u = max(0, min(w - 1, self.target_uv[0]))
        v = max(0, min(h - 1, self.target_uv[1]))

        cv2.line(frame, (u, 0), (u, h - 1), self.color, self.thickness)
        cv2.line(frame, (0, v), (w - 1, v), self.color, self.thickness)

        new_observation = dict(observation)
        new_observation[self.image_key] = frame
        return new_observation

    def get_config(self) -> dict:
        return {"image_key": self.image_key, "color": self.color, "thickness": self.thickness}

    def transform_features(self, features):
        return features  # pixel content changes, shapes/dtypes don't


def make_robot_observation_processor_with_click_target(overlay_step):
    """Single-step version, kept matching the original GB_code_permabot_labo
    signature exactly for anything that only marks one camera."""
    return RobotProcessorPipeline(
        steps=[overlay_step],
        to_transition=observation_to_transition,
        to_output=transition_to_observation,
    )


def make_robot_observation_processor_with_click_targets(overlay_steps):
    """Multi-step version -- one RobotProcessorPipeline running several
    ClickTargetOverlayStep instances in sequence, each on its own image_key.
    Each step independently passes through unchanged if its own target_uv
    is None, so this works the same whether 1, 2, or more cameras are marked."""
    return RobotProcessorPipeline(
        steps=list(overlay_steps),
        to_transition=observation_to_transition,
        to_output=transition_to_observation,
    )


def wait_for_click_on_image(image, prompt):
    """
    Show `image` (numpy array) with matplotlib, wait for one click.
    Returns (u, v), or None if the window was closed without clicking.
    """
    import matplotlib
    matplotlib.use("TkAgg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.imshow(image)
    ax.set_title(prompt + "  —  click the target, then close this window", fontsize=12)
    ax.axis('off')

    pts = plt.ginput(1, timeout=0)
    plt.close(fig)

    if not pts:
        return None
    return int(round(pts[0][0])), int(round(pts[0][1]))
