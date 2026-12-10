#!/usr/bin/env python3
"""
GB07_move_to_zero_for_measurement.py

Tiny utility: moves the arm to the all-zero joint position and holds it
there (torque stays on) so you can photograph/measure the hoe at a pose
whose exact FK rotation is fully known with zero ambiguity -- needed to
correctly convert the ruler measurements (taken in world/level/plumb
directions) into gripper_link's own local frame for the hoe-tip offset
calculation.

Holds at zero until you press Enter, then returns to rest and disconnects.

Run with: /home/gregory/miniconda3/envs/lerobot/bin/python GB07_move_to_zero_for_measurement.py
"""

import time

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

KP = 0.5
CONTROL_FREQ = 50


def move_to(robot, targets, kp=KP, control_freq=CONTROL_FREQ, duration=3.0):
    dt = 1.0 / control_freq
    for _ in range(int(duration * control_freq)):
        obs = robot.get_observation()
        action = {f"{j}.pos": obs[f"{j}.pos"] + kp * (t - obs[f"{j}.pos"]) for j, t in targets.items()}
        robot.send_action(action)
        time.sleep(dt)


def main():
    robot_config = SO101FollowerConfig(port=PORT, id=ROBOT_ID, cameras={})
    robot = SO101Follower(robot_config)
    robot.connect()
    print("Robot connected.")

    print("Moving to all-zero joint position ...")
    move_to(robot, {j: 0.0 for j in JOINT_NAMES})
    print("At zero. Take your photos/measurements now.")

    input("Press Enter when done (arm will hold zero until then) ... ")

    print("Returning to rest ...")
    move_to(robot, REST_POSITION)
    robot.disconnect()
    print("Disconnected.")


if __name__ == "__main__":
    main()
