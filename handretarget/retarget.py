"""Two ways to turn glove angles into robot hand motor values.

1. joint_mapping: scale each finger's total flex onto its motor. Simple and fast, but
   the robot's fingers and thumb have different lengths and axes than a human hand, so
   fingertips that touch on the human hand often do not touch on the robot.

2. FingertipRetargeter: start from the joint mapping, then correct it with the IK loop:
   - each robot fingertip should be where the (scaled) human fingertip is,
   - and when the human thumb is close to a finger, a "gap" goal with a high weight asks
     the robot to keep the same thumb-to-finger vector, so a pinch stays a pinch.
   The thumb has no position goal of its own. Its base sits in a different place on the
   robot than on a human hand, so its absolute position is not a useful target. Where
   no goal asks for a change, the damped step leaves the motor where the joint mapping
   put it.
"""
import numpy as np

from . import ik
from .human_hand import HumanHand
from .robot_hand import FINGERS

FLEX_RANGE = 1.57 + 1.75   # human MCP + PIP flex at a full curl, radians
THUMB_FLEX_RANGE = 0.8 + 0.8  # thumb MCP + IP flex
THUMB_CMC_RANGE = 1.0         # thumb across the palm


def joint_mapping(hand, angles):
    u = {}
    for f in FINGERS[1:]:
        flex = angles.get(f"{f}_mcp_flex", 0.0) + angles.get(f"{f}_pip_flex", 0.0)
        u[f"{f}_proximal_joint"] = flex / FLEX_RANGE
    u["thumb_proximal_yaw_joint"] = angles.get("thumb_cmc_flex", 0.0) / THUMB_CMC_RANGE
    u["thumb_proximal_pitch_joint"] = (angles.get("thumb_mcp_flex", 0.0)
                                       + angles.get("thumb_ip_flex", 0.0)) / THUMB_FLEX_RANGE
    fraction = hand.motors(**u)  # 0 = open, 1 = fully closed
    return hand.clamp(hand.u_min + fraction * (hand.u_max - hand.u_min))


class FingertipRetargeter:
    def __init__(self, hand, tip_weight=1.0, gap_weight=20.0, gap_distance=0.04):
        self.hand = hand
        self.human = HumanHand()
        self.tip_weight = tip_weight
        self.gap_weight = gap_weight
        self.gap_distance = gap_distance
        self.calibrate()

    def calibrate(self, open_angles=None):
        """Like a glove calibration: with both hands open, the targets must match exactly.

        scale  : robot hand size / human hand size (wrist to middle fingertip)
        offset : per fingertip, what is left after scaling
        """
        human = self.human.fingertips(open_angles or {})
        robot = self.hand.fingertips(np.zeros(len(self.hand.motor_names)))
        self.scale = np.linalg.norm(robot[2]) / np.linalg.norm(human[2])
        self.offset = robot - self.scale * human

    def goals(self, angles):
        human = self.human.fingertips(angles)
        targets = self.scale * human + self.offset
        goals = [("tip", f, targets[f], self.tip_weight) for f in range(1, 5)]
        for f in range(1, 5):
            gap = human[f] - human[0]
            if np.linalg.norm(gap) < self.gap_distance:
                goals.append(("gap", 0, f, self.scale * gap, self.gap_weight))
        return goals

    def __call__(self, angles):
        return ik.solve(self.hand, self.goals(angles), u0=joint_mapping(self.hand, angles))
