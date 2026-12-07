"""Two ways to turn glove angles into robot hand motor values.

1. joint_mapping: add up each finger's MCP, PIP and DIP flex into one bend value and
   scale it onto the finger's motor. Simple and fast, but the robot's fingers and thumb
   have different lengths and axes than a human hand, so fingertips that touch on the
   human hand often do not touch on the robot.

2. FingertipRetargeter: start from the joint mapping, then correct it with the IK loop:
   - each robot fingertip should be where the (scaled) human fingertip is,
   - and when the human thumb comes close to a finger, a "gap" goal asks for the same
     (scaled) thumb-to-finger vector on the robot, so a pinch stays a pinch.
   - and a weak pull towards the joint mapping, so that motors no other goal cares
     about stay where the joint mapping puts them.
   The thumb has no position goal of its own. Its base sits in a different place on the
   robot than on a human hand, so its absolute position is not a useful target. Only the
   gap goals move it away from the joint mapping, and because their weight ramps up
   smoothly, the thumb moves smoothly too.
"""
import numpy as np

from . import ik
from .human_hand import HumanHand
from .robot_hand import FINGERS

FLEX_RANGE = 1.57 + 1.75 + 1.40  # human MCP + PIP + DIP flex at a full curl, radians
THUMB_FLEX_RANGE = 0.8 + 0.8     # thumb MCP + IP flex
THUMB_CMC_RANGE = 1.0            # thumb across the palm


def joint_mapping(hand, angles):
    u = {}
    for f in FINGERS[1:]:
        bend = sum(angles.get(f"{f}_{j}_flex", 0.0) for j in ("mcp", "pip", "dip"))
        u[f"{f}_proximal_joint"] = bend / FLEX_RANGE
    u["thumb_proximal_yaw_joint"] = angles.get("thumb_cmc_flex", 0.0) / THUMB_CMC_RANGE
    u["thumb_proximal_pitch_joint"] = (angles.get("thumb_mcp_flex", 0.0)
                                       + angles.get("thumb_ip_flex", 0.0)) / THUMB_FLEX_RANGE
    fraction = hand.motors(**u)  # 0 = open, 1 = fully closed
    return hand.clamp(hand.u_min + fraction * (hand.u_max - hand.u_min))


class FingertipRetargeter:
    def __init__(self, hand, tip_weight=1.0, pinch_weight=20.0,
                 pinch_start=0.04, pinch_full=0.02, mapping_weight=1e-2):
        self.hand = hand
        self.human = HumanHand()
        self.tip_weight = tip_weight
        self.pinch_weight = pinch_weight
        self.pinch_start = pinch_start    # scaled human thumb-finger distance where it starts
        self.pinch_full = pinch_full      # ... and where it has its full weight
        self.mapping_weight = mapping_weight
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
        goals = [("motors", joint_mapping(self.hand, angles), self.mapping_weight)]
        goals += [("tip", f, targets[f], self.tip_weight) for f in range(1, 5)]
        for f in range(1, 5):
            gap = self.scale * (human[f] - human[0])
            length = np.linalg.norm(gap)
            # The weight grows from 0 at pinch_start to full at pinch_full, with the
            # square so that it starts gently. With a step change, or even a straight
            # ramp, the thumb jumped by several degrees when the goal switched on,
            # because nothing else holds the thumb except the weak pull to the mapping.
            ramp = np.clip((self.pinch_start - length) / (self.pinch_start - self.pinch_full), 0, 1)
            if ramp > 0:
                goals.append(("gap", 0, f, gap, ramp**2 * self.pinch_weight))
        return goals

    def __call__(self, angles):
        return ik.solve(self.hand, self.goals(angles), u0=joint_mapping(self.hand, angles))
