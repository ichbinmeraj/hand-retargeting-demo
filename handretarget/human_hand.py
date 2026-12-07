"""A simple kinematic model of a human right hand, driven by glove-style joint angles.

Data gloves report an angle per joint: a spread and a flex angle at the knuckle (MCP),
and a flex angle at the two finger joints (PIP, DIP). For the thumb: two angles at the
base (CMC), and a flex angle at the MCP and IP joints. This model turns those angles
into fingertip positions, so they can be used as targets for the robot hand.

Frame (same as the robot hand base): origin at the wrist, z along the fingers,
y towards the thumb side, x out of the palm. Lengths are typical adult values in
metres, not measured from a person.
"""
import numpy as np
import pinocchio as pin

# name: (knuckle position, (proximal, middle, distal) lengths)
FINGERS = {
    "index":  ((0.0,  0.025, 0.095), (0.045, 0.025, 0.020)),
    "middle": ((0.0,  0.005, 0.097), (0.048, 0.030, 0.022)),
    "ring":   ((0.0, -0.013, 0.092), (0.045, 0.028, 0.021)),
    "pinky":  ((0.0, -0.030, 0.085), (0.035, 0.020, 0.018)),
}
THUMB_BASE = (0.015, 0.025, 0.040)
THUMB_LENGTHS = (0.050, 0.035, 0.028)  # metacarpal, proximal, distal

# Glove angle names, in the order they are stored in q.
ANGLES = ["thumb_cmc_spread", "thumb_cmc_flex", "thumb_mcp_flex", "thumb_ip_flex"] + [
    f"{f}_{j}" for f in FINGERS for j in ("mcp_spread", "mcp_flex", "pip_flex", "dip_flex")]


def _revolute(model, parent, name, placement, axis):
    joint = {"x": pin.JointModelRX(), "y": pin.JointModelRY(), "z": pin.JointModelRZ()}[axis]
    return model.addJoint(parent, joint, placement, name)


def _segment(length):
    return pin.SE3(np.eye(3), np.array([0.0, 0.0, length]))


def build_model():
    model = pin.Model()
    # Thumb: points up and out to the thumb side at rest (45 degrees from the fingers).
    rest = pin.SE3(pin.rpy.rpyToMatrix(-np.pi / 4, 0, 0), np.array(THUMB_BASE))
    j = _revolute(model, 0, "thumb_cmc_spread", rest, "y")       # towards the palm front
    j = _revolute(model, j, "thumb_cmc_flex", pin.SE3.Identity(), "x")  # across the palm
    j = _revolute(model, j, "thumb_mcp_flex", _segment(THUMB_LENGTHS[0]), "y")
    j = _revolute(model, j, "thumb_ip_flex", _segment(THUMB_LENGTHS[1]), "y")
    model.addFrame(pin.Frame("thumb_tip", j, _segment(THUMB_LENGTHS[2]), pin.FrameType.OP_FRAME))
    # Fingers: spread about x (sideways), flex about y (curl towards the palm, +x).
    for name, (knuckle, (l1, l2, l3)) in FINGERS.items():
        base = pin.SE3(np.eye(3), np.array(knuckle))
        j = _revolute(model, 0, f"{name}_mcp_spread", base, "x")
        j = _revolute(model, j, f"{name}_mcp_flex", pin.SE3.Identity(), "y")
        j = _revolute(model, j, f"{name}_pip_flex", _segment(l1), "y")
        j = _revolute(model, j, f"{name}_dip_flex", _segment(l2), "y")
        model.addFrame(pin.Frame(f"{name}_tip", j, _segment(l3), pin.FrameType.OP_FRAME))
    assert [model.names[i] for i in range(1, model.njoints)] == ANGLES
    return model


class HumanHand:
    def __init__(self):
        self.model = build_model()
        self.data = self.model.createData()
        self.tip_ids = [self.model.getFrameId(f"{f}_tip") for f in ["thumb", *FINGERS]]

    def fingertips(self, angles):
        """angles: dict of glove angles in radians (missing ones are 0). Returns 5 x 3."""
        q = np.array([angles.get(name, 0.0) for name in ANGLES])
        pin.framesForwardKinematics(self.model, self.data, q)
        return np.array([self.data.oMf[i].translation for i in self.tip_ids])
