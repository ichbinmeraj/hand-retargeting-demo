"""A robot hand loaded from URDF, where some joints follow others (<mimic>).

The Inspire hand has 12 joints but only 6 motors. Each finger's second joint is driven
by the same motor as the first, through a linkage. The URDF describes this with <mimic>:

    q_follower = multiplier * q_leader + offset

So all 12 joint angles q are a linear function of the 6 motor values u:

    q = A @ u + b

I work in motor space u everywhere, because that is what the real hand accepts.
"""
import pathlib
import xml.etree.ElementTree as ET

import numpy as np
import pinocchio as pin

FINGERS = ["thumb", "index", "middle", "ring", "pinky"]
DEFAULT_URDF = (pathlib.Path(__file__).resolve().parent.parent
                / "models" / "inspire_hand" / "inspire_hand_right.urdf")


class RobotHand:
    def __init__(self, urdf_path=DEFAULT_URDF, margin=0.0):
        self.urdf_path = str(urdf_path)
        self.model = pin.buildModelFromUrdf(self.urdf_path)
        self.data = self.model.createData()
        self.tip_ids = [self.model.getFrameId(f + "_tip") for f in FINGERS]
        self._read_coupling()
        self._motor_limits(margin)

    def _read_coupling(self):
        mimic = {}
        for joint in ET.parse(self.urdf_path).getroot().iter("joint"):
            tag = joint.find("mimic")
            if tag is not None:
                mimic[joint.get("name")] = (tag.get("joint"),
                                            float(tag.get("multiplier", 1.0)),
                                            float(tag.get("offset", 0.0)))
        names = list(self.model.names)[1:]  # index 0 is "universe"
        self.motor_names = [n for n in names if n not in mimic]
        for leader, _, _ in mimic.values():
            assert leader in self.motor_names, "a mimic chain (follower of a follower)"

        self.A = np.zeros((self.model.nq, len(self.motor_names)))
        self.b = np.zeros(self.model.nq)
        for name in names:
            row = self.model.idx_qs[self.model.getJointId(name)]
            if name in mimic:
                leader, multiplier, offset = mimic[name]
                self.A[row, self.motor_names.index(leader)] = multiplier
                self.b[row] = offset
            else:
                self.A[row, self.motor_names.index(name)] = 1.0

    def _motor_limits(self, margin):
        """Motor limits such that every joint, also the followers, stays inside its URDF limit.

        This matters: in this URDF the thumb's 0.6 rad pitch limit times the 1.334
        multiplier gives 0.8004 rad, just over the follower's own 0.8 rad limit.
        """
        lower, upper = self.model.lowerPositionLimit, self.model.upperPositionLimit
        nu = len(self.motor_names)
        self.u_min = np.full(nu, -np.inf)
        self.u_max = np.full(nu, np.inf)
        for row in range(self.model.nq):
            col = int(np.flatnonzero(self.A[row])[0])
            k, b = self.A[row, col], self.b[row]
            lo, hi = sorted([(lower[row] - b) / k, (upper[row] - b) / k])
            self.u_min[col] = max(self.u_min[col], lo)
            self.u_max[col] = min(self.u_max[col], hi)
        self.u_min += margin
        self.u_max -= margin

    def clamp(self, u):
        return np.clip(u, self.u_min, self.u_max)

    def joint_angles(self, u):
        return self.A @ u + self.b

    def motors(self, **values):
        """Motor vector from names, e.g. motors(index_proximal_joint=1.0). Others are 0."""
        u = np.zeros(len(self.motor_names))
        for name, value in values.items():
            u[self.motor_names.index(name)] = value
        return u

    def fingertips(self, u):
        """5 x 3 fingertip positions in the hand base frame, in metres."""
        pin.framesForwardKinematics(self.model, self.data, self.joint_angles(u))
        return np.array([self.data.oMf[i].translation for i in self.tip_ids])

    def fingertip_jacobians(self, u):
        """5 x 3 x 6: how each fingertip moves per radian of each motor."""
        pin.computeJointJacobians(self.model, self.data, self.joint_angles(u))
        pin.updateFramePlacements(self.model, self.data)
        jacobians = []
        for frame in self.tip_ids:
            J_q = pin.getFrameJacobian(self.model, self.data, frame,
                                       pin.LOCAL_WORLD_ALIGNED)[:3]  # linear part
            jacobians.append(J_q @ self.A)  # chain rule: dq/du = A
        return np.array(jacobians)
