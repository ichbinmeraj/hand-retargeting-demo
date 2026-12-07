"""Check how far two links of the hand overlap, with the URDF collision meshes.

The IK does not know about the finger surfaces, only the tip points. This is a check
afterwards: 0 means the links do not touch, a positive number is how deep they overlap.
"""
import pathlib
import warnings

import coal
import numpy as np
import pinocchio as pin


class CollisionCheck:
    def __init__(self, hand):
        self.hand = hand
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.geom = pin.buildGeomFromUrdf(
                hand.model, hand.urdf_path, pin.GeometryType.COLLISION,
                package_dirs=[str(pathlib.Path(hand.urdf_path).parent)])
        self.geom_data = self.geom.createData()
        self.names = [obj.name for obj in self.geom.geometryObjects]

    def overlap(self, u, link_a, link_b):
        """Deepest overlap between two links in metres (0 if they do not touch)."""
        pin.forwardKinematics(self.hand.model, self.hand.data, self.hand.joint_angles(u))
        pin.updateGeometryPlacements(self.hand.model, self.hand.data, self.geom, self.geom_data)
        a, b = self.names.index(link_a + "_0"), self.names.index(link_b + "_0")
        request = coal.CollisionRequest()
        request.enable_contact = True
        request.num_max_contacts = 100
        result = coal.CollisionResult()

        def placement(i):
            m = self.geom_data.oMg[i]
            return coal.Transform3s(m.rotation, m.translation)

        coal.collide(self.geom.geometryObjects[a].geometry, placement(a),
                     self.geom.geometryObjects[b].geometry, placement(b), request, result)
        if not result.isCollision():
            return 0.0
        return max(-c.penetration_depth for c in result.getContacts())
