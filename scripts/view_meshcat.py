"""Play the test poses in a browser with meshcat: joint mapping (grey) next to
fingertip IK (blue).

    python scripts/view_meshcat.py          # prints a URL, open it in a browser
"""
import pathlib
import sys
import time

import meshcat
import meshcat.geometry as g
import meshcat.transformations as tf
import numpy as np
import pinocchio as pin

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from handretarget.poses import POSES, blend  # noqa: E402
from handretarget.render import HandRenderer  # noqa: E402
from handretarget.retarget import FingertipRetargeter, joint_mapping  # noqa: E402
from handretarget.robot_hand import RobotHand  # noqa: E402

SIDE_BY_SIDE = 0.15  # metres between the two hands


def add_hand(viewer, renderer, name, color, y):
    viewer[name].set_transform(tf.translation_matrix([0, y, 0]))
    for k, (vertices, triangles) in enumerate(renderer.meshes):
        viewer[name][str(k)].set_object(g.TriangularMeshGeometry(vertices, triangles),
                                        g.MeshLambertMaterial(color=color))


def show(viewer, renderer, name, u):
    hand = renderer.hand
    pin.forwardKinematics(hand.model, hand.data, hand.joint_angles(u))
    pin.updateGeometryPlacements(hand.model, hand.data, renderer.geom, renderer.geom_data)
    for k, placement in enumerate(renderer.geom_data.oMg):
        viewer[name][str(k)].set_transform(placement.homogeneous)


def main(loops=1):
    hand = RobotHand()
    retarget = FingertipRetargeter(hand)
    renderer = HandRenderer(hand)
    viewer = meshcat.Visualizer()
    print("open", viewer.url())
    # look at the hands from close by (the default camera is metres away)
    viewer["/Cameras/default"].set_transform(tf.translation_matrix([0, 0, 0.11]))
    viewer["/Cameras/default/rotated/<object>"].set_property("position", [0.36, 0.06, -0.12])
    add_hand(viewer, renderer, "joint_mapping", 0xb0b4ba, -SIDE_BY_SIDE / 2)
    add_hand(viewer, renderer, "fingertip_ik", 0x6f9fd8, SIDE_BY_SIDE / 2)
    order = ["open", "fist", "open", "pinch", "open", "tripod", "open"]
    for _ in range(loops):
        for a, b in zip(order, order[1:]):
            for t in np.linspace(0, 1, 30):
                angles = blend(POSES[a], POSES[b], t)
                show(viewer, renderer, "joint_mapping", joint_mapping(hand, angles))
                show(viewer, renderer, "fingertip_ik", retarget(angles).u)
                time.sleep(1 / 30)
            time.sleep(0.8)


if __name__ == "__main__":
    main(loops=int(sys.argv[1]) if len(sys.argv) > 1 else 1000)
