"""Draw the robot hand with matplotlib, for images that work without a browser.

Pinocchio reads the visual geometry from the URDF and places it with the forward
kinematics. The meshes are glTF binary (.glb) files with several parts each, which I
read myself (load_glb), because Pinocchio's mesh loader
did not load the parts correctly for these files.
"""
import json
import pathlib
import struct
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pinocchio as pin  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402


def load_glb(path):
    """Vertices (n x 3) and triangles (m x 3) of every part of a .glb file.

    A .glb file is a small header, a JSON chunk that describes the meshes, and a binary
    chunk with the numbers. Each node places one mesh, which has one or more parts.
    """
    raw = pathlib.Path(path).read_bytes()
    json_length = struct.unpack_from("<I", raw, 12)[0]
    gltf = json.loads(raw[20:20 + json_length])
    binary = raw[20 + json_length + 8:]

    def accessor(index):
        acc = gltf["accessors"][index]
        view = gltf["bufferViews"][acc["bufferView"]]
        dtype = {5126: np.float32, 5125: np.uint32, 5123: np.uint16}[acc["componentType"]]
        width = {"SCALAR": 1, "VEC3": 3}[acc["type"]]
        start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
        return np.frombuffer(binary, dtype, acc["count"] * width, start).reshape(-1, width)

    vertices, triangles = [], []
    for node in gltf["nodes"]:
        if "mesh" not in node:
            continue
        x, y, z, w = node.get("rotation", [0, 0, 0, 1])
        rotation = pin.Quaternion(w, x, y, z).toRotationMatrix()
        translation = np.array(node.get("translation", [0, 0, 0]))
        for part in gltf["meshes"][node["mesh"]]["primitives"]:
            v = accessor(part["attributes"]["POSITION"]).astype(float)
            t = accessor(part["indices"]).reshape(-1, 3).astype(int)
            triangles.append(t + sum(len(a) for a in vertices))
            vertices.append(v @ rotation.T + translation)
    return np.concatenate(vertices), np.concatenate(triangles)


LIGHT = np.array([0.4, -0.3, 0.85]) / np.linalg.norm([0.4, -0.3, 0.85])


class HandRenderer:
    def __init__(self, hand):
        self.hand = hand
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # mesh paths in the URDF are relative to its folder
            self.geom = pin.buildGeomFromUrdf(hand.model, hand.urdf_path, pin.GeometryType.VISUAL,
                                              package_dirs=[str(pathlib.Path(hand.urdf_path).parent)])
        self.geom_data = self.geom.createData()
        self.meshes = [load_glb(obj.meshPath) for obj in self.geom.geometryObjects]

    def triangles(self, u):
        q = self.hand.joint_angles(u)
        pin.forwardKinematics(self.hand.model, self.hand.data, q)
        pin.updateGeometryPlacements(self.hand.model, self.hand.data, self.geom, self.geom_data)
        out = []
        for (vertices, tris), placement in zip(self.meshes, self.geom_data.oMg):
            world = vertices @ placement.rotation.T + placement.translation
            out.append(world[tris])
        return np.concatenate(out)

    def draw(self, ax, u, title="", targets=None, color=(0.75, 0.78, 0.82)):
        tris = self.triangles(u) * 1000  # mm
        normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
        shade = 0.35 + 0.65 * np.abs(normals @ LIGHT)
        ax.add_collection3d(Poly3DCollection(tris, facecolors=shade[:, None] * np.array(color),
                                             edgecolor="none"))
        tips = self.hand.fingertips(u) * 1000
        ax.scatter(*tips.T, color="tab:red", s=8, depthshade=False)
        if targets is not None:
            ax.scatter(*(np.asarray(targets) * 1000).T, color="tab:blue", marker="x", s=20)
        c, r = np.array([20.0, 35.0, 115.0]), 90.0  # view box centre and half size, mm
        ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=10, azim=100)  # from the thumb side
        ax.set_axis_off()
        ax.set_title(title, fontsize=10)


def figure(n_cols, n_rows=1, size=3.2):
    fig = plt.figure(figsize=(size * n_cols, size * n_rows))
    axes = [fig.add_subplot(n_rows, n_cols, i + 1, projection="3d") for i in range(n_cols * n_rows)]
    fig.subplots_adjust(left=0, right=1, bottom=0, top=0.92, wspace=0, hspace=0.05)
    return fig, axes
