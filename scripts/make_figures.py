"""Run the four test poses, print the results table, and save the README images.

    python scripts/make_figures.py          # table + docs/poses.png + docs/playback.gif
"""
import pathlib
import sys

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from handretarget.collision import CollisionCheck  # noqa: E402
from handretarget.human_hand import HumanHand  # noqa: E402
from handretarget.poses import POSES, blend  # noqa: E402
from handretarget.render import HandRenderer, figure  # noqa: E402
from handretarget.retarget import FingertipRetargeter, joint_mapping  # noqa: E402
from handretarget.robot_hand import RobotHand  # noqa: E402

DOCS = pathlib.Path(__file__).resolve().parent.parent / "docs"


def thumb_gaps(tips):
    """Distance from the thumb tip to the index and middle tips, in mm."""
    return [np.linalg.norm(tips[f] - tips[0]) * 1000 for f in (1, 2)]


def table(hand, retarget):
    human = HumanHand()
    check = CollisionCheck(hand)
    print("| pose | human hand | joint mapping | fingertip IK | IK steps | stopped "
          "| mesh overlap, thumb-index (mm) |")
    print("|---|---|---|---|---|---|---|")
    for name, angles in POSES.items():
        result = retarget(angles)
        cells = [thumb_gaps(human.fingertips(angles)),
                 thumb_gaps(hand.fingertips(joint_mapping(hand, angles))),
                 thumb_gaps(hand.fingertips(result.u))]
        text = [" / ".join(f"{g:.1f}" for g in c) for c in cells]
        overlap = check.overlap(result.u, "thumb_distal", "index_intermediate") * 1000
        print(f"| {name} | {text[0]} | {text[1]} | {text[2]} | {result.steps} "
              f"| {result.stopped} | {overlap:.1f} |")


def poses_image(hand, retarget, renderer):
    fig, axes = figure(4, 2)
    for k, (name, angles) in enumerate(POSES.items()):
        renderer.draw(axes[k], joint_mapping(hand, angles), f"{name}: joint mapping")
        renderer.draw(axes[4 + k], retarget(angles).u, f"{name}: fingertip IK")
    fig.savefig(DOCS / "poses.png", dpi=110)
    plt.close(fig)


def playback_gif(hand, retarget, renderer, frames_per_move=6):
    order = ["open", "fist", "open", "pinch", "open", "tripod", "open"]
    frames = []
    for a, b in zip(order, order[1:]):
        for t in np.linspace(0, 1, frames_per_move, endpoint=False):
            angles = blend(POSES[a], POSES[b], t)
            fig, axes = figure(2, size=2.6)
            fig.set_dpi(130)
            renderer.draw(axes[0], joint_mapping(hand, angles), "joint mapping")
            renderer.draw(axes[1], retarget(angles).u, "fingertip IK")
            fig.canvas.draw()
            frames.append(np.asarray(fig.canvas.buffer_rgba())[:, :, :3])
            plt.close(fig)
    imageio.mimsave(DOCS / "playback.gif", frames, duration=0.08, loop=0)


def main():
    hand = RobotHand()
    retarget = FingertipRetargeter(hand)
    table(hand, retarget)
    DOCS.mkdir(exist_ok=True)
    renderer = HandRenderer(hand)
    poses_image(hand, retarget, renderer)
    playback_gif(hand, retarget, renderer)
    print(f"saved {DOCS / 'poses.png'} and {DOCS / 'playback.gif'}")


if __name__ == "__main__":
    main()
