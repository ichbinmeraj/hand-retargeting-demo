import numpy as np
import pytest

from handretarget.human_hand import HumanHand
from handretarget.poses import POSES, blend
from handretarget.retarget import FingertipRetargeter, joint_mapping


@pytest.fixture(scope="module")
def retarget(hand):
    return FingertipRetargeter(hand)


def gap(hand, u, finger):
    tips = hand.fingertips(u)
    return np.linalg.norm(tips[finger] - tips[0])


def test_human_model_poses_touch():
    tips = HumanHand().fingertips(POSES["pinch"])
    assert np.linalg.norm(tips[1] - tips[0]) < 0.001
    tips = HumanHand().fingertips(POSES["tripod"])
    assert np.linalg.norm(tips[1] - tips[0]) < 0.010
    assert np.linalg.norm(tips[2] - tips[0]) < 0.010


def test_open_hand_is_exact(hand, retarget):
    result = retarget(POSES["open"])
    assert result.status == "converged"
    assert np.allclose(result.u, 0.0)


def test_fist_closes_all_fingers(hand, retarget):
    u = retarget(POSES["fist"]).u
    for f in ("index", "middle", "ring", "pinky"):
        i = hand.motor_names.index(f"{f}_proximal_joint")
        assert u[i] > 0.9 * hand.u_max[i]


def test_pinch_closes_where_joint_mapping_does_not(hand, retarget):
    assert gap(hand, joint_mapping(hand, POSES["pinch"]), 1) > 0.020
    assert gap(hand, retarget(POSES["pinch"]).u, 1) < 0.002


def test_tripod_brings_thumb_to_index_and_middle(hand, retarget):
    u = retarget(POSES["tripod"]).u
    assert gap(hand, u, 1) < 0.010
    # 12 mm is about the closest this hand's thumb gets to the middle tip at all
    assert gap(hand, u, 2) < 0.015


def test_playback_stays_inside_limits(hand, retarget):
    names = list(POSES)
    for a, b in zip(names, names[1:] + names[:1]):
        for t in np.linspace(0, 1, 6):
            result = retarget(blend(POSES[a], POSES[b], t))
            assert result.steps <= 150
            assert np.all(result.u >= hand.u_min) and np.all(result.u <= hand.u_max)
