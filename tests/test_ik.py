import numpy as np
import pytest

from handretarget import ik


@pytest.mark.parametrize("seed", range(20))
def test_round_trip_reaches_reachable_fingertips(hand, seed):
    rng = np.random.default_rng(seed)
    u_true = rng.uniform(hand.u_min, hand.u_max)
    tips = hand.fingertips(u_true)
    result = ik.solve(hand, [("tip", i, tips[i], 1.0) for i in range(5)])
    assert result.status == "converged"
    assert result.error < 1e-4          # 0.1 mm
    assert result.steps <= 150
    assert np.abs(result.u - u_true).max() < np.radians(0.5)


def test_unreachable_target_is_reported_and_limits_hold(hand):
    far = np.array([0.0, 0.0, 0.5])     # half a metre away
    result = ik.solve(hand, [("tip", 1, far, 1.0)])
    assert result.status == "out_of_reach"
    assert np.all(result.u >= hand.u_min) and np.all(result.u <= hand.u_max)


def test_pinch_gap_goal(hand):
    goal = [("gap", 0, 1, np.zeros(3), 1.0)]   # thumb tip onto index tip
    result = ik.solve(hand, goal, u0=hand.motors(thumb_proximal_yaw_joint=1.0,
                                                 index_proximal_joint=0.5))
    assert result.status == "converged"
