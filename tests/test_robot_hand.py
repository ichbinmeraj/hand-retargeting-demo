import numpy as np


def test_six_motors_drive_twelve_joints(hand):
    assert hand.model.nq == 12
    assert len(hand.motor_names) == 6
    assert hand.A.shape == (12, 6)


def test_followers_stay_inside_their_urdf_limits(hand):
    for u in (hand.u_min, hand.u_max):
        q = hand.joint_angles(u)
        assert np.all(q >= hand.model.lowerPositionLimit - 1e-9)
        assert np.all(q <= hand.model.upperPositionLimit + 1e-9)


def test_thumb_pitch_limit_is_tightened(hand):
    pitch = hand.motor_names.index("thumb_proximal_pitch_joint")
    assert hand.u_max[pitch] < 0.6
    assert np.isclose(hand.u_max[pitch], 0.8 / 1.334)


def test_jacobian_matches_finite_differences(hand):
    u = np.random.default_rng(1).uniform(hand.u_min, hand.u_max)
    J = hand.fingertip_jacobians(u)
    h = 1e-6
    for k in range(len(u)):
        du = np.zeros_like(u)
        du[k] = h
        numeric = (hand.fingertips(u + du) - hand.fingertips(u - du)) / (2 * h)
        assert np.allclose(J[:, :, k], numeric, atol=1e-6)


def test_coupling_matches_pinocchio_mimic(hand):
    # Pinocchio can read <mimic> itself. My q = A u + b must give the same fingertips.
    import pinocchio as pin
    model = pin.buildModelFromUrdf(hand.urdf_path, mimic=True)
    data = model.createData()
    assert model.nq == len(hand.motor_names)
    u = np.random.default_rng(2).uniform(hand.u_min, hand.u_max)
    q = np.zeros(model.nq)
    for k, name in enumerate(hand.motor_names):
        q[model.idx_qs[model.getJointId(name)]] = u[k]
    pin.framesForwardKinematics(model, data, q)
    tips = np.array([data.oMf[model.getFrameId(f + "_tip")].translation
                     for f in ("thumb", "index", "middle", "ring", "pinky")])
    assert np.allclose(tips, hand.fingertips(u), atol=1e-9)
