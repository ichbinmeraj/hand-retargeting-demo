import pytest

from handretarget.robot_hand import DEFAULT_URDF, RobotHand


@pytest.fixture(scope="session")
def hand():
    if not DEFAULT_URDF.exists():
        pytest.skip("run `python fetch_model.py` first")
    return RobotHand()
