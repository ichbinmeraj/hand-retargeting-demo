# hand-retargeting-demo

A small experiment: drive a robot hand from glove-style joint angles, in Python with
[Pinocchio](https://github.com/stack-of-tasks/pinocchio).

I had never worked with a robot hand. I have done URDF fixes and Jacobian IK for an
industrial cobot arm, and I was curious how much of that carries over to a hand with
coupled joints. So I tried it on the Inspire hand model from
[dex-urdf](https://github.com/dexsuite/dex-urdf). This is all in simulation. Nothing
here has run on a real hand or with a real glove.

![four poses](docs/poses.png)

Top row: each finger's flex angle copied onto its motor ("joint mapping").
Bottom row: the same glove angles through fingertip IK. In the pinch, the thumb and
index tips are 35 mm apart with joint mapping and 0.8 mm apart with fingertip IK.

![playback](docs/playback.gif)

## Results

Distance from the robot's thumb tip to the index / middle tips, in mm
(`python scripts/make_figures.py`):

| pose | human hand model | joint mapping | fingertip IK | IK steps |
|---|---|---|---|---|
| open | 104.1 / 127.1 | 133.7 / 150.7 | 133.7 / 150.7 | 1 |
| fist | 81.2 / 74.1 | 57.9 / 61.1 | 65.1 / 68.3 | 2 |
| pinch | 0.3 / 70.9 | 34.8 / 55.1 | **0.8** / 54.1 | 7 |
| tripod | 9.2 / 9.5 | 22.7 / 33.3 | **7.9 / 12.5** | 18 |

Over a 200-frame playback, one retargeting call took 0.85 ms on average and at most
22 IK steps (on a cloud VM, single thread).

## How it works

**1. Six motors, twelve joints.** The hand has 12 revolute joints and 6 motors. The
second joint of each finger, and two thumb joints, follow a motor through a linkage.
The URDF describes this with `<mimic>` tags (`q = multiplier * q_leader + offset`). I
read those tags and build one linear map from motors to joints:

    q = A u + b        (A is 12 x 6)

Everything else works in motor space `u`, because that is what the real hand accepts.
The fingertip Jacobian with respect to the motors is the joint Jacobian times `A`
(chain rule). See [`robot_hand.py`](handretarget/robot_hand.py).

**A small URDF problem.** The thumb pitch motor goes up to 0.6 rad, and its follower
joint has a multiplier of 1.334, so it would reach 0.8004 rad. The follower's own
limit is 0.8 rad. So I compute the motor limits from all the joints that follow each
motor, and the thumb pitch limit becomes 0.5997 rad. There is a test for this.

**2. IK loop.** Damped least squares in motor space
([`ik.py`](handretarget/ik.py)), with the same stop rule I use for our arm:

- start from a given guess, take a Jacobian step towards the targets,
- clamp to the motor limits after every step, and never move more than 0.2 rad at once,
- stop when every target is within 0.1 mm, or after 150 steps. If it did not get
  there, the result is "accepted" below 1 mm and "out of reach" above that.

There is one difference from the arm. The targets here are fingertip positions only. A
finger with one motor can't also match an orientation, so there is no angle
tolerance. And because 6 motors can't match 12 or more target coordinates exactly,
the loop also stops when a step no longer changes anything (`no_progress`): that is
the best fit it can find.

The round-trip test checks the loop itself: pick random motor values, compute the
fingertips, solve from zero, and check it gets back to within 0.1 mm (20 cases).

**3. Glove angles to fingertips.** [`human_hand.py`](handretarget/human_hand.py) is a
simple kinematic model of a human hand, with typical adult lengths, not measured from a
person. It takes the angles a data glove reports (spread and flex at the knuckle, flex
at the other finger joints, two angles at the thumb base) and gives fingertip
positions. The test poses are in [`poses.py`](handretarget/poses.py). They are
synthetic, not recorded glove data.

**4. Retargeting.** [`retarget.py`](handretarget/retarget.py) has two methods:

- *Joint mapping*: each finger's MCP + PIP flex, scaled onto its motor range. Thumb
  rotation across the palm goes to the thumb yaw motor, and thumb flex to the pitch
  motor.
- *Fingertip IK*: start from the joint mapping, then run the IK loop with two kinds of
  goals:
  - each robot fingertip goes to the scaled human fingertip. The scale and an offset
    per finger come from a calibration with both hands open, so the open hand matches
    exactly.
  - when the human thumb is within 40 mm of a finger, a "gap" goal with 20 times the
    weight asks the robot to keep the same thumb-to-finger vector. This is what closes
    the pinch.

**The thumb.** The robot's thumb base sits in a different place than a human thumb,
so its absolute position is not a useful target. I first tried it with a low weight,
and the solver pulled the thumb to strange places. Now the thumb has no position goal
of its own. Only the gap goals move it, and otherwise it stays where the joint mapping
put it, because the damped step does not change motors that no goal asks to change.

## What I found and what is missing

- The tripod is limited by the hand itself. Asking only for the thumb tip to touch the
  middle tip, the closest the IK gets is about 12 mm. For ring and pinky it is about
  32 and 53 mm. I would want to check this on the real hand.
- In the fist, the finger targets are deeper in the palm than the robot fingers can
  curl, so the IK takes the fingers to their limit (17 to 29 mm short of the targets).
  That also moves the tips a little further from the thumb than joint mapping does.
- No collision checks between fingers. In the pinch the two tip points are 0.8 mm apart,
  but I have not checked the meshes for overlap.
- The human hand model and poses are synthetic. Next step would be recorded glove data,
  and a per-person calibration instead of my fixed lengths.
- The gap threshold (40 mm) and weight (20) are hand-picked. I have not tuned them.

## Run it

Python 3.10 or newer.

    pip install -r requirements.txt
    python fetch_model.py              # downloads the hand model (needs git)
    python -m pytest -q                # 32 tests
    python scripts/make_figures.py     # results table, docs/poses.png, docs/playback.gif
    python scripts/view_meshcat.py     # playback in the browser (meshcat)

## Credits and licences

- My code in this repository: MIT, see [LICENSE](LICENSE).
- Inspire hand URDF and meshes: from [dex-urdf](https://github.com/dexsuite/dex-urdf),
  derived from the CAD files of Inspire Robots, licensed CC BY-NC-SA 4.0. They are not
  included here. `fetch_model.py` downloads them from a pinned commit.
- [Pinocchio](https://github.com/stack-of-tasks/pinocchio) for the kinematics,
  [meshcat](https://github.com/meshcat-dev/meshcat-python) for the browser view.

This is a personal project. It is not affiliated with Inspire Robots or any glove maker.
