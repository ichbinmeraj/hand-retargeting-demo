# hand-retargeting-demo

A small experiment: drive a robot hand from glove-style joint angles, in Python with
[Pinocchio](https://github.com/stack-of-tasks/pinocchio).

I had never worked with a robot hand. I have done URDF fixes and Jacobian IK for an
industrial cobot arm, and I was curious how much of that carries over to a hand with
coupled joints. So I tried it on the Inspire hand model from
[dex-urdf](https://github.com/dexsuite/dex-urdf). dex-urdf does not say which Inspire
model it is, so it is not necessarily the current one. This is all in simulation.
Nothing here has run on a real hand or with a real glove.

![four poses](docs/poses.png)

Top row: each finger's bend scaled onto its motor ("joint mapping").
Bottom row: the same glove angles through fingertip IK. In the pinch, the thumb and
index tips are 35 mm apart with joint mapping and 1.7 mm apart with fingertip IK.

![playback](docs/playback.gif)

## Results

Distance from the thumb tip to the index / middle tips, in mm, and how deep the
thumb and index collision meshes overlap with fingertip IK
(`python scripts/make_figures.py`):

| pose | human hand model | joint mapping | fingertip IK | IK steps | overlap thumb-index |
|---|---|---|---|---|---|
| open | 104.1 / 127.1 | 133.7 / 150.7 | 133.7 / 150.7 | 1 | 0 |
| fist | 81.2 / 74.1 | 47.5 / 50.8 | 61.3 / 66.2 | 11 | 0 |
| pinch | 0.3 / 70.9 | 35.2 / 60.2 | **1.7** / 61.6 | 7 | 1.3 |
| tripod | 9.2 / 9.5 | 24.3 / 34.5 | **7.6 / 12.6** | 11 | 0.8 |

Over a 200-frame playback, one retargeting call took 0.72 ms on average and at most
13 IK steps (on a cloud VM, single thread).

## How it works

**1. Six motors, twelve joints.** The hand has 12 revolute joints and 6 motors. The
second joint of each finger, and two thumb joints, follow a motor through a linkage.
The URDF describes this with `<mimic>` tags (`q = multiplier * q_leader + offset`). I
read those tags and build one linear map from motors to joints:

    q = A u + b        (A is 12 x 6)

Everything else works in motor space `u`, because that is what the real hand accepts.
The fingertip Jacobian with respect to the motors is the joint Jacobian times `A`
(chain rule). See [`robot_hand.py`](handretarget/robot_hand.py).

Pinocchio can also read `<mimic>` itself (`buildModelFromUrdf(..., mimic=True)`). I
wrote the map out to see what it does, and a test checks that both give the same
fingertips.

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

- *Joint mapping*: each finger's MCP + PIP + DIP flex, added into one bend value and
  scaled onto its motor range. Thumb rotation across the palm goes to the thumb yaw
  motor, and thumb flex to the pitch motor. I did not tune this per pose, so it is a
  simple baseline, not the best a joint mapping can do.
- *Fingertip IK*: start from the joint mapping, then run the IK loop with three kinds
  of goals:
  - each robot fingertip goes to the scaled human fingertip. The scale and an offset
    per finger come from a calibration with both hands open, so the open hand matches
    exactly.
  - when the (scaled) human thumb is within 40 mm of a finger, a "gap" goal asks the
    robot to keep the same thumb-to-finger vector. Its weight grows to 20 times the
    fingertip weight at 20 mm. This is what closes the pinch.
  - a weak pull towards the joint mapping (weight 0.01), for the motors that no other
    goal cares about.

**The thumb.** The robot's thumb base sits in a different place than a human thumb,
so its absolute position is not a useful target. I first tried it with a low weight,
and the solver pulled the thumb to strange places. Now the thumb has no position goal
of its own. Only the gap goals move it, and otherwise the weak pull keeps it at the
joint mapping.

This needed care in motion. When a gap goal switched on at 40 mm, the thumb jumped by
up to 15 degrees in one frame, even with the weight ramping up in a straight line: a
small weight is already enough to move a thumb that nothing else holds. Two changes
fixed it: the weak pull to the joint mapping, and a weight that grows with the square
of the distance into the 40 to 20 mm band, so it starts gently. Now no motor moves more
than 1 degree between frames when a move is played in 400 frames (a smooth move is
about 0.2 degrees per frame), and a test checks this.

## What I found and what is missing

- The tripod is limited by the hand itself. Asking only for the thumb tip to touch the
  middle tip, the closest the IK gets is about 12 mm. For ring and pinky it is about
  32 and 53 mm. I would want to check this on the real hand.
- In the fist, the finger targets are deeper in the palm than the robot fingers can
  curl, so the IK takes the fingers close to their limit and still ends 21 to 30 mm
  short of the targets. That also moves the tips a little further from the thumb than
  joint mapping does.
- The IK only knows the tip points, not the finger surfaces. In the pinch the thumb and
  index collision meshes overlap by 1.3 mm, and in the tripod by 0.8 mm
  ([`collision.py`](handretarget/collision.py) checks this afterwards). A real hand
  would stop at contact instead. A proper fix is a contact or collision goal in the IK.
- The motor values are in radians. I have not mapped them to the real hand's command
  units or checked the joint directions against a real hand.
- The human hand model and poses are synthetic. Next step would be recorded glove data,
  and a per-person calibration instead of my fixed lengths.
- The weights and the 40 / 20 mm band are hand-picked. I have not tuned them
  systematically.

## Run it

Python 3.10 or newer.

    pip install -r requirements.txt
    python fetch_model.py              # downloads the hand model (needs git)
    python -m pytest -q                # 35 tests
    python scripts/make_figures.py     # results table, docs/poses.png, docs/playback.gif
    python scripts/view_meshcat.py     # playback in the browser (meshcat)

### On Windows

PyPI has no Windows wheel for `pin`, so `pip install -r requirements.txt` tries to
build Pinocchio and fails. What worked for me is a conda-forge environment (I tested
with Pinocchio 4.1.0):

    winget install mamba.micromamba
    # open a new PowerShell, then once:
    micromamba shell init -s powershell
    # open another new PowerShell, then:
    micromamba create -n hand -c conda-forge python=3.12 pinocchio numpy matplotlib imageio pytest
    micromamba activate hand
    pip install meshcat

Then run `fetch_model.py`, the tests and the scripts as above, but skip
`pip install -r requirements.txt`.

Without the `shell init` step, `micromamba activate` fails with "Shell not
initialized". To use it in the current window only, run
`micromamba shell hook -s powershell | Out-String | Invoke-Expression` instead.

The environment's `Library\bin` folders must be on `PATH`. Activating the environment
does that. If you run its `python.exe` directly without them, the tests crash with a
DLL error on the first matrix multiply.

## Credits and licences

- My code in this repository: MIT, see [LICENSE](LICENSE).
- Inspire hand URDF and meshes: from [dex-urdf](https://github.com/dexsuite/dex-urdf),
  derived from the CAD files of Inspire Robots, licensed CC BY-NC-SA 4.0. They are not
  included here. `fetch_model.py` downloads them from a pinned commit.
- [Pinocchio](https://github.com/stack-of-tasks/pinocchio) for the kinematics,
  [meshcat](https://github.com/meshcat-dev/meshcat-python) for the browser view.

This is a personal project. It is not affiliated with Inspire Robots or any glove maker.
