"""Fingertip inverse kinematics in motor space, with a Jacobian loop.

A goal is one of:
  ("tip", i, target)          fingertip i should be at target (3-vector, metres)
  ("gap", i, j, target)       the vector from tip i to tip j should equal target

Each goal has a weight. The loop is damped least squares:

    du = (J^T W J + lambda I)^-1  J^T W e

After every step the motors are clamped to their limits. The loop stops when
  - every goal is within tol (0.1 mm): "converged"
  - or the step gets tiny, so the motors cannot get closer (a limit, or the targets
    ask for more than 6 motors can give)
  - or after max_steps (150).
If it did not converge, the result is still "accepted" below 1 mm and
"out_of_reach" above that. These are the same numbers I use for our arm.

Fingertip goals are positions only. A finger with one motor cannot also match an
orientation, so there is no angle tolerance here.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class IKResult:
    u: np.ndarray
    error: float   # worst goal error in metres, unweighted
    steps: int
    status: str    # "converged", "accepted" or "out_of_reach"
    stopped: str   # "tolerance", "no_progress" or "max_steps"


def residual(hand, u, goals):
    """Stacked errors e, Jacobian J and weights w for all goals at motors u."""
    tips = hand.fingertips(u)
    jac = hand.fingertip_jacobians(u)
    errors, rows, weights = [], [], []
    for goal in goals:
        kind, weight = goal[0], goal[-1]
        if kind == "tip":
            _, i, target, _ = goal
            errors.append(target - tips[i])
            rows.append(jac[i])
        else:  # "gap"
            _, i, j, target, _ = goal
            errors.append(target - (tips[j] - tips[i]))
            rows.append(jac[j] - jac[i])
        weights.append(np.full(3, weight))
    return np.array(errors), np.vstack(rows), np.concatenate(weights)


def solve(hand, goals, u0=None, tol=1e-4, accept=1e-3, max_steps=150,
          damping=1e-6, max_step_rad=0.2):
    u = hand.clamp(np.zeros(len(hand.motor_names)) if u0 is None else np.array(u0, float))
    stopped = "max_steps"
    for step in range(1, max_steps + 1):
        e, J, w = residual(hand, u, goals)
        error = np.linalg.norm(e, axis=1).max()
        if error < tol:
            return IKResult(u, error, step, "converged", "tolerance")
        JtW = J.T * w
        du = np.linalg.solve(JtW @ J + damping * np.eye(len(u)), JtW @ e.ravel())
        du *= min(1.0, max_step_rad / np.abs(du).max())  # no big jumps
        u_next = hand.clamp(u + du)
        if np.abs(u_next - u).max() < 1e-7:
            stopped = "no_progress"
            break
        u = u_next
    e, _, _ = residual(hand, u, goals)
    error = np.linalg.norm(e, axis=1).max()
    status = "converged" if error < tol else "accepted" if error < accept else "out_of_reach"
    return IKResult(u, error, step, status, stopped)
