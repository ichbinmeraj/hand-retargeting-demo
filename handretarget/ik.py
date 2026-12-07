"""Fingertip inverse kinematics in motor space, with a Jacobian loop.

A goal is one of:
  ("tip", i, target, weight)        fingertip i should be at target (3-vector, metres)
  ("gap", i, j, target, weight)     the vector from tip i to tip j should equal target
  ("motors", u_ref, weight)         a weak pull towards motor values u_ref (radians).
                                    It does not count for the tolerance below.

Each goal adds rows to one error vector e and its Jacobian J. The step is damped
least squares:

    du = (J^T W J + lambda I)^-1  J^T W e

After every step the motors are clamped to their limits. The loop stops when
  - every goal is within tol (0.1 mm): "converged"
  - or the step gets tiny, so the motors cannot get closer (a limit, or the targets
    ask for more than 6 motors can give): "no_progress"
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
    """Errors of the position goals (a list of 3-vectors), and the stacked e, J and w."""
    tips = hand.fingertips(u)
    jac = hand.fingertip_jacobians(u)
    errors, rows, weights = [], [], []
    for goal in goals:
        if goal[0] == "motors":
            _, u_ref, weight = goal
            errors.append(u_ref - u)
            rows.append(np.eye(len(u)))
        elif goal[0] == "tip":
            _, i, target, weight = goal
            errors.append(target - tips[i])
            rows.append(jac[i])
        else:  # "gap"
            _, i, j, target, weight = goal
            errors.append(target - (tips[j] - tips[i]))
            rows.append(jac[j] - jac[i])
        weights.append(np.full(len(errors[-1]), weight))
    positions = [e for e, goal in zip(errors, goals) if goal[0] != "motors"]
    return positions, np.concatenate(errors), np.vstack(rows), np.concatenate(weights)


def worst(errors):
    return max(np.linalg.norm(e) for e in errors)


def solve(hand, goals, u0=None, tol=1e-4, accept=1e-3, max_steps=150,
          damping=1e-6, max_step_rad=0.2):
    u = hand.clamp(np.zeros(len(hand.motor_names)) if u0 is None else np.array(u0, float))
    stopped = "max_steps"
    for step in range(1, max_steps + 1):
        errors, e, J, w = residual(hand, u, goals)
        if worst(errors) < tol:
            return IKResult(u, worst(errors), step, "converged", "tolerance")
        JtW = J.T * w
        du = np.linalg.solve(JtW @ J + damping * np.eye(len(u)), JtW @ e)
        du *= min(1.0, max_step_rad / np.abs(du).max())  # no big jumps
        u_next = hand.clamp(u + du)
        if np.abs(u_next - u).max() < 1e-7:
            stopped = "no_progress"
            break
        u = u_next
    error = worst(residual(hand, u, goals)[0])
    status = "converged" if error < tol else "accepted" if error < accept else "out_of_reach"
    return IKResult(u, error, step, status, stopped)
