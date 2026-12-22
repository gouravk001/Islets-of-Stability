"""
The 4D coupled standard map (Froeschle map) and its tangent map, in numpy.

    coupled_step_4d   one step of the map (used by 06 phase3_census.sali_ftle)
    _tangent_step     one step of the tangent map (used by common/full4d.py, 06 phase3_census.sali_ftle and
                      08 resonance_analysis.check_rotation)

Repository version: an FTLE classifier of an earlier stage (classify_points_4d), not used by any script here, was
removed.
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
import numpy as np


def coupled_step_4d(p1, t1, p2, t2, K, epsilon):
    """
    One step of the 4D Coupled Standard Map (symplectic Froeschlé map).

    Derived from Hamiltonian:  H = -K(cos t1 + cos t2) - epsilon * cos(t1 - t2)

    This gives an ANTISYMMETRIC coupling:
        p1 kick = +epsilon * sin(t1 - t2)
        p2 kick = -epsilon * sin(t1 - t2)
    which is required for the 4D map to be symplectic (volume-preserving).

    NOTE on wrapping: Both p and theta are wrapped to [0, 2π] to create a
    4-torus topology. This is intentional — it is the wrapping of momentum p
    that allows accelerator modes to close on themselves and form stable islands.
    Without this, the system is an open cylinder and islands are destroyed (an earlier stage of the project).
    """
    coupling = epsilon * np.sin(t1 - t2)
    p1_new = (p1 + K * np.sin(t1) + coupling) % (2 * np.pi)
    p2_new = (p2 + K * np.sin(t2) - coupling) % (2 * np.pi)
    t1_new = (t1 + p1_new) % (2 * np.pi)
    t2_new = (t2 + p2_new) % (2 * np.pi)
    return p1_new, t1_new, p2_new, t2_new


def _tangent_step(t1, t2, dp1, dt1, dp2, dt2, K, epsilon):
    """
    One step of the linearized (tangent) map, evaluated at pre-step angles t1, t2.

    This is the Jacobian of coupled_step_4d acting on a tangent vector (dp1, dt1, dp2, dt2).
    Must be called BEFORE stepping the base orbit so the Jacobian uses the correct pre-step values.

    Jacobian derivation from the symplectic map:
        c = epsilon * cos(t1 - t2)
        A1 = K*cos(t1) + c
        A2 = K*cos(t2) + c

        dp1_new = dp1 + A1*dt1 - c*dt2
        dp2_new = dp2 + A2*dt2 - c*dt1
        dt1_new = dt1 + dp1_new        (angle uses updated momentum)
        dt2_new = dt2 + dp2_new
    """
    c = epsilon * np.cos(t1 - t2)
    A1 = K * np.cos(t1) + c
    A2 = K * np.cos(t2) + c

    dp1_new = dp1 + A1 * dt1 - c * dt2
    dp2_new = dp2 + A2 * dt2 - c * dt1
    dt1_new = dt1 + dp1_new
    dt2_new = dt2 + dp2_new
    return dp1_new, dt1_new, dp2_new, dt2_new

