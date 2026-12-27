"""Leg kinematics of the Unitree Go1 (three-joint legs, order FL, FR, RL, RR)."""
import numpy as np

LINK_LENGTHS = (0.080, 0.213, 0.213)      # abduction offset, thigh, calf [m]
HIP_OFFSET = (0.376 / 2, 0.093 / 2, 0.0)  # hip position relative to the base [m]
LEG_SIGNS = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]], dtype=float)  # (x, y) of each hip


def foot_positions(q):
    """Foot positions in the base frame, shape (4, 3), from the 12 joint angles."""
    q = np.asarray(q, dtype=float).reshape(4, 3)
    l1, l2, l3 = LINK_LENGTHS
    side = LEG_SIGNS[:, 1] * l1
    c1, s1 = np.cos(q[:, 0]), np.sin(q[:, 0])
    x = -l2 * np.sin(q[:, 1]) - l3 * np.sin(q[:, 1] + q[:, 2])
    z = -l2 * np.cos(q[:, 1]) - l3 * np.cos(q[:, 1] + q[:, 2])
    feet = np.stack([x, c1 * side - s1 * z, s1 * side + c1 * z], axis=1)
    feet[:, 0] += LEG_SIGNS[:, 0] * HIP_OFFSET[0]
    feet[:, 1] += LEG_SIGNS[:, 1] * HIP_OFFSET[1]
    return feet


def foot_velocities(q, qd):
    """Foot velocities relative to the base, in the base frame, shape (4, 3)."""
    q = np.asarray(q, dtype=float).reshape(4, 3)
    qd = np.asarray(qd, dtype=float).reshape(4, 3)
    _, l2, l3 = LINK_LENGTHS
    side = LEG_SIGNS[:, 1] * LINK_LENGTHS[0]
    c1, s1 = np.cos(q[:, 0]), np.sin(q[:, 0])
    c2, s2 = np.cos(q[:, 1]), np.sin(q[:, 1])
    c23, s23 = np.cos(q[:, 1] + q[:, 2]), np.sin(q[:, 1] + q[:, 2])

    jac = np.zeros((4, 3, 3))
    jac[:, 0, 1] = -l2 * c2 - l3 * c23
    jac[:, 0, 2] = -l3 * c23
    jac[:, 1, 0] = -side * s1 + c1 * (l2 * c2 + l3 * c23)
    jac[:, 1, 1] = -s1 * (l2 * s2 + l3 * s23)
    jac[:, 1, 2] = -l3 * s1 * s23
    jac[:, 2, 0] = side * c1 + s1 * (l2 * c2 + l3 * c23)
    jac[:, 2, 1] = c1 * (l2 * s2 + l3 * s23)
    jac[:, 2, 2] = l3 * c1 * s23
    return np.einsum("nij,nj->ni", jac, qd)
