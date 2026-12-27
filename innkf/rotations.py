"""Rotation helpers. Euler angles are roll, pitch, yaw with R = Rz(yaw) Ry(pitch) Rx(roll)."""
import numpy as np
import torch


def rpy_to_matrix(rpy):
    """(..., 3) numpy array -> (..., 3, 3)."""
    rpy = np.asarray(rpy, dtype=float)
    cr, sr = np.cos(rpy[..., 0]), np.sin(rpy[..., 0])
    cp, sp = np.cos(rpy[..., 1]), np.sin(rpy[..., 1])
    cy, sy = np.cos(rpy[..., 2]), np.sin(rpy[..., 2])
    return np.stack([
        np.stack([cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], axis=-1),
        np.stack([sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], axis=-1),
        np.stack([-sp, cp * sr, cp * cr], axis=-1),
    ], axis=-2)


def rpy_to_matrix_torch(rpy):
    """(..., 3) tensor -> (..., 3, 3)."""
    cr, cp, cy = torch.cos(rpy).unbind(-1)
    sr, sp, sy = torch.sin(rpy).unbind(-1)
    return torch.stack([
        torch.stack([cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], dim=-1),
        torch.stack([sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], dim=-1),
        torch.stack([-sp, cp * sr, cp * cr], dim=-1),
    ], dim=-2)


def matrix_to_rpy(R):
    """(..., 3, 3) numpy array -> (..., 3)."""
    R = np.asarray(R, dtype=float)
    return np.stack([
        np.arctan2(R[..., 2, 1], R[..., 2, 2]),
        np.arctan2(-R[..., 2, 0], np.hypot(R[..., 2, 1], R[..., 2, 2])),
        np.arctan2(R[..., 1, 0], R[..., 0, 0]),
    ], axis=-1)


class AngleUnwrapper:
    """Keeps a stream of Euler angles continuous across the +/- pi boundary."""

    def __init__(self):
        self.previous = np.zeros(3)

    def __call__(self, rpy):
        rpy = np.asarray(rpy, dtype=float)
        self.previous = rpy + 2 * np.pi * np.round((self.previous - rpy) / (2 * np.pi))
        return self.previous.copy()
