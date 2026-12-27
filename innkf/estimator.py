"""Invariant Neural-Augmented Kalman Filter."""
import os
import sys
from collections import deque

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from innkf.contact_net import ContactNet, class_to_contacts
from innkf.kinematics import foot_positions, foot_velocities
from innkf.model import SEGGN, se23_inverse
from innkf.rotations import AngleUnwrapper, matrix_to_rpy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URDF_PATH = os.path.join(ROOT, "resources", "go1", "go1.urdf")
TIME_STEP = 0.002
WINDOW = 50


def _make_inekf(position, quaternion):
    build_dir = os.path.join(ROOT, "legged_state_estimator", "build")
    if build_dir not in sys.path:
        sys.path.append(build_dir)
    try:
        import LeggedStateEstimator as lse
    except ImportError as error:
        raise ImportError("Build the C++ InEKF first (see README.md, Installation). "
                          f"Original error: {error}") from error

    settings = lse.LeggedStateEstimatorSettings.UnitreeA1(URDF_PATH, TIME_STEP)
    settings.contact_estimator_settings.beta0 = [-20.0] * 4
    settings.contact_estimator_settings.beta1 = [0.7] * 4
    settings.contact_estimator_settings.contact_force_covariance_alpha = 1e-4
    settings.inekf_noise_params.contact_cov = 0.01 * np.eye(3)
    settings.contact_position_noise = 0.001
    settings.contact_rotation_noise = 0.001
    settings.lpf_gyro_accel_cutoff_frequency = 200
    settings.lpf_lin_accel_cutoff_frequency = 200
    settings.lpf_dqJ_cutoff_frequency = 5
    settings.lpf_ddqJ_cutoff_frequency = 5
    settings.lpf_tauJ_cutoff_frequency = 5

    inekf = lse.LeggedStateEstimator(settings)
    inekf.init(np.asarray(position, dtype=float), np.asarray(quaternion, dtype=float),
               np.zeros(3), np.zeros(3), np.zeros(3))
    return inekf


def _load(model, path):
    model.load_state_dict(torch.load(path, map_location="cpu")["model"])
    return model.eval().requires_grad_(False)


def _window(buffer):
    return torch.from_numpy(np.stack(buffer).astype(np.float32)).unsqueeze(0)


class InNKF:
    """Call `update` once per time step (500 Hz) with the raw IMU and joint measurements.

    contact_checkpoint: weights of the contact network
    checkpoint: weights of the neural compensator; without it, `update` returns the InEKF state
    position, quaternion: initial base pose, quaternion as (x, y, z, w)
    """

    def __init__(self, contact_checkpoint, checkpoint=None,
                 position=(0.0, 0.0, 0.0), quaternion=(0.0, 0.0, 0.0, 1.0)):
        self.inekf = _make_inekf(position, quaternion)
        self.contact_net = _load(ContactNet(), contact_checkpoint)
        self.compensator = _load(SEGGN(), checkpoint) if checkpoint else None
        self.proprioception = deque(maxlen=WINDOW)
        self.network_input = deque(maxlen=WINDOW)
        self.contacts = np.ones(4)  # until the contact network has a full window
        self.unwrap_inekf, self.unwrap_output = AngleUnwrapper(), AngleUnwrapper()

    @torch.no_grad()
    def update(self, gyro, accel, joint_pos, joint_vel, joint_tau):
        """Returns the base state [roll, pitch, yaw, velocity, position] in the world frame.

        The first 49 steps, which fill the input window, return the InEKF state.
        """
        # Invariant EKF
        self.inekf.update(gyro, accel, joint_pos, joint_vel, joint_tau)
        rotation = Rotation.from_quat(self.inekf.base_quaternion_estimate).as_matrix()
        velocity = np.array(self.inekf.base_linear_velocity_estimate_world)
        position = np.array(self.inekf.base_position_estimate)
        state = np.concatenate([self.unwrap_inekf(matrix_to_rpy(rotation)), velocity, position])

        # Foot contacts
        proprioception = np.concatenate([
            gyro, accel, foot_positions(joint_pos).ravel(),
            foot_velocities(joint_pos, joint_vel).ravel(), joint_pos, joint_vel])
        self.proprioception.append(proprioception)
        if len(self.proprioception) == WINDOW:
            logits = self.contact_net(_window(self.proprioception))
            self.contacts = class_to_contacts(logits.argmax(dim=1))[0].numpy().astype(float)

        # Neural compensation: X = E^-1 X_InEKF
        self.network_input.append(np.concatenate([proprioception, self.contacts, state]))
        if self.compensator is None or len(self.network_input) < WINDOW:
            return state
        X = np.eye(5)
        X[:3, :3], X[:3, 3], X[:3, 4] = rotation, velocity, position
        error = self.compensator(_window(self.network_input).transpose(1, 2)).double()
        X = se23_inverse(error)[0].numpy() @ X
        return np.concatenate([self.unwrap_output(matrix_to_rpy(X[:3, :3])), X[:3, 3], X[:3, 4]])

    def training_sample(self):
        """Inputs of the compensator at the current step, see `innkf/dataset.py`."""
        return {"network_input": self.network_input[-1]}
