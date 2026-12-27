"""Sliding windows over training files.

A training file is an .npz with one row per time step (500 Hz), written by `run.py --export`:

    network_input  (N, 67)  gyroscope, accelerometer, foot positions and velocities (base frame),
                            joint positions and velocities, contacts, InEKF state
    gt             (N, 9)   ground-truth state

A state is [roll, pitch, yaw, velocity, position] in the world frame.
"""
import numpy as np
import torch
from torch.utils.data import ConcatDataset, Dataset

FIELDS = ("network_input", "gt")


class WindowDataset(Dataset):
    """Windows of consecutive steps. The last row of a window is the current time step."""

    def __init__(self, arrays, window=50):
        self.tensors = {name: torch.from_numpy(np.asarray(values, dtype=np.float32))
                        for name, values in arrays.items()}
        self.window = window

    def __len__(self):
        return max(0, len(next(iter(self.tensors.values()))) - self.window + 1)

    def __getitem__(self, index):
        return {name: values[index:index + self.window] for name, values in self.tensors.items()}


def load_training_files(paths):
    datasets = []
    for path in paths:
        with np.load(path) as file:
            datasets.append(WindowDataset({name: file[name] for name in FIELDS}))
    return ConcatDataset(datasets)
