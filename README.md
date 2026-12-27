<h1 align="center">InNKF</h1>
<h3 align="center">Legged Robot State Estimation Using Invariant Neural-Augmented Kalman Filter<br>with a Neural Compensator</h3>

<p align="center">
  Seokju Lee, Hyun-Bin Kim, Kyung-Soo Kim<br>
  Mechatronics, Systems and Control Lab, KAIST<br>
  <i>IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), 2025</i>
</p>

<p align="center">
  <a href="https://seokju-lee.github.io/innkf_webpage"><img src="https://img.shields.io/badge/Project-Page-1f5a92" alt="Project"></a>
  <a href="https://ieeexplore.ieee.org/document/11247668"><img src="https://img.shields.io/badge/IEEE-Xplore-00629B" alt="IEEE"></a>
  <a href="https://arxiv.org/abs/2503.00344"><img src="https://img.shields.io/badge/arXiv-2503.00344-B31B1B" alt="arXiv"></a>
  <a href="https://youtu.be/k1ZVb6Xj8D8"><img src="https://img.shields.io/badge/Video-YouTube-c4302b" alt="Video"></a>
</p>

<p align="center">
  <img src="docs/architecture.jpg" width="95%" alt="Architecture of the InNKF">
</p>

InNKF estimates the orientation, velocity and position of a legged robot from proprioception only
(IMU and joint encoders). A contact-aided invariant extended Kalman filter (InEKF) provides the
state, and a neural compensator corrects it after the update step.

## Method

The neural compensator is an SE₂(3) group generation network (SEGGN):

1. A temporal convolutional network reads the last 50 time steps and outputs nine coefficients.
2. The coefficients weight the generators of the Lie algebra se₂(3).
3. The matrix exponential maps the sum to an error in SE₂(3).

<p align="center">
  <img src="docs/seggn.jpg" width="75%" alt="SE2(3) group generation network">
</p>

The network learns the right-invariant error of the updated InEKF state, and its inverse corrects
the state, which therefore stays on the group:

```math
\mathbf{E}^{r} = \bar{\mathbf{X}}^{+}\,\mathbf{X}_{GT}^{-1} \in \mathrm{SE}_2(3), \qquad
\bar{\mathbf{X}}^{++} = (\hat{\mathbf{E}}^{r})^{-1}\,\bar{\mathbf{X}}^{+}
```

<p align="center">
  <img src="docs/training.jpg" width="55%" alt="Training of the neural compensator">
</p>

## Results

Position estimates in Isaac Gym on stairs, a slope, uneven terrain and discrete obstacles:

<p align="center">
  <img src="docs/terrains.jpg" width="80%" alt="Terrains in Isaac Gym">
</p>
<p align="center">
  <img src="docs/isaacgym_result.jpg" width="95%" alt="Position estimates in Isaac Gym">
</p>

Translation error over the distance traveled in RaiSim:

<p align="center">
  <img src="docs/raisim_result.jpg" width="65%" alt="Translation error in RaiSim">
</p>

The method was also tested on a Unitree Go1:

<p align="center">
  <img src="docs/real_robot.jpg" width="50%" alt="Unitree Go1 in the real-world experiment">
</p>

See the [paper](https://arxiv.org/abs/2503.00344) for the numerical comparison.

## Installation

Requires Python 3.8 or newer, CMake, a C++17 compiler, Eigen, pybind11 and Pinocchio.

```bash
conda install -c conda-forge cmake eigen pybind11 pinocchio
pip install -r requirements.txt

cd legged_state_estimator
cmake -S . -B build -DPYTHON_EXECUTABLE=$(which python)
cmake --build build -j
cd ..
```

If Pinocchio is installed elsewhere, add its prefix, e.g. `-DCMAKE_PREFIX_PATH=/opt/openrobots`.
Run all commands below from the repository root.

## Usage

Recordings and trained weights are not included.

```python
from innkf.estimator import InNKF

estimator = InNKF("checkpoints/contact_net.pt", "checkpoints/innkf/innkf_epoch200.pt",
                  position=[0, 0, 0.3], quaternion=[0, 0, 0, 1])  # initial base pose

# once per time step, 500 Hz
state = estimator.update(gyro, accel, joint_pos, joint_vel, joint_tau)
roll_pitch_yaw, velocity, position = state[:3], state[3:6], state[6:9]  # world frame
```

`run.py` does the same for a recorded sequence and saves the states:

```bash
python run.py sequence.npz --checkpoint checkpoints/innkf/innkf_epoch200.pt --output estimate.npz
```

A sequence is an `.npz` file with one row per time step at 500 Hz. Legs are ordered FL, FR, RL, RR
and joints hip, thigh, calf.

| Array | Shape | Content |
|---|---|---|
| `gyro`, `accel` | (N, 3) | IMU angular velocity [rad/s] and acceleration [m/s²] |
| `joint_pos`, `joint_vel`, `joint_tau` | (N, 12) | Joint position [rad], velocity [rad/s] and torque [Nm] |
| `gt` | (N, 9) | Ground-truth roll, pitch, yaw, velocity and position in the world frame. Needed for training and must be time-aligned with the sensors. If present, it also sets the initial pose. |
| `contact` | (N, 4) | Foot contact, positive if in contact. Needed only to train the contact network. |

Check the time alignment before training: a constant delay of a motion-capture system is learned as part
of the correction and does not carry over to other recordings. The delay can be found by
cross-correlating the angular velocity of the ground-truth orientation with the gyroscope.

## Training

```bash
# 1. Contact network
python -m innkf.train_contact_net --train train.npz --val val.npz

# 2. Run the InEKF on the training sequence and export the network inputs
python run.py train.npz --export train_inputs.npz

# 3. Neural compensator
python -m innkf.train --data train_inputs.npz
```

`--train`, `--val` and `--data` accept several files. Use `--init-checkpoint` to fine-tune existing
weights, e.g. to adapt a compensator trained in simulation to a small set of real data. Evaluate on
sequences that are not part of the training data.

## Repository structure

```
run.py                   run the estimator on a sequence, export training data
innkf/
  estimator.py           InNKF: InEKF, contact network and neural compensator
  model.py               neural compensator
  train.py               training of the compensator
  contact_net.py         contact network
  train_contact_net.py   training of the contact network
  dataset.py             sliding-window training data
  kinematics.py          leg kinematics of the Unitree Go1
  rotations.py           rotation helpers
legged_state_estimator/  contact-aided InEKF in C++ with Python bindings
resources/go1/           robot description
```

To use another robot, replace the URDF, `innkf/kinematics.py` and the InEKF settings in
`innkf/estimator.py`.

## Citation

```bibtex
@inproceedings{lee2025innkf,
  author    = {Lee, Seokju and Kim, Hyun-Bin and Kim, Kyung-Soo},
  title     = {Legged Robot State Estimation Using Invariant Neural-Augmented Kalman Filter with a Neural Compensator},
  booktitle = {2025 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  year      = {2025},
  pages     = {15445--15452},
  doi       = {10.1109/IROS60139.2025.11247668}
}
```

## Acknowledgements

The filter builds on the contact-aided InEKF of Hartley et al.
([IJRR 2020](https://doi.org/10.1177/0278364919894385)), and the contact network follows Lin et al.
([CoRL 2021](https://proceedings.mlr.press/v164/lin22b.html)). We thank the authors for making their
code available.

## License

BSD 3-Clause, see [LICENSE](LICENSE). The InEKF is based on
[legged_state_estimator](https://github.com/mayataka/legged_state_estimator) and
[invariant-ekf](https://github.com/RossHartley/invariant-ekf). [THIRD_PARTY.md](THIRD_PARTY.md) lists
all third-party components and their licenses.
The figures in `docs/` are from the paper and
not covered by this license.
