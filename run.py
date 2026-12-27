"""Run the InNKF on a recorded sequence, see README.md for the file format."""
import argparse
import os

import numpy as np
from scipy.spatial.transform import Rotation

from innkf.estimator import InNKF
from innkf.rotations import rpy_to_matrix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", help=".npz file with the sensor signals")
    parser.add_argument("--contact-checkpoint", default="checkpoints/contact_net.pt")
    parser.add_argument("--checkpoint", help="neural compensator; leave out to run only the InEKF")
    parser.add_argument("--output", default="estimate.npz", help="estimated states")
    parser.add_argument("--export", metavar="FILE",
                        help="write a training file instead; the sequence needs `gt`")
    args = parser.parse_args()

    with np.load(args.sequence) as file:
        seq = {name: file[name].astype(float) for name in file.files}
    if args.export and "gt" not in seq:
        raise SystemExit("--export needs the ground-truth state `gt` in the sequence")

    # Start from the ground truth if it is available.
    pose = {}
    if "gt" in seq:
        pose = {"position": seq["gt"][0, 6:9],
                "quaternion": Rotation.from_matrix(rpy_to_matrix(seq["gt"][0, :3])).as_quat()}
    estimator = InNKF(args.contact_checkpoint, None if args.export else args.checkpoint, **pose)

    states, samples = [], []
    signals = [seq[name] for name in ("gyro", "accel", "joint_pos", "joint_vel", "joint_tau")]
    for step in zip(*signals):
        states.append(estimator.update(*step))
        if args.export:
            samples.append(estimator.training_sample())

    output, data = args.output, {"state": np.array(states)}
    if args.export:
        first = 49  # from here on, the contact network has a full window
        output = args.export
        data = {name: np.array([s[name] for s in samples[first:]]) for name in samples[0]}
        data["gt"] = seq["gt"][first:len(samples)]
    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    np.savez_compressed(output, **data)
    print(f"{len(states)} steps, written to {output}")


if __name__ == "__main__":
    main()
