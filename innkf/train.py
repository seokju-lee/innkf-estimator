"""Train the neural compensator of the InNKF on InEKF estimates with ground truth."""
import argparse
import os

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from innkf.dataset import load_training_files
from innkf.rotations import rpy_to_matrix_torch
from innkf.model import SEGGN, se23_inverse


def state_to_se23(state):
    """[roll, pitch, yaw, velocity, position] (batch, 9) -> (batch, 5, 5)."""
    X = torch.eye(5, device=state.device, dtype=state.dtype).repeat(len(state), 1, 1)
    X[:, :3, :3] = rpy_to_matrix_torch(state[:, :3])
    X[:, :3, 3] = state[:, 3:6]
    X[:, :3, 4] = state[:, 6:9]
    return X


def compensation_loss(estimate, target, geodesic_weight=0.1, translation_weight=1.5):
    """Rotation (Frobenius + geodesic) loss plus L1 velocity and position loss."""
    R, R_gt = estimate[:, :3, :3], target[:, :3, :3]
    frobenius = ((R - R_gt) ** 2).sum(dim=(1, 2))
    cosine = ((R * R_gt).sum(dim=(1, 2)) - 1) / 2
    geodesic = torch.arccos(cosine.clamp(-0.999, 0.999))
    rotation = (frobenius + geodesic_weight * geodesic).mean()
    translation = (estimate[:, :3, 3:] - target[:, :3, 3:]).abs().sum(dim=(1, 2)).mean()
    return rotation + translation_weight * translation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", nargs="+", required=True, help="files written by run.py --export")
    parser.add_argument("--init-checkpoint",
                        help="start from this checkpoint, e.g. one trained in simulation")
    parser.add_argument("--output-dir", default="checkpoints/innkf")
    parser.add_argument("--log-dir", default="runs/innkf")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--save-every", type=int, default=50)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = load_training_files(args.data)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    model = SEGGN().to(device)
    if args.init_checkpoint:
        model.load_state_dict(torch.load(args.init_checkpoint, map_location=device)["model"])
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    writer = SummaryWriter(args.log_dir)
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"{len(dataset)} training windows, device {device}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for batch in loader:
            network_input = batch["network_input"].to(device)
            inekf_state = state_to_se23(network_input[:, -1, 58:])
            gt_state = state_to_se23(batch["gt"][:, -1].to(device))
            corrected = se23_inverse(model(network_input.transpose(1, 2))) @ inekf_state
            loss = compensation_loss(corrected, gt_state)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        writer.add_scalar("loss/train", total / len(loader), epoch)
        print(f"[InNKF] epoch {epoch}: loss {total / len(loader):.5f}")
        if epoch % args.save_every == 0 or epoch == args.epochs:
            torch.save({"model": model.state_dict(), "epoch": epoch},
                       os.path.join(args.output_dir, f"innkf_epoch{epoch}.pt"))


if __name__ == "__main__":
    main()
