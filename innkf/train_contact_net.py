"""Train the contact network on sequences with contact labels, see README.md."""
import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader
from torch.utils.tensorboard import SummaryWriter

from innkf.contact_net import ContactNet, contacts_to_class
from innkf.dataset import WindowDataset
from innkf.kinematics import foot_positions, foot_velocities


def load_sequences(paths):
    datasets = []
    for path in paths:
        with np.load(path) as file:
            q, qd = file["joint_pos"], file["joint_vel"]
            feet_pos = np.array([foot_positions(a).ravel() for a in q])
            feet_vel = np.array([foot_velocities(a, b).ravel() for a, b in zip(q, qd)])
            datasets.append(WindowDataset({
                "proprioception": np.hstack([file["gyro"], file["accel"], feet_pos, feet_vel, q, qd]),
                "contact": file["contact"] > 0}))
    return ConcatDataset(datasets)


def run_epoch(model, loader, device, optimizer=None):
    model.train(optimizer is not None)
    total, count = 0.0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for batch in loader:
            target = contacts_to_class(batch["contact"][:, -1].to(device))
            loss = F.cross_entropy(model(batch["proprioception"].to(device)), target)
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += loss.item() * len(target)
            count += len(target)
    return total / count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", nargs="+", required=True, help="sequence .npz files")
    parser.add_argument("--val", nargs="+", required=True, help="sequence .npz files")
    parser.add_argument("--output", default="checkpoints/contact_net.pt")
    parser.add_argument("--log-dir", default="runs/contact_net")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-5)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = DataLoader(load_sequences(args.train), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(load_sequences(args.val), batch_size=args.batch_size)
    model = ContactNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    writer = SummaryWriter(args.log_dir)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_loader, device, optimizer)
        val_loss = run_epoch(model, val_loader, device)
        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("loss/val", val_loss, epoch)
        print(f"[contact] epoch {epoch}: train {train_loss:.5f}, val {val_loss:.5f}")
        if val_loss < best:
            best = val_loss
            torch.save({"model": model.state_dict(), "epoch": epoch}, args.output)


if __name__ == "__main__":
    main()
