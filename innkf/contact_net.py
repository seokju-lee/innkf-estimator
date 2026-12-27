"""Contact classifier: 50 steps of proprioception -> one of the 16 contact combinations.

The architecture follows Lin et al., "Legged Robot State Estimation using Invariant Kalman
Filtering and Learned Contact Events", CoRL 2021 (UMich-CURLY/deep-contact-estimator).
"""
import torch
import torch.nn as nn


def _conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1), nn.ReLU(),
        nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1), nn.ReLU(),
        nn.Dropout(0.5), nn.MaxPool1d(kernel_size=2, stride=2),
    )


class ContactNet(nn.Module):
    def __init__(self, input_dim=54, window=50, num_classes=16):
        super().__init__()
        self.block1 = _conv_block(input_dim, 64)
        self.block2 = _conv_block(64, 128)
        self.fc = nn.Sequential(
            nn.Linear(128 * (window // 4), 2048), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(2048, 512), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        """x: (batch, window, input_dim) -> logits (batch, num_classes)."""
        x = self.block2(self.block1(x.transpose(1, 2)))
        return self.fc(x.flatten(1))


def contacts_to_class(contacts):
    """(..., 4) binary contacts (FL, FR, RL, RR) -> class index, FL being the highest bit."""
    weights = torch.tensor([8, 4, 2, 1], device=contacts.device)
    return (contacts.long() * weights).sum(dim=-1)


def class_to_contacts(index):
    """Inverse of `contacts_to_class`."""
    weights = torch.tensor([8, 4, 2, 1], device=index.device)
    return index.unsqueeze(-1).bitwise_and(weights).ne(0)
