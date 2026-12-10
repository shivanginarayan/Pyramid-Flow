"""IDMT log-Mel adaptation of Liu et al.'s CNN–TCN classifier (Table 1)."""
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import weight_norm


class TemporalBlock(nn.Module):
    def __init__(self, inputs, outputs, dilation, dropout=0.5):
        super().__init__()
        self.padding = 2 * dilation
        self.conv1 = weight_norm(nn.Conv1d(inputs, outputs, 3, dilation=dilation))
        self.conv2 = weight_norm(nn.Conv1d(outputs, outputs, 3, dilation=dilation))
        self.dropout = nn.Dropout(dropout)
        self.residual = nn.Identity() if inputs == outputs else nn.Conv1d(inputs, outputs, 1)

    def forward(self, x):
        y = self.dropout(F.relu(self.conv1(F.pad(x, (self.padding, 0)))))
        y = self.dropout(F.relu(self.conv2(F.pad(y, (self.padding, 0)))))
        return F.relu(y + self.residual(x))


class StateCNN(nn.Module):
    """[B,1,128,259] normalized log-Mel -> three condition logits."""
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(128, 32, 3, padding=1), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool1d(2),
        )
        self.tcn = nn.Sequential(TemporalBlock(128, 128, 1), TemporalBlock(128, 64, 2))
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(64, 3)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1:3] != (1, 128):
            raise ValueError(f'Expected [batch,1,128,time], got {tuple(x.shape)}')
        return self.head(self.pool(self.tcn(self.cnn(x.squeeze(1)))).squeeze(-1))
