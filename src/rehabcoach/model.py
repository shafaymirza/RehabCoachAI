"""Temporal convolutional network: three seconds of skeleton in, exercise name out."""
import torch
from torch import nn

CLASSES = ["rest", "squats", "lunges", "pushups", "situps", "bicep_curls", "tricep_extensions", "dumbbell_rows",
           "dumbbell_shoulder_press", "lateral_shoulder_raises", "jumping_jacks"]
FPS, WIN = 15, 45


class Block(nn.Module):
    def __init__(self, c, d, p):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(c, c, 5, padding=2 * d, dilation=d), nn.BatchNorm1d(c), nn.GELU(), nn.Dropout(p),
                                 nn.Conv1d(c, c, 1), nn.BatchNorm1d(c))

    def forward(self, x):
        return nn.functional.gelu(x + self.net(x))


class ExerciseTCN(nn.Module):
    def __init__(self, n=len(CLASSES), c=96, p=0.25):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(102, c, 3, padding=1), nn.BatchNorm1d(c), nn.GELU())
        self.blocks = nn.Sequential(*[Block(c, d, p) for d in (1, 2, 4, 8)])
        self.head = nn.Sequential(nn.Dropout(p), nn.Linear(2 * c, n))

    def forward(self, x):                                   # x: (B, T, 51)
        v = torch.zeros_like(x)
        v[:, 1:] = x[:, 1:] - x[:, :-1]
        h = self.blocks(self.stem(torch.cat([x, v], -1).transpose(1, 2)))
        return self.head(torch.cat([h.mean(-1), h.amax(-1)], -1))
