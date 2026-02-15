import numpy as np
import torch
import torch.nn as nn


# 1. архітектура
class Net(nn.Module):
    def __init__(self, in_feature):
        super(Net, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(in_feature, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.model(x)