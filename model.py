import torch
import torch.nn as nn


class MNISTClassifier(nn.Module):
    def __init__(self, config: dict) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(config["model"]["input"], config["model"]["hidden1"]),
            nn.ReLU(),
            nn.Linear(config["model"]["hidden1"], config["model"]["hidden2"]),
            nn.ReLU(),
            nn.Linear(config["model"]["hidden2"], config["model"]["output"]),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x.view(x.size(0), -1))
