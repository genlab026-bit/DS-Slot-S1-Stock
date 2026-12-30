"""Bayesian-tuned LSTM (PyTorch), manuscript Section 3.3.2.

window of (scaled, last-relative) log-prices [+ optional exogenous channel]
-> nn.LSTM(num_layers in {1,2,3}, hidden H, inter-layer dropout p if layers>1)
-> final hidden state of the top layer -> Dropout(p) -> Linear(H -> 1)
Output: scaled direct h-step log-return; price forecast p_t * exp(r_hat).
"""
from __future__ import annotations

from .nn_training import torch


def build(hidden_units: int, num_layers: int, dropout: float, in_channels: int = 1):
    t = torch()
    nn = t.nn

    class LSTMForecaster(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(input_size=in_channels, hidden_size=hidden_units,
                                num_layers=num_layers, batch_first=True,
                                dropout=dropout if num_layers > 1 else 0.0)
            self.dropout = nn.Dropout(dropout)
            self.head = nn.Linear(hidden_units, 1)

        def forward(self, x):            # x: (B, W, C)
            out, _ = self.lstm(x)
            return self.head(self.dropout(out[:, -1, :])).squeeze(-1)

    return LSTMForecaster()


def architecture_string(cfg: dict, in_channels: int = 1) -> str:
    return (f"LSTM(in={in_channels}, hidden={cfg['hidden_units']}, layers={cfg['num_layers']}, "
            f"dropout={cfg['dropout']}) -> Dropout({cfg['dropout']}) -> Linear({cfg['hidden_units']}->1); "
            f"window={cfg['window']}, lr={cfg['learning_rate']}")
