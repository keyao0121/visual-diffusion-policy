import torch
import torch.nn as nn
import torch.nn.functional as F


class MambaMemory(nn.Module):
    def __init__(
        self,
        input_dim,
        state_dim=128,
        dropout=0.0,
        residual=True,
    ):
        super().__init__()
        self.norm = nn.LayerNorm(input_dim)
        self.in_proj = nn.Linear(input_dim, state_dim)
        self.dt_proj = nn.Linear(state_dim, state_dim)
        self.gate_proj = nn.Linear(input_dim, state_dim)
        self.out_proj = nn.Linear(state_dim, input_dim)

        self.log_decay = nn.Parameter(torch.zeros(state_dim))
        self.skip = nn.Parameter(torch.ones(state_dim))
        self.dropout = nn.Dropout(dropout)
        self.residual = residual

    def forward(self, x):
        if x.ndim != 3:
            raise ValueError(f"expected input shape (B,T,D), got {tuple(x.shape)}")

        residual = x
        z = self.norm(x)
        u = self.in_proj(z)
        gate = torch.sigmoid(self.gate_proj(z))

        state = torch.zeros(
            x.shape[0],
            u.shape[-1],
            device=x.device,
            dtype=x.dtype,
        )

        decay = F.softplus(self.log_decay) + 1e-4
        outputs = []

        for t in range(x.shape[1]):
            dt = F.softplus(self.dt_proj(u[:, t]))
            alpha = torch.exp(-dt * decay)
            state = alpha * state + (1.0 - alpha) * u[:, t]
            outputs.append((state * self.skip + u[:, t]) * gate[:, t])

        y = torch.stack(outputs, dim=1)
        y = self.dropout(self.out_proj(y))

        if self.residual:
            return residual + y
        return y
