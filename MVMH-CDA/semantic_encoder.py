import torch.nn as nn
import torch.nn.functional as F


class SemanticEncoder(nn.Module):
    def __init__(self, in_dim, out_dim):
        super(SemanticEncoder, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.ReLU(),
            nn.Linear(out_dim, out_dim)
        )
        if in_dim != out_dim:
            self.residual_proj = nn.Linear(in_dim, out_dim)
        else:
            self.residual_proj = None
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, g, h):
        x = self.mlp(h)
        if self.residual_proj is not None:
            h_res = self.residual_proj(h)
        else:
            h_res = h

        out = x + h_res
        out = self.norm(out)
        out = F.relu(out)
        return out
