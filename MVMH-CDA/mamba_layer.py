import torch
import torch.nn as nn
from mamba_ssm.modules.mamba_simple import Mamba
import torch.nn.init as init
import math


class MambaBlock(nn.Module):
    def __init__(self, dim, max_nodes=3072, depth=2):
        print(f"[MambaBlock] depth = {depth}")

        super(MambaBlock, self).__init__()

        self.max_nodes = max_nodes
        self.dim = dim

        self.pos_emb = nn.Parameter(torch.empty(max_nodes, dim))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)

        self.gate = nn.Sequential(
            nn.Linear(2 * dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
            nn.Sigmoid()
        )

        self.layers = nn.Sequential(*[Mamba(d_model=dim) for _ in range(depth)])



    def forward(self, x):
        B, T, D = x.size()
        pos_emb = self.pos_emb[:T, :].unsqueeze(0).expand(B, -1, -1)
        gate_input = torch.cat([x, pos_emb], dim=-1)
        gate_weight = self.gate(gate_input)
        x = gate_weight * x + (1 - gate_weight) * pos_emb
        return self.layers(x)
