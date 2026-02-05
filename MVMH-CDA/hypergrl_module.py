import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.decomposition import PCA

class SymmetricHypergraphConv(nn.Module):
    def __init__(self, in_channels, out_channels, bias=True):
        super().__init__()
        self.linear = nn.Linear(in_channels, out_channels, bias=bias)
        self.register_buffer('H_norm_cache', None)
        self.cache_key = None
        self.norm = nn.LayerNorm(out_channels)

    @torch.no_grad()
    def _compute_H_norm(self, H: torch.Tensor):
        dv = H.sum(dim=1)
        de = H.sum(dim=0)
        dv_inv_sqrt = torch.zeros_like(dv)
        mask_v = dv > 0
        dv_inv_sqrt[mask_v] = 1.0 / torch.sqrt(dv[mask_v])

        de_inv = torch.zeros_like(de)
        mask_e = de > 0
        de_inv[mask_e] = 1.0 / de[mask_e]

        H_scaled = H * de_inv.unsqueeze(0)
        T = H_scaled @ H.t()
        H_norm = (dv_inv_sqrt.unsqueeze(1) * T) * dv_inv_sqrt.unsqueeze(0)

        H_norm = torch.nan_to_num(H_norm, nan=0.0, posinf=0.0, neginf=0.0)
        return H_norm

    def forward(self, x, H):
        with torch.no_grad():
            checksum = float(H.sum().item())
        key = (H.shape[0], H.shape[1], H.device, checksum)
        if (self.H_norm_cache is None) or (self.cache_key != key):
            self.H_norm_cache = self._compute_H_norm(H)
            self.cache_key = key

        x = self.linear(x)
        x = self.H_norm_cache @ x
        x = self.norm(x)
        return F.relu(x)

class HypergraphEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dims):
        super(HypergraphEncoder, self).__init__()
        self.layers = nn.ModuleList()
        dims = [input_dim] + list(hidden_dims)
        for i in range(len(dims) - 1):
            self.layers.append(SymmetricHypergraphConv(dims[i], dims[i+1]))

    def forward(self, x, H):
        for layer in self.layers:
            x = layer(x, H)
        return x


class HyperGRLEncoder(nn.Module):
    def __init__(self, circ_feat_dim, dis_feat_dim, embed_dim=128):
        super(HyperGRLEncoder, self).__init__()
        self.circ_encoder = HypergraphEncoder(circ_feat_dim, [256, 128, embed_dim])
        self.dis_encoder  = HypergraphEncoder(dis_feat_dim,  [256, 128, embed_dim])

    def forward(self, circ_feat, dis_feat, H_circ, H_dis):
        Z_circ = self.circ_encoder(circ_feat, H_circ)
        Z_dis  = self.dis_encoder(dis_feat, H_dis)
        return Z_circ, Z_dis

def integrate_circ_features(cfs1, clev, cfs2):
    combined = (cfs1 + clev + cfs2) / 3.0
    return combined

def integrate_dis_features(dmesh, dgipk, ddo):
    combined = (dmesh + dgipk + ddo) / 3.0
    return combined

def pca_reduce(features, dim=256, var_show=True):
    pca = PCA(n_components=dim)
    reduced = pca.fit_transform(features)
    if var_show and hasattr(pca, "explained_variance_ratio_"):
        evr = pca.explained_variance_ratio_
        cum = np.cumsum(evr)
        eff_k = int((evr > 1e-8).sum())
        print(
            f"[PCA] n_components={dim} | "
            f"cum@16={cum[min(15, len(cum)-1)]:.6f} "
            f"cum@32={cum[min(31, len(cum)-1)]:.6f} "
            f"cum@64={cum[min(63, len(cum)-1)]:.6f} "
            f"cum@96={cum[min(95, len(cum)-1)]:.6f} "
            f"cum@128={cum[min(127, len(cum)-1)]:.6f} "
            f"cum@256={cum[min(255, len(cum)-1)]:.6f} "
            f"cum@{dim}={cum[-1]:.6f} | "
            f"effective_k≈{eff_k}"
        )
    print(f"[PCA] reduced dim = {reduced.shape[1]}")
    return torch.tensor(reduced, dtype=torch.float32)


def build_incidence_matrix(assoc_matrix, mode='circ'):
    if not isinstance(assoc_matrix, torch.Tensor):
        assoc_matrix = torch.tensor(assoc_matrix, dtype=torch.float32)
    if mode == 'circ':
        H = assoc_matrix.clone()
    else:
        H = assoc_matrix.T.clone()
    return H.float()


def prepare_hypergraph_features(circSimi, disSimi, A, device,
                                pca_dim: int = 96,
                                var_show: bool = True):
    circ_feat_pca = pca_reduce(circSimi, dim=pca_dim, var_show=var_show)
    dis_feat_pca  = pca_reduce(disSimi, dim=pca_dim, var_show=var_show)

    H_circ = build_incidence_matrix(A, mode='circ')
    H_dis  = build_incidence_matrix(A, mode='dis')

    circ_feat_pca = circ_feat_pca.to(torch.float32).to(device)
    dis_feat_pca  = dis_feat_pca.to(torch.float32).to(device)
    H_circ = H_circ.to(torch.float32).to(device)
    H_dis  = H_dis.to(torch.float32).to(device)
    return circ_feat_pca, dis_feat_pca, H_circ, H_dis
