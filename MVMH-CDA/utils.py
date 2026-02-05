import numpy as np
import torch
import dgl
import matplotlib.pyplot as plt
import warnings
import torch
import torch.nn as nn
import math
import torch.nn.functional as F
from collections import OrderedDict

warnings.filterwarnings("ignore", message="DGLGraph\.__len__")

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def build_heterograph(circrna_disease_matrix, circSimi, disSimi, K=20):
    A = np.asarray(circrna_disease_matrix)
    C = np.asarray(circSimi)
    D = np.asarray(disSimi)

    assert A.ndim == 2 and C.ndim == 2 and D.ndim == 2, "输入必须是二维矩阵"
    Nc, Nd = A.shape
    assert C.shape == (Nc, Nc), f"circSimi 形状应为 ({Nc},{Nc})，得到 {C.shape}"
    assert D.shape == (Nd, Nd), f"disSimi 形状应为 ({Nd},{Nd})，得到 {D.shape}"

    def _topk_edges(sim_mat: np.ndarray, k: int, make_sym: bool = True):
        sim = sim_mat.copy().astype(np.float64, copy=False)
        np.fill_diagonal(sim, -np.inf)
        n = sim.shape[0]
        k = int(max(1, min(k, n - 1)))
        idx_part = np.argpartition(sim, kth=n - k, axis=1)[:, -k:]
        rows = np.repeat(np.arange(n), k)
        cols = idx_part.reshape(-1)
        if make_sym:
            rows = np.concatenate([rows, cols])
            cols = np.concatenate([cols, rows[:len(cols)]])
        edges = np.unique(np.stack([rows, cols], axis=1), axis=0)
        return torch.from_numpy(edges[:, 0].astype(np.int64)), torch.from_numpy(edges[:, 1].astype(np.int64))

    cc_src, cc_dst = _topk_edges(C, K, make_sym=True)
    dd_src, dd_dst = _topk_edges(D, K, make_sym=True)

    cd_r, cd_c = np.nonzero(A)
    cd_src = torch.from_numpy(cd_r.astype(np.int64))
    cd_dst = torch.from_numpy(cd_c.astype(np.int64))
    dc_src = cd_dst.clone()
    dc_dst = cd_src.clone()

    num_nodes_dict = OrderedDict([('circRNA', Nc), ('disease', Nd)])
    data_dict = {
        ('circRNA', 'circRNA_circRNA', 'circRNA'): (cc_src, cc_dst),
        ('disease', 'disease_disease', 'disease'): (dd_src, dd_dst),
        ('circRNA', 'circRNA_disease', 'disease'): (cd_src, cd_dst),
        ('disease', 'disease_circRNA', 'circRNA'): (dc_src, dc_dst),
    }
    g_hetero = dgl.heterograph(data_dict, num_nodes_dict=num_nodes_dict)

    g_homo = dgl.to_homogeneous(g_hetero)
    return g_homo




class StableGatedFusion(nn.Module):
    def __init__(self, dim, hidden=128, tau=3, residual_scale=0.1, init_bias=None):
        super().__init__()
        self.tau = tau
        self.residual_scale = residual_scale
        self.gate_fc1 = nn.Linear(2*dim, hidden)
        self.gate_fc2 = nn.Linear(hidden, 2)
        self.hidden = hidden

        nn.init.kaiming_uniform_(self.gate_fc1.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.gate_fc2.weight, a=math.sqrt(5))
        if init_bias is None:
            b0 = 0.0
        else:
            b0 = float(init_bias)
        with torch.no_grad():
            self.gate_fc2.bias.data = torch.tensor([b0, -b0], dtype=self.gate_fc2.bias.data.dtype,
                                                   device=self.gate_fc2.bias.data.device)
        print(f"[StableGatedFusion] hidden = {self.hidden}, dim = {dim}, tau = {self.tau}")

    def forward(self, z_mamba, z_hyper, return_alpha=True):
        z1 = F.layer_norm(z_mamba, z_mamba.shape[-1:])
        z2 = F.layer_norm(z_hyper, z_hyper.shape[-1:])

        z_cat = torch.cat([z1, z2], dim=-1)
        h = F.relu(self.gate_fc1(z_cat))
        logits = self.gate_fc2(h)
        alpha = F.softmax(logits / self.tau, dim=-1)
        a1 = alpha[..., 0:1]
        a2 = alpha[..., 1:2]

        fused = a1 * z1 + a2 * z2
        out = fused + self.residual_scale * (z1 + z2)

        return (out, alpha) if return_alpha else out

class ManualGatedFusion(nn.Module):
    def __init__(self, dim: int, m_ratio: float = 0.5, normalize: bool = True):
        super().__init__()
        self.dim = dim
        self.normalize = normalize

        m = float(m_ratio)
        m = max(0.0, min(1.0, m))
        h = 1.0 - m

        self.register_buffer("alpha", torch.tensor([m, h], dtype=torch.float32))

    @property
    def m_ratio(self) -> float:
        return float(self.alpha[0].item())

    @property
    def h_ratio(self) -> float:
        return float(self.alpha[1].item())

    @torch.no_grad()
    def set_m_ratio(self, m_ratio: float):
        m = float(m_ratio)
        m = max(0.0, min(1.0, m))
        h = 1.0 - m
        self.alpha[0] = m
        self.alpha[1] = h

    def forward(self, m_feat: torch.Tensor, h_feat: torch.Tensor, return_alpha: bool = False):
        assert m_feat.shape == h_feat.shape, "ManualGatedFusion: m_feat 与 h_feat 形状不一致"
        assert m_feat.size(-1) == self.dim, "ManualGatedFusion: 特征维度 dim 不匹配"

        alpha = self.alpha
        if self.normalize:
            s = alpha.sum().clamp(min=1e-6)
            w = alpha / s
        else:
            w = alpha

        fused = w[0] * m_feat + w[1] * h_feat

        if return_alpha:
            N = m_feat.size(0)
            gate_weights = w.view(1, 2).expand(N, 2)
            return fused, gate_weights
        else:
            return fused




def train_features_choose(rel_adj_mat, features_embedding, negative_sample_times):
    device_local = features_embedding.device
    rel_adj = rel_adj_mat.to(device_local)
    R, D = rel_adj.shape
    E = features_embedding.shape[1]
    Zc = features_embedding[:R, :]
    Zd = features_embedding[R:, :]

    pos_idx = torch.nonzero(rel_adj == 1, as_tuple=False)
    if pos_idx.numel() == 0:
        return torch.empty(0, E, device=device_local), torch.empty(0, 1, device=device_local)
    zc_pos = Zc.index_select(0, pos_idx[:, 0])
    zd_pos = Zd.index_select(0, pos_idx[:, 1])
    pos_feat = zc_pos * zd_pos
    pos_lbl = torch.ones((pos_feat.size(0), 1), device=device_local)

    k = int(max(1, negative_sample_times))
    r_rep = pos_idx[:, 0].repeat_interleave(k)
    d_rand = torch.randint(low=0, high=D, size=(pos_idx.size(0)*k,), device=device_local)
    d_pos_rep = pos_idx[:, 1].repeat_interleave(k)
    same = (d_rand == d_pos_rep)
    if same.any():
        d_rand[same] = (d_rand[same] + 1) % D
    mask = rel_adj[r_rep, d_rand] == 1
    tries = 0
    while mask.any() and tries < 5:
        num = int(mask.sum().item())
        d_rand[mask] = torch.randint(0, D, (num,), device=device_local)
        mask = rel_adj[r_rep, d_rand] == 1
        tries += 1

    zc_neg = Zc.index_select(0, r_rep)
    zd_neg = Zd.index_select(0, d_rand)
    neg_feat = zc_neg * zd_neg
    neg_lbl = torch.zeros((neg_feat.size(0), 1), device=device_local)

    feats = torch.cat([pos_feat, neg_feat], dim=0)
    labels = torch.cat([pos_lbl, neg_lbl], dim=0)

    return feats, labels

def test_features_choose(rel_adj_mat, features_embedding):
    device_local = features_embedding.device
    rel = rel_adj_mat.to(device_local)
    R, D = rel.shape
    Zc = features_embedding[:R, :]
    Zd = features_embedding[R:, :]
    feat = (Zc.unsqueeze(1) * Zd.unsqueeze(0)).reshape(R*D, -1)
    lbl = rel.reshape(-1, 1).float()
    return feat, lbl



def sort_matrix(score_matrix, interact_matrix):
    sort_index = np.argsort(-score_matrix, axis=0)
    score_sorted = np.zeros(score_matrix.shape)
    y_sorted = np.zeros(interact_matrix.shape)
    for i in range(interact_matrix.shape[1]):
        score_sorted[:, i] = score_matrix[:, i][sort_index[:, i]]
        y_sorted[:, i] = interact_matrix[:, i][sort_index[:, i]]
    return y_sorted, score_sorted

def GKL(data):
    circR_disease = np.array(data)
    m, n = np.shape(circR_disease)
    normValueList_C = []
    for i in range(m):
        temp = np.linalg.norm(circR_disease[i], ord=2)
        normValueList_C.append(temp * temp)
    segamac = m / (np.sum(normValueList_C))
    normValueList_D = []
    for j in range(n):
        tempd = np.linalg.norm(circR_disease[:, j], ord=2)
        normValueList_D.append(tempd * tempd)
    segamad = n / (np.sum(normValueList_D))
    cicRNA_result = np.zeros((m, m))
    for i in range(m):
        for j in range(m):
            tempcirc = np.linalg.norm(circR_disease[i] - circR_disease[j], ord=2)
            cicRNA_result[i][j] = np.exp(-segamac * (tempcirc * tempcirc))
    disease_result = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            tempdisea = np.linalg.norm(circR_disease[:, i] - circR_disease[:, j], ord=2)
            disease_result[i][j] = np.exp(-segamad * (tempdisea * tempdisea))
    return cicRNA_result, disease_result

def draw_alone_validation_roc_line(tpr_arr_matrix, fpr_arr_matrix):
    handlist = []
    font2 = {'family': 'Arial',
             'weight': 'normal',
             'size': 18,
             }
    font1 = {'family': 'Arial',
             'weight': 'normal',
             'size': 15,
             }
    figsize = 12, 9
    figure, ax = plt.subplots(figsize=figsize)
    for row in range(tpr_arr_matrix.shape[0]):
        data_tpr, data_fpr = tpr_arr_matrix[row, :], fpr_arr_matrix[row, :]
        roc_auc = np.trapz(data_tpr, data_fpr)
        b, = plt.plot(data_fpr, data_tpr, label='ROC fold{} (AUC={})'.format(row + 1, round(roc_auc, 4)),
                      linewidth=2)
        handlist.append(b)
    plt.legend(handles=handlist, prop=font1, loc='lower right')
    plt.title('Receiver Operating Characteristic curve: 5-Fold CV', font2)
    plt.xlabel('False positive rate, (1-Specificity)', font2)
    plt.ylabel('True positive rate, (Sensitivity)', font2)
    plt.tick_params(labelsize=18)
    labels = ax.get_xticklabels() + ax.get_yticklabels()
    [label.set_fontname('Arial') for label in labels]

    plt.show()

def score_pairs_chunked(features_embedding, rel_adj_mat, mlp_module, batch_pairs=65536):
    device_local = features_embedding.device
    R, D = rel_adj_mat.shape
    Zc = features_embedding[:R, :]
    Zd = features_embedding[R:, :]

    total = R * D
    logits_out = torch.empty(total, device=device_local)
    labels_out = rel_adj_mat.reshape(-1).to(device_local).float()

    ptr = 0
    for i in range(R):
        zc_all = Zc[i:i+1, :].expand(D, -1)
        zd_all = Zd
        feats_i = torch.cat(
            [zc_all,
             zd_all,
             torch.abs(zc_all - zd_all),
             zc_all * zd_all],
            dim=1
        )
        j0 = 0
        while j0 < D:
            j1 = min(j0 + batch_pairs, D)
            logits_chunk = mlp_module(feats_i[j0:j1, :])
            logits_out[ptr + j0: ptr + j1] = logits_chunk.view(-1)
            j0 = j1
        ptr += D

    return logits_out, labels_out

class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=0.25, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, inputs, targets):
        BCE_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-BCE_loss)
        loss = self.alpha * (1 - pt) ** self.gamma * BCE_loss

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        elif self.reduction == 'none':
            return loss
        return loss

class InfoNCE(nn.Module):
    def __init__(self, temperature: float = 0.2, symmetric: bool = True):
        super().__init__()
        self.tau = temperature
        self.symmetric = symmetric
    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        z1 = F.normalize(z1, dim=-1)
        z2 = F.normalize(z2, dim=-1)
        logits = z1 @ z2.t()
        logits = logits / self.tau
        labels = torch.arange(logits.size(0), device=logits.device)
        loss_i = F.cross_entropy(logits, labels)
        if self.symmetric:
            loss_j = F.cross_entropy(logits.t(), labels)
            return 0.5 * (loss_i + loss_j)
        return loss_i



def _smooth_binary_targets(y, eps=0.1, mode='all'):
    y = y.float()
    if eps <= 0.0:
        return y
    if mode == 'all':
        return y * (1 - eps) + (1 - y) * eps
    elif mode == 'pos':
        return torch.where(y == 1, torch.full_like(y, 1 - eps), torch.zeros_like(y))
    elif mode == 'neg':
        return torch.where(y == 0, torch.full_like(y, eps), torch.ones_like(y))
    else:
        return y

def probs_vector_to_matrix(probs_vec: np.ndarray, n_circ: int, n_dis: int) -> np.ndarray:
    assert probs_vec.ndim == 1 and probs_vec.size == n_circ * n_dis, \
        f"size mismatch: got {probs_vec.size}, expect {n_circ*n_dis}"
    return probs_vec.reshape(n_dis, n_circ).T

def binarize_by_topk_topp(
    probs_mat: np.ndarray,
    mode: str = "topk",
    per: str = "disease",
    K: int = 5,
    p: float = 0.10
) -> np.ndarray:
    probs = probs_mat.copy()
    n_circ, n_dis = probs.shape
    bin_mat = np.zeros_like(probs, dtype=np.int64)

    if per == "disease":
        for j in range(n_dis):
            col = probs[:, j]
            if mode == "topk":
                k = min(K, n_circ)
                idx = np.argpartition(-col, kth=k-1)[:k]
                bin_mat[idx, j] = 1
            elif mode == "topp":
                k = max(1, int(np.ceil(n_circ * p)))
                idx = np.argpartition(-col, kth=k-1)[:k]
                bin_mat[idx, j] = 1
            else:
                raise ValueError("mode must be 'topk' or 'topp'")
    elif per == "circ":
        for i in range(n_circ):
            row = probs[i, :]
            if mode == "topk":
                k = min(K, n_dis)
                idx = np.argpartition(-row, kth=k-1)[:k]
                bin_mat[i, idx] = 1
            elif mode == "topp":
                k = max(1, int(np.ceil(n_dis * p)))
                idx = np.argpartition(-row, kth=k-1)[:k]
                bin_mat[i, idx] = 1
            else:
                raise ValueError("mode must be 'topk' or 'topp'")
    else:
        raise ValueError("per must be 'disease' or 'circ'")

    return bin_mat

def bin_matrix_to_vector(bin_mat: np.ndarray) -> np.ndarray:
    n_circ, n_dis = bin_mat.shape
    return bin_mat.T.reshape(-1)
