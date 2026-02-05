import torch
import torch.nn as nn
import torch.nn.functional as F
from GAT import GATv2Conv
from utils import train_features_choose, test_features_choose
from hypergrl_module import HyperGRLEncoder
from mamba_layer import MambaBlock
from utils import StableGatedFusion
from semantic_encoder import SemanticEncoder

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

class MLP(nn.Module):
        def __init__(self, input_dim, dropout_rate=0.5):
            super(MLP, self).__init__()
            self.fc1 = nn.Linear(input_dim, 256)
            self.dropout = nn.Dropout(dropout_rate)
            self.fc2 = nn.Linear(256, 1)

        def forward(self, x):
            x = self.fc1(x)
            x = F.relu(x)
            x = self.dropout(x)
            x = self.fc2(x)
            return x.squeeze(-1)

class MVMHCDA(nn.Module):
    def __init__(self,
                 in_circfeat_size,
                 in_disfeat_size,
                 outfeature_size,
                 heads,
                 drop_rate,
                 negative_slope,
                 features_embedding_size,
                 negative_times,):

        super(MVMHCDA, self).__init__()
        self.in_circfeat_size = in_circfeat_size
        self.in_disfeat_size = in_disfeat_size
        self.outfeature_size = outfeature_size
        self.heads = heads
        self.drop_rate = drop_rate
        self.negative_slope = negative_slope
        self.features_embedding_size = self.heads * self.outfeature_size
        self.negative_times = negative_times
        self.final_embedding_size = self.features_embedding_size + self.outfeature_size
        self.semantic_encoder = SemanticEncoder(
            in_dim=self.outfeature_size,
            out_dim=self.outfeature_size
        )
        self.hyper_encoder = HyperGRLEncoder(
            circ_feat_dim=self.hyper_pca_dim,
            dis_feat_dim=self.hyper_pca_dim,
            embed_dim=self.outfeature_size
        )
        self.gat_layer = GATv2Conv(self.outfeature_size, self.outfeature_size, self.heads,
                                   self.drop_rate, self.drop_rate, self.negative_slope,
                                   allow_zero_in_degree=True)
        self.mamba_block = MambaBlock(dim=outfeature_size)
        self.mamba_input_proj = nn.Linear(self.features_embedding_size, self.outfeature_size)
        self.fusion = StableGatedFusion(
            dim=self.outfeature_size,
            hidden=128,
            tau=3.0,
            residual_scale=0.1,
            init_bias=None
        )
        self.W_rna = nn.Parameter(torch.zeros(size=(self.in_circfeat_size, self.outfeature_size)))
        self.W_dis = nn.Parameter(torch.zeros(size=(self.in_disfeat_size, self.outfeature_size)))
        nn.init.xavier_uniform_(self.W_rna.data, gain=1.414)
        nn.init.xavier_uniform_(self.W_dis.data, gain=1.414)
        self.residual_linear = nn.Linear(self.outfeature_size, self.features_embedding_size)
        self.norm = nn.LayerNorm(self.features_embedding_size)
        self.dropout = nn.Dropout(p=self.drop_rate)
        mlp_in_dim =2 * self.outfeature_size
        self.mlp_prediction = MLP(input_dim=mlp_in_dim, dropout_rate=self.drop_rate)

    def forward(self, graph, circ_feat_raw, dis_feat_raw,
                circ_feat_pca, dis_feat_pca, H_circ, H_dis,
                rel_matrix, train_model):

        circ_proj = circ_feat_raw.mm(self.W_rna)
        dis_proj = dis_feat_raw.mm(self.W_dis)
        h_input = torch.cat((circ_proj, dis_proj), dim=0)
        N = h_input.size(0)

        gat_raw = self.gat_layer(graph, h_input)
        gat_raw = gat_raw.view(N, -1)

        residual = self.residual_linear(h_input)
        gat_out = self.norm(gat_raw + residual)
        gat_out = self.dropout(gat_out)

        mamba_input = self.mamba_input_proj(gat_out)
        mamba_seq = mamba_input.unsqueeze(0)
        mamba_out = self.mamba_block(mamba_seq).squeeze(0)

        semantic_out = self.semantic_encoder(graph, h_input)

        Z_circ_hyper, Z_dis_hyper = self.hyper_encoder(circ_feat_pca, dis_feat_pca, H_circ, H_dis)
        hyper_out = torch.cat((Z_circ_hyper, Z_dis_hyper), dim=0)

        fused_mh, gate_weights = self.fusion(mamba_out, hyper_out, return_alpha=True)
        self.last_gate_weights = gate_weights.detach()

        final_embedding = torch.cat([fused_mh, semantic_out], dim=-1)

        if train_model:
            x_pair, y_label = train_features_choose(rel_matrix, final_embedding, self.negative_times)
            pred = self.mlp_prediction(x_pair)

            R, D = rel_matrix.shape
            Zc = final_embedding[:R, :]
            Zd = final_embedding[R:, :]
            pos_idx = torch.nonzero(rel_matrix == 1, as_tuple=False)
            zc_pos = Zc.index_select(0, pos_idx[:, 0])
            zd_pos = Zd.index_select(0, pos_idx[:, 1])

            return pred, y_label, (zc_pos, zd_pos)
        else:
            x_pair, y_label = test_features_choose(rel_matrix, final_embedding)
            pred = self.mlp_prediction(x_pair)
            return pred, y_label




