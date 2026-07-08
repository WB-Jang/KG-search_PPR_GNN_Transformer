"""
src/models/graph_transformer.py

Heterogeneous Graph Transformer (HGT) — PyG 없이 순수 PyTorch 구현.

참고: Hu et al. "Heterogeneous Graph Transformer" (WWW 2020)
  - 노드 타입별 Q/K/V 프로젝션
  - 엣지 스코프(INTRA/SIBLING/CROSS)별 어텐션 bias
  - scatter 기반 집계

엣지 스코프 인코딩:
  0 = INTRA, 1 = SIBLING, 2 = CROSS
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


EDGE_SCOPE = {"INTRA": 0, "SIBLING": 1, "CROSS": 2}


def _scatter_softmax(scores: torch.Tensor, dst_idx: torch.Tensor, n_nodes: int) -> torch.Tensor:
    """
    scores   : (E, H) — 각 엣지·헤드별 raw attention score
    dst_idx  : (E,)   — 각 엣지의 목적지 노드 인덱스
    반환     : (E, H) — 목적지 노드 내에서 softmax 정규화된 값
    """
    # (E, H) → max per (dst, head)
    max_vals = torch.full((n_nodes, scores.size(1)), float("-inf"), device=scores.device)
    dst_expanded = dst_idx.unsqueeze(1).expand_as(scores)  # (E, H)
    max_vals.scatter_reduce_(0, dst_expanded, scores, reduce="amax", include_self=True)
    scores_shifted = scores - max_vals[dst_idx]             # (E, H)

    exp_s = scores_shifted.exp()
    sum_exp = torch.zeros(n_nodes, scores.size(1), device=scores.device)
    sum_exp.scatter_add_(0, dst_expanded, exp_s)            # (N, H)

    return exp_s / (sum_exp[dst_idx] + 1e-8)               # (E, H)


class HGTLayer(nn.Module):
    """
    단일 HGT 레이어.

    n_node_types : 법령 종류 수 (9). 노드 타입 = law_id_enc
    n_edge_scopes: 3 (INTRA/SIBLING/CROSS)
    """

    def __init__(
        self,
        hidden_dim: int,
        n_heads: int,
        n_node_types: int,
        n_edge_scopes: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert hidden_dim % n_heads == 0
        self.hidden_dim = hidden_dim
        self.n_heads    = n_heads
        self.head_dim   = hidden_dim // n_heads

        # 노드 타입별 Q/K/V 프로젝션
        self.W_Q = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim, bias=False) for _ in range(n_node_types)])
        self.W_K = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim, bias=False) for _ in range(n_node_types)])
        self.W_V = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim, bias=False) for _ in range(n_node_types)])

        # 엣지 스코프별 어텐션 bias (learnable scalar per head)
        self.edge_bias = nn.Embedding(n_edge_scopes, n_heads)

        # 출력 프로젝션 (노드 타입별)
        self.W_O = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(n_node_types)])

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn   = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,           # (N, H)
        edge_index: torch.Tensor,  # (2, E) — [src, dst]
        edge_scope: torch.Tensor,  # (E,) int ∈ {0,1,2}
        node_type: torch.Tensor,   # (N,) int = law_id_enc
    ) -> torch.Tensor:
        N = x.size(0)
        E = edge_index.size(1)
        n_heads, head_dim = self.n_heads, self.head_dim
        src_idx, dst_idx = edge_index[0], edge_index[1]

        # ----- Q/K/V 계산 (노드 타입별) -----
        Q = torch.zeros(N, n_heads, head_dim, device=x.device)
        K = torch.zeros(N, n_heads, head_dim, device=x.device)
        V = torch.zeros(N, n_heads, head_dim, device=x.device)

        for t in range(len(self.W_Q)):
            mask = (node_type == t)
            if mask.any():
                Q[mask] = self.W_Q[t](x[mask]).view(-1, n_heads, head_dim)
                K[mask] = self.W_K[t](x[mask]).view(-1, n_heads, head_dim)
                V[mask] = self.W_V[t](x[mask]).view(-1, n_heads, head_dim)

        # ----- Attention score -----
        q_e = Q[dst_idx]   # (E, heads, head_dim)
        k_e = K[src_idx]   # (E, heads, head_dim)
        v_e = V[src_idx]   # (E, heads, head_dim)

        # (E, heads)
        attn = (q_e * k_e).sum(-1) / math.sqrt(head_dim)
        attn = attn + self.edge_bias(edge_scope)   # edge scope bias (E, heads)

        attn = _scatter_softmax(attn, dst_idx, N)  # (E, heads)
        attn = self.dropout(attn)

        # ----- 집계 -----
        msg = attn.unsqueeze(-1) * v_e             # (E, heads, head_dim)
        msg = msg.view(E, self.hidden_dim)         # (E, H)

        agg = torch.zeros(N, self.hidden_dim, device=x.device)
        agg.scatter_add_(0, dst_idx.unsqueeze(1).expand_as(msg), msg)  # (N, H)

        # 노드 타입별 출력 프로젝션
        out = torch.zeros(N, self.hidden_dim, device=x.device)
        for t in range(len(self.W_O)):
            mask = (node_type == t)
            if mask.any():
                out[mask] = self.W_O[t](agg[mask])

        # Residual + LayerNorm
        x = self.norm1(x + self.dropout(out))
        x = self.norm2(x + self.dropout(self.ffn(x)))
        return x


class HGT(nn.Module):
    """다층 HGT 인코더."""

    def __init__(
        self,
        hidden_dim: int,
        n_layers: int,
        n_heads: int,
        n_node_types: int,
        n_edge_scopes: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.layers = nn.ModuleList([
            HGTLayer(hidden_dim, n_heads, n_node_types, n_edge_scopes, dropout)
            for _ in range(n_layers)
        ])

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_scope: torch.Tensor,
        node_type: torch.Tensor,
    ) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, edge_index, edge_scope, node_type)
        return x
