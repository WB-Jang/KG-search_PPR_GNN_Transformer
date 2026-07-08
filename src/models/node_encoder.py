"""
src/models/node_encoder.py

노드 피처를 hidden_dim으로 프로젝션한다.

입력 피처:
  text_emb (1024d)      BGE-m3 dense embedding
  law_id_enc            int, 법령 종류 (9개)
  law_type_enc          int, 법률/시행령/고시
  entity_type_enc       int, 노드 엔티티 타입
  cross_law_ref_count   float, 타 법령 인용 횟수
  law_position_ratio    float, 법령 내 상대 위치

출력: (N, hidden_dim)
"""

import torch
import torch.nn as nn


class NodeEncoder(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        text_dim: int = 1024,
        n_law_ids: int = 9,
        n_law_types: int = 4,    # <UNK> + 법률 + 시행령 + 고시
        n_entity_types: int = 16,
        law_emb_dim: int = 16,
        type_emb_dim: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.text_proj = nn.Linear(text_dim, hidden_dim)

        self.law_id_emb     = nn.Embedding(n_law_ids,    law_emb_dim)
        self.law_type_emb   = nn.Embedding(n_law_types,  type_emb_dim)
        self.entity_type_emb = nn.Embedding(n_entity_types, type_emb_dim)

        cat_dim = hidden_dim + law_emb_dim + type_emb_dim + type_emb_dim + 2  # +2 for scalars
        self.proj = nn.Sequential(
            nn.Linear(cat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        text_emb: torch.Tensor,       # (N, 1024)
        law_id_enc: torch.Tensor,     # (N,) int
        law_type_enc: torch.Tensor,   # (N,) int
        entity_type_enc: torch.Tensor,# (N,) int
        cross_law_ref: torch.Tensor,  # (N,) float
        position_ratio: torch.Tensor, # (N,) float
    ) -> torch.Tensor:
        t = self.text_proj(text_emb)                          # (N, H)
        l = self.law_id_emb(law_id_enc)                       # (N, 16)
        lt = self.law_type_emb(law_type_enc)                  # (N, 8)
        et = self.entity_type_emb(entity_type_enc)            # (N, 8)
        scalars = torch.stack([cross_law_ref, position_ratio], dim=-1)  # (N, 2)

        x = torch.cat([t, l, lt, et, scalars], dim=-1)
        return self.proj(x)                                    # (N, H)
