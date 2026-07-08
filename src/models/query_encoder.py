"""
src/models/query_encoder.py

Stage 2: 질의 텍스트 → HGT 임베딩 공간(256d)으로 직접 투영하는 경량 MLP.

구조:
  BGE-m3(frozen) → 1024d CLS → Linear(1024→512) → GELU → Linear(512→hidden_dim) → L2-norm

BGE-m3는 이 모듈 밖에서 관리한다. forward()는 이미 계산된 BGE-m3 임베딩(1024d)을 받는다.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class QueryEncoder(nn.Module):
    def __init__(self, hidden_dim: int = 256, text_dim: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(text_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, hidden_dim),
        )

    def forward(self, bge_emb: torch.Tensor) -> torch.Tensor:
        """bge_emb: (B, 1024) → (B, hidden_dim) L2-normalized"""
        return F.normalize(self.mlp(bge_emb), dim=-1)
