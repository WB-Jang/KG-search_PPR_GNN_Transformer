"""
src/training/train_multilaw.py

통합 멀티 법령 그래프 위에서 HGT를 학습한다.

학습 목표 (링크 예측 회귀):
  - 양성 쌍 (엣지):
      INTRA : target = shared_count / max_shared_count
      CROSS/SIBLING : target = confidence (FSC co-occurrence 기반)
  - 음성 쌍 : 랜덤 노드 쌍, target = 0

손실:
  L = MSE_intra + λ * MSE_cross
  (λ는 --lambda_cross로 조절, 기본 1.0)

모델 출력:
  cosine_similarity(emb_i, emb_j) → target과 MSE

사용법:
  docker compose run --rm train python src/training/train_multilaw.py
  docker compose run --rm train python src/training/train_multilaw.py --epochs 50 --hidden 256 --layers 3
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from models.node_encoder import NodeEncoder
from models.graph_transformer import HGT, EDGE_SCOPE

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 데이터 로드
# ---------------------------------------------------------------------------

def load_graph(graph_dir: Path, device: str) -> dict:
    """통합 그래프 데이터를 모두 로드하여 dict로 반환한다."""
    nodes = pd.read_csv(graph_dir / "nodes.csv", encoding="utf-8-sig")
    intra = pd.read_csv(graph_dir / "intra_edges.csv", encoding="utf-8-sig")
    cross = pd.read_csv(graph_dir / "cross_edges.csv", encoding="utf-8-sig")
    vocab = json.loads((graph_dir / "vocab.json").read_text(encoding="utf-8"))
    node_emb = torch.load(graph_dir / "node_emb.pt", weights_only=True)

    N = len(nodes)

    # 노드 피처 텐서
    law_id_enc      = torch.tensor(nodes["law_id_enc"].values,      dtype=torch.long)
    law_type_enc    = torch.tensor(nodes["law_type_enc"].values,     dtype=torch.long)
    entity_type_enc = torch.tensor(nodes["entity_type_enc"].values,  dtype=torch.long)
    cross_law_ref   = torch.tensor(nodes["cross_law_ref_count"].fillna(0).values, dtype=torch.float32)
    position_ratio  = torch.tensor(nodes["law_position_ratio"].fillna(0.5).values, dtype=torch.float32)

    # 엣지 인덱스 (양방향)
    def to_bidirectional(src, dst):
        fwd = torch.stack([src, dst], dim=0)
        bwd = torch.stack([dst, src], dim=0)
        return torch.cat([fwd, bwd], dim=1)

    if len(intra) > 0:
        intra_src = torch.tensor(intra["src_idx"].values.astype(int), dtype=torch.long)
        intra_dst = torch.tensor(intra["dst_idx"].values.astype(int), dtype=torch.long)
        intra_edge_idx = to_bidirectional(intra_src, intra_dst)
    else:
        intra_edge_idx = torch.zeros(2, 0, dtype=torch.long)
    intra_scope = torch.zeros(intra_edge_idx.size(1), dtype=torch.long)  # 0 = INTRA

    cross_src = torch.tensor(cross["src_idx"].values, dtype=torch.long)
    cross_dst = torch.tensor(cross["dst_idx"].values, dtype=torch.long)
    cross_edge_idx = to_bidirectional(cross_src, cross_dst)
    raw_scope = cross["edge_scope"].map(EDGE_SCOPE).values
    cross_scope_vals = torch.tensor(raw_scope, dtype=torch.long)
    cross_scope = torch.cat([cross_scope_vals, cross_scope_vals], dim=0)

    # 전체 엣지 통합
    edge_index = torch.cat([intra_edge_idx, cross_edge_idx], dim=1)
    edge_scope  = torch.cat([intra_scope, cross_scope], dim=0)

    # 학습 타겟 (양방향이라 동일 값 복제)
    if len(intra) > 0:
        intra_max = intra["shared_count"].max()
        intra_targets_raw = torch.tensor(
            (intra["shared_count"].values / intra_max).clip(0, 1), dtype=torch.float32
        )
        intra_targets = torch.cat([intra_targets_raw, intra_targets_raw])
    else:
        intra_targets = torch.zeros(0, dtype=torch.float32)

    cross_targets_raw = torch.tensor(cross["confidence"].values, dtype=torch.float32)
    cross_targets = torch.cat([cross_targets_raw, cross_targets_raw])

    logger.info("그래프 로드 완료: N=%d, 엣지=%d (intra=%d, cross=%d)",
                N, edge_index.size(1), intra_edge_idx.size(1), cross_edge_idx.size(1))

    return {
        "N": N,
        "node_emb": node_emb.to(device),
        "law_id_enc": law_id_enc.to(device),
        "law_type_enc": law_type_enc.to(device),
        "entity_type_enc": entity_type_enc.to(device),
        "cross_law_ref": cross_law_ref.to(device),
        "position_ratio": position_ratio.to(device),
        "edge_index": edge_index.to(device),
        "edge_scope": edge_scope.to(device),
        # 학습용
        "intra_edge_idx": intra_edge_idx.to(device),
        "intra_targets": intra_targets.to(device),
        "cross_edge_idx": cross_edge_idx.to(device),
        "cross_targets": cross_targets.to(device),
        "vocab": vocab,
        "law_id_enc_raw": nodes["law_id_enc"].values,
    }


# ---------------------------------------------------------------------------
# 학습 유틸리티
# ---------------------------------------------------------------------------

def sample_negatives_intra(
    pos_pairs: torch.Tensor,
    law_id_enc: torch.Tensor,
    n_neg: int,
    device: str,
) -> torch.Tensor:
    """
    Intra-law 음성 샘플: src와 같은 법령 내 랜덤 노드를 dst로 사용한다.
    Cross-law 노드를 음성으로 쓰지 않아 cross-law 공간을 오염시키지 않는다.
    """
    N = law_id_enc.size(0)
    src = pos_pairs[0].repeat(n_neg)                  # (n_pos * n_neg,)
    law_of_src = law_id_enc[src]                      # 각 src의 법령

    # 랜덤 전역 노드 → 같은 법령이 아니면 src 자신으로 fallback하여 재샘플
    dst = torch.randint(0, N, src.shape, device=device)
    # 같은 법령인지 확인, 최대 3회 재시도
    for _ in range(3):
        wrong = law_id_enc[dst] != law_of_src
        if not wrong.any():
            break
        dst[wrong] = torch.randint(0, N, (wrong.sum().item(),), device=device)

    return torch.stack([src, dst], dim=0)


def sample_negatives_cross(
    pos_pairs: torch.Tensor,
    law_id_enc: torch.Tensor,
    n_neg: int,
    device: str,
) -> torch.Tensor:
    """
    Cross-law 음성 샘플: 서로 다른 법령 노드 쌍을 랜덤 생성한다.
    """
    N = law_id_enc.size(0)
    n_pos = pos_pairs.size(1)
    src = torch.randint(0, N, (n_pos * n_neg,), device=device)
    # dst는 src와 다른 법령에서
    dst = torch.randint(0, N, (n_pos * n_neg,), device=device)
    # 같은 법령이면 다시 샘플 (간단히 flip)
    same = law_id_enc[src] == law_id_enc[dst]
    dst[same] = (dst[same] + N // 2) % N
    return torch.stack([src, dst], dim=0)


def link_pred_loss(
    emb: torch.Tensor,
    pos_pairs: torch.Tensor,
    pos_targets: torch.Tensor,
    neg_pairs: torch.Tensor,
) -> torch.Tensor:
    """cosine similarity 기반 MSE 손실."""
    def cos_sim(pairs):
        e_src = F.normalize(emb[pairs[0]], dim=-1)
        e_dst = F.normalize(emb[pairs[1]], dim=-1)
        return (e_src * e_dst).sum(-1)          # (M,)

    pos_sim = cos_sim(pos_pairs)
    neg_sim = cos_sim(neg_pairs)

    pos_loss = F.mse_loss(pos_sim, pos_targets)
    neg_loss = F.mse_loss(neg_sim, torch.zeros_like(neg_sim))
    return pos_loss + neg_loss


# ---------------------------------------------------------------------------
# 메인
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="멀티 법령 HGT 학습")
    parser.add_argument("--graph_dir",    default="./data/unified_graph")
    parser.add_argument("--ckpt_dir",     default="./checkpoints")
    parser.add_argument("--hidden",       type=int,   default=256)
    parser.add_argument("--layers",       type=int,   default=3)
    parser.add_argument("--heads",        type=int,   default=4)
    parser.add_argument("--epochs",       type=int,   default=100)
    parser.add_argument("--lr",           type=float, default=1e-3)
    parser.add_argument("--lambda_cross", type=float, default=1.0,
                        help="Cross-law loss 가중치")
    parser.add_argument("--neg_ratio",    type=int,   default=3,
                        help="양성 쌍 대비 음성 쌍 비율")
    parser.add_argument("--dropout",      type=float, default=0.1)
    parser.add_argument("--val_frac",     type=float, default=0.1,
                        help="검증 분리 비율 (엣지 기준)")
    parser.add_argument("--patience",     type=int,   default=5,
                        help="Early stopping patience (검증 횟수 기준, 기본 5)")
    args = parser.parse_args()

    graph_dir = Path(args.graph_dir)
    ckpt_dir  = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("device: %s", device)

    # 1. 데이터 로드
    logger.info("=== 데이터 로드 ===")
    g = load_graph(graph_dir, device)

    vocab = g["vocab"]
    n_law_ids    = len(vocab["law_id"])
    n_law_types  = len(vocab["law_type"])
    n_entity_types = len(vocab["entity_type"])

    # 2. Train/val 분리 (엣지 기준)
    def split_edges(edge_idx, targets, val_frac):
        n = edge_idx.size(1)
        perm = torch.randperm(n, device=device)
        n_val = max(1, int(n * val_frac))
        val_idx  = perm[:n_val]
        train_idx = perm[n_val:]
        return (edge_idx[:, train_idx], targets[train_idx],
                edge_idx[:, val_idx],   targets[val_idx])

    intra_tr, intra_tr_tgt, intra_val, intra_val_tgt = split_edges(
        g["intra_edge_idx"], g["intra_targets"], args.val_frac)
    cross_tr, cross_tr_tgt, cross_val, cross_val_tgt = split_edges(
        g["cross_edge_idx"], g["cross_targets"], args.val_frac)

    logger.info("학습 intra: %d  cross: %d", intra_tr.size(1), cross_tr.size(1))
    logger.info("검증 intra: %d  cross: %d", intra_val.size(1), cross_val.size(1))

    # 3. 모델 초기화
    node_enc = NodeEncoder(
        hidden_dim=args.hidden,
        n_law_ids=n_law_ids,
        n_law_types=n_law_types,
        n_entity_types=n_entity_types,
        dropout=args.dropout,
    ).to(device)

    hgt = HGT(
        hidden_dim=args.hidden,
        n_layers=args.layers,
        n_heads=args.heads,
        n_node_types=n_law_ids,
        dropout=args.dropout,
    ).to(device)

    params = list(node_enc.parameters()) + list(hgt.parameters())
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_loss = float("inf")
    patience_counter = 0
    logger.info("\n=== 학습 시작 (%d epochs, patience=%d) ===", args.epochs, args.patience)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        node_enc.train(); hgt.train()

        # 노드 임베딩 계산
        x = node_enc(
            g["node_emb"], g["law_id_enc"], g["law_type_enc"],
            g["entity_type_enc"], g["cross_law_ref"], g["position_ratio"],
        )
        # GNN forward (전체 그래프)
        emb = hgt(x, g["edge_index"], g["edge_scope"], g["law_id_enc"])

        # 음성 샘플링 (각각 같은 공간 내에서)
        neg_cross = sample_negatives_cross(cross_tr, g["law_id_enc"], args.neg_ratio, device)
        loss_cross = link_pred_loss(emb, cross_tr, cross_tr_tgt, neg_cross)

        if intra_tr.size(1) > 0:
            neg_intra = sample_negatives_intra(intra_tr, g["law_id_enc"], args.neg_ratio, device)
            loss_intra = link_pred_loss(emb, intra_tr, intra_tr_tgt, neg_intra)
            loss = loss_intra + args.lambda_cross * loss_cross
        else:
            loss_intra = torch.tensor(float("nan"))
            loss = loss_cross

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        scheduler.step()

        # 검증
        if epoch % 10 == 0 or epoch == 1:
            node_enc.eval(); hgt.eval()
            with torch.no_grad():
                x_v = node_enc(
                    g["node_emb"], g["law_id_enc"], g["law_type_enc"],
                    g["entity_type_enc"], g["cross_law_ref"], g["position_ratio"],
                )
                emb_v = hgt(x_v, g["edge_index"], g["edge_scope"], g["law_id_enc"])

                neg_cross_v = sample_negatives_cross(cross_val, g["law_id_enc"], 1, device)
                val_cross = link_pred_loss(emb_v, cross_val, cross_val_tgt, neg_cross_v)

                if intra_val.size(1) > 0:
                    neg_intra_v = sample_negatives_intra(intra_val, g["law_id_enc"], 1, device)
                    val_intra = link_pred_loss(emb_v, intra_val, intra_val_tgt, neg_intra_v)
                    val_loss = val_intra + args.lambda_cross * val_cross
                else:
                    val_intra = torch.tensor(float("nan"))
                    val_loss = val_cross

            elapsed = time.time() - t0
            logger.info(
                "Epoch %3d | train %.4f (intra %.4f + λ×cross %.4f) | val %.4f | %.1fs",
                epoch, loss.item(), loss_intra.item(), loss_cross.item(), val_loss.item(), elapsed,
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                ckpt = {
                    "epoch": epoch,
                    "node_enc": node_enc.state_dict(),
                    "hgt": hgt.state_dict(),
                    "val_loss": best_val_loss,
                    "args": vars(args),
                }
                torch.save(ckpt, ckpt_dir / "best_model.pt")
                logger.info("  → best model 저장 (val_loss=%.4f)", best_val_loss)
            else:
                patience_counter += 1
                if patience_counter >= args.patience:
                    logger.info("Early stopping (patience=%d, epoch=%d)", args.patience, epoch)
                    break

    logger.info("학습 완료. 최고 val_loss=%.4f", best_val_loss)

    # Best model 로드 후 임베딩 저장
    best_ckpt = torch.load(ckpt_dir / "best_model.pt", map_location=device, weights_only=True)
    node_enc.load_state_dict(best_ckpt["node_enc"])
    hgt.load_state_dict(best_ckpt["hgt"])
    logger.info("best model 로드 (epoch %d, val_loss=%.4f)", best_ckpt["epoch"], best_ckpt["val_loss"])

    node_enc.eval(); hgt.eval()
    with torch.no_grad():
        x_f = node_enc(
            g["node_emb"], g["law_id_enc"], g["law_type_enc"],
            g["entity_type_enc"], g["cross_law_ref"], g["position_ratio"],
        )
        final_emb = hgt(x_f, g["edge_index"], g["edge_scope"], g["law_id_enc"])

    torch.save(final_emb.cpu(), ckpt_dir / "node_embeddings_best.pt")
    logger.info("Best 노드 임베딩 저장: %s", tuple(final_emb.shape))


if __name__ == "__main__":
    main()
