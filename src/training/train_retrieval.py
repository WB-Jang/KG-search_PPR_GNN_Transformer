"""
src/training/train_retrieval.py

Stage 2: QueryEncoder를 InfoNCE + Hard Negative Mining으로 학습한다.
- BGE-m3(frozen): 질의 → 1024d
- HGT node_embeddings(frozen): 6103개 L2-norm 노드 임베딩
- QueryEncoder(학습): 1024d → 256d L2-norm

Hard Negative Mining:
  warmup 이후 매 hard_neg_interval epoch마다, 현재 모델로 전체 train 쿼리를
  inference하여 상위 유사도 노드 중 positive가 아닌 것을 hard negative로 지정.
  InfoNCE에 margin hinge loss를 추가: hard negative < best_positive - margin

학습 후 체크포인트: checkpoints_stage2/query_encoder_best.pt
                   checkpoints_stage2/query_encoder_final.pt

사용법:
  docker compose run --rm dev python src/training/train_retrieval.py \
      --pairs data/retrieval_pairs_all.jsonl \
      --ckpt_dir checkpoints_stage2 \
      --graph_dir data/unified_graph \
      --epochs 100 \
      --batch_size 32 \
      --lr 3e-4 \
      --temp 0.1 \
      --hard_neg_k 10 \
      --hard_neg_warmup 10 \
      --hard_neg_interval 5 \
      --hard_neg_margin 0.1

Stage 1 체크포인트: checkpoints/  (HGT, best_model.pt, node_embeddings_best.pt)
Stage 2 체크포인트: checkpoints_stage2/  (query_encoder_best.pt, query_encoder_final.pt)
"""

import argparse
import json
import logging
import random
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.models.query_encoder import QueryEncoder

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)


# ── BGE-m3 유틸 ──────────────────────────────────────────────────────────────

def load_bge_m3(device: str):
    from transformers import AutoTokenizer, AutoModel
    logger.info("BGE-m3 로드...")
    tok = AutoTokenizer.from_pretrained("BAAI/bge-m3")
    mdl = AutoModel.from_pretrained("BAAI/bge-m3", use_safetensors=True).to(device)
    mdl.eval()
    for p in mdl.parameters():
        p.requires_grad_(False)
    return tok, mdl


@torch.no_grad()
def encode_texts(texts: list[str], tok, mdl, device: str, batch_size: int = 32) -> torch.Tensor:
    """texts → (N, 1024) L2-norm BGE-m3 CLS 임베딩"""
    all_embs = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i : i + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
        out = mdl(**enc)
        emb = F.normalize(out.last_hidden_state[:, 0, :].float(), dim=-1)
        all_embs.append(emb.cpu())
    return torch.cat(all_embs, dim=0)


# ── InfoNCE loss ──────────────────────────────────────────────────────────────

def infonce_loss(
    q_emb: torch.Tensor,        # (B, D) query embeddings
    node_emb: torch.Tensor,     # (N, D) all node embeddings (frozen)
    pos_idxs: list[list[int]],  # positive node indices per query
    temp: float,
    node_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """multi-positive InfoNCE. validation에서 사용."""
    logits = (q_emb @ node_emb.T) / temp
    loss = torch.tensor(0.0, device=q_emb.device)
    for i, pos_list in enumerate(pos_idxs):
        if not pos_list:
            continue
        log_denom = torch.logsumexp(logits[i], dim=0)
        log_pos = _weighted_pos(logits[i], pos_list, node_weight)
        loss = loss + (log_denom - log_pos)
    return loss / len(pos_idxs)


def _weighted_pos(logits_row: torch.Tensor, pos_list: list[int], node_weight: torch.Tensor | None) -> torch.Tensor:
    """Weighted mean of positive logits (up-weights 시행령/decree positives if node_weight set)."""
    if node_weight is None:
        return logits_row[pos_list].mean()
    w = node_weight[pos_list]
    return (logits_row[pos_list] * w).sum() / w.sum().clamp(min=1e-9)


def infonce_with_hard_negatives(
    q_emb: torch.Tensor,              # (B, D)
    node_emb: torch.Tensor,           # (N, D)
    pos_idxs: list[list[int]],
    hard_neg_idxs: list[list[int]],   # 사전 채굴된 hard negative 인덱스 (없으면 [])
    temp: float,
    margin: float,                    # cosine 유사도 기준 margin
    node_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """InfoNCE + hard negative margin hinge loss.

    hard negative 조건: sim(q, hard_neg) < sim(q, best_pos) - margin
    위반 시 hinge penalty를 InfoNCE에 더한다.
    """
    sims = q_emb @ node_emb.T          # (B, N) raw cosine similarity
    logits = sims / temp

    loss = torch.tensor(0.0, device=q_emb.device)
    for i, pos_list in enumerate(pos_idxs):
        if not pos_list:
            continue
        log_denom = torch.logsumexp(logits[i], dim=0)
        log_pos = _weighted_pos(logits[i], pos_list, node_weight)
        step_loss = log_denom - log_pos

        hard_negs = hard_neg_idxs[i]
        if hard_negs:
            best_pos_sim = sims[i][pos_list].max()
            hard_neg_sims = sims[i][hard_negs]
            # hard_neg_sim이 best_pos_sim - margin보다 크면 패널티
            step_loss = step_loss + F.relu(hard_neg_sims - best_pos_sim + margin).mean()

        loss = loss + step_loss
    return loss / len(pos_idxs)


@torch.no_grad()
def mine_hard_negatives(
    model: nn.Module,
    qemb: torch.Tensor,       # (N_train, 1024) BGE-m3 임베딩 (device 위)
    node_emb: torch.Tensor,   # (N_nodes, 256) HGT 임베딩 (device 위)
    samples: list[dict],      # train_samples, hard_neg_idxs 필드를 in-place 업데이트
    k: int,
) -> None:
    """현재 모델로 inference 후 상위 유사도 non-positive를 hard negative로 저장."""
    model.eval()
    q_all = model(qemb)                         # (N_train, 256)
    sims = q_all @ node_emb.T                   # (N_train, N_nodes)
    fetch = min(k * 4, sims.shape[1])           # 여유있게 가져와서 positive 제거 후 k개 선택
    top_idx = sims.topk(fetch, dim=1).indices   # (N_train, fetch)

    for i, sample in enumerate(samples):
        pos_set = set(sample["pos_idxs"])
        hard_negs = [
            idx.item() for idx in top_idx[i]
            if idx.item() not in pos_set
        ][:k]
        sample["hard_neg_idxs"] = hard_negs
    model.train()


# ── 데이터 ────────────────────────────────────────────────────────────────────

class RetrievalDataset:
    def __init__(self, pairs_path: Path, node_id_to_idx: dict[str, int]):
        self.samples: list[dict] = []
        with open(pairs_path, encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line.strip())
                pos_idxs = [node_id_to_idx[n] for n in obj["positives"] if n in node_id_to_idx]
                if pos_idxs:
                    self.samples.append({"query": obj["query"], "pos_idxs": pos_idxs})
        logger.info("데이터셋: %d 쌍", len(self.samples))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        return self.samples[idx]


# ── 메인 학습 루프 ────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs",        default="data/retrieval_pairs.jsonl")
    parser.add_argument("--ckpt_dir",     default="checkpoints_stage2",
                        help="Stage2 QueryEncoder 저장 디렉토리")
    parser.add_argument("--hgt_ckpt_dir", default="checkpoints",
                        help="Stage1 HGT node_embeddings 로드 디렉토리 (frozen)")
    parser.add_argument("--graph_dir",    default="data/unified_graph")
    parser.add_argument("--epochs",       type=int,   default=100)
    parser.add_argument("--batch_size",   type=int,   default=32)
    parser.add_argument("--lr",           type=float, default=3e-4)
    parser.add_argument("--temp",         type=float, default=0.1)
    parser.add_argument("--hidden_dim",        type=int,   default=256)
    parser.add_argument("--val_ratio",         type=float, default=0.1)
    parser.add_argument("--seed",              type=int,   default=42)
    # ── #2 improvements ──
    parser.add_argument("--target", choices=["hgt", "dense"], default="hgt",
                        help="alignment target: hgt(256, node_embeddings_best) | dense(1024, node_emb.pt BGE)")
    parser.add_argument("--dense_emb_file", default="node_emb.pt",
                        help="dense target file under graph_dir (e.g. node_emb_smooth.pt for A1)")
    parser.add_argument("--ckpt_name", default="query_encoder",
                        help="checkpoint basename (→ <name>_best.pt / _final.pt)")
    parser.add_argument("--decree_weight", type=float, default=1.0,
                        help="positive up-weight for 시행령/decree nodes (1.0 = off, e.g. 2.0)")
    # Hard negative mining
    parser.add_argument("--hard_neg_k",        type=int,   default=10,
                        help="쿼리당 hard negative 수 (0이면 비활성)")
    parser.add_argument("--hard_neg_warmup",   type=int,   default=10,
                        help="hard negative mining 시작 전 warmup epoch 수")
    parser.add_argument("--hard_neg_interval", type=int,   default=5,
                        help="hard negative 갱신 주기 (epoch)")
    parser.add_argument("--hard_neg_margin",   type=float, default=0.1,
                        help="hinge margin (cosine 유사도 단위)")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("device: %s", device)

    ckpt_dir     = Path(args.ckpt_dir)
    hgt_ckpt_dir = Path(args.hgt_ckpt_dir)
    graph_dir    = Path(args.graph_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # 노드 임베딩 (frozen) 로드 — target에 따라 HGT(256) 또는 BGE-dense(1024)
    if args.target == "dense":
        emb_path = graph_dir / args.dense_emb_file    # BGE 1024d (text); node_emb_smooth.pt for A1
    else:
        emb_path = hgt_ckpt_dir / "node_embeddings_best.pt"
        if not emb_path.exists():
            emb_path = hgt_ckpt_dir / "node_embeddings_final.pt"
    node_emb = torch.load(emb_path, weights_only=True).to(device)
    node_emb = F.normalize(node_emb.float(), dim=-1)
    args.hidden_dim = node_emb.size(1)                # query encoder output must match target dim
    logger.info("타깃=%s 노드 임베딩: %s (hidden_dim=%d)", args.target, tuple(node_emb.shape), args.hidden_dim)

    # 노드 ID → 인덱스 매핑
    nodes = pd.read_csv(graph_dir / "nodes.csv", encoding="utf-8-sig").sort_values("node_idx").reset_index(drop=True)
    node_id_to_idx = dict(zip(nodes["node_id"], nodes["node_idx"]))

    # 시행령/decree positive 가중 (시행령 recall 직격)
    node_weight = None
    if args.decree_weight != 1.0:
        law = nodes["law_id"].astype(str)
        w = [args.decree_weight if l.endswith("시행령") else 1.0 for l in law]
        node_weight = torch.tensor(w, dtype=torch.float32, device=device)
        logger.info("decree 가중 적용: 시행령 노드 %d개 ×%.1f", int((law.str.endswith("시행령")).sum()), args.decree_weight)

    # 데이터셋
    dataset = RetrievalDataset(Path(args.pairs), node_id_to_idx)
    samples = dataset.samples
    random.shuffle(samples)

    n_val = max(1, int(len(samples) * args.val_ratio))
    val_samples  = samples[:n_val]
    train_samples = samples[n_val:]
    logger.info("train=%d  val=%d", len(train_samples), len(val_samples))

    # BGE-m3 로드 후 쿼리 임베딩 사전 계산 (전체, 한 번만)
    tok, bge = load_bge_m3(device)

    logger.info("쿼리 임베딩 사전 계산 (train)...")
    train_queries = [s["query"] for s in train_samples]
    train_qemb = encode_texts(train_queries, tok, bge, device)  # (n_tr, 1024)

    logger.info("쿼리 임베딩 사전 계산 (val)...")
    val_queries = [s["query"] for s in val_samples]
    val_qemb = encode_texts(val_queries, tok, bge, device)  # (n_val, 1024)

    # BGE-m3는 이후 불필요 — GPU 메모리 해제
    del bge
    if device == "cuda":
        torch.cuda.empty_cache()

    # QueryEncoder 초기화
    model = QueryEncoder(hidden_dim=args.hidden_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val  = 0.0   # val R@15 기준 (높을수록 좋음)
    train_qemb = train_qemb.to(device)
    val_qemb   = val_qemb.to(device)

    # hard_neg_idxs 초기화 (warmup 전에는 빈 리스트)
    for s in train_samples:
        s["hard_neg_idxs"] = []
    use_hard_neg = args.hard_neg_k > 0

    for epoch in range(1, args.epochs + 1):
        # ── hard negative mining ──
        if use_hard_neg and epoch > args.hard_neg_warmup:
            epochs_since_warmup = epoch - args.hard_neg_warmup
            if epochs_since_warmup % args.hard_neg_interval == 1:
                mine_hard_negatives(model, train_qemb, node_emb, train_samples, args.hard_neg_k)
                logger.info("epoch %3d: hard negatives 갱신 (k=%d)", epoch, args.hard_neg_k)

        # ── train ──
        model.train()
        idxs = list(range(len(train_samples)))
        random.shuffle(idxs)

        epoch_loss = 0.0
        n_batches  = 0
        for start in range(0, len(idxs), args.batch_size):
            batch_idx = idxs[start : start + args.batch_size]
            bge_batch = train_qemb[batch_idx]                   # (B, 1024)
            pos_batch      = [train_samples[i]["pos_idxs"]      for i in batch_idx]
            hard_neg_batch = [train_samples[i]["hard_neg_idxs"] for i in batch_idx]

            q = model(bge_batch)                                 # (B, 256)
            loss = infonce_with_hard_negatives(
                q, node_emb, pos_batch, hard_neg_batch, args.temp, args.hard_neg_margin, node_weight
            )

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            n_batches  += 1

        scheduler.step()
        avg_loss = epoch_loss / max(n_batches, 1)

        # ── val ──
        model.eval()
        with torch.no_grad():
            val_q = model(val_qemb)                              # (n_val, 256)
            pos_batch_val = [s["pos_idxs"] for s in val_samples]
            val_loss = infonce_loss(val_q, node_emb, pos_batch_val, args.temp, node_weight).item()

        # Recall@K 계산 (K=5, K=15)
        with torch.no_grad():
            logits_val = val_q @ node_emb.T                     # (n_val, N)
            recall_5  = _recall_at_k(logits_val, pos_batch_val, k=5)
            recall_15 = _recall_at_k(logits_val, pos_batch_val, k=15)

        logger.info(
            "epoch %3d | train_loss=%.4f | val_loss=%.4f | R@5=%.3f R@15=%.3f",
            epoch, avg_loss, val_loss, recall_5, recall_15,
        )

        if recall_15 > best_val:
            best_val = recall_15
            torch.save(model.state_dict(), ckpt_dir / f"{args.ckpt_name}_best.pt")
            logger.info("  → best 저장 (val R@15=%.4f)", best_val)

    torch.save(model.state_dict(), ckpt_dir / f"{args.ckpt_name}_final.pt")
    logger.info("학습 완료. best val R@15=%.4f", best_val)


def _recall_at_k(logits: torch.Tensor, pos_idxs: list[list[int]], k: int) -> float:
    """Recall@K: 상위 K 노드 중 최소 1개의 positive가 포함된 비율."""
    hits = 0
    top_k = logits.topk(k, dim=1).indices  # (n_val, k)
    for i, pos in enumerate(pos_idxs):
        if not pos:
            continue
        pos_set = set(pos)
        if any(idx.item() in pos_set for idx in top_k[i]):
            hits += 1
    return hits / len(pos_idxs)


if __name__ == "__main__":
    main()
