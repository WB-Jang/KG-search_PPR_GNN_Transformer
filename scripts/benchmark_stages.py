"""
scripts/benchmark_stages.py

Stage 1 vs Stage 2를 동일 테스트셋(FSC Q&A 기반)으로 비교 벤치마크한다.

테스트셋: data/retrieval_pairs.jsonl 중 마지막 20% (seed=42 shuffle 후)
         → Stage 2 학습에 미포함된 데이터 (train_retrieval.py와 동일 split 로직)

지표:
  Recall@K  : 상위 K 중 positive 1개 이상 포함 비율
  MRR@K     : 첫 번째 positive의 역순위 평균 (K까지만)

Stage 1 플로우:
  질의요지 → BGE-m3 → 원본 노드 임베딩 cosine → 시드노드 1개 선택
           → HGT 임베딩 cosine similarity → Top-K

Stage 2 플로우:
  질의요지 → BGE-m3 → QueryEncoder(MLP) → HGT 임베딩 cosine similarity → Top-K

실행:
  docker compose run --rm dev python scripts/benchmark_stages.py
"""

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.models.query_encoder import QueryEncoder

TEST_PATH    = Path("data/test_pairs.jsonl")   # 사전 분리된 고정 test set
GRAPH_DIR    = Path("data/unified_graph")
CKPT_DIR1    = Path("checkpoints")        # Stage 1: HGT node embeddings
CKPT_DIR2    = Path("checkpoints_stage2") # Stage 2: QueryEncoder
DATA_DIR     = Path("data")

Ks           = [1, 5, 10, 15, 30]


# ── 데이터 로드 ───────────────────────────────────────────────────────────────

def load_pairs(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


# ── 임베딩 로드 ───────────────────────────────────────────────────────────────

def load_embeddings():
    """HGT 노드 임베딩, BGE-m3 원본 임베딩, 노드 테이블을 로드한다."""
    nodes = pd.read_csv(GRAPH_DIR / "nodes.csv", encoding="utf-8-sig")
    node_id_to_idx = dict(zip(nodes["node_id"], nodes["node_idx"]))

    hgt_emb = torch.load(CKPT_DIR1 / "node_embeddings_best.pt", weights_only=True)
    hgt_emb = F.normalize(hgt_emb, dim=-1)  # (N, 256)

    raw_emb = torch.load(DATA_DIR / "unified_graph" / "node_emb.pt", weights_only=True)
    raw_emb = F.normalize(raw_emb, dim=-1)  # (N, 1024)

    return nodes, node_id_to_idx, hgt_emb, raw_emb


def load_bge_m3(device: str):
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained("BAAI/bge-m3")
    mdl = AutoModel.from_pretrained("BAAI/bge-m3", use_safetensors=True).to(device)
    mdl.eval()
    for p in mdl.parameters():
        p.requires_grad_(False)
    return tok, mdl


@torch.no_grad()
def encode_texts(texts: list[str], tok, mdl, device: str, batch: int = 32) -> torch.Tensor:
    """texts → (N, 1024) L2-norm CLS"""
    out = []
    for i in range(0, len(texts), batch):
        chunk = texts[i : i + batch]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
        h = mdl(**enc).last_hidden_state[:, 0, :].float()
        out.append(F.normalize(h, dim=-1).cpu())
    return torch.cat(out, dim=0)


# ── 지표 계산 ─────────────────────────────────────────────────────────────────

def recall_at_k(ranked: list[int], positives: set[int], k: int) -> float:
    if not positives:
        return 0.0
    # K개 안의 정답 개수 / 전체 정답 개수
    hits = sum(1 for r in ranked[:k] if r in positives)
    return float(hits) / len(positives)

def mrr_at_k(ranked: list[int], positives: set[int], k: int) -> float:
    for i, r in enumerate(ranked[:k], 1):
        if r in positives:
            return 1.0 / i
    return 0.0


def evaluate(
    queries_bge: torch.Tensor,     # (Q, 1024)
    pos_idxs_list: list[list[int]],
    hgt_emb: torch.Tensor,         # (N, 256)
    stage1_seeds: list[int],       # seed node idx per query (Stage 1)
    qe: QueryEncoder | None,       # Stage 2 model (None → skip stage2)
    ks: list[int],
) -> dict:
    """두 단계 모두를 평가하여 지표 dict를 반환한다."""

    # Stage 2 query embeddings
    if qe is not None:
        qe.eval()
        with torch.no_grad():
            q_embs_s2 = qe(queries_bge)  # (Q, 256) CPU

    results = {
        "stage1": {k: [] for k in ks},
        "stage1_mrr": {k: [] for k in ks},
    }
    if qe is not None:
        results["stage2"] = {k: [] for k in ks}
        results["stage2_mrr"] = {k: [] for k in ks}

    max_k = max(ks)

    for i, pos_list in enumerate(pos_idxs_list):
        if not pos_list:
            continue
        pos_set = set(pos_list)

        # Stage 1: cosine sim from seed node
        seed_emb = hgt_emb[stage1_seeds[i]].unsqueeze(0)    # (1, 256)
        sims1 = (seed_emb @ hgt_emb.T).squeeze(0)
        sims1[stage1_seeds[i]] = -1.0                        # 자기 자신 제외
        ranked1 = sims1.topk(max_k).indices.tolist()

        for k in ks:
            results["stage1"][k].append(recall_at_k(ranked1, pos_set, k))
            results["stage1_mrr"][k].append(mrr_at_k(ranked1, pos_set, k))

        # Stage 2: QueryEncoder → cosine
        if qe is not None:
            q_e = q_embs_s2[i].unsqueeze(0)                 # (1, 256)
            sims2 = (q_e @ hgt_emb.T).squeeze(0)
            ranked2 = sims2.topk(max_k).indices.tolist()

            for k in ks:
                results["stage2"][k].append(recall_at_k(ranked2, pos_set, k))
                results["stage2_mrr"][k].append(mrr_at_k(ranked2, pos_set, k))

    # 평균
    agg = {}
    for stage in [s for s in results if not s.endswith("_mrr")]:
        mrr_key = stage + "_mrr"
        agg[stage] = {}
        for k in ks:
            agg[stage][f"R@{k}"] = sum(results[stage][k]) / max(len(results[stage][k]), 1)
            agg[stage][f"MRR@{k}"] = sum(results[mrr_key][k]) / max(len(results[mrr_key][k]), 1)

    return agg


# ── 메인 ─────────────────────────────────────────────────────────────────────

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    # 데이터 (사전 분리된 고정 test set)
    test_pairs = load_pairs(TEST_PATH)
    print(f"테스트: {len(test_pairs)}")

    nodes, node_id_to_idx, hgt_emb, raw_emb = load_embeddings()
    print(f"HGT emb: {tuple(hgt_emb.shape)}, BGE-m3 raw emb: {tuple(raw_emb.shape)}")

    # BGE-m3 로드 → 쿼리 인코딩
    print("BGE-m3 로드 및 쿼리 인코딩...")
    tok, bge = load_bge_m3(device)
    queries_text = [p["query"] for p in test_pairs]
    queries_bge  = encode_texts(queries_text, tok, bge, device)  # (Q, 1024) CPU
    del bge
    if device == "cuda":
        torch.cuda.empty_cache()

    # positive 인덱스 목록
    pos_idxs_list = []
    for p in test_pairs:
        idxs = [node_id_to_idx[n] for n in p["positives"] if n in node_id_to_idx]
        pos_idxs_list.append(idxs)

    # Stage 1 시드 결정: 질의요지 BGE-m3 → 원본 임베딩에서 가장 가까운 노드
    print("Stage 1 시드 결정 (BGE-m3 → raw node emb)...")
    raw_emb_cpu = raw_emb.cpu()
    sims_seed = queries_bge @ raw_emb_cpu.T  # (Q, N)
    stage1_seeds = sims_seed.argmax(dim=1).tolist()  # (Q,)

    # Stage 2 QueryEncoder 로드
    qe_path = CKPT_DIR2 / "query_encoder_best.pt"
    if not qe_path.exists():
        qe_path = CKPT_DIR2 / "query_encoder_final.pt"
    if qe_path.exists():
        qe = QueryEncoder(hidden_dim=hgt_emb.size(1))
        qe.load_state_dict(torch.load(qe_path, weights_only=True, map_location="cpu"))
        qe.eval()
        print(f"QueryEncoder 로드: {qe_path}")
    else:
        qe = None
        print("QueryEncoder 없음 → Stage 2 건너뜀")

    # 평가
    print("\n평가 중...")
    agg = evaluate(queries_bge, pos_idxs_list, hgt_emb, stage1_seeds, qe, Ks)

    # 출력
    header = f"{'지표':<12}" + "".join(f"{'K='+str(k):>10}" for k in Ks)
    print(f"\n{'='*70}")
    print(f"테스트 쌍: {len(test_pairs)}개 (positive 있음: {sum(1 for p in pos_idxs_list if p)}개)")
    print(f"{'='*70}")

    for stage_label, stage_key in [("Stage 1 (시드→HGT)", "stage1"), ("Stage 2 (QueryEncoder)", "stage2")]:
        if stage_key not in agg:
            continue
        print(f"\n── {stage_label} ──")
        print(header)
        for metric in ["R", "MRR"]:
            row = f"{metric+'@K':<12}"
            for k in Ks:
                val = agg[stage_key].get(f"{metric}@{k}", 0.0)
                row += f"{val:>10.3f}"
            print(row)

    print(f"\n{'='*70}")
    if "stage1" in agg and "stage2" in agg:
        print("\n── 개선률 (Stage 2 - Stage 1) ──")
        print(header)
        for metric in ["R", "MRR"]:
            row = f"Δ{metric+'@K':<11}"
            for k in Ks:
                d = agg["stage2"].get(f"{metric}@{k}", 0) - agg["stage1"].get(f"{metric}@{k}", 0)
                row += f"{d:>+10.3f}"
            print(row)


if __name__ == "__main__":
    main()
