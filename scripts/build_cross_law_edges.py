"""
scripts/build_cross_law_edges.py

FSC Q&A co-occurrence 기반으로 법령 간(cross-law) 엣지를 생성한다.

전략:
  1. 2개 이상의 KG 내 법령이 언급된 FSC Q&A 행 필터링
  2. 각 행의 연관키워드 → BGE-m3 임베딩 → 가장 유사한 KG 노드 매핑 (임계값 0.6)
  3. 다른 법령 소속 노드 쌍의 co-occurrence 횟수 집계
  4. 결과 저장: data/cross_law_edges.csv

출력 컬럼:
  src_node_id       {law_id}::{article_number}
  dst_node_id       {law_id}::{article_number}  (src와 다른 법령)
  co_occurrence     동일 Q&A에서 함께 등장한 횟수
  confidence        co_occurrence / max_co_occurrence ∈ (0, 1]
  relation_category FSC_COOCCURRENCE

사용법:
  docker compose run --rm build_edges
  docker compose run --rm build_edges --threshold 0.5 --min_co 2
  docker compose run --rm build_edges --force
"""

import argparse
import json
import logging
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import torch
import torch.nn.functional as F
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

BGE_MODEL = "BAAI/bge-m3"

# FSC 법령명 → KG law_id 정규화
FSC_TO_LAWID: dict[str, str] = {
    "자본시장법":                          "자본시장법",
    "자본시장법 시행령":                   "자본시장법시행령",
    "자본시장과 금융투자업에 관한 법률":   "자본시장법",
    "자본시장과 금융투자업에 관한 법률 시행령": "자본시장법시행령",
    "보험업법":                            "보험업법",
    "신용정보법":                          "신용정보법",
    "신용정보의 이용 및 보호에 관한 법률": "신용정보법",
    "전자금융거래법":                      "전자금융거래법",
    "여신전문금융업법":                    "여신전문금융업법",
    "금융투자업규정":                      "금융투자업규정",
    "지배구조법":                          "지배구조법",
    "지배구조법 시행령":                   "지배구조법시행령",
    "금융회사의 지배구조에 관한 법률":             "지배구조법",
    "금융회사의 지배구조에 관한 법률 시행령":      "지배구조법시행령",
}

# 키워드에서 제거할 법령명 집합 (개념 키워드가 아님)
_LAW_NAME_KWS: set[str] = set(FSC_TO_LAWID.keys()) | set(FSC_TO_LAWID.values())


# ---------------------------------------------------------------------------
# 테스트셋 누수 방지: test 질의(질의요지)에 해당하는 FSC 행 제외
# ---------------------------------------------------------------------------

def _norm_query(s: str) -> str:
    """공백 정규화 — test_pairs의 query와 FSC 질의요지를 동일 기준으로 매칭."""
    return " ".join(str(s).split()).strip()


def load_excluded_queries(path: Path) -> set[str]:
    """test_pairs.jsonl의 query를 정규화하여 제외 집합으로 반환."""
    qs: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            qs.add(_norm_query(json.loads(line)["query"]))
        except Exception:
            continue
    return qs


# ---------------------------------------------------------------------------
# 1. 노드 임베딩 로드
# ---------------------------------------------------------------------------

def load_all_embeddings(data_dir: Path) -> tuple[torch.Tensor, list[str]]:
    all_embs, all_node_ids = [], []
    for law_dir in sorted(d for d in data_dir.iterdir() if d.is_dir()):
        emb_path   = law_dir / "text_embeddings.pt"
        order_path = law_dir / "text_embeddings.node_order.txt"
        if not emb_path.exists() or not order_path.exists():
            continue
        embs     = torch.load(emb_path, weights_only=True)
        node_ids = order_path.read_text(encoding="utf-8").strip().split("\n")
        assert embs.shape[0] == len(node_ids)
        all_embs.append(embs)
        all_node_ids.extend(node_ids)
        logger.info("  로드: %-55s %d nodes", law_dir.name[:55], len(node_ids))
    return torch.cat(all_embs, dim=0), all_node_ids


# ---------------------------------------------------------------------------
# 2. 키워드 임베딩
# ---------------------------------------------------------------------------

def embed_keywords(keywords: list[str], device: str) -> torch.Tensor:
    from transformers import AutoTokenizer, AutoModel

    logger.info("BGE-m3 로드 (키워드 임베딩)...")
    tokenizer = AutoTokenizer.from_pretrained(BGE_MODEL)
    model = AutoModel.from_pretrained(BGE_MODEL, use_safetensors=True).to(device)
    model.eval()

    BATCH = 128
    all_embs: list[torch.Tensor] = []
    with torch.no_grad():
        for i in range(0, len(keywords), BATCH):
            batch = keywords[i : i + BATCH]
            enc = tokenizer(
                batch, return_tensors="pt", padding=True,
                truncation=True, max_length=64,
            ).to(device)
            out = model(**enc)
            emb = F.normalize(out.last_hidden_state[:, 0, :], dim=-1)
            all_embs.append(emb.cpu().float())
            logger.info("  %d / %d keywords", min(i + BATCH, len(keywords)), len(keywords))

    return torch.cat(all_embs, dim=0)


# ---------------------------------------------------------------------------
# 3. 키워드 → KG 노드 매핑
# ---------------------------------------------------------------------------

def map_keywords_to_nodes(
    kw_embs: torch.Tensor,
    keywords: list[str],
    all_embs: torch.Tensor,
    all_node_ids: list[str],
    threshold: float,
) -> dict[str, str | None]:
    sims = kw_embs @ all_embs.T          # (N_kw, N_nodes)
    best_sims, best_idxs = sims.max(dim=1)

    mapping: dict[str, str | None] = {}
    for kw, sim, idx in zip(keywords, best_sims.tolist(), best_idxs.tolist()):
        mapping[kw] = all_node_ids[idx] if sim >= threshold else None

    matched = sum(1 for v in mapping.values() if v is not None)
    logger.info("키워드 → 노드 매핑: %d / %d 성공 (임계값=%.2f)", matched, len(keywords), threshold)
    return mapping


# ---------------------------------------------------------------------------
# 4. Cross-law 엣지 생성
# ---------------------------------------------------------------------------

def build_cross_law_edges(
    fsc_path: Path,
    kw_to_node: dict[str, str | None],
    exclude_qj: set[str] | None = None,
) -> pd.DataFrame:
    df = pd.read_csv(fsc_path, encoding="utf-8-sig")
    co_count: dict[tuple[str, str], int] = defaultdict(int)
    n_excluded = 0

    for _, row in df.iterrows():
        # 테스트셋 누수 방지: test 질의 행은 co-occurrence 집계에서 제외
        if exclude_qj and _norm_query(row.get("질의요지", "")) in exclude_qj:
            n_excluded += 1
            continue

        # 해당 행에서 KG 내 법령이 2개 이상인지 확인
        laws_raw = str(row.get("법령집합", "")).split("|")
        kg_laws = {FSC_TO_LAWID[l.strip()] for l in laws_raw if l.strip() in FSC_TO_LAWID}
        if len(kg_laws) < 2:
            continue

        # 법령명 키워드 제외 후 노드 매핑
        keywords = [kw.strip() for kw in str(row.get("연관키워드집합", "")).split("|")]
        nodes = [
            kw_to_node[kw]
            for kw in keywords
            if kw and kw not in _LAW_NAME_KWS and kw in kw_to_node and kw_to_node[kw] is not None
        ]

        if len(nodes) < 2:
            continue

        # 서로 다른 법령 노드 쌍만 카운트 (양방향 통합)
        for n1, n2 in combinations(nodes, 2):
            if n1.split("::")[0] != n2.split("::")[0]:
                key = (min(n1, n2), max(n1, n2))
                co_count[key] += 1

    if exclude_qj:
        logger.info("test 질의 제외: %d행 스킵", n_excluded)
    logger.info("고유 cross-law 노드 쌍: %d", len(co_count))
    if not co_count:
        return pd.DataFrame(columns=["src_node_id", "dst_node_id", "co_occurrence", "confidence", "relation_category"])

    max_cnt = max(co_count.values())
    rows = [
        {
            "src_node_id":       src,
            "dst_node_id":       dst,
            "co_occurrence":     cnt,
            "confidence":        round(cnt / max_cnt, 4),
            "relation_category": "FSC_COOCCURRENCE",
        }
        for (src, dst), cnt in sorted(co_count.items(), key=lambda x: -x[1])
    ]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 메인
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="FSC co-occurrence 기반 cross-law 엣지 생성")
    parser.add_argument("--data_dir",  default="./data")
    parser.add_argument("--threshold", type=float, default=0.6, help="키워드→노드 매핑 최소 유사도")
    parser.add_argument("--min_co",    type=int,   default=1,   help="최소 co-occurrence 필터 (기본 1)")
    parser.add_argument("--exclude_queries", default=None,
                        help="test 질의(jsonl)에 해당하는 FSC 행을 cross-edge 집계에서 제외 (누수 방지)")
    parser.add_argument("--force",     action="store_true",     help="기존 결과 덮어쓰기")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_path = data_dir / "cross_law_edges.csv"

    if out_path.exists() and not args.force:
        logger.info("이미 존재: %s  (--force로 덮어쓰기)", out_path)
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("device: %s | threshold: %.2f | min_co: %d", device, args.threshold, args.min_co)

    # 테스트셋 누수 방지: 제외할 test 질의 로드
    exclude_qj: set[str] | None = None
    if args.exclude_queries:
        exclude_qj = load_excluded_queries(Path(args.exclude_queries))
        logger.info("누수 방지: test 질의 %d개 로드 (%s) → cross-edge 집계에서 제외",
                    len(exclude_qj), args.exclude_queries)

    # 1. 노드 임베딩 로드
    logger.info("\n=== 1. 노드 임베딩 로드 ===")
    all_embs, all_node_ids = load_all_embeddings(data_dir)
    logger.info("총 %d 노드  emb shape=%s", len(all_node_ids), tuple(all_embs.shape))
    all_embs = all_embs.to(device)

    # 2. FSC multi-law 행에서 고유 키워드 수집
    logger.info("\n=== 2. FSC 키워드 수집 ===")
    fsc_path = data_dir / "fsc_combined_5axis_v2.csv"
    df = pd.read_csv(fsc_path, encoding="utf-8-sig")

    unique_kws: set[str] = set()
    n_multi_law = 0
    for _, row in df.iterrows():
        if exclude_qj and _norm_query(row.get("질의요지", "")) in exclude_qj:
            continue
        laws_raw = str(row.get("법령집합", "")).split("|")
        kg_laws = {FSC_TO_LAWID[l.strip()] for l in laws_raw if l.strip() in FSC_TO_LAWID}
        if len(kg_laws) < 2:
            continue
        n_multi_law += 1
        for kw in str(row.get("연관키워드집합", "")).split("|"):
            kw = kw.strip()
            if kw and kw not in _LAW_NAME_KWS:
                unique_kws.add(kw)

    logger.info("multi-law 행: %d건  고유 개념 키워드: %d개", n_multi_law, len(unique_kws))

    # 3. 키워드 임베딩
    logger.info("\n=== 3. 키워드 임베딩 ===")
    kw_list = sorted(unique_kws)
    kw_embs = embed_keywords(kw_list, device).to(device)

    # 4. 키워드 → 노드 매핑
    logger.info("\n=== 4. 키워드 → 노드 매핑 ===")
    kw_to_node = map_keywords_to_nodes(kw_embs, kw_list, all_embs, all_node_ids, args.threshold)

    # 매핑 샘플 출력
    sample = [(kw, nid) for kw, nid in kw_to_node.items() if nid is not None][:15]
    logger.info("매핑 샘플:")
    for kw, nid in sample:
        logger.info("  %-20s → %s", kw, nid)

    # 5. Cross-law 엣지 생성
    logger.info("\n=== 5. Cross-law 엣지 생성 ===")
    edges_df = build_cross_law_edges(fsc_path, kw_to_node, exclude_qj)

    if args.min_co > 1 and len(edges_df) > 0:
        before = len(edges_df)
        edges_df = edges_df[edges_df["co_occurrence"] >= args.min_co].reset_index(drop=True)
        logger.info("min_co=%d 필터: %d → %d 엣지", args.min_co, before, len(edges_df))

    edges_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    logger.info("\n저장 완료: %s  (%d cross-law 엣지)", out_path, len(edges_df))

    if len(edges_df) == 0:
        logger.warning("cross-law 엣지가 없습니다. threshold를 낮추거나 데이터를 확인하세요.")
        return

    # 요약
    logger.info("\n=== 상위 20 cross-law 엣지 ===")
    for _, r in edges_df.head(20).iterrows():
        logger.info("  [%2d] %s  ↔  %s", r["co_occurrence"], r["src_node_id"], r["dst_node_id"])

    law_pair_cnt: dict[tuple[str, str], int] = defaultdict(int)
    for _, r in edges_df.iterrows():
        l1 = r["src_node_id"].split("::")[0]
        l2 = r["dst_node_id"].split("::")[0]
        law_pair_cnt[(min(l1, l2), max(l1, l2))] += 1

    logger.info("\n=== 법령 쌍 별 엣지 수 ===")
    for (l1, l2), cnt in sorted(law_pair_cnt.items(), key=lambda x: -x[1]):
        logger.info("  %-22s ↔ %-22s : %d", l1, l2, cnt)


if __name__ == "__main__":
    main()
