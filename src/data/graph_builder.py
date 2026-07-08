"""
src/data/graph_builder.py

9개 법령 KG를 통합하여 단일 이종 그래프(heterogeneous graph)를 구성한다.

노드:
  - article 노드: node_id = {law_id}::{article_number} (6,112개)
  - 노드 피처: text_emb(1024d) + categorical(law_id, law_type, entity_type) + numeric(cross_law_ref_count, law_position_ratio)

엣지 (무향, 양방향으로 저장):
  - INTRA  : 같은 법령 내 두 노드가 공통 triplet subject/object를 공유하는 경우
  - SIBLING: 같은 모법-시행령 쌍 노드 간 cross-law FSC 엣지
  - CROSS  : 서로 다른 법령 간 FSC co-occurrence 엣지

출력 (data/unified_graph/):
  nodes.csv           node_id, law_id, law_type, entity_type, cross_law_ref_count, law_position_ratio, node_idx
  intra_edges.csv     src_idx, dst_idx, shared_count, edge_scope
  cross_edges.csv     src_idx, dst_idx, confidence, edge_scope
  node_emb.pt         Tensor (N, 1024) — 노드 순서는 nodes.csv의 node_idx
  vocab.json          categorical 레이블 → int 인코딩 사전

사용법:
  docker compose run --rm build_edges python src/data/graph_builder.py
  docker compose run --rm build_edges python src/data/graph_builder.py --min_shared 2
"""

import argparse
import json
import logging
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import torch
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

# 모법-시행령 쌍: cross-law 엣지 중 이 관계에 해당하면 SIBLING으로 분류
SIBLING_PAIRS: set[frozenset] = {
    frozenset({"자본시장법", "자본시장법시행령"}),
    frozenset({"지배구조법", "지배구조법시행령"}),
    frozenset({"보험업법", "보험업법시행령"}),
}


# ---------------------------------------------------------------------------
# 헬퍼
# ---------------------------------------------------------------------------

def _make_vocab(series: pd.Series, pad_unknown: bool = True) -> dict[str, int]:
    """Series의 고유 값을 정수로 인코딩하는 사전을 반환한다."""
    vals = ["<UNK>"] if pad_unknown else []
    vals += sorted(series.dropna().unique().tolist())
    return {v: i for i, v in enumerate(vals)}


def _apply_vocab(series: pd.Series, vocab: dict[str, int]) -> pd.Series:
    return series.map(lambda x: vocab.get(str(x), vocab.get("<UNK>", 0)))


# ---------------------------------------------------------------------------
# 노드 테이블 구성
# ---------------------------------------------------------------------------

def build_node_table(data_dir: Path) -> pd.DataFrame:
    """9개 법령 nodes_enriched.csv를 병합하여 통합 노드 테이블을 반환한다."""
    frames = []
    for law_dir in sorted(d for d in data_dir.iterdir() if d.is_dir()):
        p = law_dir / "nodes_enriched.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p, encoding="utf-8-sig")
        df = df[df["article_number"] != "Unknown"]  # 파싱 실패 단편 제거
        # full_text 길이 내림차순 정렬 후 dedup → 가장 긴 텍스트 보존
        df["_txt_len"] = df["full_text"].fillna("").str.len()
        df = (df.sort_values("_txt_len", ascending=False)
                .drop(columns=["_txt_len"])
                .drop_duplicates(subset="article_number", keep="first")
                .reset_index(drop=True))
        frames.append(df)
        logger.info("  노드 로드: %-18s %d rows", df["law_id"].iloc[0], len(df))

    nodes = pd.concat(frames, ignore_index=True)
    nodes = nodes.drop_duplicates(subset="node_id", keep="first").reset_index(drop=True)
    nodes["node_idx"] = nodes.index
    logger.info("통합 노드: %d개", len(nodes))
    return nodes


# ---------------------------------------------------------------------------
# 텍스트 임베딩 로드
# ---------------------------------------------------------------------------

def load_text_embeddings(data_dir: Path, nodes: pd.DataFrame) -> torch.Tensor:
    """
    node_idx 순서에 맞춰 텍스트 임베딩 텐서를 반환한다.
    node_order.txt의 node_id → 임베딩 행을 역방향 매핑하여 정렬.
    """
    node_id_to_emb: dict[str, torch.Tensor] = {}

    for law_dir in sorted(d for d in data_dir.iterdir() if d.is_dir()):
        emb_path   = law_dir / "text_embeddings.pt"
        order_path = law_dir / "text_embeddings.node_order.txt"
        if not emb_path.exists() or not order_path.exists():
            continue
        embs     = torch.load(emb_path, weights_only=True)           # (N, 1024)
        node_ids = order_path.read_text(encoding="utf-8").strip().split("\n")
        for nid, emb in zip(node_ids, embs):
            node_id_to_emb[nid] = emb

    dim = next(iter(node_id_to_emb.values())).shape[0]
    result = torch.zeros(len(nodes), dim)
    missing = 0
    for _, row in nodes.iterrows():
        nid = row["node_id"]
        if nid in node_id_to_emb:
            result[row["node_idx"]] = node_id_to_emb[nid]
        else:
            missing += 1

    if missing:
        logger.warning("임베딩 없는 노드: %d개 (0벡터로 채움)", missing)
    logger.info("텍스트 임베딩 로드 완료: shape=%s", tuple(result.shape))
    return result


# ---------------------------------------------------------------------------
# Intra-law 엣지 구성 (공유 triplet entity 기반)
# ---------------------------------------------------------------------------

def build_intra_edges(data_dir: Path, node_id_to_idx: dict[str, int], min_shared: int) -> pd.DataFrame:
    """
    같은 법령 내 두 노드가 공통 triplet subject 또는 object를 공유하면 엣지를 생성한다.
    shared_count >= min_shared 인 쌍만 포함.
    """
    rows = []

    for law_dir in sorted(d for d in data_dir.iterdir() if d.is_dir()):
        p = law_dir / "triplets_enriched.csv"
        if not p.exists():
            continue
        trips = pd.read_csv(p, encoding="utf-8-sig")

        # 엔티티 → 해당 article 노드 집합
        entity_to_nodes: dict[str, set[str]] = defaultdict(set)
        for _, row in trips.iterrows():
            nid = row.get("src_node_id")
            if pd.isna(nid) or nid not in node_id_to_idx:
                continue
            for col in ("subject", "object"):
                val = str(row.get(col, "")).strip()
                if val and val != "nan":
                    entity_to_nodes[val].add(nid)

        # 공유 엔티티 수 집계
        pair_count: dict[tuple[str, str], int] = defaultdict(int)
        for entity, nids in entity_to_nodes.items():
            if len(nids) < 2:
                continue
            for n1, n2 in combinations(sorted(nids), 2):
                pair_count[(n1, n2)] += 1

        law_id = trips["law_id"].iloc[0] if len(trips) > 0 else "?"
        valid = sum(1 for cnt in pair_count.values() if cnt >= min_shared)
        logger.info("  INTRA %-18s : %d 쌍 (min_shared=%d 이상: %d)", law_id, len(pair_count), min_shared, valid)

        for (n1, n2), cnt in pair_count.items():
            if cnt < min_shared:
                continue
            rows.append({
                "src_node_id": n1, "dst_node_id": n2,
                "src_idx": node_id_to_idx[n1], "dst_idx": node_id_to_idx[n2],
                "shared_count": cnt,
                "edge_scope": "INTRA",
            })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Cross-law 엣지 구성
# ---------------------------------------------------------------------------

def build_cross_edges(
    cross_csvs: list[Path],
    node_id_to_idx: dict[str, int],
) -> pd.DataFrame:
    """
    cross_law_edges.csv 및 citation_edges.csv를 로드하여 통합한다.
    같은 노드 쌍이 여러 소스에 있으면 co_occurrence 합산, confidence 재정규화.
    """
    # 소스 파일 전부 로드
    frames = []
    for p in cross_csvs:
        if p.exists():
            frames.append(pd.read_csv(p, encoding="utf-8-sig"))
            logger.info("  엣지 소스 로드: %-35s %d행", p.name, len(frames[-1]))
        else:
            logger.warning("  엣지 소스 없음 (건너뜀): %s", p)
    if not frames:
        return pd.DataFrame()

    raw = pd.concat(frames, ignore_index=True)

    # 노드 존재 확인 + 정규화 키 (src < dst 보장)
    rows = []
    missing = 0
    for _, r in raw.iterrows():
        src, dst = r["src_node_id"], r["dst_node_id"]
        if src not in node_id_to_idx or dst not in node_id_to_idx:
            missing += 1
            continue
        if src > dst:
            src, dst = dst, src
        rows.append({
            "src_node_id": src, "dst_node_id": dst,
            "co_occurrence": int(r.get("co_occurrence", 1)),
        })

    logger.info("Cross-law 엣지: %d → (노드 미매핑 %d개 제외)", len(raw), missing)

    merged = (
        pd.DataFrame(rows)
        .groupby(["src_node_id", "dst_node_id"], as_index=False)["co_occurrence"]
        .sum()
    )

    max_co = merged["co_occurrence"].max()
    merged["confidence"] = (merged["co_occurrence"] / max_co).clip(0, 1)

    result_rows = []
    for _, r in merged.iterrows():
        src, dst = r["src_node_id"], r["dst_node_id"]
        l1, l2 = src.split("::")[0], dst.split("::")[0]
        scope = "SIBLING" if frozenset({l1, l2}) in SIBLING_PAIRS else "CROSS"
        result_rows.append({
            "src_node_id": src, "dst_node_id": dst,
            "src_idx": node_id_to_idx[src], "dst_idx": node_id_to_idx[dst],
            "confidence": round(r["confidence"], 4),
            "co_occurrence": int(r["co_occurrence"]),
            "edge_scope": scope,
        })

    df_out = pd.DataFrame(result_rows)
    if len(df_out) > 0:
        for scope, grp in df_out.groupby("edge_scope"):
            logger.info("  %s: %d엣지", scope, len(grp))
    logger.info("통합 cross-law 엣지: %d (고유 쌍 기준)", len(df_out))
    return df_out


# ---------------------------------------------------------------------------
# 메인
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="통합 멀티 법령 그래프 구성")
    parser.add_argument("--data_dir",   default="./data")
    parser.add_argument("--out_dir",    default="./data/unified_graph")
    parser.add_argument("--min_shared", type=int, default=1, help="intra-law 엣지 최소 공유 엔티티 수")
    parser.add_argument("--no_intra",   action="store_true", help="intra-law 엣지 없이 cross-law 엣지만 사용")
    parser.add_argument("--force",      action="store_true")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir  = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if (out_dir / "nodes.csv").exists() and not args.force:
        logger.info("이미 존재: %s (--force로 재생성)", out_dir)
        return

    # 1. 노드 테이블
    logger.info("\n=== 1. 노드 테이블 구성 ===")
    nodes = build_node_table(data_dir)

    # Categorical vocab
    law_id_vocab    = _make_vocab(nodes["law_id"],    pad_unknown=False)
    law_type_vocab  = _make_vocab(nodes["law_type"],  pad_unknown=True)
    entity_type_vocab = _make_vocab(nodes["entity_type"], pad_unknown=True)

    nodes["law_id_enc"]      = _apply_vocab(nodes["law_id"],      law_id_vocab)
    nodes["law_type_enc"]    = _apply_vocab(nodes["law_type"],    law_type_vocab)
    nodes["entity_type_enc"] = _apply_vocab(nodes["entity_type"], entity_type_vocab)

    vocab = {
        "law_id":      law_id_vocab,
        "law_type":    law_type_vocab,
        "entity_type": entity_type_vocab,
    }
    (out_dir / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")

    save_cols = ["node_id", "law_id", "law_type", "entity_type",
                 "cross_law_ref_count", "law_position_ratio",
                 "law_id_enc", "law_type_enc", "entity_type_enc", "node_idx",
                 "full_text"]
    nodes[save_cols].to_csv(out_dir / "nodes.csv", index=False, encoding="utf-8-sig")
    logger.info("nodes.csv 저장 완료: %d 노드", len(nodes))

    node_id_to_idx = dict(zip(nodes["node_id"], nodes["node_idx"]))

    # 2. 텍스트 임베딩
    logger.info("\n=== 2. 텍스트 임베딩 ===")
    node_emb = load_text_embeddings(data_dir, nodes)
    torch.save(node_emb, out_dir / "node_emb.pt")
    logger.info("node_emb.pt 저장 완료: %s", tuple(node_emb.shape))

    # 3. Intra-law 엣지
    if args.no_intra:
        logger.info("\n=== 3. Intra-law 엣지 건너뜀 (--no_intra) ===")
        intra_df = pd.DataFrame(columns=["src_node_id","dst_node_id","src_idx","dst_idx","shared_count","edge_scope"])
    else:
        logger.info("\n=== 3. Intra-law 엣지 구성 (min_shared=%d) ===", args.min_shared)
        intra_df = build_intra_edges(data_dir, node_id_to_idx, args.min_shared)
    intra_df.to_csv(out_dir / "intra_edges.csv", index=False, encoding="utf-8-sig")
    logger.info("intra_edges.csv 저장 완료: %d 엣지", len(intra_df))

    # 4. Cross-law 엣지 (키워드 co-occurrence + 직접 조문 인용 병합)
    logger.info("\n=== 4. Cross-law 엣지 구성 ===")
    cross_sources = [
        data_dir / "cross_law_edges.csv",    # 키워드 co-occurrence 기반
        data_dir / "citation_edges.csv",     # 직접 조문 인용 기반
    ]
    cross_df = build_cross_edges(cross_sources, node_id_to_idx)
    cross_df.to_csv(out_dir / "cross_edges.csv", index=False, encoding="utf-8-sig")
    logger.info("cross_edges.csv 저장 완료: %d 엣지", len(cross_df))

    # 5. 통계 요약
    stats = {
        "n_nodes":        int(len(nodes)),
        "n_laws":         int(nodes["law_id"].nunique()),
        "n_intra_edges":  int(len(intra_df)),
        "n_cross_edges":  int(len(cross_df)),
        "n_sibling_edges": int((cross_df["edge_scope"] == "SIBLING").sum()) if len(cross_df) > 0 else 0,
        "emb_dim":        int(node_emb.shape[1]),
        "law_node_counts": nodes["law_id"].value_counts().to_dict(),
    }
    (out_dir / "graph_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    logger.info("\n=== 통합 그래프 요약 ===")
    logger.info("  노드 수      : %d", stats["n_nodes"])
    logger.info("  법령 수      : %d", stats["n_laws"])
    logger.info("  INTRA 엣지   : %d", stats["n_intra_edges"])
    logger.info("  SIBLING 엣지 : %d", stats["n_sibling_edges"])
    logger.info("  CROSS 엣지   : %d", stats["n_cross_edges"] - stats["n_sibling_edges"])
    logger.info("  임베딩 차원  : %d", stats["emb_dim"])
    logger.info("\n  법령별 노드 수:")
    for law, cnt in sorted(stats["law_node_counts"].items(), key=lambda x: -x[1]):
        logger.info("    %-20s %d", law, cnt)


if __name__ == "__main__":
    main()
