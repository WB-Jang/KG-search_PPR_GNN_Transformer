"""
src/inference/pipeline.py

학습된 HGT 임베딩으로 seed 노드 → Top-K 유사 노드를 찾는다.

── Stage 1 (키워드/시드 기반) ──────────────────────────────────────────────
  docker compose run --rm dev python src/inference/pipeline.py \
      --seed "자본시장법::제3조" --top_k 15

  # 키워드로 seed 검색 (BGE-m3 기반)
  docker compose run --rm dev python src/inference/pipeline.py \
      --keyword "준법감시인" --top_k 15

  # seed 법령 내 노드 목록 확인
  docker compose run --rm dev python src/inference/pipeline.py \
      --list_law 지배구조법

── Stage 2 (질의 직접 검색) ────────────────────────────────────────────────
  docker compose run --rm dev python src/inference/pipeline.py \
      --query "준법감시인의 자격요건은 무엇인가?" --top_k 15 --cross_only
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)


def load_index(graph_dir: Path, ckpt_dir: Path):
    """노드 테이블 + 임베딩을 로드한다."""
    nodes = pd.read_csv(graph_dir / "nodes.csv", encoding="utf-8-sig")
    emb_path = ckpt_dir / "node_embeddings_best.pt"
    if not emb_path.exists():
        emb_path = ckpt_dir / "node_embeddings_final.pt"
        logger.warning("node_embeddings_best.pt 없음, final 사용")
    emb = torch.load(emb_path, weights_only=True)   # (N, 256)
    emb = F.normalize(emb, dim=-1)

    node_id_to_idx = dict(zip(nodes["node_id"], nodes["node_idx"]))
    logger.info("인덱스 로드: %d 노드, emb=%s", len(nodes), tuple(emb.shape))
    return nodes, emb, node_id_to_idx


def keyword_to_seed(keyword: str, graph_dir: Path, nodes: pd.DataFrame, device: str = "cpu") -> str:
    """
    키워드를 BGE-m3로 임베딩하여 가장 유사한 노드 node_id를 반환한다.
    node_emb.pt (BGE-m3 임베딩)와 cosine similarity로 매칭.
    """
    from transformers import AutoTokenizer, AutoModel

    # 원본 BGE-m3 임베딩 로드 (학습된 HGT 임베딩이 아닌 원본)
    raw_emb = torch.load(graph_dir / "node_emb.pt", weights_only=True)  # (N, 1024)
    raw_emb = F.normalize(raw_emb, dim=-1)

    logger.info("BGE-m3 로드 (키워드 임베딩)...")
    tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-m3")
    model = AutoModel.from_pretrained("BAAI/bge-m3", use_safetensors=True).to(device)
    model.eval()
    with torch.no_grad():
        enc = tokenizer([keyword], return_tensors="pt", padding=True, truncation=True, max_length=64).to(device)
        out = model(**enc)
        kw_emb = F.normalize(out.last_hidden_state[:, 0, :].cpu().float(), dim=-1)  # (1, 1024)

    sims = (kw_emb @ raw_emb.T).squeeze(0)   # (N,)
    best_idx = sims.argmax().item()
    best_sim  = sims[best_idx].item()
    best_nid  = nodes.iloc[best_idx]["node_id"]
    logger.info("키워드 '%s' → %s (cos=%.3f)", keyword, best_nid, best_sim)
    return best_nid


def retrieve(
    seed_node_id: str,
    nodes: pd.DataFrame,
    emb: torch.Tensor,
    node_id_to_idx: dict,
    top_k: int = 15,
    exclude_same_law: bool = False,
) -> pd.DataFrame:
    """seed 노드와 가장 유사한 Top-K 노드를 반환한다."""
    if seed_node_id not in node_id_to_idx:
        logger.error("노드 없음: %s", seed_node_id)
        return pd.DataFrame()

    seed_idx = node_id_to_idx[seed_node_id]
    seed_law = seed_node_id.split("::")[0]
    seed_emb = emb[seed_idx].unsqueeze(0)             # (1, 256)

    sims = (seed_emb @ emb.T).squeeze(0)              # (N,)
    sims[seed_idx] = -1.0                              # 자기 자신 제외

    if exclude_same_law:
        same_law_mask = nodes["law_id"] == seed_law
        sims[same_law_mask.values] = -1.0

    top_idxs = sims.topk(top_k).indices.tolist()
    result = nodes.iloc[top_idxs].copy()
    result["similarity"] = [sims[i].item() for i in top_idxs]
    cols = ["node_id", "law_id", "law_type", "similarity"]
    if "full_text" in nodes.columns:
        cols.append("full_text")
    return result[cols]


def build_output(seed_node_id: str, result: pd.DataFrame, nodes: pd.DataFrame) -> dict[str, Any]:
    """결과를 JSON 직렬화 가능한 dict로 반환한다."""
    seed_law = seed_node_id.split("::")[0]
    seed_row = nodes[nodes["node_id"] == seed_node_id]
    seed_text = ""
    if len(seed_row) > 0 and "full_text" in seed_row.columns:
        seed_text = str(seed_row.iloc[0].get("full_text", "") or "")

    articles = []
    for rank, (_, row) in enumerate(result.iterrows(), 1):
        full_text = str(row.get("full_text", "") or "") if "full_text" in row.index else ""
        articles.append({
            "rank": rank,
            "node_id": row["node_id"],
            "law_id": row["law_id"],
            "law_type": row.get("law_type", ""),
            "similarity": round(float(row["similarity"]), 4),
            "cross_law": row["law_id"] != seed_law,
            "full_text": full_text if full_text != "nan" else "",
        })

    return {
        "seed": {
            "node_id": seed_node_id,
            "law_id": seed_law,
            "full_text": seed_text if seed_text != "nan" else "",
        },
        "results": articles,
    }


def print_result(seed_node_id: str, result: pd.DataFrame, nodes: pd.DataFrame) -> None:
    seed_law = seed_node_id.split("::")[0]
    seed_row = nodes[nodes["node_id"] == seed_node_id]
    seed_text = ""
    if len(seed_row) > 0 and "full_text" in seed_row.columns:
        seed_text = str(seed_row.iloc[0].get("full_text", "") or "")

    print(f"\n{'='*80}")
    print(f"Seed: {seed_node_id}  (law: {seed_law})")
    if seed_text and seed_text != "nan":
        print(f"[원문] {seed_text[:200]}{'...' if len(seed_text) > 200 else ''}")
    print(f"{'='*80}\n")

    for rank, (_, row) in enumerate(result.iterrows(), 1):
        cross = " ★" if row["law_id"] != seed_law else ""
        full_text = str(row.get("full_text", "") or "") if "full_text" in row.index else ""
        print(f"[{rank:>2}]{cross} {row['node_id']}  (sim={row['similarity']:.3f})")
        if full_text and full_text != "nan":
            print(f"      {full_text[:300]}{'...' if len(full_text) > 300 else ''}")
        print()


def query_to_top_k(
    query: str,
    nodes: pd.DataFrame,
    node_emb: torch.Tensor,
    node_id_to_idx: dict,
    ckpt_dir: Path,
    top_k: int = 15,
    exclude_same_law: str | None = None,
    device: str = "cpu",
) -> pd.DataFrame:
    """
    Stage 2: 질의 텍스트 → QueryEncoder → cosine similarity → Top-K 노드.
    BGE-m3와 QueryEncoder를 여기서 로드한다.
    """
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))
    from src.models.query_encoder import QueryEncoder
    from transformers import AutoTokenizer, AutoModel

    qe_path = ckpt_dir / "query_encoder_best.pt"
    if not qe_path.exists():
        qe_path = ckpt_dir / "query_encoder_final.pt"
        logger.warning("query_encoder_best.pt 없음, final 사용")
    if not qe_path.exists():
        logger.error("QueryEncoder 체크포인트 없음. train_retrieval.py를 먼저 실행하세요.")
        return pd.DataFrame()

    logger.info("BGE-m3 로드 (질의 인코딩)...")
    tok = AutoTokenizer.from_pretrained("BAAI/bge-m3")
    bge = AutoModel.from_pretrained("BAAI/bge-m3", use_safetensors=True).to(device)
    bge.eval()

    with torch.no_grad():
        enc = tok([query], return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
        out = bge(**enc)
        bge_emb = F.normalize(out.last_hidden_state[:, 0, :].cpu().float(), dim=-1)  # (1, 1024)

    del bge
    if device == "cuda":
        torch.cuda.empty_cache()

    qe = QueryEncoder(hidden_dim=node_emb.size(1)).to(device)
    qe.load_state_dict(torch.load(qe_path, weights_only=True, map_location=device))
    qe.eval()

    with torch.no_grad():
        q_emb = qe(bge_emb.to(device)).cpu()   # (1, 256) on CPU

    sims = (q_emb.cpu() @ node_emb.cpu().T).squeeze(0)   # (N,) both on CPU

    if exclude_same_law:
        mask = nodes["law_id"] == exclude_same_law
        sims[mask.values] = -1.0

    top_idxs = sims.topk(top_k).indices.tolist()
    result = nodes.iloc[top_idxs].copy()
    result["similarity"] = [sims[i].item() for i in top_idxs]
    cols = ["node_id", "law_id", "law_type", "similarity"]
    if "full_text" in nodes.columns:
        cols.append("full_text")
    return result[cols]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph_dir",  default="./data/unified_graph")
    parser.add_argument("--ckpt_dir",   default="./checkpoints",       help="Stage1 HGT 체크포인트 (node_embeddings_best.pt)")
    parser.add_argument("--ckpt_dir2",  default="./checkpoints_stage2", help="Stage2 QueryEncoder 체크포인트 (query_encoder_best.pt)")
    # Stage 1 옵션
    parser.add_argument("--seed",      default=None, help="[Stage1] node_id (e.g. 자본시장법::제3조)")
    parser.add_argument("--keyword",   default=None, help="[Stage1] 자연어 키워드 (BGE-m3 시드 매칭)")
    # Stage 2 옵션
    parser.add_argument("--query",     default=None, help="[Stage2] 질의 전체 텍스트 (QueryEncoder 직접 검색)")
    # 공통
    parser.add_argument("--top_k",     type=int, default=15)
    parser.add_argument("--cross_only", action="store_true", help="다른 법령 노드만 보기")
    parser.add_argument("--json",       action="store_true", help="결과를 JSON으로 출력")
    parser.add_argument("--output",     default=None, help="JSON 저장 경로 (지정 시 파일로 저장)")
    parser.add_argument("--list_law",  default=None, help="해당 법령 노드 목록 출력")
    args = parser.parse_args()

    graph_dir = Path(args.graph_dir)
    ckpt_dir  = Path(args.ckpt_dir)
    ckpt_dir2 = Path(args.ckpt_dir2)
    device    = "cuda" if torch.cuda.is_available() else "cpu"

    nodes, emb, node_id_to_idx = load_index(graph_dir, ckpt_dir)

    # 법령 노드 목록 출력 모드
    if args.list_law:
        sub = nodes[nodes["law_id"] == args.list_law]
        print(f"\n{args.list_law} 노드 ({len(sub)}개):")
        for _, r in sub.head(30).iterrows():
            print(f"  {r['node_id']}")
        return

    # ── Stage 2: --query ────────────────────────────────────────────────────
    if args.query:
        exclude_law = None  # cross_only는 Stage2에서 법령 지정 불가 (시드 없음)
        result = query_to_top_k(
            args.query, nodes, emb, node_id_to_idx,
            ckpt_dir=ckpt_dir2,
            top_k=args.top_k,
            exclude_same_law=exclude_law,
            device=device,
        )
        seed_label = f'[Stage2] "{args.query}"'
        if args.json or args.output:
            articles = []
            for rank, (_, row) in enumerate(result.iterrows(), 1):
                full_text = str(row.get("full_text", "") or "") if "full_text" in row.index else ""
                articles.append({
                    "rank": rank,
                    "node_id": row["node_id"],
                    "law_id": row["law_id"],
                    "law_type": row.get("law_type", ""),
                    "similarity": round(float(row["similarity"]), 4),
                    "full_text": full_text if full_text != "nan" else "",
                })
            out = {"query": args.query, "stage": 2, "results": articles}
            json_str = json.dumps(out, ensure_ascii=False, indent=2)
            if args.output:
                Path(args.output).write_text(json_str, encoding="utf-8")
                logger.info("JSON 저장: %s", args.output)
            else:
                print(json_str)
        else:
            print(f"\n{'='*80}")
            print(f"[Stage 2] Query: {args.query}")
            print(f"{'='*80}\n")
            for rank, (_, row) in enumerate(result.iterrows(), 1):
                full_text = str(row.get("full_text", "") or "") if "full_text" in row.index else ""
                print(f"[{rank:>2}] {row['node_id']}  (sim={row['similarity']:.3f})")
                if full_text and full_text != "nan":
                    print(f"      {full_text[:300]}{'...' if len(full_text) > 300 else ''}")
                print()
            if len(result) > 0:
                law_counts = result["law_id"].value_counts()
                print("법령별: " + ", ".join(f"{l}({c})" for l, c in law_counts.items()))
        return

    # ── Stage 1: --seed / --keyword ─────────────────────────────────────────
    seed_node_id = args.seed
    if args.keyword:
        seed_node_id = keyword_to_seed(args.keyword, graph_dir, nodes, device)
    if not seed_node_id:
        parser.print_help()
        return

    result = retrieve(seed_node_id, nodes, emb, node_id_to_idx,
                      top_k=args.top_k, exclude_same_law=args.cross_only)

    if args.json or args.output:
        out = build_output(seed_node_id, result, nodes)
        json_str = json.dumps(out, ensure_ascii=False, indent=2)
        if args.output:
            Path(args.output).write_text(json_str, encoding="utf-8")
            logger.info("JSON 저장: %s", args.output)
        else:
            print(json_str)
    else:
        print_result(seed_node_id, result, nodes)
        if len(result) > 0:
            cross = result[result["law_id"] != seed_node_id.split("::")[0]]
            print(f"\n다른 법령 노드: {len(cross)}/{len(result)}개")
            if len(cross) > 0:
                print("  " + ", ".join(cross["law_id"].value_counts().index.tolist()))


if __name__ == "__main__":
    main()
