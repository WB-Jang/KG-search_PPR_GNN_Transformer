"""
scripts/embed_all_laws.py

9개 법령 KG 디렉토리를 순회하며 nodes_enriched.csv의 full_text를
BGE-m3(768d)로 임베딩하여 각 법령 디렉토리에 저장한다.

출력 (각 법령 디렉토리):
  text_embeddings.pt             torch.Tensor (N_unique, 768) — float32
  text_embeddings.node_order.txt  node_id 목록 (N_unique 줄), 임베딩 행 순서와 동일

중복 article_number는 첫 번째 full_text만 사용 (최종 N_unique < 전체 rows).

사용법:
  docker compose run --rm embed                      # 기본 batch_size=32
  docker compose run --rm embed --batch_size 16      # GPU VRAM 부족 시
  docker compose run --rm embed --force              # 기존 .pt 덮어쓰기
  docker compose run --rm embed --law_id 자본시장법   # 특정 법령만 처리
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

import torch
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

BGE_MODEL = "BAAI/bge-m3"
EMBED_DIM = 1024  # BGE-m3 dense output 차원 (XLM-RoBERTa-large 기반)


# ---------------------------------------------------------------------------
# 임베딩 함수
# ---------------------------------------------------------------------------

def embed_texts(texts: list[str], batch_size: int, device: str) -> torch.Tensor:
    """
    transformers AutoModel로 BGE-m3 임베딩을 계산한다.

    FlagEmbedding / sentence-transformers 버전 충돌을 피하기 위해
    transformers를 직접 사용한다. BGE-m3는 CLS 토큰 풀링 + L2 정규화를 사용한다.
    """
    from transformers import AutoTokenizer, AutoModel

    logger.info("  BGE-m3 로드 (transformers AutoModel)...")
    tokenizer = AutoTokenizer.from_pretrained(BGE_MODEL)
    model = AutoModel.from_pretrained(BGE_MODEL, use_safetensors=True).to(device)
    model.eval()

    all_embs: list[torch.Tensor] = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            ).to(device)
            out = model(**enc)
            # CLS 토큰 풀링 (BGE-m3 dense embedding 방식)
            emb = out.last_hidden_state[:, 0, :]
            emb = torch.nn.functional.normalize(emb, dim=-1)
            all_embs.append(emb.cpu().float())
            logger.info("    %d / %d", min(i + batch_size, len(texts)), len(texts))

    return torch.cat(all_embs, dim=0)


# ---------------------------------------------------------------------------
# 법령 디렉토리 처리
# ---------------------------------------------------------------------------

def embed_law_dir(
    law_dir: Path,
    batch_size: int,
    force: bool,
    target_law_id: Optional[str],
    device: str = "cpu",
) -> Optional[dict]:
    """
    단일 법령 디렉토리를 처리한다.
    Returns: 처리 결과 요약 dict, 건너뛴 경우 None
    """
    enriched_path = law_dir / "nodes_enriched.csv"
    if not enriched_path.exists():
        logger.warning("nodes_enriched.csv 없음 (enrich 먼저 실행): %s", law_dir.name[:50])
        return None

    emb_path   = law_dir / "text_embeddings.pt"
    order_path = law_dir / "text_embeddings.node_order.txt"

    # 특정 법령만 처리
    nodes = pd.read_csv(enriched_path, encoding="utf-8-sig")
    law_id = nodes["law_id"].iloc[0] if len(nodes) > 0 else ""
    if target_law_id and law_id != target_law_id:
        return None

    # 이미 존재하는 경우 skip (--force 없으면)
    if emb_path.exists() and not force:
        logger.info("건너뜀 (이미 존재): %s — --force로 덮어쓰기 가능", law_id)
        return None

    logger.info("▶ %s  (전체 %d rows)", law_id, len(nodes))

    # 고유 article_number 기준 첫 번째 행만 사용
    nodes_dedup = nodes.drop_duplicates(subset="article_number", keep="first").reset_index(drop=True)
    n_unique = len(nodes_dedup)
    logger.info("  중복 제거: %d → %d rows", len(nodes), n_unique)

    texts    = nodes_dedup["full_text"].fillna("").tolist()
    node_ids = nodes_dedup["node_id"].tolist()   # law_id::article_number

    # 임베딩 계산
    logger.info("  임베딩 시작: %d texts (batch_size=%d)", n_unique, batch_size)
    embs = embed_texts(texts, batch_size, device)

    assert embs.shape == (n_unique, EMBED_DIM), \
        f"임베딩 shape 오류: {embs.shape}, 기대 ({n_unique}, {EMBED_DIM})"

    # 저장
    torch.save(embs, emb_path)
    order_path.write_text("\n".join(node_ids), encoding="utf-8")

    logger.info(
        "  저장 완료: %s  shape=%s",
        emb_path.name, tuple(embs.shape),
    )
    return {"law_id": law_id, "n_unique": n_unique, "emb_path": emb_path}


# ---------------------------------------------------------------------------
# 메인
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="9개 법령 BGE-m3 임베딩 일괄 생성")
    parser.add_argument("--data_dir",   default="./data", help="법령 KG 상위 디렉토리")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--force",      action="store_true", help="기존 .pt 덮어쓰기")
    parser.add_argument("--law_id",     default=None, help="특정 law_id만 처리 (예: 자본시장법)")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        logger.error("data_dir 없음: %s", data_dir)
        sys.exit(1)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("device: %s | batch_size: %d", device, args.batch_size)

    law_dirs = sorted(d for d in data_dir.iterdir() if d.is_dir())
    logger.info("법령 디렉토리 %d개 발견", len(law_dirs))

    results = []
    for law_dir in law_dirs:
        result = embed_law_dir(law_dir, args.batch_size, args.force, args.law_id, device)
        if result:
            results.append(result)

    if not results:
        logger.info("처리된 법령 없음 (모두 건너뜀 또는 해당 없음).")
        return

    logger.info("\n=== 임베딩 생성 결과 ===")
    total_nodes = 0
    for r in results:
        logger.info("  %-18s | 노드 %4d | %s", r["law_id"], r["n_unique"], r["emb_path"])
        total_nodes += r["n_unique"]
    logger.info("  총 임베딩 노드: %d", total_nodes)


if __name__ == "__main__":
    main()
