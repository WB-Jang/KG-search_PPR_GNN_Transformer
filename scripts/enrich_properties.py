"""
scripts/enrich_properties.py

9개 법령 KG 디렉토리를 순회하며 nodes_*.csv 와 triplets_*.csv 에
아래 property 컬럼을 추가한 enriched CSV를 생성한다. 원본 파일은 수정하지 않는다.

추가 컬럼 (nodes_enriched.csv):
  law_id               법령 식별자 (예: 자본시장법)
  law_type             법률 / 시행령 / 고시
  node_id              {law_id}::{article_number}  (전역 고유 ID)
  cross_law_ref_count  full_text 내 「...법/령/규정」 인용 총 횟수
  referenced_law_ids   인용된 타 법령 목록 (파이프 구분, 중복 제거)
  law_position_ratio   조 번호 기반 법령 내 상대 위치 (0.0~1.0)

추가 컬럼 (triplets_enriched.csv):
  law_id               해당 트리플릿이 속한 법령
  src_node_id          {law_id}::{article_number}

사용법:
  docker compose run --rm enrich
  또는
  python scripts/enrich_properties.py [--data_dir ./data]
"""

import argparse
import logging
import re
import sys
from pathlib import Path

import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 법령 디렉토리명 → (law_id, law_type) 매핑
# ---------------------------------------------------------------------------
LAW_DIR_PREFIXES: list[tuple[str, str, str]] = [
    # (디렉토리명 prefix, law_id, law_type)
    # 더 긴 prefix를 먼저 배치하여 오탐 방지
    ("금융회사의_지배구조에_관한_법률_시행령",  "지배구조법시행령",  "시행령"),
    ("금융회사의_지배구조에_관한_법률_법률",    "지배구조법",        "법률"),
    ("금융투자업규정_금융위원회고시",            "금융투자업규정",    "고시"),
    ("보험업법_법률",                            "보험업법",          "법률"),
    ("신용정보의_이용_및_보호에_관한_법률_법률", "신용정보법",        "법률"),
    ("여신전문금융업법_법률",                    "여신전문금융업법",  "법률"),
    ("자본시장과_금융투자업에_관한_법률_시행령", "자본시장법시행령",  "시행령"),
    ("자본시장과_금융투자업에_관한_법률_법률",   "자본시장법",        "법률"),
    ("전자금융거래법_법률",                      "전자금융거래법",    "법률"),
]

# 「」 안에서 법령 이름을 추출하는 패턴
# 법령 이름은 반드시 법/령/규정/법률/시행령/고시 중 하나로 끝남
_LAW_REF_PAT = re.compile(r"「([^」\n]+(?:법|령|규정|법률|시행령|고시))」")

# 조 번호 추출: 제X조 → X
_JO_NUM_PAT = re.compile(r"제(\d+)조")


# ---------------------------------------------------------------------------
# 헬퍼 함수
# ---------------------------------------------------------------------------

def resolve_law_info(dir_name: str) -> tuple[str, str]:
    """디렉토리명 → (law_id, law_type). 매핑 실패 시 (dir_name, '기타') 반환."""
    for prefix, law_id, law_type in LAW_DIR_PREFIXES:
        if dir_name.startswith(prefix):
            return law_id, law_type
    logger.warning("law_id 매핑 실패: %s", dir_name)
    return dir_name, "기타"


def extract_law_refs(text: str) -> tuple[int, str]:
    """
    full_text에서 「...법/령/규정」 패턴을 추출한다.

    Returns:
        (인용 총 횟수, 고유 법령명 파이프 구분 문자열)
        예: (3, "신탁법|상법|자본시장과 금융투자업에 관한 법률")
    """
    if not isinstance(text, str) or not text.strip():
        return 0, ""
    matches = _LAW_REF_PAT.findall(text)
    count = len(matches)
    unique_refs = list(dict.fromkeys(m.strip() for m in matches if m.strip()))
    return count, "|".join(unique_refs)


def compute_position_ratio(article_numbers: pd.Series) -> pd.Series:
    """
    조(条) 번호를 기준으로 법령 내 상대 위치를 반환한다.
    제1조=0.0, 마지막 조=1.0. 번호를 추출할 수 없으면 0.5(중간값) 부여.
    """
    jo_nums = article_numbers.apply(
        lambda a: int(m.group(1)) if (m := _JO_NUM_PAT.search(str(a))) else None
    )
    max_jo = jo_nums.dropna().max()
    if not max_jo or max_jo == 0:
        return pd.Series([0.5] * len(article_numbers), index=article_numbers.index)

    def _ratio(n):
        if n is None:
            return 0.5
        return round((n - 1) / (max_jo - 1), 4) if max_jo > 1 else 0.0

    return jo_nums.apply(_ratio)


# ---------------------------------------------------------------------------
# 법령 디렉토리 처리
# ---------------------------------------------------------------------------

def enrich_law_dir(law_dir: Path) -> bool:
    """
    단일 법령 디렉토리를 처리한다.
    nodes_enriched.csv, triplets_enriched.csv 를 생성한다.
    성공 여부를 반환한다.
    """
    law_id, law_type = resolve_law_info(law_dir.name)
    logger.info("▶ %s → law_id=%s  law_type=%s", law_dir.name[:55], law_id, law_type)

    # ── nodes ──────────────────────────────────────────────────────────────
    nodes_files = sorted(
        f for f in law_dir.glob("nodes_*.csv") if "enriched" not in f.name
    )
    if not nodes_files:
        logger.warning("  nodes CSV 없음: %s", law_dir)
        return False

    nodes = pd.read_csv(nodes_files[0], encoding="utf-8-sig")

    nodes["law_id"]   = law_id
    nodes["law_type"] = law_type
    nodes["node_id"]  = law_id + "::" + nodes["article_number"].astype(str)

    refs = nodes["full_text"].apply(extract_law_refs)
    nodes["cross_law_ref_count"] = refs.apply(lambda x: x[0]).astype(int)
    nodes["referenced_law_ids"]  = refs.apply(lambda x: x[1])

    nodes["law_position_ratio"] = compute_position_ratio(nodes["article_number"])

    out = law_dir / "nodes_enriched.csv"
    nodes.to_csv(out, index=False, encoding="utf-8-sig")
    logger.info(
        "  nodes_enriched.csv: %d rows | 타법령 인용 조항 %d개",
        len(nodes), (nodes["cross_law_ref_count"] > 0).sum(),
    )

    # ── triplets ───────────────────────────────────────────────────────────
    trips_files = sorted(
        f for f in law_dir.glob("triplets_*.csv") if "enriched" not in f.name
    )
    if not trips_files:
        logger.warning("  triplets CSV 없음: %s", law_dir)
        return False

    trips = pd.read_csv(trips_files[0], encoding="utf-8-sig")

    trips["law_id"]      = law_id
    trips["src_node_id"] = law_id + "::" + trips["article_number"].astype(str)

    out = law_dir / "triplets_enriched.csv"
    trips.to_csv(out, index=False, encoding="utf-8-sig")
    logger.info("  triplets_enriched.csv: %d rows", len(trips))

    return True


# ---------------------------------------------------------------------------
# 메인
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="법령 KG property 보강")
    parser.add_argument(
        "--data_dir", default="./data",
        help="법령 KG 디렉토리들이 있는 상위 폴더 (기본: ./data)",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        logger.error("data_dir 없음: %s", data_dir)
        sys.exit(1)

    law_dirs = sorted(d for d in data_dir.iterdir() if d.is_dir())
    logger.info("법령 디렉토리 %d개 발견", len(law_dirs))

    success, failure = 0, 0
    for law_dir in law_dirs:
        if enrich_law_dir(law_dir):
            success += 1
        else:
            failure += 1

    logger.info("완료: 성공=%d  실패=%d", success, failure)

    # 요약 출력
    logger.info("\n=== 보강 결과 요약 ===")
    for law_dir in sorted(d for d in data_dir.iterdir() if d.is_dir()):
        enriched = law_dir / "nodes_enriched.csv"
        if not enriched.exists():
            continue
        nodes = pd.read_csv(enriched, encoding="utf-8-sig")
        cross_count = (nodes["cross_law_ref_count"] > 0).sum()
        law_id = nodes["law_id"].iloc[0] if len(nodes) > 0 else "?"
        logger.info(
            "  %-18s | 노드 %4d | 타법령 인용 %3d개 | 위치비율 range %.2f~%.2f",
            law_id, len(nodes), cross_count,
            nodes["law_position_ratio"].min(),
            nodes["law_position_ratio"].max(),
        )


if __name__ == "__main__":
    main()
