"""
scripts/build_direct_citation_edges.py

FSC 유권해석(회답 + 이유) 텍스트에서 직접 조문 인용을 추출하여
cross-law 엣지를 생성한다.

기존 build_cross_law_edges.py(키워드 co-occurrence 기반)를 보완:
  키워드 방식: 키워드 → BGE-m3 유사도 → 노드   (간접, 노이즈 있음)
  이 스크립트: "법령명 제X조" 패턴 직접 추출    (정밀, 실제 인용)

출력: data/citation_edges.csv  (cross_law_edges.csv 와 동일 형식)
"""

import argparse
import csv
import json
import logging
import re
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path


def _norm_query(s: str) -> str:
    return " ".join(str(s).split()).strip()


def load_excluded_queries(path: Path) -> set:
    qs = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            qs.add(_norm_query(json.loads(line)["query"]))
        except Exception:
            continue
    return qs

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 법령명 정규화 테이블
# ---------------------------------------------------------------------------
LAW_ALIASES: dict[str, str] = {
    "자본시장법": "자본시장법",
    "자본시장과 금융투자업에 관한 법률": "자본시장법",
    "자본시장과금융투자업에관한법률": "자본시장법",
    "자본시장법 시행령": "자본시장법시행령",
    "자본시장법시행령": "자본시장법시행령",
    "지배구조법": "지배구조법",
    "금융회사의 지배구조에 관한 법률": "지배구조법",
    "금융회사의지배구조에관한법률": "지배구조법",
    "지배구조법 시행령": "지배구조법시행령",
    "지배구조법시행령": "지배구조법시행령",
    "보험업법": "보험업법",
    "신용정보법": "신용정보법",
    "신용정보의 이용 및 보호에 관한 법률": "신용정보법",
    "여신전문금융업법": "여신전문금융업법",
    "전자금융거래법": "전자금융거래법",
    "금융투자업규정": "금융투자업규정",
}

# 모법→시행령 매핑 (동법 시행령 처리용)
PARENT_TO_DECREE: dict[str, str] = {
    "자본시장법": "자본시장법시행령",
    "지배구조법": "지배구조법시행령",
}

KG_LAW_IDS: set[str] = set(LAW_ALIASES.values())

# ---------------------------------------------------------------------------
# 정규식 패턴
# ---------------------------------------------------------------------------
# 조문 번호: 제X조, 제X조의Y, 제X조제Y항, 제X조의Z제Y항제W호, …
_ART = r"제\d+조(?:의\d+)?(?:제\d+항(?:의\d+)?)?(?:제\d+호(?:의\d+)?)?"

# 법령명 패턴 (긴 것 먼저 — 교체 시 짧은 패턴이 먼저 걸리면 안 됨)
_law_pat_strings = sorted(LAW_ALIASES.keys(), key=len, reverse=True)
_LAW_PAT = "(" + "|".join(re.escape(s) for s in _law_pat_strings) + ")"

# 토큰화 패턴: 법령명 | 동법시행령 | 동법 | 조문번호
_TOKEN_RE = re.compile(
    rf"{_LAW_PAT}"          # 명시적 법령명
    rf"|동법\s*시행령"        # 동법 시행령
    rf"|동법|同法"           # 동법 (한자)
    rf"|동조|同條"           # 동조 (skip — 같은 조)
    rf"|({_ART})",           # 조문 번호
    re.UNICODE,
)


# ---------------------------------------------------------------------------
# 조문 base 추출 (제X조까지만)
# ---------------------------------------------------------------------------
_BASE_RE = re.compile(r"(제\d+조(?:의\d+)?)")


def _art_base(article_ref: str) -> str:
    m = _BASE_RE.match(article_ref)
    return m.group(1) if m else article_ref


# ---------------------------------------------------------------------------
# 텍스트 → (law_id, article_ref) 리스트 파싱
# ---------------------------------------------------------------------------
def parse_citations(text: str) -> list[tuple[str, str]]:
    """
    텍스트에서 (law_id, article_ref) 쌍을 순서대로 추출한다.
    '동법' 참조는 직전에 등장한 법령으로 해석한다.
    """
    results: list[tuple[str, str]] = []
    current_law: str | None = None
    pending_law: str | None = None   # 법령명이 나왔지만 아직 조문번호 없는 상태

    for m in _TOKEN_RE.finditer(text):
        token = m.group(0).strip()

        # 명시적 법령명
        if m.group(1):
            law_id = LAW_ALIASES.get(token)
            if law_id and law_id in KG_LAW_IDS:
                current_law = law_id
                pending_law = law_id
            continue

        # 동법 시행령
        if "시행령" in token:
            if current_law and current_law in PARENT_TO_DECREE:
                decree = PARENT_TO_DECREE[current_law]
                pending_law = decree
                # current_law 는 모법 유지 (다음 동법은 여전히 모법 가리킴)
            continue

        # 동법 / 同法
        if token in ("동법", "同法"):
            if current_law:
                pending_law = current_law
            continue

        # 동조 / 同條 → 무시 (같은 조, cross-law 아님)
        if token in ("동조", "同條"):
            pending_law = None
            continue

        # 조문 번호
        if m.group(2):
            article_ref = token
            target_law = pending_law or current_law
            if target_law:
                results.append((target_law, article_ref))
            pending_law = None   # 조문 번호 소비 후 초기화
            continue

    return results


# ---------------------------------------------------------------------------
# nodes.csv 로드 → 법령별 조문 base → node_id 매핑
# ---------------------------------------------------------------------------
def build_node_lookup(nodes_csv: Path) -> dict[str, dict[str, str]]:
    """
    {law_id: {article_base: best_node_id}}
    article_base = 제X조(의Y) 수준.
    같은 base에 여러 노드가 있으면 article_number 가 짧은(상위) 것 우선.
    """
    law_nodes: dict[str, list[tuple[str, str]]] = defaultdict(list)

    with open(nodes_csv, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            nid = row["node_id"]
            law = row["law_id"]
            art = nid.split("::")[-1]
            law_nodes[law].append((art, nid))

    lookup: dict[str, dict[str, str]] = {}
    for law, pairs in law_nodes.items():
        # 길이 오름차순 정렬 → base가 같으면 짧은(일반적인) 노드 우선
        pairs.sort(key=lambda x: len(x[0]))
        base_map: dict[str, str] = {}
        for art, nid in pairs:
            base = _art_base(art)
            if base not in base_map:
                base_map[base] = nid
        lookup[law] = base_map

    return lookup


def find_node(
    law_id: str,
    article_ref: str,
    lookup: dict[str, dict[str, str]],
) -> str | None:
    law_map = lookup.get(law_id)
    if not law_map:
        return None
    base = _art_base(article_ref)
    return law_map.get(base)


# ---------------------------------------------------------------------------
# 메인
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exclude_queries", default=None,
                    help="test 질의(jsonl)에 해당하는 FSC 행을 citation 추출에서 제외 (누수 방지)")
    args = ap.parse_args()

    data_dir = Path("./data")
    fsc_csv = data_dir / "fsc_combined_5axis_v2.csv"
    nodes_csv = data_dir / "unified_graph" / "nodes.csv"
    out_csv = data_dir / "citation_edges.csv"

    exclude_qj = None
    if args.exclude_queries:
        exclude_qj = load_excluded_queries(Path(args.exclude_queries))
        logger.info("누수 방지: test 질의 %d개 제외", len(exclude_qj))

    logger.info("노드 조문 매핑 테이블 구성...")
    lookup = build_node_lookup(nodes_csv)
    total_nodes = sum(len(v) for v in lookup.values())
    logger.info("  KG 법령: %d개, base 조문: %d개", len(lookup), total_nodes)

    # FSC Q&A 파싱
    pair_count: dict[tuple[str, str], int] = defaultdict(int)
    stats = {"rows": 0, "rows_with_ref": 0, "rows_with_cross": 0,
             "total_refs": 0, "mapped": 0, "cross_pairs": 0}

    logger.info("FSC Q&A 직접 인용 추출 중...")
    with open(fsc_csv, encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if exclude_qj and _norm_query(row.get("질의요지", "")) in exclude_qj:
                continue
            stats["rows"] += 1
            text = (row.get("회답") or "") + " " + (row.get("이유") or "")

            citations = parse_citations(text)
            if not citations:
                continue
            stats["rows_with_ref"] += 1
            stats["total_refs"] += len(citations)

            # 조문 → node_id 매핑
            mapped_nodes: list[str] = []
            for law_id, article_ref in citations:
                nid = find_node(law_id, article_ref, lookup)
                if nid:
                    stats["mapped"] += 1
                    mapped_nodes.append(nid)

            if len(mapped_nodes) < 2:
                continue

            # cross-law 쌍만 추출 (중복 제거, 순서 정규화)
            cross_found = False
            seen = set()
            for n1, n2 in combinations(mapped_nodes, 2):
                law1 = n1.split("::")[0]
                law2 = n2.split("::")[0]
                if law1 == law2:
                    continue
                key = (min(n1, n2), max(n1, n2))
                if key in seen:
                    continue
                seen.add(key)
                pair_count[key] += 1
                cross_found = True

            if cross_found:
                stats["rows_with_cross"] += 1

    stats["cross_pairs"] = len(pair_count)

    logger.info("파싱 결과:")
    logger.info("  전체 행:          %d", stats["rows"])
    logger.info("  조문 참조 있는 행: %d (%.1f%%)", stats["rows_with_ref"],
                stats["rows_with_ref"] / stats["rows"] * 100)
    logger.info("  총 조문 인용:      %d", stats["total_refs"])
    logger.info("  노드 매핑 성공:    %d", stats["mapped"])
    logger.info("  cross-law 행:     %d", stats["rows_with_cross"])
    logger.info("  cross-law 고유 쌍: %d", stats["cross_pairs"])

    if not pair_count:
        logger.warning("cross-law 엣지가 없습니다. 출력을 건너뜁니다.")
        return

    max_co = max(pair_count.values())

    # 법령 조합별 통계
    combo_count: dict[tuple[str, str], int] = defaultdict(int)
    for (n1, n2) in pair_count:
        l1, l2 = n1.split("::")[0], n2.split("::")[0]
        combo_count[(min(l1, l2), max(l1, l2))] += 1

    logger.info("\n법령 조합별 엣지 수 (상위 15):")
    for (l1, l2), cnt in sorted(combo_count.items(), key=lambda x: -x[1])[:15]:
        logger.info("  %-20s ↔ %-20s : %d", l1, l2, cnt)

    # CSV 저장
    with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["src_node_id", "dst_node_id", "co_occurrence",
                           "confidence", "relation_category"]
        )
        writer.writeheader()
        for (n1, n2), cnt in sorted(pair_count.items(), key=lambda x: -x[1]):
            writer.writerow({
                "src_node_id": n1,
                "dst_node_id": n2,
                "co_occurrence": cnt,
                "confidence": round(cnt / max_co, 4),
                "relation_category": "FSC_DIRECT_CITATION",
            })

    logger.info("\ncitation_edges.csv 저장 완료: %d 엣지 → %s", len(pair_count), out_csv)


if __name__ == "__main__":
    main()
