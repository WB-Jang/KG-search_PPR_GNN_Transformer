"""
scripts/build_retrieval_pairs.py

FSC Q&A 데이터에서 Stage 2 학습용 (질의요지, positive_node_ids) 쌍을 생성한다.

동작:
  1. FSC Q&A CSV에서 조문 인용을 파싱 → 노드 ID 목록
  2. 현재 unified graph nodes.csv에 존재하는 노드만 positives로 사용
  3. 출력: data/retrieval_pairs.jsonl

실행:
  # 복수법령만 (기존 동작)
  docker compose run --rm dev python scripts/build_retrieval_pairs.py

  # 단일법령 포함 전체 (새 옵션)
  docker compose run --rm dev python scripts/build_retrieval_pairs.py --all_laws \
      --out data/retrieval_pairs_all.jsonl
"""

import json
import re
import sys
from itertools import combinations
from pathlib import Path

import pandas as pd

DATA_DIR  = Path("data")
FSC_CSV   = DATA_DIR / "fsc_combined_5axis_v2.csv"
NODES_CSV = DATA_DIR / "unified_graph" / "nodes.csv"
OUT_PATH  = DATA_DIR / "retrieval_pairs.jsonl"  # 기본 출력 (복수법령만)

# ── 법령명 정규화 ────────────────────────────────────────────────────────────
LAW_ALIASES: dict[str, str] = {
    "자본시장법": "자본시장법",
    "자본시장과 금융투자업에 관한 법률": "자본시장법",
    "자본시장과금융투자업에관한법률": "자본시장법",
    "자본시장법 시행령": "자본시장법시행령",
    "자본시장과 금융투자업에 관한 법률 시행령": "자본시장법시행령",
    "금융투자업규정": "금융투자업규정",
    "지배구조법": "지배구조법",
    "금융회사의 지배구조에 관한 법률": "지배구조법",
    "금융회사의지배구조에관한법률": "지배구조법",
    "지배구조법 시행령": "지배구조법시행령",
    "금융회사의 지배구조에 관한 법률 시행령": "지배구조법시행령",
    "보험업법": "보험업법",
    "보험업법 시행령": "보험업법시행령",
    "신용정보법": "신용정보법",
    "신용정보의 이용 및 보호에 관한 법률": "신용정보법",
    "전자금융거래법": "전자금융거래법",
    "여신전문금융업법": "여신전문금융업법",
}

PARENT_TO_DECREE: dict[str, str] = {
    "자본시장법":   "자본시장법시행령",
    "지배구조법":   "지배구조법시행령",
    "보험업법":     "보험업시행령",
}

_ALL_LAW_NAMES = sorted(LAW_ALIASES.keys(), key=len, reverse=True)
_LAW_PAT = "(" + "|".join(re.escape(n) for n in _ALL_LAW_NAMES) + ")"

_ART = (
    r"제\s*\d+\s*조(?:\s*의\s*\d+)?"         # 제X조 or 제X조의Y
    r"(?:\s*제\s*\d+\s*항)?"                  # 제N항
    r"(?:\s*제\s*\d+\s*호)?"                  # 제N호
    r"(?:\s*[가-힣]\s*목)?"                    # X목
)

_TOKEN_RE = re.compile(
    rf"{_LAW_PAT}"
    rf"|동법\s*시행령"
    rf"|동법|同法"
    rf"|동조|同條"
    rf"|({_ART})",
    re.UNICODE,
)


def _normalize_law(raw: str) -> str | None:
    raw = raw.strip()
    return LAW_ALIASES.get(raw)


def _base_article(article_ref: str) -> str:
    """'제3조제1항제2호' → '제3조'"""
    m = re.match(r"(제\s*\d+\s*조(?:\s*의\s*\d+)?)", article_ref.replace(" ", ""))
    return m.group(1).replace(" ", "") if m else article_ref.replace(" ", "")


def parse_citations(text: str) -> list[tuple[str, str]]:
    """텍스트에서 (law_id, article_ref) 쌍 목록을 추출한다."""
    results: list[tuple[str, str]] = []
    current_law: str | None = None
    pending_law: str | None = None

    for m in _TOKEN_RE.finditer(text):
        tok = m.group(0).replace(" ", "")

        if "동조" in tok or "同條" in tok:
            continue

        if "동법시행령" in tok:
            parent = current_law
            if parent and parent in PARENT_TO_DECREE:
                pending_law = PARENT_TO_DECREE[parent]
            continue

        if "동법" in tok or "同法" in tok:
            pending_law = current_law
            continue

        # 명시적 법령명
        raw_law = m.group(1)
        if raw_law:
            norm = _normalize_law(raw_law)
            if norm:
                current_law = norm
                pending_law = norm
            continue

        # 조문
        article_raw = m.group(2)
        if article_raw:
            law = pending_law or current_law
            pending_law = None
            if law:
                results.append((law, article_raw.replace(" ", "")))

    return results


def find_node(law_id: str, article_ref: str, lookup: dict[str, str]) -> str | None:
    """조문 참조 → node_id 매핑. 기본 조문(제X조)으로 prefix 매칭."""
    base = _base_article(article_ref)
    # exact match
    candidate = f"{law_id}::{article_ref}"
    if candidate in lookup:
        return candidate
    # prefix: 기본 조문으로 시작하는 노드 중 가장 짧은 것
    prefix = f"{law_id}::{base}"
    matches = [v for v in lookup if v.startswith(prefix)]
    if matches:
        return min(matches, key=len)
    return None


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--all_laws", action="store_true",
                        help="단일법령 행(법령수=1)도 포함 (기본: 복수법령만)")
    parser.add_argument("--out", default=None,
                        help="출력 경로 (기본: data/retrieval_pairs.jsonl 또는 retrieval_pairs_all.jsonl)")
    args = parser.parse_args()

    out_path = Path(args.out) if args.out else (
        DATA_DIR / "retrieval_pairs_all.jsonl" if args.all_laws else OUT_PATH
    )

    fsc = pd.read_csv(FSC_CSV, encoding="utf-8-sig")
    nodes = pd.read_csv(NODES_CSV, encoding="utf-8-sig")

    node_ids: set[str] = set(nodes["node_id"].tolist())
    lookup = {n: n for n in node_ids}

    if args.all_laws:
        multi = fsc[fsc["법령수"].fillna(0) >= 1].copy()
        print(f"전체 법령 행 사용: {len(multi)}/{len(fsc)}")
    else:
        multi = fsc[fsc["법령수"].fillna(0) >= 2].copy()
        print(f"복수 법령 행: {len(multi)}/{len(fsc)}")

    pairs: list[dict] = []
    no_pos = 0

    for _, row in multi.iterrows():
        query = str(row.get("질의요지", "") or "").strip()
        if not query:
            continue

        answer_text = str(row.get("회답", "") or "") + " " + str(row.get("이유", "") or "")
        citations = parse_citations(answer_text)

        positives: list[str] = []
        seen: set[str] = set()
        for law_id, art_ref in citations:
            nid = find_node(law_id, art_ref, lookup)
            if nid and nid not in seen:
                positives.append(nid)
                seen.add(nid)

        if not positives:
            no_pos += 1
            continue

        pairs.append({
            "query": query,
            "positives": positives,
            "laws": str(row.get("법령집합", "")),
        })

    print(f"학습 쌍 생성: {len(pairs)}개 (positive 없음: {no_pos}개)")

    # 통계
    pos_counts = [len(p["positives"]) for p in pairs]
    print(f"  positives per pair: min={min(pos_counts)}, avg={sum(pos_counts)/len(pos_counts):.1f}, max={max(pos_counts)}")

    out_path.write_text(
        "\n".join(json.dumps(p, ensure_ascii=False) for p in pairs),
        encoding="utf-8",
    )
    print(f"저장: {out_path}")


if __name__ == "__main__":
    main()
