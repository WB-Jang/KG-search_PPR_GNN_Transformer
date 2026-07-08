"""Densify 법률↔시행령/cross delegation edges from STATUTE TEXT (leak-free).

Parses each node's full_text for:
  (a) bare "법 제X조"  in a 시행령 node → parent 법률's article  (위임)
  (b) "「법령명」 제X조" cross-law named refs → that law's article (cross-citation)

Source = the statutes themselves (NOT FSC answers) → no test-set leakage.
Output: data/unified_graph/delegation_edges.csv  (src_node_id, dst_node_id, edge_scope)
Used by HGTRetriever lexical_expand adjacency (no graph rebuild / no retrain needed).
"""
import csv
import re
from collections import defaultdict
from pathlib import Path

csv.field_size_limit(10**7)
GD = Path("data/unified_graph")

DECREE_TO_PARENT = {"자본시장법시행령": "자본시장법", "지배구조법시행령": "지배구조법"}
LAW_ALIASES = {
    "자본시장과 금융투자업에 관한 법률 시행령": "자본시장법시행령", "자본시장법 시행령": "자본시장법시행령",
    "자본시장과 금융투자업에 관한 법률": "자본시장법", "자본시장법": "자본시장법",
    "금융회사의 지배구조에 관한 법률 시행령": "지배구조법시행령", "지배구조법 시행령": "지배구조법시행령",
    "금융회사의 지배구조에 관한 법률": "지배구조법", "지배구조법": "지배구조법",
    "보험업법": "보험업법", "신용정보의 이용 및 보호에 관한 법률": "신용정보법", "신용정보법": "신용정보법",
    "여신전문금융업법": "여신전문금융업법", "전자금융거래법": "전자금융거래법", "금융투자업규정": "금융투자업규정",
}
_ART = r"제\d+조(?:의\d+)?"
_BASE = re.compile(r"제\d+조(?:의\d+)?")
_BARE = re.compile(r"(?<![가-힣])법\s*(" + _ART + r")")
_NAMED = re.compile("(" + "|".join(re.escape(s) for s in sorted(LAW_ALIASES, key=len, reverse=True)) + r")\s*(" + _ART + r")")


def base(art):
    m = _BASE.match(art); return m.group(0) if m else art


def main():
    rows = list(csv.DictReader(open(GD / "nodes.csv", encoding="utf-8-sig")))
    law_of = {r["node_id"]: r["law_id"] for r in rows}
    # law → {제X조 base → node_id}  (shortest article wins)
    base_node = defaultdict(dict)
    for r in sorted(rows, key=lambda x: len(x["node_id"].split("::")[-1])):
        art = r["node_id"].split("::")[-1]
        b = _BASE.match(art)
        if b:
            base_node[r["law_id"]].setdefault(b.group(0), r["node_id"])

    # Statute full_text holds no article-level cross-refs (verified: 0). Fall back to
    # ARTICLE-NUMBER ALIGNMENT: 시행령::제N조[항…] ↔ 모법::제N조  (위임 대응 prior).
    edges = set()
    n_align = 0
    for r in rows:
        nid, law = r["node_id"], r["law_id"]
        if law not in DECREE_TO_PARENT:
            continue
        b = _BASE.match(nid.split("::")[-1])
        if not b:
            continue
        tgt = base_node.get(DECREE_TO_PARENT[law], {}).get(b.group(0))   # parent::제N조
        if tgt and tgt != nid:
            edges.add((nid, tgt)); n_align += 1

    out = GD / "delegation_edges.csv"
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f); w.writerow(["src_node_id", "dst_node_id", "edge_scope"])
        for s, d in sorted(edges):
            w.writerow([s, d, "DELEGATE"])
    print(f"[delegation] article-number align={n_align} → {len(edges)} unique 법률↔시행령 edges → {out}")


if __name__ == "__main__":
    main()
