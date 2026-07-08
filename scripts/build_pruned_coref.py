"""Prune COREF (intra) edges to a high-precision subset, preserving connectivity.

Keep only edges whose two nodes' full_text term-Jaccard >= THR (default 0.05),
i.e. drop the ~52% near-zero-overlap (noisy) COREF edges identified by the audit,
while retaining the rest of the graph connectivity.

Output: data/unified_graph/intra_edges_pruned.csv  (same columns as intra_edges)
"""
import csv, re, sys
from pathlib import Path

csv.field_size_limit(10**7)
GD = Path("data/unified_graph")
TOK = re.compile(r"[가-힣]{2,}")
THR = float(sys.argv[1]) if len(sys.argv) > 1 else 0.05
OUTNAME = sys.argv[2] if len(sys.argv) > 2 else "intra_edges_pruned.csv"


def main():
    nodes = list(csv.DictReader(open(GD / "nodes.csv", encoding="utf-8-sig")))
    tokset = {r["node_id"]: set(TOK.findall(r.get("full_text") or "")) for r in nodes}

    rdr = csv.DictReader(open(GD / "intra_edges.csv", encoding="utf-8-sig"))
    cols = rdr.fieldnames
    total = kept = 0
    out = GD / OUTNAME
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for e in rdr:
            total += 1
            a, b = tokset.get(e["src_node_id"], set()), tokset.get(e["dst_node_id"], set())
            j = len(a & b) / max(1, len(a | b))
            if j >= THR:
                w.writerow(e); kept += 1
    print(f"[prune] THR={THR} | kept {kept}/{total} ({kept/total:.1%}) COREF edges → {out}")


if __name__ == "__main__":
    main()
