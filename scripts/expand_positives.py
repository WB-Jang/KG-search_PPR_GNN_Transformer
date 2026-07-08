"""B1: expand training positives with 법률↔시행령 (SIBLING) neighbors.

For each train pair, add the SIBLING (and optionally CROSS) graph neighbors of
its cited positive nodes as extra positives — teaches the query encoder that a
법률-citing query should also retrieve the delegated 시행령 article.

Uses L2.1-clean cross_edges (test-excluded) on test-free train pairs → no leakage.

  python scripts/expand_positives.py --scope sibling
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

csv.field_size_limit(10**7)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="data/retrieval_pairs_train.jsonl")
    ap.add_argument("--graph_dir", default="data/unified_graph")
    ap.add_argument("--scope", choices=["sibling", "all"], default="sibling")
    ap.add_argument("--out", default="data/retrieval_pairs_train_expanded.jsonl")
    args = ap.parse_args()

    adj: dict[str, set] = defaultdict(set)
    with open(Path(args.graph_dir) / "cross_edges.csv", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if args.scope == "sibling" and (r.get("edge_scope") or "").strip() != "SIBLING":
                continue
            s, d = (r.get("src_node_id") or "").strip(), (r.get("dst_node_id") or "").strip()
            if s and d:
                adj[s].add(d)
                adj[d].add(s)

    n_before = n_after = 0
    out_lines = []
    for line in Path(args.pairs).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        pos = list(obj.get("positives", []))
        n_before += len(pos)
        expanded = set(pos)
        for p in pos:
            expanded |= adj.get(p, set())
        obj["positives"] = sorted(expanded)
        n_after += len(obj["positives"])
        out_lines.append(json.dumps(obj, ensure_ascii=False))

    Path(args.out).write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    print(f"[expand] {len(out_lines)} pairs | positives avg {n_before/max(len(out_lines),1):.2f} "
          f"→ {n_after/max(len(out_lines),1):.2f} | scope={args.scope} → {args.out}")


if __name__ == "__main__":
    main()
