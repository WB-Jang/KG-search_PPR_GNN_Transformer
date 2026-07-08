"""A1: graph-smoothed node embeddings.

node_emb (BGE 1024) + cross_edges(SIBLING/CROSS) → neighbor-averaged diffusion.
Pulls a 법률 node's vector toward its 시행령 sibling's text so that a query
matching the 법률 also scores the (previously buried) 시행령 node higher.
No learned GNN — pure label propagation on text embeddings.

  python scripts/build_smoothed_node_emb.py --alpha 0.3 --hops 1 --scope all
"""
import argparse
import csv
from pathlib import Path

import torch
import torch.nn.functional as F

csv.field_size_limit(10**7)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph_dir", default="data/unified_graph")
    ap.add_argument("--alpha", type=float, default=0.3, help="neighbor mix weight")
    ap.add_argument("--hops", type=int, default=1)
    ap.add_argument("--scope", choices=["all", "sibling"], default="all",
                    help="all = SIBLING+CROSS edges, sibling = 법률↔시행령 only")
    ap.add_argument("--out", default="node_emb_smooth.pt")
    args = ap.parse_args()

    gd = Path(args.graph_dir)
    emb = F.normalize(torch.load(gd / "node_emb.pt", weights_only=True).float(), dim=-1)  # (N,1024)
    n = emb.size(0)

    src, dst = [], []
    with open(gd / "cross_edges.csv", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if args.scope == "sibling" and (r.get("edge_scope") or "").strip() != "SIBLING":
                continue
            si, di = int(r["src_idx"]), int(r["dst_idx"])
            src += [si, di]      # symmetric (undirected)
            dst += [di, si]
    src = torch.tensor(src, dtype=torch.long)
    dst = torch.tensor(dst, dtype=torch.long)
    deg = torch.zeros(n).index_add_(0, dst, torch.ones(len(dst)))
    print(f"[smooth] N={n}, edges(sym)={len(src)}, nodes with neighbors={int((deg>0).sum())}, "
          f"alpha={args.alpha}, hops={args.hops}, scope={args.scope}")

    cur = emb.clone()
    for h in range(args.hops):
        neigh_sum = torch.zeros_like(cur).index_add_(0, dst, cur[src])
        mask = deg > 0
        neigh_mean = torch.zeros_like(cur)
        neigh_mean[mask] = neigh_sum[mask] / deg[mask].unsqueeze(1)
        nxt = cur.clone()
        nxt[mask] = (1 - args.alpha) * cur[mask] + args.alpha * neigh_mean[mask]
        cur = F.normalize(nxt, dim=-1)

    torch.save(cur, gd / args.out)
    print(f"[smooth] saved {gd/args.out}  shape={tuple(cur.shape)}")


if __name__ == "__main__":
    main()
