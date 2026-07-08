"""A2: fused node target = [BGE-text 1024 ‖ HGT-graph 256] (each L2-normed).

Unlike A1 smoothing (which blurs the text vector), this CONCATENATES the graph
embedding as extra dims, so the text signal stays intact while the query encoder
must also predict the graph-structure component from text. → query learns
structure-aware features without losing text discriminativeness.

  python scripts/build_fused_node_emb.py
"""
from pathlib import Path
import torch
import torch.nn.functional as F

gd = Path("data/unified_graph")
bge = F.normalize(torch.load(gd / "node_emb.pt", weights_only=True).float(), dim=-1)          # (N,1024)
hgt = F.normalize(torch.load("checkpoints/node_embeddings_best.pt", weights_only=True).float(), dim=-1)  # (N,256)
assert bge.size(0) == hgt.size(0), (bge.shape, hgt.shape)
fused = torch.cat([bge, hgt], dim=1)            # (N,1280); each block unit-norm
fused = F.normalize(fused, dim=-1)
torch.save(fused, gd / "node_emb_fused.pt")
print(f"[fused] {tuple(bge.shape)} ‖ {tuple(hgt.shape)} → {tuple(fused.shape)}  saved {gd/'node_emb_fused.pt'}")
