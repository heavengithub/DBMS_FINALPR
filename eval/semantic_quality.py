"""Sanity check of semantic search quality (synthetic data only): for queries
describing a latent trait, what fraction of Q3's top-10 restaurants actually
have that trait in the generator's ground truth?  -> results/semantic_quality.csv"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from yelpfinder import workload as W  # noqa: E402
from yelpfinder.db import ROOT, connect  # noqa: E402
from yelpfinder.embedder import get_embedder  # noqa: E402

QUERIES = [("anniversary dinner, romantic and intimate", "romantic"), ("bring the kids, family friendly", "kid_friendly"),
           ("eat outside on a patio", "outdoor"), ("plant based vegan menu", "vegan"),
           ("food after midnight", "late_night"), ("work on my laptop with wifi", "work_friendly"),
           ("really spicy dishes", "spicy"), ("cheap and big portions", "budget")]
gt = json.loads((ROOT / "data/synthetic/ground_truth_traits.json").read_text())
with connect() as c:
    name = c.execute("SELECT name FROM embedding_model LIMIT 1").fetchone()[0]
    emb = get_embedder("lsa" if name.startswith("lsa") else "minilm")
    c.execute("SET hnsw.ef_search = 200")
    base = {t: sum(t in v for v in gt.values()) / len(gt) for _, t in QUERIES}
    rows = []
    for q, t in QUERIES:
        _, res = W.run(c, "Q03", {"qvec": emb.encode([q])[0], "k_reviews": 200})
        p = sum(t in gt[r[0]] for r in res) / len(res)
        rows.append({"query": q, "trait": t, "precision_at_10": round(p, 2), "base_rate": round(base[t], 2)})
        print(rows[-1])
with (ROOT / "results/semantic_quality.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
