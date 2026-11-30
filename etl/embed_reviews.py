"""
Embed every review listed in view reviews_missing_embedding and store the
vectors in review_embedding (binary COPY, batched).

    python etl/embed_reviews.py --model minilm      # pre-trained (needs model download)
    python etl/embed_reviews.py --model lsa         # offline TF-IDF+SVD fallback

Idempotent: re-running only embeds reviews that are new or whose text changed
(trigger review_text_changed deletes stale vectors).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from yelpfinder.db import connect  # noqa: E402
from yelpfinder.embedder import DIM, get_embedder  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="minilm", choices=["minilm", "lsa"])
    ap.add_argument("--batch", type=int, default=5000)
    args = ap.parse_args()
    t0 = time.time()
    emb = get_embedder(args.model)
    with connect() as conn:
        cur = conn.cursor()
        current = cur.execute("SELECT DISTINCT m.name FROM review_embedding e JOIN embedding_model m USING (model_id)").fetchall()
        if current and current[0][0] != emb.name:
            sys.exit(f"review_embedding already holds {current[0][0]!r} vectors; "
                     f"TRUNCATE review_embedding before switching models")
        if args.model == "lsa" and not current:
            texts = [t for (t,) in cur.execute("SELECT review_text FROM review")]
            print(f"fitting LSA on {len(texts)} reviews ...")
            emb.fit(texts)
            del texts
        row = cur.execute("SELECT model_id FROM embedding_model WHERE name = %s", (emb.name,)).fetchone()
        model_id = row[0] if row else cur.execute(
            "INSERT INTO embedding_model (name, dim) VALUES (%s, %s) RETURNING model_id", (emb.name, DIM)).fetchone()[0]
        todo = cur.execute("SELECT review_id, review_text FROM reviews_missing_embedding").fetchall()
        print(f"{len(todo)} reviews to embed with {emb.name}")
        for i in range(0, len(todo), args.batch):
            chunk = todo[i:i + args.batch]
            vecs = emb.encode([t for _, t in chunk])
            with cur.copy("COPY review_embedding (review_id, model_id, embedding) FROM STDIN WITH (FORMAT BINARY)") as cp:
                cp.set_types(["varchar", "int2", "vector"])
                for (rid, _), v in zip(chunk, vecs):
                    cp.write_row((rid, model_id, v))
            print(f"  {min(i + args.batch, len(todo))}/{len(todo)}  ({time.time() - t0:.0f}s)")
        cur.execute("REFRESH MATERIALIZED VIEW mv_business_embedding")
        conn.commit()
        conn.execute("ANALYZE review_embedding")
        conn.execute("ANALYZE mv_business_embedding")
    print(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
