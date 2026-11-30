"""
ETL: Yelp Open Dataset (JSON lines) -> PostgreSQL, for ONE city's restaurants.

    python etl/load_yelp.py --data-dir data/yelp --city Philadelphia --state PA \
        [--max-reviews-per-business 0] [--replace]

Pipeline (the whole load is ONE transaction: any error -> ROLLBACK, the
database is left exactly as before, and the ingest_run row is marked
'failed' through a separate autocommit connection):

 1. register an ingest_run row (lineage: file SHA-256s + parameters)
 2. stream business.json, keep restaurants in the city, clean:
      - city casing/whitespace normalised          -> DQ 'repaired'
      - Python-literal attribute strings -> JSON    -> DQ 'warned' if unparsable
      - RestaurantsPriceRange2 promoted to price_range column
      - "H:M-H:M" hours parsed; bad day/time        -> DQ 'warned'
      - blank name / bad stars                      -> DQ 'rejected'
      - impossible lat/long set to NULL             -> DQ 'repaired'
 3. stream review.json for those businesses into a temporary staging table
 4. stream user.json, load only users that reviewed a kept business
 5. set-based validation of staged reviews (dup ids, stars, blank text,
    future date, orphan user, predates account) -> DQ 'rejected'
 6. INSERT clean reviews (stats trigger disabled, aggregate rebuilt once)
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from yelpfinder.db import connect  # noqa: E402

DAY_INDEX = {d: i for i, d in enumerate(
    ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])}
HOURS_RE = re.compile(r"^(\d{1,2}):(\d{1,2})-(\d{1,2}):(\d{1,2})$")
FILES = {"business": "yelp_academic_dataset_business.json",
         "review": "yelp_academic_dataset_review.json",
         "user": "yelp_academic_dataset_user.json"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_attr(raw):
    """Yelp stores attribute values as strings of Python literals.
    Returns (value, ok). value None means 'drop the key'."""
    if raw is None or isinstance(raw, (bool, int, float)):
        return raw, True
    s = str(raw).strip()
    if s in ("", "None", "none", "null"):
        return None, True
    try:
        v = ast.literal_eval(s)
    except (ValueError, SyntaxError):
        return None, False
    if isinstance(v, dict):
        v = {k: x for k, x in v.items() if x is not None}
    elif isinstance(v, str):
        v = v.strip().lower()
    return v, True


def parse_hours(spec: str):
    m = HOURS_RE.match(spec.strip())
    if not m:
        return None
    h1, m1, h2, m2 = map(int, m.groups())
    if not (0 <= h1 < 24 and 0 <= h2 < 24 and 0 <= m1 < 60 and 0 <= m2 < 60):
        return None
    return f"{h1:02d}:{m1:02d}", f"{h2:02d}:{m2:02d}"


class Loader:
    def __init__(self, args):
        self.args = args
        self.dir = Path(args.data_dir)
        self.dq = []  # (entity, key, rule, action, detail)

    def issue(self, entity, key, rule, action, detail=""):
        self.dq.append((entity, key, rule, action, str(detail)[:500]))

    # ------------------------------------------------------------------
    def clean_business(self, b):
        a = self.args
        bid = b.get("business_id")
        city_raw = b.get("city") or ""
        if city_raw.strip().casefold() != a.city.casefold():
            return None
        if a.state and (b.get("state") or "").strip().upper() != a.state.upper():
            return None
        cats = [c.strip() for c in (b.get("categories") or "").split(",") if c.strip()]
        if a.category not in cats:
            return None
        if city_raw != a.city:
            self.issue("business", bid, "city_normalised", "repaired", repr(city_raw))
        name = (b.get("name") or "").strip()
        if not name:
            self.issue("business", bid, "blank_name", "rejected")
            return None
        stars = b.get("stars")
        if stars is None or not (1 <= float(stars) <= 5):
            self.issue("business", bid, "stars_out_of_range", "rejected", stars)
            return None
        lat, lon = b.get("latitude"), b.get("longitude")
        if lat is None or lon is None or not (-90 <= lat <= 90 and -180 <= lon <= 180):
            self.issue("business", bid, "invalid_coordinates", "repaired", f"{lat},{lon} -> NULL")
            lat = lon = None
        attrs, price = {}, None
        for k, raw in (b.get("attributes") or {}).items():
            v, ok = parse_attr(raw)
            if not ok:
                self.issue("attribute", bid, "unparsable_attribute", "warned", f"{k}={raw!r}")
                continue
            if v is None:
                continue
            if k == "RestaurantsPriceRange2":
                if isinstance(v, int) and 1 <= v <= 4:
                    price = v
                else:
                    self.issue("attribute", bid, "bad_price_range", "warned", raw)
                continue
            attrs[k] = v
        hours = []
        for day, spec in (b.get("hours") or {}).items():
            d = DAY_INDEX.get(day)
            p = parse_hours(spec) if d is not None else None
            if p is None:
                self.issue("hours", bid, "unparsable_hours", "warned", f"{day}={spec}")
                continue
            hours.append((bid, d, p[0], p[1]))
        row = (bid, name, b.get("address"), a.city, (b.get("state") or "").strip().upper(),
               b.get("postal_code"), lat, lon, round(float(stars) * 2) / 2, int(b.get("review_count") or 0),
               bool(b.get("is_open")), price, json.dumps(attrs), self.run_id)
        return row, cats, hours

    # ------------------------------------------------------------------
    def run(self):
        a = self.args
        paths = {k: self.dir / v for k, v in FILES.items()}
        for p in paths.values():
            if not p.exists():
                sys.exit(f"missing {p}  (download the Yelp Open Dataset, see README)")
        t0 = time.time()
        meta = connect(autocommit=True)
        files = {p.name: sha256(p) for p in paths.values()}
        source = "synthetic" if (self.dir / "ground_truth_traits.json").exists() else "yelp_open_dataset"
        params = {k: v for k, v in vars(a).items()}
        self.run_id = meta.execute(
            "INSERT INTO ingest_run (source_name, source_files, params) VALUES (%s,%s,%s) RETURNING run_id",
            (source, json.dumps(files), json.dumps(params))).fetchone()[0]
        print(f"ingest_run {self.run_id}: hashed inputs in {time.time() - t0:.1f}s")
        try:
            with connect() as conn:
                counts = self._load(conn, paths)
                conn.commit()
        except Exception as e:
            meta.execute("UPDATE ingest_run SET status='failed', finished_at=now(), row_counts=%s WHERE run_id=%s",
                         (json.dumps({"error": str(e)[:300]}), self.run_id))
            raise
        meta.execute("UPDATE ingest_run SET status='succeeded', finished_at=now(), row_counts=%s WHERE run_id=%s",
                     (json.dumps(counts), self.run_id))
        with connect(autocommit=True) as conn:
            conn.execute("ANALYZE")
        print(f"done in {time.time() - t0:.1f}s: {counts}")

    def _load(self, conn, paths):
        a = self.args
        cur = conn.cursor()
        if a.replace:
            cur.execute("""TRUNCATE review_embedding, business_review_stats, review, business_hours,
                           business_category, category, business, yelp_user RESTART IDENTITY CASCADE""")

        # ---- businesses -------------------------------------------------
        biz_rows, cat_pairs, hour_rows = [], [], []
        with paths["business"].open() as f:
            for line in f:
                res = self.clean_business(json.loads(line))
                if res:
                    row, cats, hours = res
                    biz_rows.append(row)
                    cat_pairs += [(row[0], c) for c in dict.fromkeys(cats)]
                    hour_rows += hours
        with cur.copy("""COPY business (business_id, name, address, city, state, postal_code, latitude,
                         longitude, yelp_stars, yelp_review_count, is_open, price_range, attributes,
                         ingest_run_id) FROM STDIN""") as cp:
            for r in biz_rows:
                cp.write_row(r)
        cats = sorted({c for _, c in cat_pairs})
        cur.executemany("INSERT INTO category (name) SELECT %s WHERE NOT EXISTS "
                        "(SELECT 1 FROM category WHERE name = %s)", [(c, c) for c in cats])
        cat_id = dict(cur.execute("SELECT name, category_id FROM category").fetchall())
        with cur.copy("COPY business_category (business_id, category_id) FROM STDIN") as cp:
            for bid, c in cat_pairs:
                cp.write_row((bid, cat_id[c]))
        with cur.copy("COPY business_hours (business_id, dow, open_time, close_time) FROM STDIN") as cp:
            for r in hour_rows:
                cp.write_row(r)
        keep = {r[0] for r in biz_rows}
        print(f"  businesses kept: {len(keep)}")

        # ---- reviews -> staging ----------------------------------------
        cur.execute("""CREATE TEMP TABLE stg_review (seq BIGSERIAL, review_id TEXT, user_id TEXT,
                       business_id TEXT, stars NUMERIC, useful INT, funny INT, cool INT,
                       review_text TEXT, review_date TIMESTAMP) ON COMMIT DROP""")
        reviewers = set()
        with cur.copy("""COPY stg_review (review_id, user_id, business_id, stars, useful, funny, cool,
                         review_text, review_date) FROM STDIN""") as cp, paths["review"].open() as f:
            for line in f:
                r = json.loads(line)
                if r["business_id"] not in keep:
                    continue
                reviewers.add(r["user_id"])
                cp.write_row((r["review_id"], r["user_id"], r["business_id"], r["stars"],
                              max(0, r.get("useful", 0)), max(0, r.get("funny", 0)), max(0, r.get("cool", 0)),
                              r.get("text") or "", r["date"]))
        n_staged = cur.execute("SELECT count(*) FROM stg_review").fetchone()[0]
        print(f"  reviews staged: {n_staged}")

        # ---- users ------------------------------------------------------
        with cur.copy("""COPY yelp_user (user_id, name, yelping_since, yelp_review_count, fans,
                         average_stars, ingest_run_id) FROM STDIN""") as cp, paths["user"].open() as f:
            for line in f:
                u = json.loads(line)
                if u["user_id"] in reviewers:
                    cp.write_row((u["user_id"], u.get("name"), u["yelping_since"],
                                  max(0, u.get("review_count", 0)), max(0, u.get("fans", 0)),
                                  u.get("average_stars"), self.run_id))

        # ---- set-based review validation -> DQ log ----------------------
        rules = [
            ("duplicate_review_id",
             "seq NOT IN (SELECT min(seq) FROM stg_review GROUP BY review_id)"),
            ("stars_out_of_range", "stars NOT IN (1,2,3,4,5)"),
            ("blank_text", "btrim(review_text) = ''"),
            ("future_date", "review_date > now()"),
            ("unknown_user", "NOT EXISTS (SELECT 1 FROM yelp_user u WHERE u.user_id = s.user_id)"),
            ("predates_user_account",
             "EXISTS (SELECT 1 FROM yelp_user u WHERE u.user_id = s.user_id AND s.review_date < u.yelping_since)"),
        ]
        cur.execute("ALTER TABLE stg_review ADD COLUMN reject TEXT")
        for rule, pred in rules:
            cur.execute(f"UPDATE stg_review s SET reject = %s WHERE reject IS NULL AND {pred}", (rule,))
        cur.execute("""INSERT INTO data_quality_issue (run_id, entity, entity_key, rule, action, detail)
                       SELECT %s, 'review', review_id, reject, 'rejected', left(review_text, 80)
                       FROM stg_review WHERE reject IS NOT NULL""", (self.run_id,))
        cap = a.max_reviews_per_business
        cap_pred = "TRUE" if not cap else f"rn <= {int(cap)}"
        cur.execute("ALTER TABLE review DISABLE TRIGGER review_stats")
        cur.execute(f"""
            INSERT INTO review (review_id, user_id, business_id, stars, useful, funny, cool,
                                review_text, review_date, ingest_run_id)
            SELECT review_id, user_id, business_id, stars::smallint, useful, funny, cool,
                   review_text, review_date, %s
            FROM (SELECT s.*, row_number() OVER (PARTITION BY business_id ORDER BY review_date DESC) AS rn
                  FROM stg_review s WHERE reject IS NULL) x
            WHERE {cap_pred}""", (self.run_id,))
        n_reviews = cur.rowcount
        cur.execute("ALTER TABLE review ENABLE TRIGGER review_stats")
        cur.execute("CALL rebuild_review_stats()")

        # users with no surviving review are not needed
        cur.execute("DELETE FROM yelp_user u WHERE NOT EXISTS (SELECT 1 FROM review r WHERE r.user_id = u.user_id)")

        cur.executemany("""INSERT INTO data_quality_issue (run_id, entity, entity_key, rule, action, detail)
                           VALUES (%s,%s,%s,%s,%s,%s)""", [(self.run_id, *d) for d in self.dq])
        counts = {t: cur.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
                  for t in ("business", "category", "business_category", "business_hours", "yelp_user", "review")}
        counts["reviews_staged"] = n_staged
        counts["dq_issues"] = cur.execute("SELECT count(*) FROM data_quality_issue WHERE run_id=%s",
                                          (self.run_id,)).fetchone()[0]
        return counts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--city", default="Philadelphia")
    ap.add_argument("--state", default="PA")
    ap.add_argument("--category", default="Restaurants")
    ap.add_argument("--max-reviews-per-business", type=int, default=0, help="0 = keep all")
    ap.add_argument("--replace", action="store_true", help="truncate existing data first")
    Loader(ap.parse_args()).run()


if __name__ == "__main__":
    main()
