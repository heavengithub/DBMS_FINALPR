# YelpFinder: Hybrid Restaurant Search on PostgreSQL + pgvector

CSDS 341 Final Project (Fall 2026). YelpFinder is a PostgreSQL database of one city's Yelp restaurants. It answers three kinds of question in SQL:

- **Structured filters:** category, price, rating, "open at" day and time.
- **Semi-structured attributes:** JSON, e.g. `{"GoodForKids": true, "WiFi": "free"}`.
- **Semantic search over reviews:** pgvector, e.g. *"romantic candlelit dinner for our anniversary"*.

It also includes a workload-driven index design with a measured evaluation, triggers, transactional writes, data-quality and lineage tracking, and a Streamlit UI.

```
Yelp JSON ──► ETL (clean, DQ log, lineage) ──► PostgreSQL 16 ◄── Streamlit app
                                               ├ relational core (BCNF) + B+-tree indexes
                                               ├ JSON attributes + B+-tree on JSON values
                                               ├ review_embedding vector(384) + HNSW
                                               └ triggers, views, materialized view
```

## 1. Requirements

| | Version tested |
|---|---|
| PostgreSQL | 16 |
| pgvector | ≥ 0.5 (HNSW indexes); tested with 0.8.0 |
| Python | 3.10 – 3.13 |

The easiest setup is Docker (`docker compose up -d`). It uses the official `pgvector/pgvector:pg16` image with the settings we benchmarked with.

```bash
git clone <this repo> && cd yelpfinder
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # DATABASE_URL=postgresql://yelp:yelp@localhost:5432/yelpfinder
export $(cat .env)
docker compose up -d --wait     # or use your own PostgreSQL 16 + pgvector
```

<details><summary>Without Docker (Ubuntu)</summary>

```bash
sudo apt install postgresql-16 postgresql-16-pgvector
sudo -u postgres psql -c "CREATE ROLE yelp LOGIN SUPERUSER PASSWORD 'yelp'" -c "CREATE DATABASE yelpfinder OWNER yelp"
```
</details>

## 2. Get the data

### Option A: real Yelp Open Dataset (used for the final results)
1. Download it from https://business.yelp.com/data/resources/open-dataset/ (accept the Yelp Dataset Terms of Use: academic, non-commercial use, no redistribution, so **the data is not in this repo**).
2. Extract `yelp_academic_dataset_business.json`, `..._review.json` and `..._user.json` into `data/yelp/`.

### Option B: synthetic data in the same format (no download, about 10 s)
```bash
make synthetic        # writes data/synthetic/*.json: 6,000 businesses, 250k reviews, 50k users
```
The generator (`etl/generate_synthetic.py`, seed 341) reproduces Yelp's file layout and its quirks, such as attribute values stored as Python-literal strings (`"u'free'"`, `"{'romantic': False}"`). It also injects documented data-quality defects so the cleaning rules are exercised. It writes ground-truth "traits" per restaurant, which are used only to sanity-check semantic search.

## 3. Build everything

```bash
make all DATA=data/yelp     EMBEDDER=minilm   # real data, pre-trained embeddings
make all DATA=data/synthetic EMBEDDER=lsa     # fully offline variant
```
`make all` runs these steps:

| Step | Command | What it does |
|---|---|---|
| init | `python etl/init_db.py --reset` | schema, constraints, triggers, views (`sql/00..03`) |
| load | `python etl/load_yelp.py --data-dir DATA --city Philadelphia --state PA` | one-transaction ETL with data-quality log and lineage |
| embed | `python etl/embed_reviews.py --model minilm\|lsa` | review vectors, then refreshes the materialized view |
| indexes | `python etl/create_indexes.py` | final physical design (`sql/04_indexes.sql`) |
| test | `pytest -q` | 16 tests: constraints, triggers, rollback, concurrency, workload |

Useful options:

- `--max-reviews-per-business N` caps reviews per restaurant (newest kept). This helps on a laptop with the real data.
- `CITY=... STATE=...` changes the city.

**Embedders.** `minilm` is `sentence-transformers/all-MiniLM-L6-v2`. It is pre-trained, produces 384-d vectors, and needs a one-time model download. `lsa` is TF-IDF followed by TruncatedSVD to 384-d, fitted on the review corpus. It is fully offline and deterministic. Both produce the same dimension, so the schema does not change. The model name is stored in `embedding_model`, which prevents mixing vectors from different models.

Timings on 2 vCPU / 7 GB RAM with the synthetic set: load 10 s, LSA embed 60 s, index build 55 s (mostly HNSW). With the real Philadelphia data and MiniLM on a CPU, expect roughly 10–30 min for embedding; use `--max-reviews-per-business 30` to shorten it.

## 4. Run the app

```bash
make app            # streamlit run app/streamlit_app.py   ->  http://localhost:8501
```
The app has six tabs:

1. **Search:** hybrid search combining filters, JSON attributes and semantic text.
2. **Restaurant:** card, hours, latest reviews, rating trend and similar restaurants.
3. **Analytics:** Q6–Q8.
4. **Post a review:** a transaction demo. Try stars = 6 or blank text to see a ROLLBACK.
5. **Workload & plans:** runs any query and shows EXPLAIN ANALYZE.
6. **Data quality & lineage.**

## 5. Reproduce the evaluation

```bash
make eval       # eval/run_experiments.py   (~6 min)  -> results/*.csv, results/plans/*.txt
make figures    # eval/make_figures.py                 -> docs/figures/*.png
```

| Exp. | Question |
|---|---|
| E1 | Q5 "newest reviews": no index vs hash vs B+-tree `(business_id)` vs B+-tree `(business_id, review_date DESC)` |
| E2 | Q1 structured search: reversed `business_category` index, composite B+-tree on `business` |
| E3 | Q2 JSON attribute filter: seq scan vs B+-tree on the JSON values, at 1× and 20× table size |
| E4 | Q3 vector search: exact scan vs HNSW vector index (ef_search), recall and latency |
| E5 | Q4 hybrid search: vector index first vs filter first, for filters of different selectivity |
| E6 | Write cost: inserts per second with no / B-tree / B-tree + HNSW indexes (rolled back) |

Method: server-side `Planning + Execution Time` from `EXPLAIN (ANALYZE, BUFFERS)`, warm cache, 3 warm-up runs then 15 measured runs, reported as median and p95. Parameters are bound exactly as the app sends them.

## 6. Repository layout

```
sql/00_extensions.sql  01_schema.sql  02_triggers.sql  03_views.sql  04_indexes.sql
sql/queries/q01..q10_*.sql        the workload (each starts with its natural-language request)
etl/   generate_synthetic.py  init_db.py  load_yelp.py  embed_reviews.py  create_indexes.py
yelpfinder/  db.py  embedder.py  workload.py  write_ops.py (transactions)
app/streamlit_app.py
eval/  run_experiments.py  make_figures.py
tests/test_system.py
docs/  er_conceptual.dot  schema.dot  architecture.dot  figures/
results/  *.csv  plans/*.txt  summary.json
```

## 7. Data source and licence
- **Yelp Open Dataset.** Yelp Inc., used under the Yelp Dataset Terms of Use (academic, non-commercial). It is not redistributed here; `etl/load_yelp.py` rebuilds our subset deterministically from the official files, and records their SHA-256 hashes in `ingest_run`.
- **Synthetic data.** Generated by `etl/generate_synthetic.py` (seed 341).
- **all-MiniLM-L6-v2.** Apache-2.0.
