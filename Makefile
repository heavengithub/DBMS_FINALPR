# YelpFinder -- one-command reproduction.  Override variables on the command line, e.g.
#   make all DATA=data/yelp EMBEDDER=minilm
PY        ?= python3
DATA      ?= data/synthetic
CITY      ?= Philadelphia
STATE     ?= PA
EMBEDDER  ?= minilm
MAXREV    ?= 0

.PHONY: all db synthetic init load embed indexes eval figures test app clean

all: init load embed indexes test

db:            ## start PostgreSQL+pgvector in Docker
	docker compose up -d --wait

synthetic:     ## generate the synthetic Yelp-format dataset (no download needed)
	$(PY) etl/generate_synthetic.py --out data/synthetic

init:          ## (re)create schema, triggers, views
	$(PY) etl/init_db.py --reset

load:          ## ETL: JSON -> PostgreSQL with data-quality log + lineage
	$(PY) etl/load_yelp.py --data-dir $(DATA) --city "$(CITY)" --state $(STATE) --max-reviews-per-business $(MAXREV)

embed:         ## embed reviews (minilm = pre-trained; lsa = offline fallback)
	$(PY) etl/embed_reviews.py --model $(EMBEDDER)

indexes:       ## final physical design
	$(PY) etl/create_indexes.py

eval:          ## all physical-design experiments -> results/
	$(PY) eval/run_experiments.py

figures:       ## charts for the report -> docs/figures/
	$(PY) eval/make_figures.py

test:
	$(PY) -m pytest -q tests

app:
	streamlit run app/streamlit_app.py
