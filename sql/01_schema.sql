-- =====================================================================
-- YelpFinder: Hybrid Restaurant Search  --  logical schema
-- PostgreSQL 16 + pgvector >= 0.8
-- Run order: 00_extensions -> 01_schema -> 02_triggers -> 03_views
--            (load data) -> 04_indexes
-- =====================================================================

-- ---------------------------------------------------------------------
-- Provenance / lineage: one row per ETL execution
-- ---------------------------------------------------------------------
CREATE TABLE ingest_run (
    run_id        SERIAL PRIMARY KEY,
    source_name   TEXT        NOT NULL,              -- 'yelp_open_dataset' | 'synthetic'
    source_files  JSONB       NOT NULL DEFAULT '{}', -- {file_name: sha256}
    params        JSONB       NOT NULL DEFAULT '{}', -- {city, state, caps, ...}
    started_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at   TIMESTAMPTZ,
    status        TEXT        NOT NULL DEFAULT 'running'
                  CHECK (status IN ('running', 'succeeded', 'failed')),
    row_counts    JSONB       NOT NULL DEFAULT '{}',
    CHECK (finished_at IS NULL OR finished_at >= started_at)
);

-- Data-quality log: every rejected / repaired / suspicious source record
CREATE TABLE data_quality_issue (
    issue_id    BIGSERIAL PRIMARY KEY,
    run_id      INT  NOT NULL REFERENCES ingest_run(run_id) ON DELETE CASCADE,
    entity      TEXT NOT NULL CHECK (entity IN ('business', 'review', 'user', 'hours', 'attribute')),
    entity_key  TEXT,                       -- source id of the offending record
    rule        TEXT NOT NULL,              -- e.g. 'stars_out_of_range'
    action      TEXT NOT NULL CHECK (action IN ('rejected', 'repaired', 'warned')),
    detail      TEXT,
    logged_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ---------------------------------------------------------------------
-- Core entities
-- ---------------------------------------------------------------------
CREATE TABLE business (
    business_id       VARCHAR(22) PRIMARY KEY CHECK (length(business_id) = 22),
    name              TEXT        NOT NULL CHECK (btrim(name) <> ''),
    address           TEXT,
    city              TEXT        NOT NULL,
    state             VARCHAR(3)  NOT NULL,
    postal_code       VARCHAR(10),
    latitude          DOUBLE PRECISION CHECK (latitude  BETWEEN -90  AND 90),
    longitude         DOUBLE PRECISION CHECK (longitude BETWEEN -180 AND 180),
    -- Yelp's published rating (rounded to .5, computed by Yelp over ALL of
    -- its reviews, not only the ones in our subset) -> not derivable here.
    yelp_stars        NUMERIC(2,1) NOT NULL
                      CHECK (yelp_stars BETWEEN 1 AND 5 AND yelp_stars * 2 = trunc(yelp_stars * 2)),
    yelp_review_count INT         NOT NULL CHECK (yelp_review_count >= 0),
    is_open           BOOLEAN     NOT NULL,
    -- Promoted out of the JSON attributes: the most frequent structured
    -- filter, so it gets a typed column, statistics and a B-tree.
    price_range       SMALLINT    CHECK (price_range BETWEEN 1 AND 4),
    -- Remaining sparse, heterogeneous Yelp attributes (cleaned to real JSON)
    attributes        JSONB       NOT NULL DEFAULT '{}'
                      CHECK (jsonb_typeof(attributes) = 'object'),
    ingest_run_id     INT REFERENCES ingest_run(run_id) ON DELETE SET NULL
);

CREATE TABLE category (
    category_id SERIAL PRIMARY KEY,
    name        TEXT NOT NULL UNIQUE CHECK (btrim(name) <> '')     -- candidate key
);

-- M:N business <-> category
CREATE TABLE business_category (
    business_id VARCHAR(22) NOT NULL REFERENCES business(business_id) ON DELETE CASCADE,
    category_id INT         NOT NULL REFERENCES category(category_id) ON DELETE RESTRICT,
    PRIMARY KEY (business_id, category_id)
);

-- Weekly opening hours. dow: 0 = Monday ... 6 = Sunday (ISO-1).
-- close_time <= open_time means the interval crosses midnight;
-- open_time = close_time = 00:00 means open 24 hours.
CREATE TABLE business_hours (
    business_id VARCHAR(22) NOT NULL REFERENCES business(business_id) ON DELETE CASCADE,
    dow         SMALLINT    NOT NULL CHECK (dow BETWEEN 0 AND 6),
    open_time   TIME        NOT NULL,
    close_time  TIME        NOT NULL,
    PRIMARY KEY (business_id, dow)
);

CREATE TABLE yelp_user (
    user_id           VARCHAR(22) PRIMARY KEY CHECK (length(user_id) = 22),
    name              TEXT,
    yelping_since     TIMESTAMP   NOT NULL,
    yelp_review_count INT         NOT NULL DEFAULT 0 CHECK (yelp_review_count >= 0),
    fans              INT         NOT NULL DEFAULT 0 CHECK (fans >= 0),
    average_stars     NUMERIC(3,2) CHECK (average_stars BETWEEN 0 AND 5),
    ingest_run_id     INT REFERENCES ingest_run(run_id) ON DELETE SET NULL
);

CREATE TABLE review (
    review_id     VARCHAR(22) PRIMARY KEY CHECK (length(review_id) = 22),
    user_id       VARCHAR(22) NOT NULL REFERENCES yelp_user(user_id) ON DELETE CASCADE,
    business_id   VARCHAR(22) NOT NULL REFERENCES business(business_id) ON DELETE CASCADE,
    stars         SMALLINT    NOT NULL CHECK (stars BETWEEN 1 AND 5),
    useful        INT         NOT NULL DEFAULT 0 CHECK (useful >= 0),
    funny         INT         NOT NULL DEFAULT 0 CHECK (funny  >= 0),
    cool          INT         NOT NULL DEFAULT 0 CHECK (cool   >= 0),
    review_text   TEXT        NOT NULL,
    review_date   TIMESTAMP   NOT NULL,
    ingest_run_id INT REFERENCES ingest_run(run_id) ON DELETE SET NULL  -- NULL = posted via app
);

-- ---------------------------------------------------------------------
-- Vector component (pgvector)
-- ---------------------------------------------------------------------
CREATE TABLE embedding_model (
    model_id   SMALLSERIAL PRIMARY KEY,
    name       TEXT     NOT NULL UNIQUE,     -- e.g. 'all-MiniLM-L6-v2', 'lsa-tfidf-svd-384'
    dim        SMALLINT NOT NULL CHECK (dim > 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- 1:1 with review, kept in its own relation (vertical partition):
-- a 384-d vector is ~1.5 KB, so storing it inline would roughly double
-- the width of every review tuple scanned by the relational queries.
CREATE TABLE review_embedding (
    review_id  VARCHAR(22) PRIMARY KEY REFERENCES review(review_id) ON DELETE CASCADE,
    model_id   SMALLINT    NOT NULL REFERENCES embedding_model(model_id),
    embedding  vector(384) NOT NULL
);

-- ---------------------------------------------------------------------
-- Stored aggregate (intentional denormalisation, kept correct by trigger T2)
-- ---------------------------------------------------------------------
CREATE TABLE business_review_stats (
    business_id    VARCHAR(22) PRIMARY KEY REFERENCES business(business_id) ON DELETE CASCADE,
    n_reviews      INT       NOT NULL DEFAULT 0 CHECK (n_reviews >= 0),
    sum_stars      INT       NOT NULL DEFAULT 0 CHECK (sum_stars >= 0),
    last_review_at TIMESTAMP,
    avg_stars      NUMERIC(4,3) CHECK (avg_stars BETWEEN 1 AND 5),   -- NULL when n_reviews = 0
    CHECK (sum_stars BETWEEN n_reviews AND 5 * n_reviews)
);
