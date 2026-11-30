-- =====================================================================
-- Triggers: integrity rules that CHECK/FK constraints cannot express,
-- plus maintenance of the materialised business_review_stats aggregate.
-- =====================================================================

-- T1. Review validation (BEFORE INSERT/UPDATE)
--   * review text must be non-blank (normalised: trimmed)
--   * review cannot be dated in the future
--   * review cannot pre-date the reviewer's Yelp account
CREATE OR REPLACE FUNCTION trg_review_validate() RETURNS trigger
LANGUAGE plpgsql AS $$
DECLARE
    v_since TIMESTAMP;
BEGIN
    NEW.review_text := btrim(NEW.review_text);
    IF NEW.review_text = '' THEN
        RAISE EXCEPTION 'review % has empty text', NEW.review_id
            USING ERRCODE = 'check_violation';
    END IF;
    IF NEW.review_date > now() + interval '1 day' THEN
        RAISE EXCEPTION 'review % dated in the future (%)', NEW.review_id, NEW.review_date
            USING ERRCODE = 'check_violation';
    END IF;
    SELECT yelping_since INTO v_since FROM yelp_user WHERE user_id = NEW.user_id;
    IF v_since IS NOT NULL AND NEW.review_date < v_since THEN
        RAISE EXCEPTION 'review % (%) predates account of user % (%)',
            NEW.review_id, NEW.review_date, NEW.user_id, v_since
            USING ERRCODE = 'check_violation';
    END IF;
    RETURN NEW;
END $$;

CREATE TRIGGER review_validate
    BEFORE INSERT OR UPDATE OF review_text, review_date, user_id ON review
    FOR EACH ROW EXECUTE FUNCTION trg_review_validate();


-- T2. Keep business_review_stats consistent with review (AFTER I/U/D).
-- Every business gets its stats row when it is loaded, so the trigger only
-- needs UPDATE. The update is relative (n = n + 1): it locks the stats row, so
-- two concurrent writers for the same restaurant run one after the other
-- instead of overwriting each other (no lost update).
CREATE OR REPLACE FUNCTION trg_review_stats() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    -- (In SET, the right-hand sides see the row's values BEFORE this update.)
    IF TG_OP IN ('DELETE', 'UPDATE') THEN          -- remove the old review
        UPDATE business_review_stats
           SET n_reviews = n_reviews - 1,
               sum_stars = sum_stars - OLD.stars,
               avg_stars = CASE WHEN n_reviews - 1 = 0 THEN NULL
                                ELSE round((sum_stars - OLD.stars)::numeric / (n_reviews - 1), 3) END
         WHERE business_id = OLD.business_id;
    END IF;
    IF TG_OP IN ('INSERT', 'UPDATE') THEN          -- add the new review
        UPDATE business_review_stats
           SET n_reviews      = n_reviews + 1,
               sum_stars      = sum_stars + NEW.stars,
               avg_stars      = round((sum_stars + NEW.stars)::numeric / (n_reviews + 1), 3),
               last_review_at = GREATEST(last_review_at, NEW.review_date)
         WHERE business_id = NEW.business_id;
    END IF;
    RETURN NULL;   -- AFTER trigger: return value ignored
END $$;

CREATE TRIGGER review_stats
    AFTER INSERT OR DELETE OR UPDATE OF stars, business_id ON review
    FOR EACH ROW EXECUTE FUNCTION trg_review_stats();


-- T3. Embedding invalidation: if a review's text changes, its stored
-- embedding no longer describes it -> delete it; the embedding job
-- re-embeds everything listed in view reviews_missing_embedding.
CREATE OR REPLACE FUNCTION trg_review_text_changed() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    IF NEW.review_text IS DISTINCT FROM OLD.review_text THEN
        DELETE FROM review_embedding WHERE review_id = NEW.review_id;
    END IF;
    RETURN NULL;
END $$;

CREATE TRIGGER review_text_changed
    AFTER UPDATE OF review_text ON review
    FOR EACH ROW EXECUTE FUNCTION trg_review_text_changed();


-- Helper used after bulk loads (the stats trigger is disabled during the
-- bulk insert and the aggregate is rebuilt with one GROUP BY, which is much
-- faster than firing the trigger once per review). Every business gets a row,
-- including businesses with no reviews yet.
CREATE OR REPLACE PROCEDURE rebuild_review_stats()
LANGUAGE sql AS $$
    DELETE FROM business_review_stats;
    INSERT INTO business_review_stats (business_id, n_reviews, sum_stars, last_review_at, avg_stars)
    SELECT b.business_id, count(r.review_id), coalesce(sum(r.stars), 0), max(r.review_date),
           round(avg(r.stars), 3)
    FROM business b LEFT JOIN review r ON r.business_id = b.business_id
    GROUP BY b.business_id;
$$;
