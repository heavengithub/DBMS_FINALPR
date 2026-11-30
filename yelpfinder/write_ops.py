"""Write operations (each one ACID transaction)."""
from __future__ import annotations

import secrets
import string
from datetime import datetime

ALPHABET = string.ascii_letters + string.digits + "-_"


def new_id() -> str:
    return "".join(secrets.choice(ALPHABET) for _ in range(22))


def post_review(conn, embedder, user_id: str, business_id: str, stars: int, text: str,
                review_date: datetime | None = None) -> str:
    """W1: insert a review AND its embedding atomically.
    Triggers fire inside the same transaction: review_validate (BEFORE) and
    review_stats (AFTER). If anything fails -- bad stars (CHECK), unknown
    business (FK), blank text (trigger), embedding error -- the whole
    transaction rolls back: no review, no vector, stats unchanged."""
    rid = new_id()
    vec = embedder.encode([text])[0] if embedder is not None else None
    with conn.transaction():
        conn.execute(
            """INSERT INTO review (review_id, user_id, business_id, stars, review_text, review_date)
               VALUES (%s, %s, %s, %s, %s, coalesce(%s, now()::timestamp))""",
            (rid, user_id, business_id, stars, text, review_date))
        if vec is not None:
            conn.execute(
                """INSERT INTO review_embedding (review_id, model_id, embedding)
                   SELECT %s, model_id, %s FROM embedding_model
                   ORDER BY created_at DESC LIMIT 1""", (rid, vec))
    return rid


def edit_review_text(conn, embedder, review_id: str, text: str) -> None:
    """W2: edit text. Trigger review_text_changed drops the stale vector; we
    re-embed in the same transaction so readers never see a half state."""
    with conn.transaction():
        conn.execute("UPDATE review SET review_text = %s WHERE review_id = %s", (text, review_id))
        if embedder is not None:
            conn.execute(
                """INSERT INTO review_embedding (review_id, model_id, embedding)
                   SELECT %s, model_id, %s FROM embedding_model ORDER BY created_at DESC LIMIT 1""",
                (review_id, embedder.encode([text])[0]))
