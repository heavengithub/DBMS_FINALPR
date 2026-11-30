-- Q2  Filter on JSON attributes
-- NL: "Kid-friendly restaurants with outdoor seating and free WiFi, at most $$,
--      best local rating first (min. 5 reviews in our data)."
-- attributes ->> 'key' extracts one JSON value as text, so each condition is a
-- plain equality that a B+-tree index on those expressions can answer (E3).
SELECT b.business_id, b.name, b.price_range, s.avg_stars, s.n_reviews,
       b.attributes ->> 'NoiseLevel' AS noise
FROM business b
JOIN business_review_stats s ON s.business_id = b.business_id
WHERE b.attributes ->> 'WiFi'           = %(wifi)s
  AND b.attributes ->> 'OutdoorSeating' = %(outdoor)s
  AND b.attributes ->> 'GoodForKids'    = %(kids)s
  AND b.price_range <= %(max_price)s
  AND s.n_reviews >= 5
ORDER BY s.avg_stars DESC, s.n_reviews DESC
LIMIT 20;
