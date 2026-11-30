-- Q1  Structured search  (the NL -> RA -> SQL example in the report)
-- NL: "Show the 20 best-rated open restaurants in category :category that are
--      open on day :dow at time :t, cost at most :max_price dollar signs and
--      have at least :min_stars stars; break ties by number of reviews."
-- Open-at(d,t) covers normal hours, hours that cross midnight (opened today)
-- and the spill-over of yesterday's late-night hours.
SELECT b.business_id, b.name, b.yelp_stars, b.yelp_review_count, b.price_range
FROM business b
JOIN business_category bc ON bc.business_id = b.business_id
JOIN category c           ON c.category_id  = bc.category_id
WHERE c.name = %(category)s
  AND b.is_open
  AND b.price_range <= %(max_price)s
  AND b.yelp_stars  >= %(min_stars)s
  AND EXISTS (
        SELECT 1 FROM business_hours h
        WHERE h.business_id = b.business_id
          AND (   (h.dow = %(dow)s AND h.open_time <  h.close_time
                   AND %(t)s::time >= h.open_time AND %(t)s::time < h.close_time)
               OR (h.dow = %(dow)s AND h.open_time >= h.close_time
                   AND %(t)s::time >= h.open_time)
               OR (h.dow = (%(dow)s + 6) %% 7 AND h.open_time >= h.close_time
                   AND %(t)s::time < h.close_time)))
ORDER BY b.yelp_stars DESC, b.yelp_review_count DESC
LIMIT 20;
