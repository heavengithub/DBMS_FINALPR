-- Q6  Category analytics (aggregation + GROUP BY / HAVING)
-- NL: "For every cuisine with at least :min_biz restaurants: how many restaurants,
--      their average Yelp rating, share still open, and review volume in our data."
SELECT c.name                                  AS category,
       count(*)                                AS restaurants,
       round(avg(b.yelp_stars), 2)             AS avg_yelp_stars,
       round(avg(b.is_open::int), 2)           AS share_open,
       coalesce(sum(s.n_reviews), 0)           AS reviews_in_db,
       round(avg(b.price_range), 2)            AS avg_price
FROM category c
JOIN business_category bc USING (category_id)
JOIN business b           USING (business_id)
LEFT JOIN business_review_stats s USING (business_id)
WHERE c.name <> 'Restaurants'
GROUP BY c.name
HAVING count(*) >= %(min_biz)s
ORDER BY avg_yelp_stars DESC;
