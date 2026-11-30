-- Q5  Restaurant detail page: 10 most recent reviews
-- NL: "Show the ten newest reviews of restaurant :business_id with reviewer names."
SELECT r.review_id, u.name AS reviewer, r.stars, r.review_date, left(r.review_text, 300) AS text
FROM review r
JOIN yelp_user u USING (user_id)
WHERE r.business_id = %(business_id)s
ORDER BY r.review_date DESC
LIMIT 10;
