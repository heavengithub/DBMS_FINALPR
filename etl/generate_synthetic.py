"""
Generate a synthetic dataset in the *exact file format* of the Yelp Open
Dataset (one JSON object per line, same field names, same quirks such as
attribute values stored as Python-literal strings: "u'free'", "True",
"{'romantic': False, ...}").

Why: the real dataset must be downloaded manually from yelp.com/dataset
(licence: Yelp Dataset Terms of Use, academic/non-commercial). This
generator lets anyone run the full pipeline, tests and benchmarks without
it, and lets us inject *known* data-quality defects and *known* semantic
traits (ground truth for evaluating semantic search).

Usage:
    python etl/generate_synthetic.py --out data/synthetic --businesses 6000 \
        --reviews 200000 --users 50000 --seed 341
"""
from __future__ import annotations

import argparse
import json
import random
import string
from datetime import datetime, timedelta
from pathlib import Path

CITY, STATE = "Philadelphia", "PA"
OTHER_CITIES = [("Tampa", "FL"), ("Nashville", "TN"), ("Reno", "NV")]

CUISINES = {
    "Italian":   ["margherita pizza", "carbonara", "lasagna", "tiramisu", "gnocchi", "risotto", "cannoli"],
    "Mexican":   ["al pastor tacos", "carnitas", "guacamole", "enchiladas", "churros", "birria", "elote"],
    "Chinese":   ["soup dumplings", "mapo tofu", "dan dan noodles", "peking duck", "scallion pancakes", "kung pao chicken"],
    "Japanese":  ["omakase", "tonkotsu ramen", "spicy tuna roll", "gyoza", "katsu curry", "sashimi"],
    "Indian":    ["butter chicken", "garlic naan", "chana masala", "biryani", "samosas", "lamb vindaloo"],
    "Thai":      ["pad thai", "green curry", "tom yum soup", "mango sticky rice", "drunken noodles", "khao soi"],
    "American (Traditional)": ["cheeseburger", "fried chicken", "mac and cheese", "meatloaf", "onion rings", "apple pie"],
    "Pizza":     ["pepperoni slice", "white pizza", "garlic knots", "calzone", "grandma pie", "buffalo wings"],
    "Cheesesteaks": ["cheesesteak wit whiz", "chicken cheesesteak", "roast pork sandwich", "hoagie", "cheese fries"],
    "Breakfast & Brunch": ["eggs benedict", "pancakes", "french toast", "avocado toast", "breakfast burrito", "mimosas"],
    "Vietnamese": ["pho", "banh mi", "spring rolls", "bun cha", "vietnamese iced coffee", "broken rice"],
    "Mediterranean": ["falafel", "hummus", "chicken shawarma", "lamb kebab", "baba ganoush", "baklava"],
    "Korean":    ["korean fried chicken", "bibimbap", "bulgogi", "kimchi jjigae", "japchae", "tteokbokki"],
    "Seafood":   ["lobster roll", "raw oysters", "fish and chips", "crab cakes", "clam chowder", "grilled salmon"],
    "Vegan":     ["jackfruit tacos", "beyond burger", "cauliflower wings", "tofu scramble", "lentil soup", "acai bowl"],
    "Cafes":     ["latte", "croissant", "matcha", "cold brew", "almond scone", "quiche"],
}
EXTRA_CATS = ["Bars", "Sandwiches", "Desserts", "Salad", "Fast Food", "Food Trucks",
              "Wine Bars", "Cocktail Bars", "Noodles", "Sushi Bars", "Diners", "Steakhouses"]

# Latent traits: each maps to Yelp attributes + phrases that reviews use.
TRAITS = {
    "romantic":    ("a perfect date night spot", "romantic candlelit atmosphere", "great for an anniversary dinner",
                    "intimate and dimly lit", "took my partner here for our anniversary"),
    "kid_friendly": ("great place to bring the kids", "family friendly with a kids menu", "our children loved it",
                     "high chairs and crayons for the little ones", "perfect for a family dinner"),
    "outdoor":     ("lovely outdoor patio", "we sat outside on the terrace", "the sidewalk seating is great in summer",
                    "beautiful garden seating outside"),
    "vegan":       ("lots of vegan options", "plant based menu is excellent", "great for vegetarians",
                    "they clearly label gluten free and vegan dishes"),
    "late_night":  ("open late after the bars close", "perfect late night munchies", "still serving food at 2am",
                    "great after a night out"),
    "work_friendly": ("quiet enough to work on my laptop", "free wifi and plenty of outlets", "good spot to study",
                      "I camp here with my laptop for hours"),
    "noisy":       ("very loud and crowded", "hard to hear each other over the music", "the noise level is intense",
                    "lively and boisterous crowd"),
    "spicy":       ("the food is seriously spicy", "bring tissues, the heat is real", "they did not hold back on the chili",
                    "fiery and full of spice"),
    "budget":      ("cheap eats and huge portions", "great value for the money", "very affordable", "budget friendly"),
}
POS = ["Absolutely loved it.", "Fantastic experience overall.", "Will definitely be back.",
       "One of my favorite spots in the city.", "Service was warm and attentive.", "Everything came out fast and hot."]
NEU = ["It was fine, nothing special.", "Decent but a bit overpriced.", "Service was ok.",
       "Solid option if you are in the neighborhood.", "Some dishes were better than others."]
NEG = ["Really disappointing visit.", "We waited forever for our food.", "The staff was rude.",
       "Food arrived cold and bland.", "Would not come back.", "Way too expensive for what you get."]
NAME_A = ["Golden", "Little", "Blue", "Old", "Happy", "Red", "Corner", "Liberty", "Rittenhouse", "Fishtown",
          "Passyunk", "Spruce", "Lucky", "Jade", "Olive", "Iron", "Copper", "Saffron", "Market", "Broad Street"]
NAME_B = ["Kitchen", "Bistro", "House", "Table", "Grill", "Garden", "Cafe", "Diner", "Eatery", "Tavern",
          "Spot", "Room", "Bar", "Counter", "Trattoria", "Cantina", "Noodle Bar", "Bakery"]
FIRST = ["Alex", "Sam", "Jordan", "Taylor", "Priya", "Wei", "Maria", "Chris", "Aisha", "Diego", "Emma",
         "Noah", "Olivia", "Liam", "Sofia", "Raj", "Mei", "Omar", "Grace", "Lucas"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

ID_ALPHABET = string.ascii_letters + string.digits + "-_"


def yid(rng: random.Random) -> str:
    return "".join(rng.choice(ID_ALPHABET) for _ in range(22))


def pybool(v: bool) -> str:
    return "True" if v else "False"


def make_attributes(rng, traits, price):
    """Yelp-style attributes: values are *strings* holding Python literals."""
    a = {
        "RestaurantsPriceRange2": str(price),
        "RestaurantsTakeOut": pybool(rng.random() < 0.85),
        "RestaurantsDelivery": pybool(rng.random() < 0.6),
        "RestaurantsReservations": pybool("romantic" in traits or rng.random() < 0.3),
        "GoodForKids": pybool("kid_friendly" in traits),
        "OutdoorSeating": pybool("outdoor" in traits),
        "WiFi": rng.choice(["u'free'", "'free'"]) if "work_friendly" in traits else rng.choice(["u'no'", "'no'", "None"]),
        "NoiseLevel": "u'loud'" if "noisy" in traits else rng.choice(["u'average'", "u'quiet'", "'average'"]),
        "Alcohol": rng.choice(["u'full_bar'", "u'beer_and_wine'", "u'none'", "'none'"]),
        "Ambience": "{" + ", ".join(f"'{k}': {pybool(v)}" for k, v in {
            "romantic": "romantic" in traits, "intimate": "romantic" in traits and rng.random() < .6,
            "casual": "romantic" not in traits, "trendy": rng.random() < .2,
            "touristy": rng.random() < .05}.items()) + "}",
        "BusinessParking": "{'garage': %s, 'street': %s, 'lot': %s}" % (
            pybool(rng.random() < .2), pybool(rng.random() < .7), pybool(rng.random() < .3)),
    }
    if "vegan" in traits:
        a["DietaryRestrictions"] = "{'vegan': True, 'vegetarian': True, 'gluten-free': %s}" % pybool(rng.random() < .5)
    # Randomly drop keys: real Yelp attributes are sparse.
    for k in list(a):
        if k != "RestaurantsPriceRange2" and rng.random() < 0.12:
            del a[k]
    return a


def make_hours(rng, traits):
    if rng.random() < 0.07:
        return None                                   # Yelp: hours missing
    hours = {}
    opens = rng.choice([7, 8, 10, 11, 11, 11, 12, 16, 17])
    closes = rng.choice([21, 22, 22, 23]) if opens >= 10 else rng.choice([15, 16, 21])
    if "late_night" in traits:
        closes = rng.choice([1, 2, 3])                # crosses midnight
    for d in DAYS:
        if rng.random() < 0.12:
            continue                                  # closed that day
        c = closes + (1 if d in ("Friday", "Saturday") and closes not in (0, 1, 2, 3) and closes < 23 else 0)
        hours[d] = f"{opens}:0-{c}:0"
    if rng.random() < 0.02:
        hours[rng.choice(DAYS)] = "0:0-0:0"           # Yelp's "open 24h"
    if rng.random() < 0.004:
        hours["Funday"] = "9:0-17:0"                  # injected defect: bad day name
    if rng.random() < 0.004:
        hours["Monday"] = "25:0-9:61"                 # injected defect: bad time
    return hours


CONTEXT = ["Came here on a {day} {meal} with my {who}.", "We were a party of {n}.", "Waited about {m} minutes for a table.",
           "Stopped by for a quick {meal} on a {day}.", "Ordered takeout for {n} people.",
           "My {who} recommended this place.", "Second visit this {season}.", "First time trying {cuisine} food here.",
           "Parking on {street} was {park}.", "Our server {server} was {sv}."]
FILL = dict(day=["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
            meal=["lunch", "dinner", "brunch", "late dinner", "breakfast"],
            who=["sister", "roommate", "coworkers", "parents", "friends", "boyfriend", "girlfriend", "wife", "husband", "team"],
            season=["spring", "summer", "fall", "winter", "month", "year"],
            street=["Market", "Chestnut", "Walnut", "South", "Girard", "Spring Garden"],
            park=["easy", "a nightmare", "tight", "fine"],
            server=["Sam", "Maria", "Jay", "Kim", "Luis", "Ana", "Tom", "Nia"],
            sv=["friendly", "attentive", "slow", "rushed", "great", "forgetful"])


def context_sentence(rng, cuisine):
    t = rng.choice(CONTEXT)
    return t.format(n=rng.randint(2, 12), m=rng.choice([5, 10, 15, 20, 30, 45, 60]), cuisine=cuisine,
                    **{k: rng.choice(v) for k, v in FILL.items()})


def review_text(rng, biz, stars):
    dish = rng.choice(biz["_dishes"])
    parts = [rng.choice(POS if stars >= 4 else NEU if stars == 3 else NEG)]
    parts.append(f"I ordered the {dish}" + (" and it was excellent." if stars >= 4 else
                                              " and it was just okay." if stars == 3 else " and it was not good."))
    for t in biz["_traits"]:
        if rng.random() < 0.55:
            parts.append(rng.choice(TRAITS[t]).capitalize() + ".")
    if rng.random() < 0.3:
        parts.append(f"Also tried the {rng.choice(biz['_dishes'])}.")
    for _ in range(rng.randint(1, 3)):
        parts.append(context_sentence(rng, biz["_cuisine"]))
    rng.shuffle(parts)
    return " ".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--businesses", type=int, default=6000)
    ap.add_argument("--reviews", type=int, default=250_000)
    ap.add_argument("--users", type=int, default=50_000)
    ap.add_argument("--seed", type=int, default=341)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # ---------------- users ----------------
    users = []
    start = datetime(2006, 1, 1)
    for _ in range(args.users):
        since = start + timedelta(days=rng.randint(0, 5000), seconds=rng.randint(0, 86399))
        users.append({"user_id": yid(rng), "name": rng.choice(FIRST), "review_count": 0,
                      "yelping_since": since.strftime("%Y-%m-%d %H:%M:%S"), "useful": rng.randint(0, 200),
                      "funny": rng.randint(0, 50), "cool": rng.randint(0, 50), "elite": "", "friends": "None",
                      "fans": int(rng.paretovariate(2.5)) - 1, "average_stars": 0.0})
    # long-tailed activity: a few heavy reviewers
    user_weights = [rng.lognormvariate(0, 1.0) for _ in users]

    # ---------------- businesses ----------------
    businesses = []
    cuisine_names = list(CUISINES)
    for i in range(args.businesses):
        in_city = rng.random() < 0.9
        city, state = (CITY, STATE) if in_city else rng.choice(OTHER_CITIES)
        is_restaurant = rng.random() < 0.92
        cuisine = rng.choice(cuisine_names)
        traits = [t for t, p in [("romantic", .12), ("kid_friendly", .25), ("outdoor", .3), ("vegan", .12),
                                 ("late_night", .08), ("work_friendly", .1), ("noisy", .15), ("spicy", .1),
                                 ("budget", .25)] if rng.random() < p]
        if cuisine in ("Vegan",) and "vegan" not in traits:
            traits.append("vegan")
        if cuisine in ("Thai", "Indian", "Korean") and rng.random() < .4 and "spicy" not in traits:
            traits.append("spicy")
        if cuisine == "Cafes" and rng.random() < .5 and "work_friendly" not in traits:
            traits.append("work_friendly")
        price = 1 if "budget" in traits else (rng.choice([3, 4]) if "romantic" in traits else rng.choice([1, 2, 2, 2, 3]))
        cats = (["Restaurants"] if is_restaurant else ["Shopping"]) + [cuisine] + rng.sample(EXTRA_CATS, rng.randint(0, 2))
        if cuisine == "Cafes":
            cats.append("Coffee & Tea")
        rng.shuffle(cats)
        quality = min(5.0, max(1.2, rng.gauss(3.7, 0.7)))
        b = {
            "business_id": yid(rng),
            "name": f"{rng.choice(NAME_A)} {rng.choice(NAME_B)}" + (f" {cuisine.split()[0]}" if rng.random() < .3 else ""),
            "address": f"{rng.randint(1, 9999)} {rng.choice(['Market', 'Chestnut', 'Walnut', 'South', 'Girard', 'Spring Garden', 'Passyunk'])} St",
            "city": city if rng.random() > 0.01 else city.upper() + " ",   # injected: inconsistent casing/whitespace
            "state": state,
            "postal_code": str(rng.randint(19102, 19154)),
            "latitude": 39.95 + rng.gauss(0, 0.03),
            "longitude": -75.16 + rng.gauss(0, 0.03),
            "stars": 0.0, "review_count": 0,
            "is_open": int(rng.random() < 0.8),
            "attributes": make_attributes(rng, traits, price) if rng.random() > 0.03 else None,
            "categories": ", ".join(cats),
            "hours": make_hours(rng, traits),
            "_traits": traits, "_dishes": CUISINES[cuisine], "_quality": quality, "_cuisine": cuisine,
        }
        if rng.random() < 0.002:
            b["latitude"] = 999.0                     # injected defect: impossible coordinate
        if rng.random() < 0.001:
            b["name"] = "  "                          # injected defect: blank name
        businesses.append(b)
    biz_weights = [rng.lognormvariate(0, 1.25) for _ in businesses]   # long-tailed popularity

    # ---------------- reviews ----------------
    rev_out = (out / "yelp_academic_dataset_review.json").open("w")
    per_biz = {b["business_id"]: [] for b in businesses}
    per_user = {u["user_id"]: [] for u in users}
    user_since = {u["user_id"]: datetime.strptime(u["yelping_since"], "%Y-%m-%d %H:%M:%S") for u in users}
    end = datetime(2024, 12, 31)
    picked_b = rng.choices(businesses, weights=biz_weights, k=args.reviews)
    picked_u = rng.choices(users, weights=user_weights, k=args.reviews)
    seen_ids = []
    for b, u in zip(picked_b, picked_u):
        stars = int(min(5, max(1, round(rng.gauss(b["_quality"], 1.0)))))
        since = user_since[u["user_id"]]
        date = since + timedelta(seconds=rng.randint(0, max(1, int((end - since).total_seconds()))))
        r = {"review_id": yid(rng), "user_id": u["user_id"], "business_id": b["business_id"],
             "stars": float(stars), "useful": int(rng.expovariate(0.7)), "funny": int(rng.expovariate(1.5)),
             "cool": int(rng.expovariate(1.2)), "text": review_text(rng, b, stars),
             "date": date.strftime("%Y-%m-%d %H:%M:%S")}
        # ---- injected defects (documented; caught by the loader's DQ rules) ----
        x = rng.random()
        if x < 0.0015:
            r["stars"] = 6.0                          # out of range
        elif x < 0.0030:
            r["text"] = "   "                         # blank text
        elif x < 0.0040:
            r["user_id"] = yid(rng)                   # orphan: unknown user
        elif x < 0.0050 and seen_ids:
            r["review_id"] = rng.choice(seen_ids)     # duplicate primary key
        elif x < 0.0055:
            r["date"] = "2031-01-01 00:00:00"         # future date
        seen_ids.append(r["review_id"]) if len(seen_ids) < 5000 else None
        per_biz[b["business_id"]].append(stars)
        per_user[u["user_id"]].append(stars)
        rev_out.write(json.dumps(r) + "\n")
    rev_out.close()

    with (out / "yelp_academic_dataset_business.json").open("w") as f:
        for b in businesses:
            s = per_biz[b["business_id"]]
            mean = sum(s) / len(s) if s else b["_quality"]
            b["stars"] = max(1.0, min(5.0, round(mean * 2) / 2))
            b["review_count"] = len(s) + rng.randint(0, 40)   # Yelp counts reviews outside the dump too
            truth = {"business_id": b["business_id"], "traits": b["_traits"]}
            for k in ("_traits", "_dishes", "_quality", "_cuisine"):
                b.pop(k)
            f.write(json.dumps(b) + "\n")
            b["_truth"] = truth

    with (out / "yelp_academic_dataset_user.json").open("w") as f:
        for u in users:
            s = per_user[u["user_id"]]
            u["review_count"] = len(s) + rng.randint(0, 30)
            u["average_stars"] = round(sum(s) / len(s), 2) if s else 0.0
            f.write(json.dumps(u) + "\n")

    # Ground truth traits, used ONLY by eval/semantic_quality.py
    with (out / "ground_truth_traits.json").open("w") as f:
        json.dump({b["_truth"]["business_id"]: b["_truth"]["traits"] for b in businesses}, f)

    print(f"wrote {len(businesses)} businesses, {args.reviews} reviews, {len(users)} users to {out}")


if __name__ == "__main__":
    main()
