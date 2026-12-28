import difflib
import re
import pandas as pd

UNIT_TO_GRAMS = {
    "g": 1.0, "gram": 1.0, "grams": 1.0, "gm": 1.0,
    "kg": 1000.0, "kilogram": 1000.0, "kilograms": 1000.0,
    "mg": 0.001,
    "oz": 28.35, "ounce": 28.35, "ounces": 28.35,
    "lb": 453.6, "lbs": 453.6, "pound": 453.6, "pounds": 453.6,
    "ml": 1.0, "milliliter": 1.0, "milliliters": 1.0,
    "l": 1000.0, "liter": 1000.0, "liters": 1000.0,
    "cup": 180.0, "cups": 180.0, "c": 180.0,
    "tbsp": 15.0, "tablespoon": 15.0, "tablespoons": 15.0, "tbs": 15.0,
    "tsp": 5.0, "teaspoon": 5.0, "teaspoons": 5.0,
    "bowl": 250.0, "bowls": 250.0,
    "plate": 300.0, "plates": 300.0,
    "slice": 30.0, "slices": 30.0,
    "piece": 50.0, "pieces": 50.0, "pc": 50.0, "pcs": 50.0,
    "scoop": 30.0, "scoops": 30.0,
    "clove": 5.0, "cloves": 5.0,
    "serving": 100.0, "servings": 100.0,
    "can": 240.0, "cans": 240.0,
    "pinch": 1.0, "dash": 1.0,
}

DEFAULT_ITEM_GRAMS = {
    "egg": 50.0, "eggs": 50.0,
    "banana": 118.0, "bananas": 118.0,
    "apple": 182.0, "apples": 182.0,
    "orange": 131.0, "oranges": 131.0,
    "bread": 30.0, "roti": 40.0, "chapati": 40.0,
}

FOOD_CUP_GRAMS = {
    "butter": 227.0,
    "flour": 120.0,
    "sugar": 200.0,
    "oats": 80.0,
    "milk": 240.0,
    "rice": 185.0,
}

UNICODE_FRAC_MAP = {
    "¼": 0.25, "½": 0.5, "¾": 0.75,
    "⅓": 1 / 3, "⅔": 2 / 3,
    "⅛": 0.125, "⅜": 0.375, "⅝": 0.625, "⅞": 0.875,
}


def singularize(word):
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("es") and len(word) > 3 and not word.endswith(("oes", "ses")):
        return word[:-1]
    if word.endswith("s") and len(word) > 3 and not word.endswith("ss"):
        return word[:-1]
    return word


def parse_quantity(qty_str):
    if not qty_str:
        return 1.0
    s = str(qty_str).strip()
    for ch, val in UNICODE_FRAC_MAP.items():
        if ch in s:
            s = s.replace(ch, f" {val} ").strip()
    total = 0.0
    for part in re.split(r"[\s]+", s):
        part = part.replace(",", "")
        if "/" in part:
            try:
                num, den = part.split("/", 1)
                total += float(num) / float(den)
            except Exception:
                pass
        else:
            try:
                total += float(part)
            except Exception:
                pass
    return total if total > 0 else 1.0


class NutritionEngine:
    def __init__(self, csv_path="data/nutrition_clean.csv"):
        self.df = pd.read_csv(csv_path)
        self.df["food_name"] = self.df["food_name"].astype(str).str.strip().str.lower()
        self.food_names = self.df["food_name"].tolist()
        self.lookup = self.df.set_index("food_name").to_dict(orient="index")

    def match_food(self, query, context_line=""):
        q = query.strip().lower()
        if not q:
            return None, 0.0
        if q in self.lookup:
            return q, 1.0

        q_words = {singularize(w) for w in re.findall(r"[a-z]+", q)}
        ctx_words = set(re.findall(r"[a-z]+", context_line.lower()))
        prep_hints = ctx_words & {
            "cooked", "raw", "boiled", "roasted", "grilled",
            "fried", "baked", "breast", "thigh", "white", "brown",
        }
        avoid_words = {
            "fat", "skin", "broth", "stock", "soup", "sauce", "gravy", "sake",
            "wine", "vinegar", "babyfood", "infant", "flavor", "powder", "candy",
            "spread", "cracker", "liver", "giblet", "gizzard", "heart", "feet",
            "substitute", "imitation", "dried","dried", "dry", "dehydrated", "condensed", "evaporated", "canned", "frozen", "dehydrated", "canned", "frozen",
            "sweetened", "soy", "almond", "coconut", "peanut", "apple",
            "yolk", "nuggets", "nugget", "buttermilk", "breaded", "battered",
        } - q_words - prep_hints
        prefer_words = {
            "cooked", "raw", "whole", "white", "breast", "granulated",
            "all-purpose", "unsalted", "without", "fresh", "plain", "table",
        }

        candidates = []
        for name in self.food_names:
            if f"without {q}" in name or f"no {q}" in name:
                continue
            name_words = {singularize(w) for w in re.findall(r"[a-z]+", name)}
            if q_words and q_words.issubset(name_words):
                candidates.append(name)

        if candidates:
            def rank_candidate(name):
                first_part = name.split(",")[0].strip()
                first_words = {singularize(w) for w in re.findall(r"[a-z]+", first_part)}
                all_words = {singularize(w) for w in re.findall(r"[a-z]+", name)}

                primary_exact = 0 if first_words == q_words else (1 if q_words.issubset(first_words) else 2)
                has_avoid = 1 if (all_words & avoid_words) else 0
                missing_hints = len(prep_hints - all_words)
                has_prefer = 0 if (all_words & prefer_words) else 1
                return (has_avoid, primary_exact, missing_hints, has_prefer, len(name))

            best = min(candidates, key=rank_candidate)
            score = difflib.SequenceMatcher(None, q, best).ratio()
            return best, round(max(score, 0.75), 2)

        close = difflib.get_close_matches(q, self.food_names, n=1, cutoff=0.72)
        if close:
            best = close[0]
            score = difflib.SequenceMatcher(None, q, best).ratio()
            return best, round(score, 2)

        return None, 0.0

    def estimate_grams(self, qty_val, unit_raw, food_query):
        u = unit_raw.strip().lower()
        fq = food_query.strip().lower()
        if u in ("cup", "cups", "c"):
            for key, g in FOOD_CUP_GRAMS.items():
                if key in fq:
                    return round(qty_val * g, 1)
            return round(qty_val * 180.0, 1)
        if u in UNIT_TO_GRAMS:
            return round(qty_val * UNIT_TO_GRAMS[u], 1)
        for key, g in DEFAULT_ITEM_GRAMS.items():
            if key in fq:
                return round(qty_val * g, 1)
        return round(qty_val * 100.0, 1)

    def calculate(self, extracted_items):
        rows = []
        totals = {
            "grams": 0.0, "calories": 0.0, "protein_g": 0.0,
            "carbs_g": 0.0, "fat_g": 0.0, "fiber_g": 0.0,
            "sugar_g": 0.0,
        }

        for item in extracted_items:
            qty_val = parse_quantity(item.get("quantity", "1"))
            unit_raw = item.get("unit", "")
            food_query = item.get("food", "")
            grams = self.estimate_grams(qty_val, unit_raw, food_query)

            matched_name, _ = self.match_food(food_query, item["line"])

            if matched_name:
                info = self.lookup[matched_name]
                factor = grams / 100.0
                row = {
                    "Input": item["line"],
                    "Extracted Food": food_query,
                    "Matched Dataset Food": matched_name,
                    "Grams": grams,
                    "Calories": round(float(info.get("calories", 0)) * factor, 1),
                    "Protein (g)": round(float(info.get("protein_g", 0)) * factor, 1),
                    "Carbs (g)": round(float(info.get("carbs_g", 0)) * factor, 1),
                    "Fat (g)": round(float(info.get("fat_g", 0)) * factor, 1),
                    "Fiber (g)": round(float(info.get("fiber_g", 0)) * factor, 1),
                    "Sugar (g)": round(float(info.get("sugar_g", 0)) * factor, 1),
                }
                totals["grams"] += grams
                totals["calories"] += row["Calories"]
                totals["protein_g"] += row["Protein (g)"]
                totals["carbs_g"] += row["Carbs (g)"]
                totals["fat_g"] += row["Fat (g)"]
                totals["fiber_g"] += row["Fiber (g)"]
                totals["sugar_g"] += row["Sugar (g)"]
            else:
                row = {
                    "Input": item["line"],
                    "Extracted Food": food_query or "(not detected)",
                    "Matched Dataset Food": "Not found",
                    "Grams": grams,
                    "Calories": 0.0, "Protein (g)": 0.0, "Carbs (g)": 0.0,
                    "Fat (g)": 0.0, "Fiber (g)": 0.0, "Sugar (g)": 0.0,
                }
            rows.append(row)

        totals = {k: round(v, 1) for k, v in totals.items()}
        return rows, totals
    
