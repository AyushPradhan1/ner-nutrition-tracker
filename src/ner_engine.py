import json
import math
import os
import re
import string
import numpy as np

TOKEN_PATTERN = re.compile(
    r"\d+(?:[.,/]\d+)*|[A-Za-z\u00C0-\u00FF]+(?:['-][A-Za-z\u00C0-\u00FF]+)*|[\u00BC\u00BD\u00BE\u2150\u2151\u2152\u2153\u2154\u2155\u2156\u2157\u2158\u2159\u215A\u215B\u215C\u215D\u215E]|[^\s]"
)
UNICODE_FRACTIONS = set("\u00bc\u00bd\u00be\u2150\u2151\u2152\u2153\u2154\u2155\u2156\u2157\u2158\u2159\u215a\u215b\u215c\u215d\u215e")
PUNCT_SET = set(string.punctuation)
FRACTION_RE = re.compile(r"^\d+/\d+$")
NUMBER_RE = re.compile(r"^\d+(?:[.,/]\d+)*$")


def word_shape(word):
    out = []
    for ch in word:
        if ch.isupper():
            out.append("X")
        elif ch.islower():
            out.append("x")
        elif ch.isdigit():
            out.append("d")
        elif ch in UNICODE_FRACTIONS:
            out.append("f")
        else:
            out.append(ch)
    return "".join(out)


def short_word_shape(shape):
    if not shape:
        return ""
    out = [shape[0]]
    for ch in shape[1:]:
        if ch != out[-1]:
            out.append(ch)
    return "".join(out)


def len_bucket(n):
    if n <= 1:
        return "1"
    if n == 2:
        return "2"
    if n <= 4:
        return "3-4"
    if n <= 7:
        return "5-7"
    return "8+"


def is_fraction_token(w):
    return bool(FRACTION_RE.match(w) or any(ch in UNICODE_FRACTIONS for ch in w))


def is_number_token(w):
    return bool(NUMBER_RE.match(w) or any(ch in UNICODE_FRACTIONS for ch in w))


def is_punct_token(w):
    return all(ch in PUNCT_SET for ch in w)


def token_basic_props(w):
    wl = w.lower()
    sh = word_shape(w)
    return {
        "lower": wl,
        "shape": sh,
        "short_shape": short_word_shape(sh),
        "isdigit": w.isdigit(),
        "is_number": is_number_token(w),
        "is_fraction": is_fraction_token(w),
        "has_slash": "/" in w,
        "has_hyphen": "-" in w,
        "has_digit": any(ch.isdigit() for ch in w),
        "istitle": w.istitle(),
        "isupper": w.isupper(),
        "islower": w.islower(),
        "isalpha": w.isalpha(),
        "ispunct": is_punct_token(w),
        "len": len(w),
        "len_bucket": len_bucket(len(w)),
    }


def word2features(sent, i, props_cache):
    n = len(sent)
    p = props_cache[i]
    wl = p["lower"]

    if i == 0:
        pos_bucket = "start"
    elif i == 1:
        pos_bucket = "second"
    elif i == 2:
        pos_bucket = "third"
    elif i == n - 1:
        pos_bucket = "end"
    else:
        pos_bucket = "middle"

    feats = {
        "bias": 1.0,
        "word.lower": wl,
        "prefix1": wl[:1],
        "prefix2": wl[:2],
        "prefix3": wl[:3],
        "suffix1": wl[-1:],
        "suffix2": wl[-2:],
        "suffix3": wl[-3:],
        "suffix4": wl[-4:],
        "word.shape": p["shape"],
        "word.short_shape": p["short_shape"],
        "word.isdigit": p["isdigit"],
        "word.is_number": p["is_number"],
        "word.is_fraction": p["is_fraction"],
        "word.has_slash": p["has_slash"],
        "word.has_hyphen": p["has_hyphen"],
        "word.has_digit": p["has_digit"],
        "word.istitle": p["istitle"],
        "word.isupper": p["isupper"],
        "word.islower": p["islower"],
        "word.isalpha": p["isalpha"],
        "word.ispunct": p["ispunct"],
        "word.len": p["len"],
        "word.len_bucket": p["len_bucket"],
        "pos.index": i,
        "pos.from_end": (n - 1 - i),
        "pos.ratio": round(i / max(n - 1, 1), 3),
        "pos.bucket": pos_bucket,
        "BOS": i == 0,
        "EOS": i == n - 1,
    }

    for offset in (-2, -1, 1, 2):
        j = i + offset
        prefix = f"{offset:+d}:"
        if 0 <= j < n:
            pj = props_cache[j]
            feats[prefix + "word.lower"] = pj["lower"]
            feats[prefix + "shape"] = pj["shape"]
            feats[prefix + "short_shape"] = pj["short_shape"]
            feats[prefix + "isdigit"] = pj["isdigit"]
            feats[prefix + "is_number"] = pj["is_number"]
            feats[prefix + "is_fraction"] = pj["is_fraction"]
            feats[prefix + "istitle"] = pj["istitle"]
            feats[prefix + "ispunct"] = pj["ispunct"]
            if abs(offset) == 1:
                feats[prefix + "has_slash"] = pj["has_slash"]
                feats[prefix + "isupper"] = pj["isupper"]
                feats[prefix + "len_bucket"] = pj["len_bucket"]
                feats[prefix + "prefix2"] = pj["lower"][:2]
                feats[prefix + "suffix3"] = pj["lower"][-3:]
                if offset == -1:
                    feats["bigram_-1_0"] = f"{pj['lower']}__{wl}"
                else:
                    feats["bigram_0_+1"] = f"{wl}__{pj['lower']}"
        else:
            feats[prefix + "BOUNDARY"] = True

    return feats


def sent2features(sent):
    props_cache = [token_basic_props(w) for w in sent]
    return [word2features(sent, i, props_cache) for i in range(len(sent))]


class NEREngine:
    def __init__(self, model_dir="models"):
        weights = np.load(os.path.join(model_dir, "weights.npz"))
        self.W_emit = weights["W_emit"]
        self.W_trans = weights["W_trans"]
        self.W_bos = weights["W_bos"]
        self.W_eos = weights["W_eos"]

        with open(os.path.join(model_dir, "feature_vocab.json"), "r", encoding="utf-8") as f:
            self.feat2id = json.load(f)

        with open(os.path.join(model_dir, "best_model_info.json"), "r", encoding="utf-8") as f:
            info = json.load(f)
        self.labels = info["labels"]

    def predict_tokens(self, line):
        tokens = TOKEN_PATTERN.findall(line.strip())
        if not tokens:
            return []

        feat_dicts = sent2features(tokens)
        n_tags = len(self.labels)
        emit_scores = np.zeros((len(tokens), n_tags), dtype=np.float64)

        for i, fd in enumerate(feat_dicts):
            for k, v in fd.items():
                if isinstance(v, bool):
                    if not v:
                        continue
                    key, val = k, 1.0
                elif isinstance(v, str):
                    key, val = f"{k}={v}", 1.0
                else:
                    val = float(v)
                    if val == 0.0:
                        continue
                    if val > 1.0:
                        val = math.log1p(val) / 3.0
                    key = k
                fid = self.feat2id.get(key)
                if fid is not None:
                    emit_scores[i] += self.W_emit[fid] * val

        n = len(tokens)
        dp = np.empty((n, n_tags), dtype=np.float64)
        bp = np.empty((n, n_tags), dtype=np.int32)
        dp[0] = self.W_bos + emit_scores[0]
        for i in range(1, n):
            scores = dp[i - 1][:, None] + self.W_trans
            best_prev = np.argmax(scores, axis=0)
            bp[i] = best_prev
            dp[i] = scores[best_prev, np.arange(n_tags)] + emit_scores[i]

        path = np.empty(n, dtype=np.int32)
        path[n - 1] = int(np.argmax(dp[n - 1] + self.W_eos))
        for i in range(n - 1, 0, -1):
            path[i - 1] = bp[i, path[i]]

        return [(tok, self.labels[tag_id]) for tok, tag_id in zip(tokens, path)]

    def extract_entities(self, text):
        results = []
        delimiters = {",", ";", "+", "and", "&"}
        prep_words = {
            "cooked", "raw", "boiled", "roasted", "grilled",
            "fried", "baked", "steamed", "melted", "unsalted",
        }

        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue

            tagged = self.predict_tokens(line)

            # Fix display tags for numbers & highlight preparation words as PREP
            fixed_tagged = []
            for tok, tag in tagged:
                is_num = bool(is_number_token(tok))
                if is_num:
                    tag = "B-QUANTITY"
                elif tag == "O" and tok.lower() in prep_words:
                    tag = "B-PREP"
                fixed_tagged.append((tok, tag))

            # Split one sentence into separate ingredient chunks
            chunks = []
            cur_chunk = []
            cur_has_food = False
            cur_has_qty = False

            for tok, tag in fixed_tagged:
                is_delim = tok.lower() in delimiters
                is_new_qty = tag == "B-QUANTITY" and (cur_has_food or cur_has_qty)

                if is_delim:
                    if cur_chunk:
                        chunks.append(cur_chunk)
                        cur_chunk, cur_has_food, cur_has_qty = [], False, False
                    continue

                if is_new_qty and cur_chunk:
                    chunks.append(cur_chunk)
                    cur_chunk, cur_has_food, cur_has_qty = [], False, False

                cur_chunk.append((tok, tag))
                if tag.endswith("-FOOD"):
                    cur_has_food = True
                elif tag.endswith("-QUANTITY"):
                    cur_has_qty = True

            if cur_chunk:
                chunks.append(cur_chunk)

            # Convert each chunk with a FOOD into a separate item
            first_item = True
            for chunk in chunks:
                spans = {"QUANTITY": [], "UNIT": [], "FOOD": []}
                cur_type, cur_words = None, []

                for tok, tag in chunk:
                    if tag.startswith("B-") and tag[2:] in spans:
                        if cur_type and cur_words:
                            spans[cur_type].append(" ".join(cur_words))
                        cur_type = tag[2:]
                        cur_words = [tok]
                    elif tag.startswith("I-") and cur_type == tag[2:]:
                        cur_words.append(tok)
                    else:
                        if cur_type and cur_words:
                            spans[cur_type].append(" ".join(cur_words))
                        cur_type, cur_words = None, []

                if cur_type and cur_words:
                    spans[cur_type].append(" ".join(cur_words))

                if not spans["FOOD"]:
                    continue

                results.append({
                    "line": " ".join(tok for tok, _ in chunk),
                    "quantity": spans["QUANTITY"][0] if spans["QUANTITY"] else "1",
                    "unit": spans["UNIT"][0] if spans["UNIT"] else "",
                    "food": " ".join(spans["FOOD"]),
                    "tagged_tokens": fixed_tagged if first_item else [],
                })
                first_item = False

        return results


if __name__ == "__main__":
    engine = NEREngine("models")
    sample = "2 cups cooked rice 150 g chicken\n1 tbsp olive oil 1 banana"
    for item in engine.extract_entities(sample):
        print(item["quantity"], "|", item["unit"], "|", item["food"])