"""DocMath-Eval-Verified scorer. Python 3.9+, standard library only.

Predictions are a JSON array of {"question_id": ..., "output": <final answer>}.
Counts and years are exact. Other answers allow 0.15% relative error.
"""
import argparse
from decimal import Decimal, InvalidOperation, localcontext
import json
import math
import re

VERSION = "1.1.1"
REL_TOL = Decimal("0.0015")
SCALE = {"one": 1, "thousand": 1000, "million": 10**6, "billion": 10**9, "trillion": 10**12}
ABBR = {"k": "thousand", "m": "million", "mm": "million", "mn": "million",
        "b": "billion", "bn": "billion", "t": "trillion", "tn": "trillion"}
CURRENCY = r"(?:us\$|[$€£¥]|usd|eur|gbp|rmb|cny)"
MAGNITUDE = r"(thousand|million|billion|trillion)s?"
ASKED = re.compile(rf"(?:\bin\s+|\(\s*)(?:(?:{CURRENCY}|(?:us )?dollars?)\s*)?{MAGNITUDE}\b", re.I)
NUMBER = re.compile(
    r"([+-]?)\s*((?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+)"
    r"([Ee][+-]?[0-9]{1,3})?"
)
# Only recognized units can follow the number. Never discard arbitrary trailing text.
UNIT = re.compile(
    rf"(?:{CURRENCY}|(?:us )?dollars?|euros?|pounds?|yuan|shares?|per share|"
    r"dollars? per share|years?|months?|days?|people|employees?|stores?|loans?|"
    r"vehicles?|units?|times|x|×|mw|gwh|mwh|miles?|square feet|sq ft)"
)
PERCENT = re.compile(r"%|percent(?:age)?(?: points?)?|per cent|pp")


class Unreadable(ValueError):
    """An invalid prediction scores zero. Invalid input files stop evaluation."""


def unwrap(s):
    s = " ".join(s.strip().split()).lower().replace("−", "-").replace("–", "-")
    s = s.replace(r"\%", "%").replace(r"\$", "$").removesuffix(".").strip()
    for _ in range(5):
        prefix = re.match(r"^(?:(?:final )?answer:|the answer is\b|≈|~|approximately\b|about\b|around\b|approx\.)\s*", s)
        if prefix:
            s = s[prefix.end():]
            continue
        for left, right in (("**", "**"), ("*", "*"), ("`", "`"), ("$", "$"),
                            (r"\(", r"\)"), (r"\boxed{", "}")):
            if s.startswith(left) and s.endswith(right):
                s = s[len(left):-len(right)].strip()
                break
        else:
            break
    return s


def parse(output, *, points=False):
    """Return signed Decimal, explicit percent flag and optional scale."""
    if isinstance(output, bool) or not isinstance(output, (str, int, float, Decimal)):
        raise Unreadable("expected one number")
    if isinstance(output, (float, Decimal)) and not math.isfinite(output):
        raise Unreadable("non-finite number")
    if isinstance(output, int) and output.bit_length() > 1024:
        raise Unreadable("number out of range")
    s = unwrap(str(output))
    if not s or len(s) > 256:
        raise Unreadable("empty or oversized answer")

    # Allow both ($5) and $(5), but never join numeric fragments such as (1)2.
    currency = re.match(rf"([+-]?)\s*{CURRENCY}\s*", s)
    if currency:
        s = currency[1] + s[currency.end():]
    accounting = re.fullmatch(r"\(\s*([^()]+)\)([^()]*)", s)
    if accounting:
        inner = re.sub(rf"^{CURRENCY}\s*", "", accounting[1])
        s = inner + " " + accounting[2]
    match = NUMBER.match(s)
    if not match or (accounting and match[1]):
        raise Unreadable("invalid number or sign")
    value = Decimal(match[2].replace(",", "") + (match[3] or ""))
    if not math.isfinite(value) or len(value.as_tuple().digits) > 100:
        raise Unreadable("number out of range")
    if accounting or match[1] == "-":
        value = value.copy_negate()

    tail = s[match.end():].strip()
    # unwrap may strip the final dot of p.p. before removing wrappers.
    if PERCENT.fullmatch(tail) or (points and tail in ("p.p", "p.p.")):
        return value, True, None
    scale = None
    word, _, rest = tail.partition(" ")
    magnitude = re.fullmatch(MAGNITUDE, word)
    if magnitude or word in ABBR:
        scale = magnitude[1] if magnitude else ABBR[word]
        tail = rest.strip()
    if tail and not UNIT.fullmatch(tail):
        raise Unreadable("extra number or unrecognized unit")
    return value, False, scale


def close(value, gold):
    return abs(value - gold) <= abs(gold) * REL_TOL


def score(output, item):
    """Return 1 or 0, or raise Unreadable for an invalid final answer."""
    try:
        gold = Decimal(str(item["ground_truth"]))
    except (InvalidOperation, KeyError) as exc:
        raise ValueError(f"invalid ground_truth for {item.get('question_id')}") from exc
    if not gold.is_finite():
        raise ValueError(f"non-finite ground_truth for {item.get('question_id')}")
    points = item.get("answer_unit") == "percentage points"
    value, percent, word = parse(output, points=points)
    kind = item.get("answer_type", "number")
    with localcontext() as ctx:
        ctx.prec = 120
        if points:
            # Point differences are already in the requested units, even with %.
            return int(not word and close(value, gold))
        if kind == "percent":
            if word:
                return 0
            stated = item.get("percent_stated")
            if stated is None:
                stated = not item.get("question") or re.search(r"percent|%", item["question"], re.I)
            return int(close(value, gold) or
                       (not percent and not stated and close(value * 100, gold)))
        scale = item.get("answer_scale")
        if word and scale is None:  # Legacy records use the question's requested scale.
            units = ASKED.findall(item.get("question", ""))
            scale = units[-1].lower() if units else "one"
        factor = SCALE[scale or "one"]
        if word:
            value = value * SCALE[word] / factor
        elif percent:
            value /= 100
        if kind in ("count", "year"):
            return int(value == gold)
        full = not word and not percent and factor > 1 and item.get("scale_stated") is False
        return int(close(value, gold) or (full and close(value, gold * factor)))


def indexed(rows, label):
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{label} must be a nonempty JSON array of records with question_id")
    items = {}
    for i, row in enumerate(rows):
        q = row.get("question_id") if isinstance(row, dict) else None
        if not isinstance(q, str) or not q.strip():
            raise ValueError(f"missing or invalid {label} question_id at index {i}")
        if q in items:
            raise ValueError(f"duplicate {label} question_id {q}")
        items[q] = row
    return items


def evaluate(gold, predictions):
    labels = indexed(gold, "gold")
    preds = indexed(predictions, "prediction")
    missing, extra = labels.keys() - preds.keys(), preds.keys() - labels.keys()
    if missing or extra:
        raise ValueError(f"question_id mismatch, {len(missing)} missing {sorted(missing)[:3]}, "
                         f"{len(extra)} unknown {sorted(extra)[:3]}")
    rows = []
    for q, item in labels.items():
        try:
            rows.append(dict(question_id=q, correct=score(preds[q].get("output"), item)))
        except Unreadable as exc:
            rows.append(dict(question_id=q, correct=0, error=str(exc)))
    correct = sum(r["correct"] for r in rows)
    return dict(version=VERSION, count=len(rows), correct=correct, accuracy=100 * correct / len(rows),
                unreadable=sum("error" in r for r in rows), rows=rows)


def read_json(path):
    def number(token):
        try:
            return Decimal(token)
        except InvalidOperation:
            return Decimal("NaN")

    def unique(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f"duplicate JSON field {key!r}")
            obj[key] = value
        return obj

    with open(path, encoding="utf-8-sig") as f:
        return json.load(f, parse_float=number, parse_int=number, object_pairs_hook=unique)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prediction_file", required=True)
    ap.add_argument("--ground_truth_file", required=True)
    ap.add_argument("--details", help="write per-question results to this new JSON file")
    args = ap.parse_args()
    try:
        r = evaluate(read_json(args.ground_truth_file), read_json(args.prediction_file))
        if args.details:
            with open(args.details, "x", encoding="utf-8") as f:
                json.dump(r["rows"], f, indent=1)
    except (ValueError, KeyError, OSError) as exc:
        ap.error(str(exc))
    print(f'DocMath-Eval-Verified {VERSION}  N={r["count"]}  unreadable={r["unreadable"]}')
    print(f'Accuracy: {r["accuracy"]:.2f}')


if __name__ == "__main__":
    main()
