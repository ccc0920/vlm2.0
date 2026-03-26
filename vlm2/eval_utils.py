import re
import string
from collections import defaultdict
from math import isclose
from typing import Dict, List, Optional, Tuple


def normalize_answer(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip().lower())


def normalize_str(text: str, remove_punct: bool = True) -> str:
    text = normalize_answer(text)
    if remove_punct:
        text = text.translate(str.maketrans("", "", string.punctuation))
        text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_number_str(number_str: str) -> Optional[float]:
    cleaned = str(number_str)
    for char in ["$", "%", ","]:
        cleaned = cleaned.replace(char, "")
    match = re.search(r"[-+]?\d*\.?\d+", cleaned)
    if not match:
        return None
    try:
        return float(match.group(0))
    except ValueError:
        return None


def extract_numbers(text: str) -> List[float]:
    vals: List[float] = []
    for m in re.findall(r"[-+]?\d*\.?\d+", str(text).replace(",", "")):
        try:
            vals.append(float(m))
        except ValueError:
            continue
    return vals


def extract_choice_letter(text: str) -> str:
    candidates = re.findall(r"\b([A-F])\b", str(text).upper())
    return candidates[-1] if candidates else ""


def extract_numeric_text(text: str) -> str:
    matches = re.findall(r"[-+]?\d*\.?\d+", str(text).replace(",", ""))
    return matches[-1] if matches else ""


def _parse_choices(query: str) -> Dict[str, str]:
    matches = re.findall(r"\(([A-F])\)\s*([^\n]+)", str(query), flags=re.IGNORECASE)
    choices: Dict[str, str] = {}
    for letter, content in matches:
        choices[letter.upper()] = content.strip()
    return choices


def _canonical_unit(unit: str) -> str:
    u = normalize_answer(unit)
    aliases = {
        "meter": "m",
        "meters": "m",
        "metre": "m",
        "metres": "m",
        "cm": "cm",
        "centimeter": "cm",
        "centimeters": "cm",
        "mm": "mm",
        "millimeter": "mm",
        "millimeters": "mm",
        "km": "km",
        "kilometer": "km",
        "kilometers": "km",
        "inch": "in",
        "inches": "in",
        "in": "in",
        "foot": "ft",
        "feet": "ft",
        "ft": "ft",
        "yard": "yd",
        "yards": "yd",
        "yd": "yd",
        "mile": "mi",
        "miles": "mi",
        "mi": "mi",
        "second": "s",
        "seconds": "s",
        "s": "s",
        "sec": "s",
        "minute": "min",
        "minutes": "min",
        "min": "min",
        "hour": "h",
        "hours": "h",
        "hr": "h",
        "h": "h",
        "year": "year",
        "years": "year",
        "yr": "year",
        "yrs": "year",
    }
    return aliases.get(u, u)


def _unit_to_base_factor(unit: str) -> Optional[Tuple[str, float]]:
    u = _canonical_unit(unit)
    length = {
        "mm": 0.001,
        "cm": 0.01,
        "m": 1.0,
        "km": 1000.0,
        "in": 0.0254,
        "ft": 0.3048,
        "yd": 0.9144,
        "mi": 1609.344,
    }
    time = {
        "s": 1.0,
        "min": 60.0,
        "h": 3600.0,
        "year": 31557600.0,
    }
    if u in length:
        return ("length", length[u])
    if u in time:
        return ("time", time[u])
    return None


def _extract_number_unit(text: str) -> Optional[Tuple[float, str]]:
    match = re.search(r"([-+]?\d*\.?\d+)\s*([a-zA-Z]+)", normalize_answer(text))
    if not match:
        return None
    try:
        value = float(match.group(1))
    except ValueError:
        return None
    return value, match.group(2)


def _unit_equivalent(a: str, b: str) -> bool:
    parsed_a = _extract_number_unit(a)
    parsed_b = _extract_number_unit(b)
    if not parsed_a or not parsed_b:
        return False

    val_a, unit_a = parsed_a
    val_b, unit_b = parsed_b
    base_a = _unit_to_base_factor(unit_a)
    base_b = _unit_to_base_factor(unit_b)
    if not base_a or not base_b or base_a[0] != base_b[0]:
        return False

    converted_a = val_a * base_a[1]
    converted_b = val_b * base_b[1]
    return isclose(converted_a, converted_b, rel_tol=0.05, abs_tol=0.1)


def score_any_match(prediction: str, true_answer: str) -> bool:
    true_num = normalize_number_str(true_answer)
    if true_num is None:
        return False
    extracted_numbers = extract_numbers(prediction)
    return any(isclose(x, true_num, rel_tol=0.05, abs_tol=0.1) for x in extracted_numbers)


def score_last_match(prediction: str, true_answer: str) -> bool:
    true_num = normalize_number_str(true_answer)
    if true_num is None:
        return False
    extracted_numbers = extract_numbers(prediction)
    if not extracted_numbers:
        return False
    return isclose(extracted_numbers[-1], true_num, rel_tol=0.05, abs_tol=0.1)


def score_naive_match(prediction: str, true_answer: str) -> bool:
    pred_norm = normalize_str(prediction)
    answer_norm = normalize_str(true_answer)
    if len(pred_norm) <= len(answer_norm):
        return pred_norm == answer_norm
    return any(
        pred_norm[offset : offset + len(answer_norm)] == answer_norm
        for offset in range(len(pred_norm) - len(answer_norm) + 1)
    )


def extract_answer_for_eval(prediction: str, question_type: str) -> str:
    if not prediction:
        return ""
    if question_type == "multi_choice":
        letter = extract_choice_letter(prediction)
        if letter:
            return letter
    numeric_candidate = extract_numeric_text(prediction)
    if numeric_candidate:
        return numeric_candidate
    return normalize_answer(prediction)


def _compare_free_form(prediction: str, answer: str) -> bool:
    if score_last_match(prediction, answer) or score_any_match(prediction, answer):
        return True
    if _unit_equivalent(prediction, answer):
        return True
    return score_naive_match(prediction, answer)


def compare_prediction(prediction: str, answer: str, question_type: str, query: str = "") -> bool:
    if not answer:
        return False

    if question_type == "multi_choice":
        gt_letter = extract_choice_letter(answer)
        pred_letter = extract_choice_letter(prediction)
        if gt_letter and pred_letter:
            return pred_letter == gt_letter

        choices = _parse_choices(query)
        if gt_letter and gt_letter in choices:
            target_option_text = choices[gt_letter]
            if _compare_free_form(prediction, target_option_text):
                return True

        pred_value = extract_answer_for_eval(prediction, question_type)
        ans_value = extract_answer_for_eval(answer, question_type)
        return normalize_answer(pred_value) == normalize_answer(ans_value)

    return _compare_free_form(prediction, answer)


def build_metrics(records: List[Dict]) -> Dict:
    metrics = {
        "total": len(records),
        "evaluated": 0,
        "correct": 0,
        "accuracy": None,
        "by_category": {},
    }

    cat_stats = defaultdict(lambda: {"total": 0, "evaluated": 0, "correct": 0})

    for record in records:
        category = record["category"]
        cat_stats[category]["total"] += 1

        if record.get("answer"):
            metrics["evaluated"] += 1
            cat_stats[category]["evaluated"] += 1
            if record.get("is_correct"):
                metrics["correct"] += 1
                cat_stats[category]["correct"] += 1

    if metrics["evaluated"] > 0:
        metrics["accuracy"] = metrics["correct"] / metrics["evaluated"]

    by_category = {}
    for category, stat in cat_stats.items():
        item = dict(stat)
        if stat["evaluated"] > 0:
            item["accuracy"] = stat["correct"] / stat["evaluated"]
        else:
            item["accuracy"] = None
        by_category[category] = item

    metrics["by_category"] = by_category
    return metrics
