import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional


@dataclass
class MathVistaSample:
    category: str
    sample_id: str
    query: str
    question_type: str
    answer: str
    image_path: str
    raw: Dict


def discover_categories(data_root: Path) -> List[str]:
    categories = []
    for path in sorted(data_root.iterdir()):
        if not path.is_dir():
            continue
        if path.name == "images":
            continue
        if (path / "data.jsonl").exists():
            categories.append(path.name)
    return categories


def load_category_samples(data_root: Path, category: str) -> List[MathVistaSample]:
    data_file = data_root / category / "data.jsonl"
    samples: List[MathVistaSample] = []

    with open(data_file, "r", encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            image_path = str(data_root / row["image_path"])
            samples.append(
                MathVistaSample(
                    category=category,
                    sample_id=str(row.get("id", "")),
                    query=row.get("query") or row.get("problem_text", ""),
                    question_type=row.get("question_type", ""),
                    answer=str(row.get("answer", "") or ""),
                    image_path=image_path,
                    raw=row,
                )
            )
    return samples


def load_all_samples(data_root: Path, categories: Optional[List[str]] = None) -> List[MathVistaSample]:
    categories = categories or discover_categories(data_root)
    all_samples: List[MathVistaSample] = []
    for category in categories:
        all_samples.extend(load_category_samples(data_root, category))
    return all_samples
