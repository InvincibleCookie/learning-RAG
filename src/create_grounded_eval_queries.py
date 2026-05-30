
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm


LIST_COLUMNS = ["tags", "skills", "skill_ids", "skill_similarity_scores", "platform_category_basis"]
DURATION_LABELS = {
    0: "до 15 минут",
    1: "15–60 минут",
    2: "1–3 часа",
    3: "3–8 часов",
    4: "от 8 часов",
}

TEXT_TYPES = {"статья", "гайд", "курс", "книга", "плейлист", "профессия"}
AUDIO_TYPES = {"подкаст"}


def parse_json_maybe(value: Any) -> Any:
    if isinstance(value, list):
        return value
    if pd.isna(value):
        return []
    if not isinstance(value, str):
        return value
    value = value.strip()
    if not value:
        return []
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def normalize_text(value: Any) -> str:
    return str(value).lower().replace("ё", "е").strip()


def list_contains_any(container: Any, expected_values: list[str] | None) -> bool:
    if not expected_values:
        return True
    if isinstance(container, list):
        container_text = " ".join(str(x) for x in container)
    else:
        container_text = str(container)
    container_text = normalize_text(container_text)
    return any(normalize_text(expected) in container_text for expected in expected_values)


def value_in_expected(value: Any, expected_values: list[str] | None) -> bool:
    if not expected_values:
        return True
    value = normalize_text(value)
    return any(value == normalize_text(expected) for expected in expected_values)


def row_matches(row: pd.Series, expected: dict[str, Any]) -> bool:
    if expected.get("categories") and not value_in_expected(row.get("category"), expected["categories"]):
        return False
    if expected.get("content_types") and not value_in_expected(row.get("content_type"), expected["content_types"]):
        return False
    if expected.get("formats") and not value_in_expected(row.get("format"), expected["formats"]):
        return False
    if expected.get("sources") and not value_in_expected(row.get("source"), expected["sources"]):
        return False
    if expected.get("duration_max_rank") is not None:
        if int(row.get("duration_rank", 999)) > int(expected["duration_max_rank"]):
            return False
    if expected.get("rating_min") is not None:
        if float(row.get("rating", 0.0)) < float(expected["rating_min"]):
            return False
    if expected.get("skills") and not list_contains_any(row.get("skills", []), expected["skills"]):
        return False
    return True


def count_relevant(df: pd.DataFrame, expected: dict[str, Any]) -> int:
    return sum(1 for _, row in df.iterrows() if row_matches(row, expected))


def relevant_ids(df: pd.DataFrame, expected: dict[str, Any], limit: int = 100) -> list[str]:
    ids = []
    for _, row in df.iterrows():
        if row_matches(row, expected):
            ids.append(str(row["content_id"]))
            if len(ids) >= limit:
                break
    return ids


def choose_skill(row: pd.Series) -> str | None:
    skills = row.get("skills", [])
    if isinstance(skills, list) and skills:
        return str(skills[0])
    return None


def choose_second_skill(row: pd.Series) -> str | None:
    skills = row.get("skills", [])
    if isinstance(skills, list) and len(skills) > 1:
        return str(skills[1])
    return None


def choose_tag(row: pd.Series) -> str | None:
    tags = row.get("tags", [])
    if isinstance(tags, list) and tags:
        return str(tags[0])
    return None


def duration_phrase(max_rank: int) -> str:
    if max_rank == 0:
        return "до 15 минут"
    if max_rank == 1:
        return "не дольше часа"
    if max_rank == 2:
        return "не дольше пары часов"
    if max_rank == 3:
        return "до рабочего дня"
    return "можно подробный материал"


def format_phrase(fmt: str) -> str:
    if fmt == "текст":
        return "текстовые материалы"
    if fmt == "аудио":
        return "материалы, которые можно послушать"
    return "материалы"


def build_eval_item_from_row(
    query_id: str,
    row: pd.Series,
    mode: str,
    df: pd.DataFrame,
) -> dict[str, Any] | None:
    category = str(row["category"])
    content_type = str(row["content_type"])
    fmt = str(row["format"])
    source = str(row["source"])
    duration_rank = int(row["duration_rank"])
    rating = float(row["rating"])
    skill = choose_skill(row)
    skill2 = choose_second_skill(row)
    tag = choose_tag(row)

    if not skill:
        return None

    expected: dict[str, Any] = {
        "categories": [category],
        "skills": [skill],
    }

    if mode == "soft_semantic":
        query = f"Посоветуй материалы по теме {tag or skill}, чтобы прокачать навык {skill}."

    elif mode == "format_duration_rating":
        max_rank = min(duration_rank, 2)
        rating_min = 4.0 if rating >= 4.0 else None
        expected.update({
            "formats": [fmt],
            "duration_max_rank": max_rank,
        })
        if rating_min is not None:
            expected["rating_min"] = rating_min
        query = (
            f"Подбери {format_phrase(fmt)} по направлению {category}. "
            f"Желательно {duration_phrase(max_rank)}"
            f"{', с рейтингом не ниже 4' if rating_min is not None else ''}. "
            f"Важно развить навык {skill}."
        )

    elif mode == "type_format":
        expected.update({
            "content_types": [content_type],
            "formats": [fmt],
        })
        query = (
            f"Найди {content_type} в формате {fmt} по направлению {category}. "
            f"Материал должен быть связан с навыком {skill}."
        )

    elif mode == "source_constraint":
        expected.update({
            "sources": [source],
            "formats": [fmt],
        })
        query = (
            f"Нужны {format_phrase(fmt)} из {'внутренних ресурсов' if source == 'внутренний ресурс' else 'интернета'} "
            f"по теме {tag or skill}. Основной навык — {skill}."
        )

    elif mode == "multi_skill":
        skills = [skill]
        if skill2:
            skills.append(skill2)
        expected.update({
            "skills": skills,
            "formats": [fmt],
        })
        query = (
            f"Подбери материалы для развития навыков: {', '.join(skills)}. "
            f"Предпочтительный формат — {fmt}, направление — {category}."
        )

    elif mode == "constraint_heavy":
        max_rank = min(duration_rank, 2)
        rating_min = 4.0 if rating >= 4.0 else None
        expected.update({
            "content_types": [content_type],
            "formats": [fmt],
            "sources": [source],
            "duration_max_rank": max_rank,
        })
        if rating_min is not None:
            expected["rating_min"] = rating_min
        query = (
            f"Посоветуй {content_type} по направлению {category}, формат {fmt}, "
            f"источник — {'внутренний ресурс' if source == 'внутренний ресурс' else 'интернет'}. "
            f"Нужно {duration_phrase(max_rank)}"
            f"{', рейтинг не ниже 4' if rating_min is not None else ''}. "
            f"Цель — прокачать {skill}."
        )

    else:
        raise ValueError(f"Unknown mode: {mode}")

    total = count_relevant(df, expected)
    return {
        "query_id": query_id,
        "query": query,
        "expected": expected,
        "seed_content_id": str(row["content_id"]),
        "seed_title": str(row.get("title", "")),
        "eval_mode": mode,
        "total_relevant_in_dataset": total,
        "sample_relevant_ids": relevant_ids(df, expected, limit=20),
    }


def make_negative_queries() -> list[dict[str, Any]]:
    return [
        {
            "query_id": "neg001",
            "query": "Найди материалы по квантовой химии, молекулярной спектроскопии и расчёту орбиталей.",
            "expected": {"no_relevant": True},
            "eval_mode": "negative_no_data",
        },
        {
            "query_id": "neg002",
            "query": "Посоветуй курс по ремонту авиационных турбин и сертификации деталей самолётов.",
            "expected": {"no_relevant": True},
            "eval_mode": "negative_no_data",
        },
        {
            "query_id": "neg003",
            "query": "Нужны материалы по ветеринарной хирургии экзотических животных.",
            "expected": {"no_relevant": True},
            "eval_mode": "negative_no_data",
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", default="data/synthetic_content.csv")
    parser.add_argument("--output-path", default="data/eval_queries.json")
    parser.add_argument("--negative-output-path", default="data/eval_queries_negative.json")
    parser.add_argument("--target-queries", type=int, default=30)
    parser.add_argument("--min-relevant", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)

    df = pd.read_csv(args.data_path)
    for col in LIST_COLUMNS:
        if col in df.columns:
            df[col] = df[col].apply(parse_json_maybe)

    # Берём более качественные сиды: заполненные skills/tags и нормальный рейтинг.
    candidates = df.copy()
    candidates = candidates[candidates["skills"].apply(lambda x: isinstance(x, list) and len(x) > 0)]
    candidates = candidates[candidates["tags"].apply(lambda x: isinstance(x, list) and len(x) > 0)]
    candidates = candidates.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)

    modes = [
        "soft_semantic",
        "format_duration_rating",
        "type_format",
        "source_constraint",
        "multi_skill",
        "constraint_heavy",
    ]

    eval_items: list[dict[str, Any]] = []
    used_signatures = set()
    query_counter = 1

    for _, row in tqdm(candidates.iterrows(), total=len(candidates), desc="Building grounded eval queries"):
        random.shuffle(modes)
        for mode in modes:
            item = build_eval_item_from_row(
                query_id=f"q{query_counter:03d}",
                row=row,
                mode=mode,
                df=df,
            )
            if item is None:
                continue
            if item["total_relevant_in_dataset"] < args.min_relevant:
                continue

            signature = json.dumps(item["expected"], ensure_ascii=False, sort_keys=True) + "|" + item["eval_mode"]
            if signature in used_signatures:
                continue

            used_signatures.add(signature)
            eval_items.append(item)
            query_counter += 1

            if len(eval_items) >= args.target_queries:
                break
        if len(eval_items) >= args.target_queries:
            break

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(eval_items, ensure_ascii=False, indent=2), encoding="utf-8")

    negative_items = make_negative_queries()
    negative_output_path = Path(args.negative_output_path)
    negative_output_path.parent.mkdir(parents=True, exist_ok=True)
    negative_output_path.write_text(json.dumps(negative_items, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Saved positive eval queries: {output_path.resolve()}")
    print(f"Count: {len(eval_items)}")
    print(f"Saved negative eval queries: {negative_output_path.resolve()}")
    print("\nFirst positive query:")
    if eval_items:
        print(json.dumps(eval_items[0], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
