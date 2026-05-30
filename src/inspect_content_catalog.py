from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd


LIST_COLUMNS = ["tags", "skills", "skill_ids", "skill_similarity_scores", "platform_category_basis"]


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


def list_to_text(value: Any) -> str:
    value = parse_json_maybe(value)
    if isinstance(value, list):
        return ", ".join(str(x) for x in value)
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", default="data/synthetic_content.csv")
    parser.add_argument("--output-dir", default="data/eval_debug")
    parser.add_argument("--samples-per-category", type=int, default=5)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    data_path = Path(args.data_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    for col in LIST_COLUMNS:
        if col in df.columns:
            df[col] = df[col].apply(parse_json_maybe)

    print("=" * 100)
    print(f"Dataset: {data_path.resolve()}")
    print(f"Shape: {df.shape}")
    print("Columns:")
    print("\n".join(df.columns))

    print("\nCategory distribution:")
    print(df["category"].value_counts())

    print("\nContent type distribution:")
    print(df["content_type"].value_counts())

    print("\nFormat distribution:")
    print(df["format"].value_counts())

    print("\nDuration distribution:")
    print(df["duration_category"].value_counts())

    print("\nRating:")
    print(df["rating"].describe())

    missing_report = df.isna().sum().sort_values(ascending=False).reset_index()
    missing_report.columns = ["column", "missing_count"]
    missing_report.to_csv(output_dir / "missing_report.csv", index=False, encoding="utf-8-sig")

    df["category"].value_counts().rename_axis("category").reset_index(name="count").to_csv(
        output_dir / "category_distribution.csv", index=False, encoding="utf-8-sig"
    )
    df["content_type"].value_counts().rename_axis("content_type").reset_index(name="count").to_csv(
        output_dir / "content_type_distribution.csv", index=False, encoding="utf-8-sig"
    )
    df["duration_category"].value_counts().rename_axis("duration_category").reset_index(name="count").to_csv(
        output_dir / "duration_distribution.csv", index=False, encoding="utf-8-sig"
    )
    pd.crosstab(df["category"], df["content_type"]).to_csv(
        output_dir / "category_content_type_matrix.csv", encoding="utf-8-sig"
    )

    skill_counter: Counter[str] = Counter()
    tag_counter: Counter[str] = Counter()

    if "skills" in df.columns:
        for skills in df["skills"]:
            if isinstance(skills, list):
                skill_counter.update(str(x) for x in skills)
    if "tags" in df.columns:
        for tags in df["tags"]:
            if isinstance(tags, list):
                tag_counter.update(str(x) for x in tags)

    pd.DataFrame(skill_counter.most_common(), columns=["skill", "count"]).to_csv(
        output_dir / "skill_frequency.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(tag_counter.most_common(), columns=["tag", "count"]).to_csv(
        output_dir / "tag_frequency.csv", index=False, encoding="utf-8-sig"
    )

    sample_cols = [
        "content_id", "title", "description", "category", "content_type", "format",
        "source", "duration_category", "duration_rank", "rating", "difficulty",
        "audience", "tags", "skills",
    ]
    sample_cols = [col for col in sample_cols if col in df.columns]

    samples = []
    for category, group in df.groupby("category"):
        n = min(args.samples_per_category, len(group))
        samples.append(group.sample(n=n, random_state=args.random_state)[sample_cols])

    samples_df = pd.concat(samples, ignore_index=True) if samples else pd.DataFrame()
    for col in ["tags", "skills"]:
        if col in samples_df.columns:
            samples_df[col] = samples_df[col].apply(list_to_text)

    samples_df.to_csv(output_dir / "samples_by_category.csv", index=False, encoding="utf-8-sig")

    md_lines = ["# Примеры карточек по категориям", ""]
    for category, group in samples_df.groupby("category"):
        md_lines.append(f"## {category}")
        md_lines.append("")
        for _, row in group.iterrows():
            md_lines.append(f"### {row.get('title', '')}")
            md_lines.append(f"- ID: `{row.get('content_id', '')}`")
            md_lines.append(f"- Тип: {row.get('content_type', '')}")
            md_lines.append(f"- Формат: {row.get('format', '')}")
            md_lines.append(f"- Источник: {row.get('source', '')}")
            md_lines.append(f"- Длительность: {row.get('duration_category', '')}")
            md_lines.append(f"- Рейтинг: {row.get('rating', '')}")
            md_lines.append(f"- Навыки: {row.get('skills', '')}")
            md_lines.append(f"- Теги: {row.get('tags', '')}")
            md_lines.append("")
            md_lines.append(str(row.get("description", "")))
            md_lines.append("")

    (output_dir / "samples_by_category.md").write_text("\n".join(md_lines), encoding="utf-8")

    print("\nSaved debug files to:")
    print(output_dir.resolve())


if __name__ == "__main__":
    main()
