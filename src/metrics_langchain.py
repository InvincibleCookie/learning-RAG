from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

from answer_generator_gigachat import (
    NO_DATA_FINAL_SCORE_THRESHOLD,
    NO_DATA_LEXICAL_TOP_N,
    NO_DATA_MIN_MATCHED_QUERY_TERMS,
    NO_DATA_MIN_QUERY_TERM_COVERAGE,
    NO_DATA_MIN_TERMS_FOR_LEXICAL_GATE,
    NO_DATA_SEMANTIC_SCORE_THRESHOLD,
    get_relevance_diagnostics,
    has_relevant_results,
)
from retriever_langchain import LearningContentLangChainRetriever

DURATION_RANK_BY_LABEL = {
    "до 15 минут": 0,
    "15–60 минут": 1,
    "15-60 минут": 1,
    "15 — 60 минут": 1,
    "15 – 60 минут": 1,
    "1–3 часа": 2,
    "1-3 часа": 2,
    "1 — 3 часа": 2,
    "1 – 3 часа": 2,
    "3–8 часов": 3,
    "3-8 часов": 3,
    "3 — 8 часов": 3,
    "3 – 8 часов": 3,
    "от 8 часов": 4,
}


def parse_json_maybe(value: Any) -> Any:
    if isinstance(value, list):
        return value

    if value is None:
        return []

    try:
        if pd.isna(value):
            return []
    except (TypeError, ValueError):
        pass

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


def normalize_duration_label(value: Any) -> str:
    text = str(value).strip()
    text = text.replace("-", "–")
    text = text.replace(" — ", "–").replace(" – ", "–")
    return text


def duration_to_rank(value: Any) -> int:
    if value is None:
        return 999

    if isinstance(value, int):
        return value

    if isinstance(value, float):
        if math.isnan(value):
            return 999
        return int(value)

    text = str(value).strip()

    if not text:
        return 999

    try:
        return int(float(text))
    except ValueError:
        pass

    normalized = normalize_duration_label(text)
    return DURATION_RANK_BY_LABEL.get(normalized, 999)


def list_to_text(value: Any) -> str:
    value = parse_json_maybe(value)

    if isinstance(value, list):
        return " ".join(str(x) for x in value)

    return str(value)


def list_contains_any(container: Any, expected_values: list[str] | None) -> bool:
    if not expected_values:
        return True

    container_text = normalize_text(list_to_text(container))

    for expected in expected_values:
        if normalize_text(expected) in container_text:
            return True

    return False


def value_in_expected(value: Any, expected_values: list[str] | None) -> bool:
    if not expected_values:
        return True

    value = normalize_text(value)

    return any(value == normalize_text(expected) for expected in expected_values)


def normalize_expected(expected: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(expected or {})

    normalized.setdefault("no_relevant", False)
    normalized.setdefault("categories", [])
    normalized.setdefault("content_types", [])
    normalized.setdefault("formats", [])
    normalized.setdefault("sources", [])
    normalized.setdefault("duration_min_rank", None)
    normalized.setdefault("duration_max_rank", None)
    normalized.setdefault("rating_min", None)
    normalized.setdefault("skills", [])
    normalized.setdefault("tags", [])

    return normalized


def get_item_duration_rank(item: dict[str, Any]) -> int:
    if "duration_rank" in item:
        return duration_to_rank(item.get("duration_rank"))

    if "duration" in item:
        return duration_to_rank(item.get("duration"))

    if "duration_category" in item:
        return duration_to_rank(item.get("duration_category"))

    return 999


def is_relevant_item(item: dict[str, Any], expected: dict[str, Any]) -> bool:
    expected = normalize_expected(expected)

    if expected.get("no_relevant") is True:
        return False

    if expected.get("categories"):
        if not value_in_expected(item.get("category"), expected["categories"]):
            return False

    if expected.get("content_types"):
        if not value_in_expected(item.get("content_type"), expected["content_types"]):
            return False

    if expected.get("formats"):
        if not value_in_expected(item.get("format"), expected["formats"]):
            return False

    if expected.get("sources"):
        if not value_in_expected(item.get("source"), expected["sources"]):
            return False

    duration_rank = get_item_duration_rank(item)

    if expected.get("duration_min_rank") is not None:
        if duration_rank < int(expected["duration_min_rank"]):
            return False

    if expected.get("duration_max_rank") is not None:
        if duration_rank > int(expected["duration_max_rank"]):
            return False

    if expected.get("rating_min") is not None:
        if float(item.get("rating", 0.0)) < float(expected["rating_min"]):
            return False

    if expected.get("skills"):
        skills = item.get("skills", item.get("skills_text", ""))
        if not list_contains_any(skills, expected["skills"]):
            return False

    if expected.get("tags"):
        tags = item.get("tags", item.get("tags_text", ""))
        if not list_contains_any(tags, expected["tags"]):
            return False

    return True


def row_to_item(row: pd.Series) -> dict[str, Any]:
    return {
        "content_id": row.get("content_id"),
        "title": row.get("title"),
        "category": row.get("category"),
        "content_type": row.get("content_type"),
        "format": row.get("format"),
        "source": row.get("source"),
        "duration": row.get("duration", row.get("duration_category")),
        "duration_rank": row.get("duration_rank"),
        "rating": row.get("rating"),
        "skills": parse_json_maybe(row.get("skills", [])),
        "tags": parse_json_maybe(row.get("tags", [])),
    }


def count_relevant_in_dataset(df: pd.DataFrame, expected: dict[str, Any]) -> int:
    expected = normalize_expected(expected)

    if expected.get("no_relevant") is True:
        return 0

    count = 0

    for _, row in df.iterrows():
        item = row_to_item(row)
        if is_relevant_item(item, expected):
            count += 1

    return count


def precision_at_k(relevances: list[int], k: int) -> float:
    if k <= 0:
        return 0.0

    return sum(relevances[:k]) / k


def recall_at_k(relevances: list[int], total_relevant: int, k: int) -> float:
    if total_relevant == 0:
        return 0.0

    return sum(relevances[:k]) / total_relevant


def hit_rate_at_k(relevances: list[int], k: int) -> float:
    return 1.0 if any(relevances[:k]) else 0.0


def mrr_at_k(relevances: list[int], k: int) -> float:
    for idx, rel in enumerate(relevances[:k], start=1):
        if rel:
            return 1.0 / idx

    return 0.0


def dcg_at_k(relevances: list[int], k: int) -> float:
    dcg = 0.0

    for idx, rel in enumerate(relevances[:k], start=1):
        if rel:
            dcg += 1.0 / math.log2(idx + 1)

    return dcg


def ndcg_at_k(relevances: list[int], total_relevant: int, k: int) -> float:
    dcg = dcg_at_k(relevances, k)

    ideal_relevant_count = min(total_relevant, k)
    ideal_relevances = [1] * ideal_relevant_count + [0] * max(0, k - ideal_relevant_count)

    ideal_dcg = dcg_at_k(ideal_relevances, k)

    if ideal_dcg == 0:
        return 0.0

    return dcg / ideal_dcg


def evaluate_no_data_queries(
    no_data_eval_path: str,
    retriever: LearningContentLangChainRetriever,
    top_k: int,
    initial_k: int,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    with open(no_data_eval_path, "r", encoding="utf-8") as file:
        no_data_queries = json.load(file)

    per_query_results = []

    for query_item in tqdm(no_data_queries, desc="Evaluating no-data"):
        query_id = query_item["query_id"]
        query = query_item["query"]

        started_at = time.perf_counter()
        payload = retriever.search(
            query=query,
            top_k=top_k,
            initial_k=initial_k,
        )
        latency_ms = (time.perf_counter() - started_at) * 1000

        predicted_no_data = not has_relevant_results(payload["results"], query=query)
        diagnostics = get_relevance_diagnostics(payload["results"], query=query)

        metrics = {
            "query_id": query_id,
            "query": query,
            "query_type": query_item.get("query_type", "negative"),
            "no_data_predicted": predicted_no_data,
            "predicted_no_data": predicted_no_data,
            "no_data_reason": diagnostics.get("reason"),
            "best_final_score": diagnostics.get("top_final_score"),
            "best_semantic_score": diagnostics.get("top_semantic_score"),
            "query_term_coverage": diagnostics.get("query_term_coverage"),
            "matched_query_terms": diagnostics.get("matched_query_terms", []),
            "query_terms": diagnostics.get("query_terms", []),
            "precision_at_k": None,
            "recall_at_k": None,
            "hit_rate_at_k": None,
            "mrr_at_k": None,
            "ndcg_at_k": None,
            "total_relevant": 0,
            "relevant_returned": 0,
            "is_correct": predicted_no_data,
            "latency_ms": latency_ms,
            "diagnostics": diagnostics,
            "parsed_query": payload["parsed_query"],
            "where": payload["where"],
            "top_results": [
                {
                    "rank": item["rank"],
                    "content_id": item["content_id"],
                    "title": item["title"],
                    "category": item["category"],
                    "content_type": item["content_type"],
                    "format": item["format"],
                    "duration": item["duration"],
                    "rating": item["rating"],
                    "semantic_score": item["semantic_score"],
                    "final_score": item["final_score"],
                    "is_relevant": False,
                }
                for item in payload["results"][:top_k]
            ],
        }
        per_query_results.append(metrics)

        print(
            f"{query_id}: "
            f"no_data={predicted_no_data}, "
            f"correct={metrics['is_correct']}, "
            f"reason={diagnostics['reason']}, "
            f"coverage={diagnostics.get('query_term_coverage')}, "
            f"matched={diagnostics.get('matched_query_terms', [])}, "
            f"latency={latency_ms:.1f} ms"
        )

    total = len(per_query_results)
    if total == 0:
        aggregate = {
            "no_data_accuracy": 0.0,
            "false_positive_rate": 0.0,
            "mean_no_data_latency_ms": 0.0,
        }
    else:
        correct = sum(1 for item in per_query_results if item["is_correct"])
        false_positives = sum(1 for item in per_query_results if not item["predicted_no_data"])
        aggregate = {
            "no_data_accuracy": correct / total,
            "false_positive_rate": false_positives / total,
            "mean_no_data_latency_ms": sum(item["latency_ms"] for item in per_query_results) / total,
        }

    return per_query_results, aggregate


def evaluate(
    eval_path: str,
    data_path: str,
    top_k: int,
    initial_k: int,
    output_path: str,
    persist_dir: str,
    collection_name: str,
    no_data_eval_path: str | None = None,
) -> None:
    with open(eval_path, "r", encoding="utf-8") as file:
        eval_queries = json.load(file)

    df = pd.read_csv(data_path)

    retriever = LearningContentLangChainRetriever(
        persist_dir=persist_dir,
        collection_name=collection_name,
    )

    per_query_results = []

    positive_results = []
    negative_results = []

    for query_item in tqdm(eval_queries, desc="Evaluating"):
        query_id = query_item["query_id"]
        query = query_item["query"]
        expected = query_item.get("expected")
        query_type = query_item.get("query_type") or ("positive" if expected else "negative")

        started_at = time.perf_counter()

        payload = retriever.search(
            query=query,
            top_k=top_k,
            initial_k=initial_k,
        )

        latency_ms = (time.perf_counter() - started_at) * 1000
        results = payload["results"]
        diagnostics = get_relevance_diagnostics(results, query=query)
        no_data_predicted = not has_relevant_results(results, query=query)
        best_final_score = diagnostics.get("top_final_score")
        best_semantic_score = diagnostics.get("top_semantic_score")

        base_metrics = {
            "query_id": query_id,
            "query": query,
            "query_type": query_type,
            "no_data_predicted": no_data_predicted,
            "no_data_reason": diagnostics.get("reason"),
            "best_final_score": best_final_score,
            "best_semantic_score": best_semantic_score,
            "query_term_coverage": diagnostics.get("query_term_coverage"),
            "matched_query_terms": diagnostics.get("matched_query_terms", []),
            "query_terms": diagnostics.get("query_terms", []),
            "latency_ms": latency_ms,
            "parsed_query": payload["parsed_query"],
            "where": payload["where"],
        }

        if query_type == "negative":
            metrics = {
                **base_metrics,
                "precision_at_k": None,
                "recall_at_k": None,
                "hit_rate_at_k": None,
                "mrr_at_k": None,
                "ndcg_at_k": None,
                "total_relevant": 0,
                "relevant_returned": 0,
                "is_correct": no_data_predicted,
                "top_results": [
                    {
                        "rank": item["rank"],
                        "content_id": item["content_id"],
                        "title": item["title"],
                        "category": item["category"],
                        "content_type": item["content_type"],
                        "format": item["format"],
                        "duration": item["duration"],
                        "rating": item["rating"],
                        "semantic_score": item["semantic_score"],
                        "final_score": item["final_score"],
                        "is_relevant": False,
                    }
                    for item in results[:top_k]
                ],
            }
            print(
                f"{query_id}: "
                f"negative no_data={no_data_predicted}, "
                f"reason={diagnostics['reason']}, "
                f"best={best_final_score}, "
                f"coverage={diagnostics.get('query_term_coverage')}, "
                f"latency={latency_ms:.1f} ms"
            )
        else:
            if expected is None:
                raise ValueError(f"Positive query {query_id} must contain expected relevance criteria")

            total_relevant = count_relevant_in_dataset(df, expected)
            relevances = [
                1 if is_relevant_item(item, expected) else 0
                for item in results
            ]

            while len(relevances) < top_k:
                relevances.append(0)

            metrics = {
                **base_metrics,
                "precision_at_k": precision_at_k(relevances, top_k),
                "recall_at_k": recall_at_k(relevances, total_relevant, top_k),
                "hit_rate_at_k": hit_rate_at_k(relevances, top_k),
                "mrr_at_k": mrr_at_k(relevances, top_k),
                "ndcg_at_k": ndcg_at_k(relevances, total_relevant, top_k),
                "total_relevant": total_relevant,
                "relevant_returned": sum(relevances[:top_k]),
                "is_correct": not no_data_predicted,
                "top_results": [
                    {
                        "rank": item["rank"],
                        "content_id": item["content_id"],
                        "title": item["title"],
                        "category": item["category"],
                        "content_type": item["content_type"],
                        "format": item["format"],
                        "duration": item["duration"],
                        "rating": item["rating"],
                        "semantic_score": item["semantic_score"],
                        "final_score": item["final_score"],
                        "is_relevant": bool(relevances[idx]),
                    }
                    for idx, item in enumerate(results[:top_k])
                ],
            }
            print(
                f"{query_id}: "
                f"P@{top_k}={metrics['precision_at_k']:.3f}, "
                f"R@{top_k}={metrics['recall_at_k']:.3f}, "
                f"NDCG@{top_k}={metrics['ndcg_at_k']:.3f}, "
                f"MRR@{top_k}={metrics['mrr_at_k']:.3f}, "
                f"no_data={no_data_predicted}, "
                f"latency={latency_ms:.1f} ms"
            )

        per_query_results.append(metrics)

    no_data_results = []
    no_data_aggregate = None

    if no_data_eval_path:
        no_data_results, no_data_aggregate = evaluate_no_data_queries(
            no_data_eval_path=no_data_eval_path,
            retriever=retriever,
            top_k=top_k,
            initial_k=initial_k,
        )

    combined_per_query_results = per_query_results + no_data_results
    positive_results = [item for item in combined_per_query_results if item["query_type"] != "negative"]
    negative_results = [item for item in combined_per_query_results if item["query_type"] == "negative"]

    def mean_metric(items: list[dict[str, Any]], key: str) -> float:
        values = [float(item[key]) for item in items if item.get(key) is not None]
        return sum(values) / len(values) if values else 0.0

    aggregate = {
        "total_queries": len(combined_per_query_results),
        "positive_queries": len(positive_results),
        "negative_queries": len(negative_results),
        "mean_precision_at_k": mean_metric(positive_results, "precision_at_k"),
        "mean_recall_at_k": mean_metric(positive_results, "recall_at_k"),
        "mean_hit_rate_at_k": mean_metric(positive_results, "hit_rate_at_k"),
        "mean_mrr_at_k": mean_metric(positive_results, "mrr_at_k"),
        "mean_ndcg_at_k": mean_metric(positive_results, "ndcg_at_k"),
        "positive_mean_precision_at_k": mean_metric(positive_results, "precision_at_k"),
        "positive_mean_recall_at_k": mean_metric(positive_results, "recall_at_k"),
        "positive_mean_hit_rate_at_k": mean_metric(positive_results, "hit_rate_at_k"),
        "positive_mean_mrr_at_k": mean_metric(positive_results, "mrr_at_k"),
        "positive_mean_ndcg_at_k": mean_metric(positive_results, "ndcg_at_k"),
        "positive_false_no_data_rate": (
            sum(1 for item in positive_results if item["no_data_predicted"]) / len(positive_results)
            if positive_results else 0.0
        ),
        "negative_no_data_accuracy": (
            sum(1 for item in negative_results if item["no_data_predicted"]) / len(negative_results)
            if negative_results else 0.0
        ),
        "negative_false_positive_rate": (
            sum(1 for item in negative_results if not item["no_data_predicted"]) / len(negative_results)
            if negative_results else 0.0
        ),
        "negative_mean_best_final_score": mean_metric(negative_results, "best_final_score"),
        "mean_latency_ms": mean_metric(combined_per_query_results, "latency_ms"),
        "no_data_final_score_threshold": NO_DATA_FINAL_SCORE_THRESHOLD,
        "no_data_semantic_score_threshold": NO_DATA_SEMANTIC_SCORE_THRESHOLD,
        "no_data_min_query_term_coverage": NO_DATA_MIN_QUERY_TERM_COVERAGE,
        "no_data_min_matched_query_terms": NO_DATA_MIN_MATCHED_QUERY_TERMS,
        "no_data_min_terms_for_lexical_gate": NO_DATA_MIN_TERMS_FOR_LEXICAL_GATE,
        "no_data_lexical_top_n": NO_DATA_LEXICAL_TOP_N,
    }

    if no_data_aggregate:
        aggregate.update(no_data_aggregate)

    output = {
        "top_k": top_k,
        "initial_k": initial_k,
        "aggregate": aggregate,
        "per_query": combined_per_query_results,
        "no_data_per_query": no_data_results,
        "no_data_aggregate": no_data_aggregate,
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(output, file, ensure_ascii=False, indent=2)

    print("\nAggregate metrics:")
    for key, value in aggregate.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    print(f"\nSaved to: {output_path.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-path", default="data/eval_queries.json")
    parser.add_argument("--data-path", default="data/synthetic_content.csv")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--initial-k", type=int, default=50)
    parser.add_argument("--output-path", default="data/eval_results_langchain.json")
    parser.add_argument("--persist-dir", default="chroma_langchain_db")
    parser.add_argument("--collection-name", default="learning_content")
    parser.add_argument(
        "--no-data-eval-path",
        default=None,
        help="JSON-файл с негативными запросами, по которым система должна вернуть no_data.",
    )

    args = parser.parse_args()

    threshold = None if args.disable_no_data_threshold else args.no_data_final_score_threshold

    evaluate(
        eval_path=args.eval_path,
        data_path=args.data_path,
        top_k=args.top_k,
        initial_k=args.initial_k,
        output_path=args.output_path,
        persist_dir=args.persist_dir,
        collection_name=args.collection_name,
        no_data_eval_path=args.no_data_eval_path,
    )


if __name__ == "__main__":
    main()
