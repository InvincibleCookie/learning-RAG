from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

from tqdm import tqdm

from answer_generator_gigachat import generate_answer
from retriever_langchain import LearningContentLangChainRetriever


def normalize_text(value: Any) -> str:
    return str(value).lower().replace("ё", "е").strip()


def extract_answer_content_ids(
    answer: str,
    candidate_items: list[dict[str, Any]],
) -> tuple[list[str], list[str]]:
    answer_text = str(answer)
    answer_norm = normalize_text(answer_text)

    explicit_ids = re.findall(r"content_\d+", answer_text, flags=re.IGNORECASE)
    explicit_ids = [item.lower() for item in explicit_ids]

    candidate_by_id = {
        str(item.get("content_id", "")).lower(): item
        for item in candidate_items
        if item.get("content_id")
    }
    candidate_ids = set(candidate_by_id)

    matched_ids: list[str] = []
    for content_id in explicit_ids:
        if content_id in candidate_ids and content_id not in matched_ids:
            matched_ids.append(content_id)

    for content_id, item in candidate_by_id.items():
        title = normalize_text(item.get("title", ""))
        if title and title in answer_norm and content_id not in matched_ids:
            matched_ids.append(content_id)

    unknown_ids = [content_id for content_id in explicit_ids if content_id not in candidate_ids]
    return matched_ids, list(dict.fromkeys(unknown_ids))


def precision(predicted: list[str], expected: list[str]) -> float:
    if not predicted:
        return 0.0
    expected_set = set(expected)
    return len([item for item in predicted if item in expected_set]) / len(predicted)


def recall(predicted: list[str], expected: list[str]) -> float:
    if not expected:
        return 0.0
    predicted_set = set(predicted)
    return len([item for item in expected if item in predicted_set]) / len(expected)


def hit_rate(predicted: list[str], expected: list[str]) -> float:
    if not expected:
        return 0.0
    return 1.0 if set(predicted).intersection(expected) else 0.0


def evaluate_gigachat_answers(
    eval_path: str,
    output_path: str,
    persist_dir: str,
    collection_name: str,
    top_k: int,
    initial_k: int,
    max_answer_cards: int,
    use_llm: bool,
) -> None:
    with open(eval_path, "r", encoding="utf-8") as file:
        eval_items = json.load(file)

    retriever = LearningContentLangChainRetriever(
        persist_dir=persist_dir,
        collection_name=collection_name,
    )

    per_query: list[dict[str, Any]] = []

    for item in tqdm(eval_items, desc="Evaluating GigaChat answers"):
        query_id = item["query_id"]
        query = item["query"]
        expected_status = item.get("expected_status", "ok")
        expected_ids = [str(content_id).lower() for content_id in item.get("expected_content_ids", [])]

        started_at = time.perf_counter()
        retrieval_payload = retriever.search(query=query, top_k=top_k, initial_k=initial_k)
        answer_payload = generate_answer(
            query=query,
            retrieval_payload=retrieval_payload,
            max_cards=max_answer_cards,
            use_llm=use_llm,
        )
        latency_ms = (time.perf_counter() - started_at) * 1000

        retrieved_ids = [str(result.get("content_id", "")).lower() for result in retrieval_payload["results"]]
        prompted_items = retrieval_payload["results"][:max_answer_cards]
        prompted_ids = [str(result.get("content_id", "")).lower() for result in prompted_items]
        retrieved_expected_ids = [content_id for content_id in expected_ids if content_id in retrieved_ids]
        prompted_expected_ids = [content_id for content_id in expected_ids if content_id in prompted_ids]
        retrieval_expected_recall = recall(retrieved_ids, expected_ids) if expected_ids else None
        retrieval_expected_hit_rate = hit_rate(retrieved_ids, expected_ids) if expected_ids else None
        prompt_expected_recall = recall(prompted_ids, expected_ids) if expected_ids else None
        prompt_expected_hit_rate = hit_rate(prompted_ids, expected_ids) if expected_ids else None
        predicted_ids, unknown_ids = extract_answer_content_ids(
            answer=answer_payload.get("answer", ""),
            candidate_items=retrieval_payload["results"],
        )

        if not use_llm and not predicted_ids:
            predicted_ids = [str(content_id).lower() for content_id in answer_payload.get("used_content_ids", [])]

        status = answer_payload.get("status")
        status_correct = status == expected_status
        is_negative = expected_status == "no_data"

        if is_negative:
            query_precision = None
            query_recall = None
            query_hit_rate = None
            query_exact_match = status == "no_data"
            available_precision = None
            available_recall = None
            available_hit_rate = None
        else:
            query_precision = precision(predicted_ids, expected_ids)
            query_recall = recall(predicted_ids, expected_ids)
            query_hit_rate = hit_rate(predicted_ids, expected_ids)
            query_exact_match = set(predicted_ids) == set(expected_ids)
            if prompted_expected_ids:
                available_precision = precision(predicted_ids, prompted_expected_ids)
                available_recall = recall(predicted_ids, prompted_expected_ids)
                available_hit_rate = hit_rate(predicted_ids, prompted_expected_ids)
            else:
                available_precision = None
                available_recall = None
                available_hit_rate = None

        grounded = not unknown_ids and all(content_id in retrieved_ids for content_id in predicted_ids)

        metrics = {
            "query_id": query_id,
            "query": query,
            "query_type": item.get("query_type", "negative" if is_negative else "positive"),
            "expected_status": expected_status,
            "actual_status": status,
            "status_correct": status_correct,
            "expected_content_ids": expected_ids,
            "retrieved_content_ids": retrieved_ids,
            "prompted_content_ids": prompted_ids,
            "retrieved_expected_content_ids": retrieved_expected_ids,
            "prompted_expected_content_ids": prompted_expected_ids,
            "retrieval_expected_recall": retrieval_expected_recall,
            "retrieval_expected_hit_rate": retrieval_expected_hit_rate,
            "prompt_expected_recall": prompt_expected_recall,
            "prompt_expected_hit_rate": prompt_expected_hit_rate,
            "retrieval_limited": bool(expected_ids and not retrieved_expected_ids),
            "prompt_limited": bool(expected_ids and not prompted_expected_ids),
            "predicted_content_ids": predicted_ids,
            "unknown_content_ids_in_answer": unknown_ids,
            "precision": query_precision,
            "recall": query_recall,
            "hit_rate": query_hit_rate,
            "exact_match": query_exact_match,
            "available_expected_precision": available_precision,
            "available_expected_recall": available_recall,
            "available_expected_hit_rate": available_hit_rate,
            "grounded": grounded,
            "latency_ms": latency_ms,
            "answer": answer_payload.get("answer", ""),
            "diagnostics": answer_payload.get("diagnostics", {}),
            "top_results": [
                {
                    "rank": result.get("rank"),
                    "content_id": result.get("content_id"),
                    "title": result.get("title"),
                    "category": result.get("category"),
                    "final_score": result.get("final_score"),
                    "semantic_score": result.get("semantic_score"),
                }
                for result in retrieval_payload["results"]
            ],
        }
        per_query.append(metrics)

        print(
            f"{query_id}: status={status}, expected={expected_status}, "
            f"P={query_precision}, R={query_recall}, hit={query_hit_rate}, "
            f"retrieval_hit={retrieval_expected_hit_rate}, prompt_hit={prompt_expected_hit_rate}, "
            f"grounded={grounded}, latency={latency_ms:.1f} ms"
        )

    positives = [item for item in per_query if item["expected_status"] != "no_data"]
    negatives = [item for item in per_query if item["expected_status"] == "no_data"]

    def mean(values: list[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    def mean_present(items: list[dict[str, Any]], key: str) -> float:
        values = [float(item[key]) for item in items if item.get(key) is not None]
        return mean(values)

    available_positive_results = [item for item in positives if item.get("prompted_expected_content_ids")]

    aggregate = {
        "total_queries": len(per_query),
        "positive_queries": len(positives),
        "negative_queries": len(negatives),
        "status_accuracy": mean([1.0 if item["status_correct"] else 0.0 for item in per_query]),
        "positive_mean_precision": mean([float(item["precision"] or 0.0) for item in positives]),
        "positive_mean_recall": mean([float(item["recall"] or 0.0) for item in positives]),
        "positive_hit_rate": mean([float(item["hit_rate"] or 0.0) for item in positives]),
        "positive_exact_match_rate": mean([1.0 if item["exact_match"] else 0.0 for item in positives]),
        "positive_retrieval_expected_recall": mean_present(positives, "retrieval_expected_recall"),
        "positive_retrieval_expected_hit_rate": mean_present(positives, "retrieval_expected_hit_rate"),
        "positive_prompt_expected_recall": mean_present(positives, "prompt_expected_recall"),
        "positive_prompt_expected_hit_rate": mean_present(positives, "prompt_expected_hit_rate"),
        "positive_expected_available_queries": len(available_positive_results),
        "positive_retrieval_limited_rate": mean([1.0 if item.get("retrieval_limited") else 0.0 for item in positives]),
        "positive_prompt_limited_rate": mean([1.0 if item.get("prompt_limited") else 0.0 for item in positives]),
        "positive_available_mean_precision": mean_present(available_positive_results, "available_expected_precision"),
        "positive_available_mean_recall": mean_present(available_positive_results, "available_expected_recall"),
        "positive_available_hit_rate": mean_present(available_positive_results, "available_expected_hit_rate"),
        "negative_no_data_accuracy": mean([1.0 if item["actual_status"] == "no_data" else 0.0 for item in negatives]),
        "answer_groundedness": mean([1.0 if item["grounded"] else 0.0 for item in per_query]),
        "mean_latency_ms": mean([float(item["latency_ms"]) for item in per_query]),
        "use_llm": use_llm,
        "top_k": top_k,
        "initial_k": initial_k,
        "max_answer_cards": max_answer_cards,
    }
    interpretation = build_interpretation(aggregate)

    output = {
        "aggregate": aggregate,
        "interpretation": interpretation,
        "per_query": per_query,
    }

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as file:
        json.dump(output, file, ensure_ascii=False, indent=2)

    print("\nAggregate GigaChat answer metrics:")
    for key, value in aggregate.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    print("\nInterpretation:")
    print(json.dumps(interpretation, ensure_ascii=False, indent=2))
    print(f"\nSaved to: {out_path.resolve()}")



def build_interpretation(aggregate: dict[str, Any]) -> dict[str, Any]:
    """Return a compact, rule-based explanation for the aggregate metrics."""

    status_accuracy = float(aggregate.get("status_accuracy", 0.0))
    no_data_accuracy = float(aggregate.get("negative_no_data_accuracy", 0.0))
    groundedness = float(aggregate.get("answer_groundedness", 0.0))
    retrieval_hit = float(aggregate.get("positive_retrieval_expected_hit_rate", 0.0))
    prompt_hit = float(aggregate.get("positive_prompt_expected_hit_rate", retrieval_hit))
    retrieval_limited_rate = float(aggregate.get("positive_retrieval_limited_rate", 0.0))
    prompt_limited_rate = float(aggregate.get("positive_prompt_limited_rate", retrieval_limited_rate))
    available_hit = float(aggregate.get("positive_available_hit_rate", 0.0))
    available_recall = float(aggregate.get("positive_available_mean_recall", 0.0))
    available_precision = float(aggregate.get("positive_available_mean_precision", 0.0))
    positive_precision = float(aggregate.get("positive_mean_precision", 0.0))

    checks = {
        "status_routing_ok": status_accuracy >= 0.95,
        "no_data_gate_ok": no_data_accuracy >= 0.95,
        "groundedness_ok": groundedness >= 0.98,
        "retrieval_expected_coverage_ok": retrieval_hit >= 0.9 and retrieval_limited_rate <= 0.1,
        "prompt_expected_coverage_ok": prompt_hit >= 0.9 and prompt_limited_rate <= 0.1,
        "answer_selection_ok_when_expected_available": available_hit >= 0.9 and available_recall >= 0.8,
    }

    bottlenecks: list[str] = []
    recommendations: list[str] = []

    if not checks["retrieval_expected_coverage_ok"]:
        bottlenecks.append("retrieval_or_expected_set")
        recommendations.append(
            "Проверить positive-запросы с retrieval_limited=true: ожидаемые карточки не попали "
            "в top-K retrieval. Для диагностики попробуйте увеличить --top-k/--initial-k "
            "или расширить expected_content_ids до всех допустимых карточек."
        )

    if not checks["prompt_expected_coverage_ok"]:
        bottlenecks.append("prompt_candidate_set")
        recommendations.append(
            "Проверить positive-запросы с prompt_limited=true: ожидаемые карточки есть в retrieval, "
            "но не попали в первые max_answer_cards карточек, которые видит GigaChat. "
            "Попробуйте увеличить --max-answer-cards или улучшить reranking."
        )

    if not checks["answer_selection_ok_when_expected_available"]:
        bottlenecks.append("answer_card_selection")
        recommendations.append(
            "Проверить запросы, где prompted_expected_content_ids непустой, но available_expected_hit_rate=0: "
            "там ожидаемые карточки были переданы GigaChat, однако модель выбрала другие карточки."
        )

    if available_recall >= 0.7 and available_precision < 0.5 and positive_precision < 0.4:
        bottlenecks.append("strict_precision_penalty")
        recommendations.append(
            "Низкая precision частично связана с тем, что ответчик перечисляет 3–5 карточек, "
            "а expected-набор может быть узким и не исчерпывать все релевантные варианты. "
            "Смотрите available_recall/hit_rate вместе с precision, а exact_match используйте только как строгий smoke-check."
        )

    if checks["no_data_gate_ok"] and checks["groundedness_ok"]:
        recommendations.append(
            "No-data gate и groundedness выглядят стабильными: текущие исправления лучше направить "
            "на retrieval/eval calibration и выбор карточек, а не на запрет генерации."
        )

    if not bottlenecks:
        bottlenecks.append("none_detected")
        recommendations.append("Критичных проблем по агрегированным метрикам не найдено.")

    return {
        "summary": (
            "no_data_and_grounding_ok"
            if checks["no_data_gate_ok"] and checks["groundedness_ok"]
            else "needs_attention"
        ),
        "checks": checks,
        "bottlenecks": list(dict.fromkeys(bottlenecks)),
        "recommendations": recommendations,
    }

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-path", default="data/gigachat_answer_eval.json")
    parser.add_argument("--output-path", default="data/gigachat_answer_eval_results.json")
    parser.add_argument("--persist-dir", default="chroma_langchain_db")
    parser.add_argument("--collection-name", default="learning_content")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--initial-k", type=int, default=50)
    parser.add_argument("--max-answer-cards", type=int, default=5)
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Не вызывать GigaChat и оценить deterministic fallback answer.",
    )
    args = parser.parse_args()

    evaluate_gigachat_answers(
        eval_path=args.eval_path,
        output_path=args.output_path,
        persist_dir=args.persist_dir,
        collection_name=args.collection_name,
        top_k=args.top_k,
        initial_k=args.initial_k,
        max_answer_cards=args.max_answer_cards,
        use_llm=not args.no_llm,
    )


if __name__ == "__main__":
    main()
