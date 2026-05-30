from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def print_query_report(item: dict, index: int):
    print("=" * 120)
    print(f"{index}. {item.get('query_id')}")
    print(f"Query: {item.get('query')}")
    print()
    print(
        f"P@K={item.get('precision_at_k'):.3f} | "
        f"R@K={item.get('recall_at_k'):.3f} | "
        f"Hit={item.get('hit_rate_at_k'):.3f} | "
        f"MRR={item.get('mrr_at_k'):.3f} | "
        f"NDCG={item.get('ndcg_at_k'):.3f} | "
        f"Relevant returned={item.get('relevant_returned')} | "
        f"Total relevant={item.get('total_relevant')}"
    )

    print("\nParsed query:")
    print(json.dumps(item.get("parsed_query"), ensure_ascii=False, indent=2))

    print("\nChroma filter:")
    print(json.dumps(item.get("where"), ensure_ascii=False, indent=2))

    print("\nTop results:")
    for result in item.get("top_results", []):
        flag = "✅" if result.get("is_relevant") else "❌"
        print(
            f"{flag} #{result.get('rank')} | "
            f"{result.get('content_id')} | "
            f"{result.get('title')} | "
            f"category={result.get('category')} | "
            f"type={result.get('content_type')} | "
            f"format={result.get('format')} | "
            f"duration={result.get('duration')} | "
            f"rating={result.get('rating')} | "
            f"score={result.get('final_score')}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-path", default="data/eval_results_langchain.json")
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()

    data = load_json(args.results_path)
    per_query = data["per_query"]

    failed = [
        item for item in per_query
        if item.get("hit_rate_at_k", 0) == 0
    ]

    low_precision = [
        item for item in per_query
        if item.get("precision_at_k", 0) < 0.5
    ]

    low_ndcg = [
        item for item in per_query
        if item.get("ndcg_at_k", 0) < 0.6
    ]

    print("\nAggregate:")
    print(json.dumps(data["aggregate"], ensure_ascii=False, indent=2))

    print("\nSummary:")
    print(f"Total queries: {len(per_query)}")
    print(f"Failed Hit@K queries: {len(failed)}")
    print(f"Low Precision@K queries: {len(low_precision)}")
    print(f"Low NDCG@K queries: {len(low_ndcg)}")

    worst = sorted(
        per_query,
        key=lambda x: (
            x.get("hit_rate_at_k", 0),
            x.get("precision_at_k", 0),
            x.get("ndcg_at_k", 0),
            x.get("mrr_at_k", 0),
        )
    )

    print("\nWorst queries:")
    for index, item in enumerate(worst[:args.limit], start=1):
        print_query_report(item, index)


if __name__ == "__main__":
    main()