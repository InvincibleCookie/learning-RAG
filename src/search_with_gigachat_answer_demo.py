from __future__ import annotations

import argparse
import json

from answer_generator_gigachat import generate_answer
from retriever_langchain import LearningContentLangChainRetriever


def print_json_section(title: str, value: object) -> None:
    print(title)
    print(json.dumps(value, ensure_ascii=False, indent=2))


def print_rejected_candidates(payload: dict) -> None:
    print("\nRejected candidates (diagnostic only, not recommendations):")
    for item in payload.get("results", []):
        print("=" * 100)
        print(f"{item['rank']}. {item['title']}")
        print(f"ID: {item['content_id']}")
        print(f"Категория: {item['category']}")
        print(f"Тип: {item['content_type']}")
        print(f"Final score: {item['final_score']}")
        print(f"Semantic score: {item['semantic_score']}")


def print_positive_results(payload: dict) -> None:
    print_json_section("Parsed query:", payload["parsed_query"])
    print("\nChroma filter:")
    print(json.dumps(payload["where"], ensure_ascii=False, indent=2))
    print("\nResults:")

    for item in payload["results"]:
        print("=" * 100)
        print(f"{item['rank']}. {item['title']}")
        print(f"ID: {item['content_id']}")
        print(f"Категория: {item['category']}")
        print(f"Тип: {item['content_type']}")
        print(f"Формат: {item['format']}")
        print(f"Источник: {item['source']}")
        print(f"Длительность: {item['duration']}")
        print(f"Рейтинг: {item['rating']}")
        print(f"Навыки: {item['skills']}")
        print(f"Теги: {item['tags']}")
        print(f"Distance: {item['distance']}")
        print(f"Final score: {item['final_score']}")
        print(f"Semantic score: {item['semantic_score']}")
        print(f"Metadata score: {item['metadata_score']}")
        print(f"Skill score: {item['skill_score']}")
        print(f"Rating score: {item['rating_score']}")
        print(f"Почему подходит: {item['explanation']}")


def print_no_data_diagnostics(payload: dict, answer_payload: dict, show_rejected_candidates: bool) -> None:
    print_json_section("No-data diagnostics:", answer_payload["diagnostics"])
    print("\nParsed query (debug):")
    print(json.dumps(payload["parsed_query"], ensure_ascii=False, indent=2))
    print("\nChroma filter used before no-data gate (debug):")
    print(json.dumps(payload["where"], ensure_ascii=False, indent=2))

    if show_rejected_candidates:
        print_rejected_candidates(payload)
    else:
        print(
            "\nRetrieved candidates were rejected by the no-data gate and are hidden by default. "
            "Use --show-rejected-candidates to inspect them for debugging."
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--initial-k", type=int, default=40)
    parser.add_argument("--persist-dir", default="chroma_langchain_db")
    parser.add_argument("--collection-name", default="learning_content")
    parser.add_argument("--max-answer-cards", type=int, default=5)
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Не вызывать GigaChat и сформировать детерминированный ответ по карточкам.",
    )
    parser.add_argument(
        "--show-rejected-candidates",
        action="store_true",
        help="Показать top-K кандидатов, которые были отсечены no-data gate. Только для debug.",
    )
    args = parser.parse_args()

    retriever = LearningContentLangChainRetriever(
        persist_dir=args.persist_dir,
        collection_name=args.collection_name,
    )

    payload = retriever.search(
        query=args.query,
        top_k=args.top_k,
        initial_k=args.initial_k,
    )
    answer_payload = generate_answer(
        query=args.query,
        retrieval_payload=payload,
        max_cards=args.max_answer_cards,
        use_llm=not args.no_llm,
    )

    print("Answer:")
    print(json.dumps(answer_payload, ensure_ascii=False, indent=2))
    print("\n" + "=" * 100 + "\n")

    if answer_payload["status"] == "no_data":
        print_no_data_diagnostics(
            payload=payload,
            answer_payload=answer_payload,
            show_rejected_candidates=args.show_rejected_candidates,
        )
    else:
        print_positive_results(payload)


if __name__ == "__main__":
    main()
