import argparse
import json

from retriever_langchain import LearningContentLangChainRetriever


def print_results(payload: dict):
    print("Parsed query:")
    print(json.dumps(payload["parsed_query"], ensure_ascii=False, indent=2))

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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--initial-k", type=int, default=40)
    parser.add_argument("--persist-dir", default="chroma_langchain_db")
    parser.add_argument("--collection-name", default="learning_content")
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

    print_results(payload)


if __name__ == "__main__":
    main()