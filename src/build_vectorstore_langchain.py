from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_gigachat.embeddings import GigaChatEmbeddings
from tqdm import tqdm


load_dotenv()


LIST_COLUMNS = [
    "tags",
    "skill_ids",
    "skills",
    "skill_similarity_scores",
    "platform_category_basis",
]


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
        return ", ".join(str(item) for item in value)

    return str(value)


def get_env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)

    if value is None:
        return default

    return value.lower() in {"1", "true", "yes", "y"}


def build_search_text(row: pd.Series) -> str:
    """
    Важно: для документов с EmbeddingsGigaR инструкцию НЕ добавляем.
    Документ должен содержать только полезный индексируемый контент.
    """

    tags_text = list_to_text(row.get("tags", []))
    skills_text = list_to_text(row.get("skills", []))

    parts = [
        f"Название: {row.get('title', '')}",
        f"Описание: {row.get('description', '')}",
        f"Категория: {row.get('category', '')}",
        f"Тип материала: {row.get('content_type', '')}",
        f"Формат: {row.get('format', '')}",
        f"Длительность: {row.get('duration_category', '')}",
        f"Источник: {row.get('source', '')}",
        f"Уровень сложности: {row.get('difficulty', '')}",
        f"Аудитория: {row.get('audience', '')}",
        f"Теги: {tags_text}",
        f"Навыки: {skills_text}",
    ]

    return ". ".join(part for part in parts if part and not part.endswith(": "))


def build_metadata(row: pd.Series) -> dict[str, Any]:
    """
    Chroma metadata должна быть простой:
    str/int/float/bool/None.

    Поэтому списки tags/skills сохраняем как строки:
    tags_text, skills_text.
    """

    metadata = {
        "content_id": str(row["content_id"]),
        "title": str(row.get("title", "")),
        "duration_category": str(row.get("duration_category", "")),
        "duration_rank": int(row.get("duration_rank", 0)),
        "content_type": str(row.get("content_type", "")),
        "format": str(row.get("format", "")),
        "source": str(row.get("source", "")),
        "category": str(row.get("category", "")),
        "rating": float(row.get("rating", 0.0)),
        "difficulty": str(row.get("difficulty", "")),
        "audience": str(row.get("audience", "")),
        "tags_text": list_to_text(row.get("tags", [])),
        "skills_text": list_to_text(row.get("skills", [])),
    }

    optional_columns = [
        "text_generation_method",
        "skill_assignment_method",
        "platform_category_basis",
    ]

    for col in optional_columns:
        if col in row:
            metadata[col] = list_to_text(row.get(col, ""))

    return metadata


def load_documents(data_path: str) -> list[Document]:
    df = pd.read_csv(data_path)

    for col in LIST_COLUMNS:
        if col in df.columns:
            df[col] = df[col].apply(parse_json_maybe)

    documents = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Preparing documents"):
        content_id = str(row["content_id"])

        page_content = row.get("search_text")
        if not isinstance(page_content, str) or not page_content.strip():
            page_content = build_search_text(row)

        documents.append(
            Document(
                page_content=page_content,
                metadata=build_metadata(row),
                id=content_id,
            )
        )

    return documents


def get_gigachat_embeddings() -> GigaChatEmbeddings:
    credentials = os.getenv("GIGACHAT_CREDENTIALS")
    if not credentials:
        raise ValueError("Не найден GIGACHAT_CREDENTIALS в .env")

    model = os.getenv("GIGACHAT_EMBEDDING_MODEL", "EmbeddingsGigaR")
    scope = os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS")
    verify_ssl_certs = get_env_bool("GIGACHAT_VERIFY_SSL_CERTS", default=False)

    return GigaChatEmbeddings(
        credentials=credentials,
        scope=scope,
        model=model,
        verify_ssl_certs=verify_ssl_certs,
    )


def build_vectorstore(
    data_path: str,
    persist_dir: str,
    collection_name: str,
    batch_size: int,
    recreate: bool,
) -> None:
    persist_path = Path(persist_dir)

    if recreate and persist_path.exists():
        shutil.rmtree(persist_path)

    documents = load_documents(data_path)
    embeddings = get_gigachat_embeddings()

    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=persist_dir,
        collection_metadata={"hnsw:space": "cosine"},
    )

    for start in tqdm(range(0, len(documents), batch_size), desc="Embedding and indexing"):
        batch = documents[start:start + batch_size]

        vectorstore.add_documents(
            documents=batch,
            ids=[doc.metadata["content_id"] for doc in batch],
        )

    print("Vectorstore built successfully")
    print(f"Documents indexed: {len(documents)}")
    print(f"Persist dir: {persist_path.resolve()}")
    print(f"Collection: {collection_name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", default="data/synthetic_content.csv")
    parser.add_argument("--persist-dir", default="chroma_langchain_db")
    parser.add_argument("--collection-name", default="learning_content")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--recreate", action="store_true")
    args = parser.parse_args()

    build_vectorstore(
        data_path=args.data_path,
        persist_dir=args.persist_dir,
        collection_name=args.collection_name,
        batch_size=args.batch_size,
        recreate=args.recreate,
    )


if __name__ == "__main__":
    main()