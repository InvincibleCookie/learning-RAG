from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Optional

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_gigachat.embeddings import GigaChatEmbeddings

from query_parser_vectorized import (
    ParsedQuery,
    VectorDictionaryMatcher,
    build_chroma_where,
    parse_user_query_vectorized,
    parsed_query_to_dict,
)


load_dotenv()


RETRIEVAL_QUERY_INSTRUCTION = (
    "Дан запрос пользователя, необходимо найти наиболее релевантные "
    "обучающие материалы в каталоге. Запрос: "
)


def get_env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)

    if value is None:
        return default

    return value.lower() in {"1", "true", "yes", "y"}


class RetrievalGigaChatEmbeddings(GigaChatEmbeddings):
    """
    Для EmbeddingsGigaR:
    - документы индексируем без инструкции;
    - query индексируем с retrieval-инструкцией.
    """

    def embed_query(self, text: str) -> list[float]:
        instructed_query = RETRIEVAL_QUERY_INSTRUCTION + text
        return super().embed_query(instructed_query)


def get_embeddings() -> RetrievalGigaChatEmbeddings:
    credentials = os.getenv("GIGACHAT_CREDENTIALS")

    if not credentials:
        raise ValueError("Не найден GIGACHAT_CREDENTIALS в .env")

    return RetrievalGigaChatEmbeddings(
        credentials=credentials,
        scope=os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS"),
        model=os.getenv("GIGACHAT_EMBEDDING_MODEL", "EmbeddingsGigaR"),
        verify_ssl_certs=get_env_bool("GIGACHAT_VERIFY_SSL_CERTS", default=False),
    )


@dataclass
class RetrievedItem:
    rank: int
    content_id: str
    title: str
    description: str
    category: str
    content_type: str
    format: str
    source: str
    duration: str
    duration_rank: int
    rating: float
    difficulty: str
    audience: str
    skills: str
    tags: str
    distance: float
    semantic_score: float
    metadata_score: float
    skill_score: float
    rating_score: float
    final_score: float
    explanation: str


class LearningContentLangChainRetriever:
    def __init__(
        self,
        persist_dir: str = "chroma_langchain_db",
        collection_name: str = "learning_content",
        data_dir: str = "data",
    ):
        self.persist_dir = persist_dir
        self.collection_name = collection_name

        self.embeddings = get_embeddings()

        self.vectorstore = Chroma(
            collection_name=collection_name,
            embedding_function=self.embeddings,
            persist_directory=persist_dir,
        )

        self.matcher = VectorDictionaryMatcher(data_dir=data_dir)

    def search(
        self,
        query: str,
        top_k: int = 5,
        initial_k: int = 40,
        where: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        parsed = parse_user_query_vectorized(query, matcher=self.matcher)

        if where is None:
            where = build_chroma_where(parsed)

        raw_results = self.vectorstore.similarity_search_with_score(
            query=parsed.rewritten_query,
            k=max(top_k, initial_k),
            filter=where,
        )

        ranked = self._rerank(raw_results=raw_results, parsed=parsed)
        ranked = ranked[:top_k]

        for index, item in enumerate(ranked, start=1):
            item.rank = index

        return {
            "query": query,
            "parsed_query": parsed_query_to_dict(parsed),
            "where": where,
            "results": [item.__dict__ for item in ranked],
        }

    def _rerank(
        self,
        raw_results: list[tuple[Any, float]],
        parsed: ParsedQuery,
    ) -> list[RetrievedItem]:
        items = []

        for doc, distance in raw_results:
            metadata = doc.metadata

            semantic_score = self._semantic_score(distance)
            metadata_score = self._metadata_score(metadata, parsed)
            skill_score = self._skill_score(metadata, parsed)
            rating_score = self._rating_score(metadata)

            final_score = (
                0.55 * semantic_score
                + 0.20 * metadata_score
                + 0.15 * skill_score
                + 0.10 * rating_score
            )

            explanation = self._build_explanation(
                metadata=metadata,
                parsed=parsed,
                skill_score=skill_score,
            )

            item = RetrievedItem(
                rank=0,
                content_id=str(metadata.get("content_id", "")),
                title=str(metadata.get("title", "")),
                description=doc.page_content,
                category=str(metadata.get("category", "")),
                content_type=str(metadata.get("content_type", "")),
                format=str(metadata.get("format", "")),
                source=str(metadata.get("source", "")),
                duration=str(metadata.get("duration_category", "")),
                duration_rank=int(metadata.get("duration_rank", 0)),
                rating=float(metadata.get("rating", 0.0)),
                difficulty=str(metadata.get("difficulty", "")),
                audience=str(metadata.get("audience", "")),
                skills=str(metadata.get("skills_text", "")),
                tags=str(metadata.get("tags_text", "")),
                distance=round(float(distance), 6),
                semantic_score=round(semantic_score, 4),
                metadata_score=round(metadata_score, 4),
                skill_score=round(skill_score, 4),
                rating_score=round(rating_score, 4),
                final_score=round(final_score, 4),
                explanation=explanation,
            )

            items.append(item)

        items.sort(key=lambda item: item.final_score, reverse=True)
        return items

    @staticmethod
    def _semantic_score(distance: float) -> float:
        """
        Для cosine distance:
        меньше distance = выше сходство.
        """
        return max(0.0, min(1.0, 1.0 - float(distance)))

    @staticmethod
    def _rating_score(metadata: dict[str, Any]) -> float:
        return max(0.0, min(1.0, float(metadata.get("rating", 0.0)) / 5.0))

    @staticmethod
    def _metadata_score(metadata: dict[str, Any], parsed: ParsedQuery) -> float:
        checks = []

        if parsed.categories:
            checks.append(metadata.get("category") in parsed.categories)

        if parsed.content_types:
            checks.append(metadata.get("content_type") in parsed.content_types)

        if parsed.formats:
            checks.append(metadata.get("format") in parsed.formats)

        if parsed.sources:
            checks.append(metadata.get("source") in parsed.sources)

        if parsed.duration_max_rank is not None:
            checks.append(int(metadata.get("duration_rank", 0)) <= parsed.duration_max_rank)

        if parsed.rating_min is not None:
            checks.append(float(metadata.get("rating", 0.0)) >= parsed.rating_min)

        if not checks:
            return 0.5

        return sum(checks) / len(checks)

    @staticmethod
    def _skill_score(metadata: dict[str, Any], parsed: ParsedQuery) -> float:
        if not parsed.skills:
            return 0.5

        skills_text = str(metadata.get("skills_text", "")).lower()
        matched = 0

        for skill in parsed.skills:
            if skill.lower() in skills_text:
                matched += 1

        return matched / len(parsed.skills)

    @staticmethod
    def _build_explanation(
        metadata: dict[str, Any],
        parsed: ParsedQuery,
        skill_score: float,
    ) -> str:
        reasons = []

        if parsed.categories and metadata.get("category") in parsed.categories:
            reasons.append(f"соответствует категории «{metadata.get('category')}»")

        if parsed.content_types and metadata.get("content_type") in parsed.content_types:
            reasons.append(f"подходит по типу: {metadata.get('content_type')}")

        if parsed.formats and metadata.get("format") in parsed.formats:
            reasons.append(f"подходит по формату: {metadata.get('format')}")

        if parsed.sources and metadata.get("source") in parsed.sources:
            reasons.append(f"подходит по источнику: {metadata.get('source')}")

        if parsed.duration_max_rank is not None:
            if int(metadata.get("duration_rank", 0)) <= parsed.duration_max_rank:
                reasons.append(f"подходит по длительности: {metadata.get('duration_category')}")

        if parsed.rating_min is not None:
            if float(metadata.get("rating", 0.0)) >= parsed.rating_min:
                reasons.append(f"рейтинг не ниже {parsed.rating_min}: {metadata.get('rating')}")

        if parsed.skills and skill_score > 0:
            reasons.append("содержит релевантные навыки")

        if not reasons:
            reasons.append("подходит по смысловой близости к запросу")

        return "; ".join(reasons)