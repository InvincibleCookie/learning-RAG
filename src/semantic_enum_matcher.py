from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np


@dataclass
class SemanticEnumMatch:
    value: str | None
    values: list[str]
    score: float
    none_score: float
    margin_over_none: float
    debug: list[dict[str, Any]]


class SemanticEnumMatcher:
    """
    Semantic matcher for small controlled vocabularies.

    It compares a user query with descriptions of allowed enum values and
    uses a special ``__none__`` candidate to avoid adding filters when the
    user did not explicitly specify this field.
    """

    def __init__(
        self,
        embedder: Any,
        candidates: list[dict[str, str]],
        none_value: str = "__none__",
    ) -> None:
        if not candidates:
            raise ValueError("candidates must not be empty")

        self.embedder = embedder
        self.candidates = candidates
        self.none_value = none_value
        self.names = [item["name"] for item in candidates]
        self.texts = [self._candidate_to_text(item) for item in candidates]
        self.vectors = np.asarray(self.embedder.embed_documents(self.texts), dtype=np.float32)

    @staticmethod
    def _candidate_to_text(candidate: dict[str, str]) -> str:
        name = candidate.get("name", "")
        description = candidate.get("description", "")
        examples = candidate.get("examples", "")
        return f"{name}. {description}. Примеры формулировок: {examples}".strip()

    @staticmethod
    def _cosine_scores(query_vector: np.ndarray, matrix: np.ndarray) -> np.ndarray:
        query_norm = np.linalg.norm(query_vector) + 1e-9
        matrix_norms = np.linalg.norm(matrix, axis=1) + 1e-9
        return matrix @ query_vector / (matrix_norms * query_norm)

    def score(self, query: str, top_k_debug: int = 8) -> tuple[np.ndarray, list[int], list[dict[str, Any]]]:
        query_vector = np.asarray(self.embedder.embed_query(query), dtype=np.float32)
        scores = self._cosine_scores(query_vector, self.vectors)
        order = np.argsort(scores)[::-1]
        debug = [
            {"name": self.names[int(idx)], "score": round(float(scores[int(idx)]), 4)}
            for idx in order[:top_k_debug]
        ]
        return scores, [int(idx) for idx in order], debug

    def match_one(
        self,
        query: str,
        min_score: float = 0.68,
        margin_over_none: float = 0.08,
        top_k_debug: int = 8,
    ) -> SemanticEnumMatch:
        scores, order, debug = self.score(query, top_k_debug=top_k_debug)

        none_score = self._get_none_score(scores)
        best_idx = order[0]
        best_name = self.names[best_idx]
        best_score = float(scores[best_idx])
        margin = best_score - none_score

        value = None
        if (
            best_name != self.none_value
            and best_score >= min_score
            and margin >= margin_over_none
        ):
            value = best_name

        return SemanticEnumMatch(
            value=value,
            values=[] if value is None else [value],
            score=round(best_score, 4),
            none_score=round(none_score, 4),
            margin_over_none=round(margin, 4),
            debug=debug,
        )

    def match_many(
        self,
        query: str,
        min_score: float = 0.68,
        margin_over_none: float = 0.08,
        close_to_best_delta: float = 0.045,
        max_values: int = 3,
        top_k_debug: int = 8,
    ) -> SemanticEnumMatch:
        scores, order, debug = self.score(query, top_k_debug=top_k_debug)

        none_score = self._get_none_score(scores)
        best_idx = order[0]
        best_name = self.names[best_idx]
        best_score = float(scores[best_idx])
        margin = best_score - none_score

        if (
            best_name == self.none_value
            or best_score < min_score
            or margin < margin_over_none
        ):
            return SemanticEnumMatch(
                value=None,
                values=[],
                score=round(best_score, 4),
                none_score=round(none_score, 4),
                margin_over_none=round(margin, 4),
                debug=debug,
            )

        values: list[str] = []
        for idx in order:
            name = self.names[idx]
            score = float(scores[idx])
            if name == self.none_value:
                continue
            if score >= min_score and score >= best_score - close_to_best_delta:
                values.append(name)
            if len(values) >= max_values:
                break

        return SemanticEnumMatch(
            value=values[0] if values else None,
            values=values,
            score=round(best_score, 4),
            none_score=round(none_score, 4),
            margin_over_none=round(margin, 4),
            debug=debug,
        )

    def _get_none_score(self, scores: np.ndarray) -> float:
        if self.none_value not in self.names:
            return 0.0
        return float(scores[self.names.index(self.none_value)])


def merge_unique(values: Iterable[str]) -> list[str]:
    result: list[str] = []
    for value in values:
        if value and value not in result:
            result.append(value)
    return result
