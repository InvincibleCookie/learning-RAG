from __future__ import annotations

import json
import os
import re
from typing import Any


NO_DATA_FINAL_SCORE_THRESHOLD = float(os.getenv("NO_DATA_FINAL_SCORE_THRESHOLD", "0.45"))
NO_DATA_SEMANTIC_SCORE_THRESHOLD = float(os.getenv("NO_DATA_SEMANTIC_SCORE_THRESHOLD", "0.40"))
NO_DATA_MIN_QUERY_TERM_COVERAGE = float(os.getenv("NO_DATA_MIN_QUERY_TERM_COVERAGE", "0.25"))
NO_DATA_MIN_MATCHED_QUERY_TERMS = int(os.getenv("NO_DATA_MIN_MATCHED_QUERY_TERMS", "2"))
NO_DATA_MIN_TERMS_FOR_LEXICAL_GATE = int(os.getenv("NO_DATA_MIN_TERMS_FOR_LEXICAL_GATE", "3"))
NO_DATA_LEXICAL_TOP_N = int(os.getenv("NO_DATA_LEXICAL_TOP_N", "3"))
DEFAULT_NO_DATA_ANSWER = (
    "В текущем каталоге нет материалов, которые достаточно хорошо соответствуют запросу. "
    "Попробуйте расширить ограничения или сформулировать тему более общо."
)
SYSTEM_PROMPT = (
    "Ты помощник по подбору обучающих материалов. Отвечай только на основе переданных "
    "карточек из каталога. Не придумывай материалы, ссылки, авторов, платформы и факты, "
    "которых нет в карточках. Если карточки не соответствуют запросу, скажи, что в "
    "каталоге нет подходящих материалов."
)
USER_PROMPT_TEMPLATE = """Запрос пользователя:
{query}

Найденные карточки:
{retrieved_cards}

Сформируй ответ:
- кратко объясни, сколько материалов найдено;
- перечисли лучшие материалы строго из списка выше и сохрани порядок карточек по rank/final_score;
- если передано 5 карточек, перечисли 5 карточек; если карточек меньше, перечисли все переданные карточки;
- не пропускай карточку только потому, что нашёл похожую альтернативу: используй только переданный список;
- для каждого материала обязательно укажи content_id, название, тип, длительность, рейтинг и почему он подходит;
- не используй информацию вне карточек;
- если карточки слабо соответствуют запросу, явно скажи, что точных материалов нет.
"""


GENERIC_QUERY_TERMS = {
    "без", "более", "бы", "вам", "вас", "все", "для", "его", "если", "есть", "еще", "или",
    "как", "какие", "какой", "когда", "мне", "мной", "можно", "мой", "моя", "над", "нам",
    "нас", "наш", "нее", "ней", "нет", "них", "нужен", "нужна", "нужны", "нужно", "она",
    "они", "оно", "под", "при", "про", "сам", "себя", "так", "там", "тем", "то", "это",
    "этот", "эти", "эту", "что", "чтобы",
    "материал", "материала", "материалам", "материалами", "материале", "материалов", "материалы",
    "курс", "курса", "курсе", "курсов", "курсы", "гайд", "гайда", "гайды", "статья", "статьи",
    "статью", "книга", "книги", "подкаст", "подкасты", "плейлист", "профессия",
    "обучение", "обучающие", "обучающий", "учебные", "учебный", "практический", "практичные",
    "практичный", "короткий", "короткие", "длинный", "лучше", "хороший", "хорошим", "рейтинг",
    "рейтингом", "найди", "найти", "подбери", "посоветуй", "хочу", "желательно", "подойдет",
    "подходят", "ищу", "нужны", "нужен", "нужна", "работа", "работе", "работу", "работы",
    "основы", "основа", "подход", "подходы", "метод", "методы", "подготовка", "подготовке",
    "изучить", "изучение", "навык", "навыки", "тема", "теме", "темы", "направление",
}

ALWAYS_KEEP_TERMS = {
    "api", "bi", "crm", "git", "iot", "llm", "ml", "mvp", "rag", "sql", "ui", "ux",
}


def normalize_text(value: Any) -> str:
    return str(value).lower().replace("ё", "е")


def extract_query_terms(query: str) -> list[str]:
    normalized = normalize_text(query)
    raw_terms = re.findall(r"[a-zа-я0-9+#]+", normalized)
    terms: list[str] = []

    for term in raw_terms:
        if term in ALWAYS_KEEP_TERMS:
            terms.append(term)
            continue
        if len(term) < 4:
            continue
        if term in GENERIC_QUERY_TERMS:
            continue
        terms.append(term)

    return list(dict.fromkeys(terms))


def term_key(term: str) -> str:
    term = normalize_text(term)
    if term in ALWAYS_KEEP_TERMS or len(term) <= 5:
        return term
    return term[:5]


def item_text_for_coverage(item: dict[str, Any]) -> str:
    fields = [
        "title", "description", "category", "content_type", "format", "source", "duration",
        "difficulty", "audience", "skills", "tags", "explanation",
    ]
    return " ".join(str(item.get(field, "")) for field in fields)


def calculate_query_term_coverage(
    query: str,
    results: list[dict[str, Any]],
    top_n: int = NO_DATA_LEXICAL_TOP_N,
) -> dict[str, Any]:
    query_terms = extract_query_terms(query)
    if not query_terms:
        return {
            "query_terms": [],
            "matched_query_terms": [],
            "matched_query_term_count": 0,
            "query_term_count": 0,
            "query_term_coverage": 1.0,
            "lexical_gate_applied": False,
        }

    combined_text = normalize_text(" ".join(item_text_for_coverage(item) for item in results[:top_n]))
    result_terms = re.findall(r"[a-zа-я0-9+#]+", combined_text)
    result_keys = {term_key(term) for term in result_terms}

    matched_terms = [term for term in query_terms if term_key(term) in result_keys]
    coverage = len(matched_terms) / len(query_terms)
    lexical_gate_applied = len(query_terms) >= NO_DATA_MIN_TERMS_FOR_LEXICAL_GATE

    return {
        "query_terms": query_terms,
        "matched_query_terms": matched_terms,
        "matched_query_term_count": len(matched_terms),
        "query_term_count": len(query_terms),
        "query_term_coverage": round(coverage, 4),
        "lexical_gate_applied": lexical_gate_applied,
        "lexical_top_n": top_n,
        "min_query_term_coverage": NO_DATA_MIN_QUERY_TERM_COVERAGE,
        "min_matched_query_terms": NO_DATA_MIN_MATCHED_QUERY_TERMS,
        "min_terms_for_lexical_gate": NO_DATA_MIN_TERMS_FOR_LEXICAL_GATE,
    }


def get_env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)

    if value is None:
        return default

    return value.lower() in {"1", "true", "yes", "y"}


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def get_relevance_diagnostics(
    results: list[dict[str, Any]],
    query: str | None = None,
) -> dict[str, Any]:
    if not results:
        return {
            "has_results": False,
            "top_final_score": None,
            "top_semantic_score": None,
            "final_score_threshold": NO_DATA_FINAL_SCORE_THRESHOLD,
            "semantic_score_threshold": NO_DATA_SEMANTIC_SCORE_THRESHOLD,
            "reason": "retriever_returned_no_results",
            "query_term_coverage": None,
            "matched_query_term_count": 0,
            "query_term_count": 0,
        }

    best = results[0]
    top_final_score = _as_float(best.get("final_score"))
    top_semantic_score = _as_float(best.get("semantic_score"))

    coverage_diagnostics = calculate_query_term_coverage(query, results) if query else {
        "query_terms": [],
        "matched_query_terms": [],
        "matched_query_term_count": None,
        "query_term_count": None,
        "query_term_coverage": None,
        "lexical_gate_applied": False,
    }

    if top_final_score < NO_DATA_FINAL_SCORE_THRESHOLD:
        reason = "top_final_score_below_threshold"
    elif top_semantic_score < NO_DATA_SEMANTIC_SCORE_THRESHOLD:
        reason = "top_semantic_score_below_threshold"
    elif (
        coverage_diagnostics["lexical_gate_applied"]
        and (
            coverage_diagnostics["query_term_coverage"] < NO_DATA_MIN_QUERY_TERM_COVERAGE
            or coverage_diagnostics["matched_query_term_count"] < NO_DATA_MIN_MATCHED_QUERY_TERMS
        )
    ):
        reason = "query_terms_not_supported_by_results"
    else:
        reason = "relevant_results_found"

    return {
        "has_results": True,
        "top_content_id": best.get("content_id"),
        "top_title": best.get("title"),
        "top_final_score": top_final_score,
        "top_semantic_score": top_semantic_score,
        "final_score_threshold": NO_DATA_FINAL_SCORE_THRESHOLD,
        "semantic_score_threshold": NO_DATA_SEMANTIC_SCORE_THRESHOLD,
        "reason": reason,
        **coverage_diagnostics,
    }


def has_relevant_results(results: list[dict[str, Any]], query: str | None = None) -> bool:
    diagnostics = get_relevance_diagnostics(results, query=query)
    return diagnostics["reason"] == "relevant_results_found"


def _card_for_prompt(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "rank": item.get("rank"),
        "content_id": item.get("content_id"),
        "title": item.get("title"),
        "category": item.get("category"),
        "content_type": item.get("content_type"),
        "format": item.get("format"),
        "source": item.get("source"),
        "duration": item.get("duration"),
        "rating": item.get("rating"),
        "difficulty": item.get("difficulty"),
        "audience": item.get("audience"),
        "skills": item.get("skills"),
        "tags": item.get("tags"),
        "final_score": item.get("final_score"),
        "semantic_score": item.get("semantic_score"),
        "explanation": item.get("explanation"),
    }


def build_retrieved_cards_prompt(results: list[dict[str, Any]], max_cards: int = 5) -> str:
    cards = [_card_for_prompt(item) for item in results[:max_cards]]
    return json.dumps(cards, ensure_ascii=False, indent=2)


def build_user_prompt(query: str, results: list[dict[str, Any]], max_cards: int = 5) -> str:
    return USER_PROMPT_TEMPLATE.format(
        query=query,
        retrieved_cards=build_retrieved_cards_prompt(results, max_cards=max_cards),
    )


def build_gigachat_llm():
    from langchain_gigachat.chat_models import GigaChat

    credentials = os.getenv("GIGACHAT_CREDENTIALS")
    if not credentials:
        raise ValueError("Не найден GIGACHAT_CREDENTIALS в .env")

    return GigaChat(
        credentials=credentials,
        scope=os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS"),
        model=os.getenv("GIGACHAT_CHAT_MODEL", "GigaChat"),
        verify_ssl_certs=get_env_bool("GIGACHAT_VERIFY_SSL_CERTS", default=False),
    )


def invoke_gigachat(query: str, results: list[dict[str, Any]], max_cards: int = 5) -> str:
    from langchain_core.messages import HumanMessage, SystemMessage

    llm = build_gigachat_llm()
    response = llm.invoke(
        [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=build_user_prompt(query, results, max_cards=max_cards)),
        ]
    )
    return str(response.content).strip()



def ensure_answer_mentions_used_cards(answer: str, used_results: list[dict[str, Any]]) -> str:
    """Append a grounded card index when the LLM skipped provided content IDs."""

    answer_text = str(answer).strip()
    answer_norm = normalize_text(answer_text)
    missing_cards = []

    for item in used_results:
        content_id = str(item.get("content_id", "")).strip()
        if not content_id:
            continue
        if normalize_text(content_id) not in answer_norm:
            missing_cards.append(item)

    if not missing_cards:
        return answer_text

    lines = [
        "",
        "Для прозрачности, дополнительные карточки из переданного списка кандидатов:",
    ]
    for item in missing_cards:
        lines.append(
            "- {content_id}: {title} — {content_type}, {duration}, рейтинг {rating}.".format(
                content_id=item.get("content_id", "без ID"),
                title=item.get("title", "Без названия"),
                content_type=item.get("content_type", "тип не указан"),
                duration=item.get("duration", "длительность не указана"),
                rating=item.get("rating", "не указан"),
            )
        )

    return answer_text + "\n" + "\n".join(lines)

def generate_answer(
    query: str,
    retrieval_payload: dict[str, Any],
    max_cards: int = 5,
    use_llm: bool = True,
) -> dict[str, Any]:
    results = list(retrieval_payload.get("results", []))
    diagnostics = get_relevance_diagnostics(results, query=query)

    if not has_relevant_results(results, query=query):
        return {
            "status": "no_data",
            "answer": DEFAULT_NO_DATA_ANSWER,
            "used_content_ids": [],
            "diagnostics": diagnostics,
        }

    used_results = results[:max_cards]
    used_content_ids = [str(item.get("content_id", "")) for item in used_results if item.get("content_id")]

    if use_llm:
        answer = invoke_gigachat(query=query, results=used_results, max_cards=max_cards)
        answer = ensure_answer_mentions_used_cards(answer=answer, used_results=used_results)
    else:
        answer = build_template_answer(query=query, results=used_results)

    return {
        "status": "ok",
        "answer": answer,
        "used_content_ids": used_content_ids,
        "diagnostics": diagnostics,
    }


def build_template_answer(query: str, results: list[dict[str, Any]]) -> str:
    lines = [
        f"По запросу «{query}» найдено релевантных материалов: {len(results)}.",
        "Лучшие варианты:",
    ]

    for item in results:
        lines.append(
            "- {content_id}: {title} — {content_type}, {duration}, рейтинг {rating}. Почему подходит: {explanation}.".format(
                content_id=item.get("content_id", "без ID"),
                title=item.get("title", "Без названия"),
                content_type=item.get("content_type", "тип не указан"),
                duration=item.get("duration", "длительность не указана"),
                rating=item.get("rating", "не указан"),
                explanation=item.get("explanation", "подходит по результатам поиска"),
            )
        )

    return "\n".join(lines)
