from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()


DEFAULT_MODEL = os.getenv("OPENAI_TEXT_GENERATION_MODEL", "gpt-5.4-mini")
CACHE_PATH = Path("data/generated_card_texts_cache.jsonl")


@dataclass
class ContentCardTextInput:
    category: str
    content_type: str
    format: str
    duration_category: str
    topic: str
    tags: list[str]
    primary_skill: str
    audience: str
    difficulty: str
    source: str


@dataclass
class GeneratedCardText:
    title: str
    description: str
    method: str
    is_valid: bool
    validation_errors: list[str]
    model: Optional[str] = None
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None


FALLBACK_TITLE_PATTERNS = [
    "{topic}: практический разбор для {audience}",
    "Как применять {skill} в рабочих задачах",
    "{content_type_cap} по теме «{topic}»",
    "Основы темы «{topic}» для {audience}",
    "Пошаговый подход к развитию навыка «{skill}»",
    "{topic}: от базовых понятий к практике",
    "Что важно знать про {topic}",
    "Разбор темы «{topic}» без лишней теории",
]


FALLBACK_DESCRIPTION_PATTERNS = [
    (
        "Материал раскрывает тему «{topic}» через практические примеры и типовые рабочие ситуации. "
        "Основной акцент сделан на навыке «{skill}» и его применении в направлении «{category}». "
        "После изучения пользователь сможет увереннее работать с темами: {tag_line}."
    ),
    (
        "Этот материал помогает разобраться в направлении «{category}» без лишней теории. "
        "В нём объясняется, как использовать {tag1} и {tag2} для решения прикладных задач. "
        "Материал особенно полезен для развития навыка «{skill}»."
    ),
    (
        "Материал построен вокруг темы «{topic}» и показывает путь от базового понимания к практическому применению. "
        "Внутри есть ключевые понятия, типовые ошибки и рекомендации для самостоятельной отработки. "
        "Содержание связано с навыком «{skill}» и смежными тегами: {tag_line}."
    ),
]


CARD_TEXT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "title": {
            "type": "string",
            "description": "Название обучающего материала на русском языке.",
        },
        "description": {
            "type": "string",
            "description": "Аннотация обучающего материала на русском языке.",
        },
    },
    "required": ["title", "description"],
}


def normalize_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def normalize_text(text: str) -> str:
    return normalize_spaces(text).lower().replace("ё", "е")


def count_sentences(text: str) -> int:
    parts = re.split(r"[.!?]+", text)
    return len([part.strip() for part in parts if part.strip()])


def strip_wrapping_quotes(text: str) -> str:
    text = normalize_spaces(text).strip("`").strip()
    if len(text) >= 2 and text[0] in ['"', "«"] and text[-1] in ['"', "»"]:
        text = text[1:-1].strip()
    return normalize_spaces(text)


def build_system_prompt() -> str:
    return """
Ты редактор образовательного каталога. Твоя задача — создавать реалистичные названия и аннотации обучающих материалов на русском языке.

Пиши нейтрально, конкретно и без рекламного стиля. Текст должен выглядеть как карточка реального образовательного каталога.

Нельзя:
- придумывать авторов, компании, платформы, даты, сертификаты и ссылки;
- использовать Markdown, списки, эмодзи;
- писать от первого лица;
- использовать слова "синтетический", "сгенерированный", "карточка";
- обещать гарантированный результат;
- использовать кликбейт: "лучший", "уникальный", "революционный", "эксклюзивный".

Верни только JSON по заданной схеме.
""".strip()


def build_user_prompt(card: ContentCardTextInput) -> str:
    tags = ", ".join(card.tags)

    return f"""
Сгенерируй название и аннотацию обучающего материала.

Требования к названию:
- 4–12 слов.
- Чётко отражает тему материала.
- Подходит для образовательного каталога.
- Не повторяет дословно категорию и все теги.
- Упоминает тему или ключевой навык.
- Не содержит кавычек в начале и конце.

Требования к описанию:
- 2–4 предложения.
- 180–650 символов.
- Логически связано с названием.
- Раскрывает, чему посвящён материал и чем он полезен.
- Упоминает тему, ключевой навык или один из тегов.
- Без списков, Markdown, ссылок и выдуманных фактов.

Данные материала:
Категория: {card.category}
Тип материала: {card.content_type}
Формат: {card.format}
Длительность: {card.duration_category}
Тема: {card.topic}
Теги: {tags}
Ключевой навык: {card.primary_skill}
Аудитория: {card.audience}
Уровень сложности: {card.difficulty}
Источник: {card.source}
""".strip()


def parse_response_json(response_text: str) -> dict[str, str]:
    try:
        payload = json.loads(response_text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", response_text, flags=re.DOTALL)
        if not match:
            raise
        payload = json.loads(match.group(0))

    return {
        "title": strip_wrapping_quotes(payload.get("title", "")),
        "description": strip_wrapping_quotes(payload.get("description", "")),
    }


def has_overlap_with_card(text: str, card: ContentCardTextInput) -> bool:
    normalized = normalize_text(text)

    terms = [
        card.category,
        card.topic,
        card.primary_skill,
        *card.tags,
    ]

    normalized_terms = [
        normalize_text(term)
        for term in terms
        if term and len(normalize_text(term)) >= 3
    ]

    return any(term in normalized for term in normalized_terms)


def validate_title(title: str, card: ContentCardTextInput) -> list[str]:
    errors = []
    title = normalize_spaces(title)

    if not title:
        errors.append("title is empty")

    if len(title) < 15:
        errors.append("title is too short")

    if len(title) > 120:
        errors.append("title is too long")

    words = re.findall(r"[а-яА-Яa-zA-Z0-9]+", title)
    if len(words) < 3:
        errors.append("title has too few words")

    if len(words) > 14:
        errors.append("title has too many words")

    lower_title = normalize_text(title)

    forbidden = [
        "http://",
        "https://",
        "синтетический",
        "сгенерированный",
        "карточка",
        "лучший",
        "уникальный",
        "революционный",
        "эксклюзивный",
    ]

    for fragment in forbidden:
        if fragment in lower_title:
            errors.append(f"title contains forbidden fragment: {fragment}")

    if title.startswith(("-", "*", "1.", "2.")):
        errors.append("title looks like a list item")

    if not has_overlap_with_card(title, card):
        errors.append("title has no overlap with topic/skill/tags/category")

    return errors


def validate_description(description: str, title: str, card: ContentCardTextInput) -> list[str]:
    errors = []
    description = normalize_spaces(description)

    if not description:
        errors.append("description is empty")

    if len(description) < 160:
        errors.append("description is too short")

    if len(description) > 750:
        errors.append("description is too long")

    sentence_count = count_sentences(description)
    if sentence_count < 2 or sentence_count > 5:
        errors.append(f"description sentence count must be 2–5, got {sentence_count}")

    lower_description = normalize_text(description)

    forbidden = [
        "http://",
        "https://",
        "- ",
        "* ",
        "1.",
        "2.",
        "markdown",
        "синтетический",
        "сгенерированный",
        "карточка",
        "как ai",
        "как модель",
        "лучший",
        "уникальный",
        "революционный",
        "эксклюзивный",
    ]

    for fragment in forbidden:
        if fragment in lower_description:
            errors.append(f"description contains forbidden fragment: {fragment}")

    if not has_overlap_with_card(description, card):
        errors.append("description has no overlap with topic/skill/tags/category")

    title_words = set(re.findall(r"[а-яa-z0-9]+", normalize_text(title)))
    desc_words = set(re.findall(r"[а-яa-z0-9]+", lower_description))

    if title_words:
        overlap_ratio = len(title_words.intersection(desc_words)) / len(title_words)
        if overlap_ratio < 0.15:
            errors.append("description is weakly connected to title")

    return errors


def validate_card_text(title: str, description: str, card: ContentCardTextInput) -> tuple[bool, list[str]]:
    errors = []
    errors.extend(validate_title(title, card))
    errors.extend(validate_description(description, title, card))
    return len(errors) == 0, errors


def fallback_card_text(card: ContentCardTextInput) -> GeneratedCardText:
    title_pattern = random.choice(FALLBACK_TITLE_PATTERNS)
    description_pattern = random.choice(FALLBACK_DESCRIPTION_PATTERNS)

    tag1 = card.tags[0] if card.tags else card.topic
    tag2 = card.tags[1] if len(card.tags) > 1 else card.primary_skill
    tag_line = ", ".join(card.tags[:5]) if card.tags else card.topic

    title = title_pattern.format(
        topic=card.topic,
        skill=card.primary_skill,
        category=card.category,
        audience=card.audience,
        content_type=card.content_type,
        content_type_cap=card.content_type.capitalize(),
    )

    description = description_pattern.format(
        topic=card.topic,
        skill=card.primary_skill,
        category=card.category,
        tag1=tag1,
        tag2=tag2,
        tag_line=tag_line,
    )

    is_valid, errors = validate_card_text(title, description, card)

    return GeneratedCardText(
        title=title,
        description=description,
        method="template_fallback",
        is_valid=is_valid,
        validation_errors=errors,
    )


def get_usage_tokens(response: Any) -> tuple[Optional[int], Optional[int]]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return None, None

    return (
        getattr(usage, "input_tokens", None),
        getattr(usage, "output_tokens", None),
    )


def generate_card_text_openai(
    card: ContentCardTextInput,
    model: str = DEFAULT_MODEL,
    max_retries: int = 2,
    sleep_seconds: float = 1.0,
) -> GeneratedCardText:
    client = OpenAI()

    last_errors = []

    for attempt in range(max_retries + 1):
        try:
            response = client.responses.create(
                model=model,
                instructions=build_system_prompt(),
                input=build_user_prompt(card),
                max_output_tokens=350,
                temperature=0.75,
                text={
                    "format": {
                        "type": "json_schema",
                        "name": "generated_card_text",
                        "schema": CARD_TEXT_SCHEMA,
                        "strict": True,
                    }
                },
            )

            payload = parse_response_json(response.output_text)

            title = payload["title"]
            description = payload["description"]

            is_valid, errors = validate_card_text(title, description, card)
            input_tokens, output_tokens = get_usage_tokens(response)

            if is_valid:
                return GeneratedCardText(
                    title=title,
                    description=description,
                    method="openai",
                    is_valid=True,
                    validation_errors=[],
                    model=model,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                )

            last_errors = errors

        except Exception as error:
            last_errors = [str(error)]

        if attempt < max_retries:
            time.sleep(sleep_seconds)

    fallback = fallback_card_text(card)
    fallback.validation_errors = last_errors or fallback.validation_errors
    return fallback


def card_cache_key(card: ContentCardTextInput, model: str) -> str:
    payload = {
        "model": model,
        "card": asdict(card),
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def load_cache(path: Path = CACHE_PATH) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}

    cache = {}

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            row = json.loads(line)
            cache[row["key"]] = row["result"]

    return cache


def append_cache(key: str, result: GeneratedCardText, path: Path = CACHE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    row = {
        "key": key,
        "result": asdict(result),
    }

    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(row, ensure_ascii=False) + "\n")


def generate_card_text_cached(
    card: ContentCardTextInput,
    model: str = DEFAULT_MODEL,
    use_cache: bool = True,
) -> GeneratedCardText:
    key = card_cache_key(card, model)

    if use_cache:
        cache = load_cache()
        if key in cache:
            return GeneratedCardText(**cache[key])

    result = generate_card_text_openai(card=card, model=model)

    if use_cache:
        append_cache(key=key, result=result)

    return result


def demo_cards() -> list[ContentCardTextInput]:
    return [
        ContentCardTextInput(
            category="анализ данных и BI",
            content_type="курс",
            format="текст",
            duration_category="1–3 часа",
            topic="дашборды",
            tags=["SQL", "метрики", "визуализация данных", "BI", "отчётность"],
            primary_skill="построение дашбордов",
            audience="аналитиков",
            difficulty="средний",
            source="интернет",
        ),
        ContentCardTextInput(
            category="информационная безопасность",
            content_type="гайд",
            format="текст",
            duration_category="15–60 минут",
            topic="фишинг",
            tags=["персональные данные", "социальная инженерия", "доступы", "киберриски"],
            primary_skill="распознавание фишинга",
            audience="специалистов офиса",
            difficulty="начальный",
            source="внутренний ресурс",
        ),
    ]


if __name__ == "__main__":
    for index, card in enumerate(demo_cards(), start=1):
        result = generate_card_text_cached(card)

        print("=" * 100)
        print(f"Пример {index}")
        print(f"Метод: {result.method}")
        print(f"Валидно: {result.is_valid}")
        print(f"Название: {result.title}")
        print(f"Описание: {result.description}")

        if result.validation_errors:
            print(f"Ошибки валидации: {result.validation_errors}")

        if result.input_tokens is not None:
            print(f"Input tokens: {result.input_tokens}")

        if result.output_tokens is not None:
            print(f"Output tokens: {result.output_tokens}")