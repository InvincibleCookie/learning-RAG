from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.feature_extraction.text import HashingVectorizer

from semantic_enum_matcher import SemanticEnumMatcher, merge_unique


load_dotenv()

PARSER_VERSION = "v6_rating_product_intent_2026_05_28"

DURATION_LABELS = {
    0: "до 15 минут",
    1: "15–60 минут",
    2: "1–3 часа",
    3: "3–8 часов",
    4: "от 8 часов",
}

TEXT_ONLY_CONTENT_TYPES = {"статья", "гайд", "книга"}
AUDIO_CONTENT_TYPES = {"подкаст"}

CONTENT_TYPE_CANDIDATES = [
    {
        "name": "статья",
        "description": "Пользователь явно просит статью, текстовую статью, лонгрид или материал для чтения.",
        "examples": "статья, статьи, статью, лонгрид, материал для чтения",
    },
    {
        "name": "гайд",
        "description": "Пользователь явно просит гайд, инструкцию, руководство, чек-лист или пошаговый материал.",
        "examples": "гайд, инструкция, руководство, чек-лист, пошаговый разбор",
    },
    {
        "name": "курс",
        "description": "Пользователь явно просит курс, интенсив или последовательную программу обучения.",
        "examples": "курс, курсы, интенсив, программа обучения",
    },
    {
        "name": "книга",
        "description": "Пользователь явно просит книгу, учебник или длинный материал для глубокого изучения.",
        "examples": "книга, книги, учебник",
    },
    {
        "name": "подкаст",
        "description": "Пользователь явно просит подкаст, аудио, выпуск для прослушивания или аудиоразбор.",
        "examples": "подкаст, аудио, послушать, выпуск, аудиоразбор",
    },
    {
        "name": "плейлист",
        "description": "Пользователь явно просит плейлист, подборку или серию материалов.",
        "examples": "плейлист, подборка, серия материалов",
    },
    {
        "name": "профессия",
        "description": "Пользователь явно просит профессию или длинную образовательную программу для освоения профессии.",
        "examples": "профессия, обучение новой профессии, длинная программа",
    },
    {
        "name": "__none__",
        "description": "Пользователь не указывает конкретный тип материала и говорит об обучающих материалах в целом.",
        "examples": "материалы, ресурсы, обучение, что-нибудь по теме",
    },
]

FORMAT_CANDIDATES = [
    {
        "name": "текст",
        "description": "Пользователь явно хочет читать текстовые материалы.",
        "examples": "текст, текстовый, почитать, для чтения, статья, гайд, книга",
    },
    {
        "name": "аудио",
        "description": "Пользователь явно хочет слушать аудио материалы.",
        "examples": "аудио, послушать, подкаст, аудиоформат",
    },
    {
        "name": "__none__",
        "description": "Пользователь не указывает предпочтительный формат материала.",
        "examples": "материалы, ресурсы, обучение без уточнения формата",
    },
]

SOURCE_CANDIDATES = [
    {
        "name": "интернет",
        "description": "Пользователь явно просит материалы из интернета, внешних или открытых источников.",
        "examples": "интернет, внешние источники, открытые источники, онлайн-ресурсы",
    },
    {
        "name": "внутренний ресурс",
        "description": "Пользователь явно просит внутренние, корпоративные или проверенные внутри компании материалы.",
        "examples": "внутренние ресурсы, корпоративная база, внутренний портал, база знаний",
    },
    {
        "name": "__none__",
        "description": "Пользователь не указывает источник материала.",
        "examples": "материалы без уточнения источника",
    },
]

CATEGORY_ALIASES = {
    "анализ данных и BI": ["аналитика данных", "анализ данных", "bi", "sql", "дашборд", "метрика"],
    "информационная безопасность": ["информационная безопасность", "кибербезопасность", "фишинг", "персональные данные"],
    "искусственный интеллект и нейросети": ["искусственный интеллект", "нейросеть", "llm", "rag", "машинное обучение"],
    "программирование": ["программирование", "разработка", "python", "api", "git", "база данных"],
    "менеджмент и управление": ["управление", "лидерство", "руководитель", "управление командой"],
    "маркетинг": ["маркетинг", "продвижение", "реклама", "бренд"],
    "дизайн и UX": ["дизайн", "ux", "ui", "интерфейс", "пользовательский опыт"],
    "финансы и инвестиции": ["финансы", "инвестиции", "p&l", "юнит-экономика", "бюджет"],
    "продуктовое управление": ["продуктовое управление", "управление продуктом", "продукт", "mvp", "product", "product management", "продуктовые гипотезы"],
    "управление продуктом": ["продуктовое управление", "управление продуктом", "продукт", "mvp", "product", "product management", "продуктовые гипотезы"],
    "продуктовый менеджмент": ["продуктовый менеджмент", "продукт", "mvp", "product", "product management", "продуктовые гипотезы"],
    "бизнес и предпринимательство": ["бизнес", "предпринимательство", "mvp", "бизнес-модель", "гипотеза", "продуктовые гипотезы"],
}

SKILL_ALIASES = {
    "работа с SQL": ["sql"],
    "построение дашбордов": ["дашборд"],
    "интерпретация метрик": ["метрика"],
    "распознавание фишинга": ["фишинг"],
    "защита персональных данных": ["персональные данные"],
    "проверка гипотез": ["гипотеза", "гипотезы", "продуктовые гипотезы"],
    "формирование бизнес-гипотез": ["бизнес-гипотеза", "бизнес гипотеза", "продуктовые гипотезы"],
    "анализ бизнес-модели": ["бизнес-модель", "бизнес модель"],
    "создание ценностного предложения": ["ценностное предложение", "value proposition"],
}


@dataclass
class ParsedQuery:
    raw_query: str
    rewritten_query: str
    categories: list[str]
    content_types: list[str]
    formats: list[str]
    sources: list[str]
    duration_max_rank: Optional[int]
    duration_max_label: Optional[str]
    rating_min: Optional[float]
    skills: list[str]
    debug_scores: dict[str, Any]


class LocalHashingEmbedder:
    """Offline fallback used only when GigaChat credentials are unavailable."""

    def __init__(self) -> None:
        self.vectorizer = HashingVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            n_features=4096,
            alternate_sign=False,
            norm="l2",
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.vectorizer.transform(texts).toarray().astype(float).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def get_env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "y"}


def get_query_parser_embedder() -> Any:
    provider = os.getenv("QP_EMBEDDING_PROVIDER", "gigachat").lower()
    credentials = os.getenv("GIGACHAT_CREDENTIALS")

    if provider == "local" or not credentials:
        return LocalHashingEmbedder()

    try:
        from langchain_gigachat.embeddings import GigaChatEmbeddings

        return GigaChatEmbeddings(
            credentials=credentials,
            scope=os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS"),
            model=os.getenv("GIGACHAT_EMBEDDING_MODEL", "EmbeddingsGigaR"),
            verify_ssl_certs=get_env_bool("GIGACHAT_VERIFY_SSL_CERTS", default=False),
        )
    except Exception:
        return LocalHashingEmbedder()


@lru_cache(maxsize=1)
def get_morph_analyzer() -> Any | None:
    try:
        import pymorphy3

        return pymorphy3.MorphAnalyzer()
    except Exception:
        return None


def normalize_text(text: str) -> str:
    text = str(text).lower().replace("ё", "е")
    text = re.sub(r"[^а-яa-z0-9+&\-\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list[str]:
    return re.findall(r"[а-яa-z0-9+&\-]+", normalize_text(text))


def lemmatize_tokens(text: str) -> set[str]:
    tokens = tokenize(text)
    morph = get_morph_analyzer()
    if morph is None:
        return set(tokens)

    lemmas = set(tokens)
    for token in tokens:
        if re.fullmatch(r"[а-я\-]+", token):
            try:
                lemmas.add(morph.parse(token)[0].normal_form.replace("ё", "е"))
            except Exception:
                lemmas.add(token)
        else:
            lemmas.add(token)
    return lemmas


def contains_phrase(text: str, phrases: list[str]) -> bool:
    normalized = normalize_text(text)
    return any(normalize_text(phrase) in normalized for phrase in phrases)


def contains_lemma(text: str, lemmas: set[str]) -> bool:
    return bool(lemmatize_tokens(text).intersection(lemmas))


def parse_json_maybe(value: Any) -> Any:
    if isinstance(value, list):
        return value
    if value is None:
        return []
    try:
        if pd.isna(value):
            return []
    except Exception:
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


def cosine_scores(query_vector: list[float], matrix: np.ndarray) -> np.ndarray:
    q = np.asarray(query_vector, dtype=np.float32)
    q_norm = np.linalg.norm(q) + 1e-9
    m_norms = np.linalg.norm(matrix, axis=1) + 1e-9
    return matrix @ q / (m_norms * q_norm)


class VectorDictionaryMatcher:
    def __init__(
        self,
        data_dir: str = "data",
        embedder: Any | None = None,
        category_threshold: float | None = None,
        skill_threshold: float | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.embedder = embedder or get_query_parser_embedder()
        self.category_threshold = category_threshold or float(os.getenv("QP_CATEGORY_MIN_SCORE", "0.62"))
        self.skill_threshold = skill_threshold or float(os.getenv("QP_SKILL_MIN_SCORE", "0.62"))

        self.categories = self._load_categories()
        self.skills = self._load_skills()

        self.category_names = [item["name"] for item in self.categories]
        self.category_texts = [item["text"] for item in self.categories]
        self.skill_names = [item["name"] for item in self.skills]
        self.skill_texts = [item["text"] for item in self.skills]

        self.category_vectors = np.asarray(self.embedder.embed_documents(self.category_texts), dtype=np.float32)
        self.skill_vectors = np.asarray(self.embedder.embed_documents(self.skill_texts), dtype=np.float32)

        self.content_type_matcher = SemanticEnumMatcher(self.embedder, CONTENT_TYPE_CANDIDATES)
        self.format_matcher = SemanticEnumMatcher(self.embedder, FORMAT_CANDIDATES)
        self.source_matcher = SemanticEnumMatcher(self.embedder, SOURCE_CANDIDATES)

    def _load_categories(self) -> list[dict[str, str]]:
        categories: list[str] = []

        csv_path = self.data_dir / "synthetic_content.csv"
        if csv_path.exists():
            df = pd.read_csv(csv_path, usecols=lambda col: col == "category")
            categories = sorted(str(item) for item in df["category"].dropna().unique())

        json_path = self.data_dir / "dictionaries" / "categories.json"
        if not categories and json_path.exists():
            raw = json.loads(json_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                for item in raw:
                    if isinstance(item, str):
                        categories.append(item)
                    elif isinstance(item, dict):
                        categories.append(str(item.get("name") or item.get("category") or ""))

        categories = [item for item in categories if item]
        return [{"name": name, "text": f"Категория обучения: {name}. Направление образовательного контента."} for name in categories]

    def _load_skills(self) -> list[dict[str, str]]:
        path = self.data_dir / "skills_reference.csv"
        if not path.exists():
            return []

        df = pd.read_csv(path)
        name_col = "skill_name" if "skill_name" in df.columns else "name"
        category_col = "category" if "category" in df.columns else None
        desc_col = "skill_description" if "skill_description" in df.columns else None

        skills = []
        for _, row in df.iterrows():
            name = str(row.get(name_col, "")).strip()
            if not name:
                continue
            category = str(row.get(category_col, "")).strip() if category_col else ""
            desc = str(row.get(desc_col, "")).strip() if desc_col else ""
            text = f"Навык: {name}. Категория: {category}. Описание навыка: {desc}".strip()
            skills.append({"name": name, "category": category, "text": text})
        return skills

    def match_categories(self, query: str, top_k_debug: int = 8) -> tuple[list[str], list[dict[str, Any]]]:
        if not self.category_names:
            return [], []
        scores = cosine_scores(self.embedder.embed_query(query), self.category_vectors)
        order = np.argsort(scores)[::-1]
        debug = [
            {"name": self.category_names[int(idx)], "score": round(float(scores[int(idx)]), 4)}
            for idx in order[:top_k_debug]
        ]
        return [item["name"] for item in debug if item["score"] >= self.category_threshold], debug

    def match_skills(self, query: str, top_k_debug: int = 10) -> tuple[list[str], list[dict[str, Any]]]:
        if not self.skill_names:
            return [], []
        scores = cosine_scores(self.embedder.embed_query(query), self.skill_vectors)
        order = np.argsort(scores)[::-1]
        debug = [
            {"name": self.skill_names[int(idx)], "score": round(float(scores[int(idx)]), 4)}
            for idx in order[:top_k_debug]
        ]
        return [item["name"] for item in debug if item["score"] >= self.skill_threshold], debug


def select_by_margin(
    debug: list[dict[str, Any]],
    min_score: float,
    max_delta_from_best: float,
    max_items: int,
) -> list[str]:
    if not debug:
        return []
    best_score = float(debug[0]["score"])
    selected = []
    for item in debug:
        score = float(item["score"])
        if score >= min_score and best_score - score <= max_delta_from_best:
            selected.append(str(item["name"]))
    return selected[:max_items]


def exact_match_aliases(text: str, aliases: dict[str, list[str]], allowed_names: set[str] | None = None) -> list[str]:
    found = []
    normalized = normalize_text(text)
    for canonical, variants in aliases.items():
        if allowed_names is not None and canonical not in allowed_names:
            continue
        for variant in variants:
            if normalize_text(variant) in normalized:
                found.append(canonical)
                break
    return merge_unique(found)



def has_product_intent(text: str) -> bool:
    normalized = normalize_text(text)
    lemmas = lemmatize_tokens(text)

    if "mvp" in lemmas or "mvp" in normalized:
        return True

    if any(token.startswith("продукт") for token in lemmas):
        return True

    return contains_phrase(
        normalized,
        [
            "product management",
            "product manager",
            "продуктовые гипотезы",
            "продуктовым гипотезам",
            "продуктовая гипотеза",
            "управление продуктом",
            "продуктовое управление",
        ],
    )


def infer_product_categories(available_names: set[str]) -> list[str]:
    """
    Не подставляем близкие, но неверные категории вроде UX/e-commerce,
    если в справочнике нет продуктовой категории.
    В таком случае лучше оставить category пустой и дать semantic search найти кандидатов.
    """

    priority = [
        "продуктовое управление",
        "управление продуктом",
        "продуктовый менеджмент",
        "product management",
        "бизнес и предпринимательство",
        "бизнес и стратегия",
    ]

    for category in priority:
        if category in available_names:
            return [category]

    return []


def infer_product_skills(available_skill_names: list[str]) -> list[str]:
    priority_patterns = [
        r"mvp",
        r"продукт.*гипотез",
        r"провер.*гипотез",
        r"формирован.*гипотез",
        r"бизнес.*гипотез",
        r"ценностн.*предлож",
        r"бизнес.*модел",
        r"custdev",
        r"пользовательск.*интерв",
    ]

    selected: list[str] = []

    for pattern in priority_patterns:
        for skill in available_skill_names:
            if re.search(pattern, normalize_text(skill)):
                selected.append(skill)

    return merge_unique(selected)


def extract_content_types_explicit(text: str) -> list[str]:
    lemmas = lemmatize_tokens(text)
    normalized = normalize_text(text)
    found: list[str] = []

    if "статья" in lemmas or "лонгрид" in lemmas:
        found.append("статья")
    if {"гайд", "инструкция", "руководство", "чек-лист", "чеклист"}.intersection(lemmas):
        found.append("гайд")
    if "курс" in lemmas or "интенсив" in lemmas or "программа обучения" in normalized:
        found.append("курс")
    if "книга" in lemmas or "учебник" in lemmas:
        found.append("книга")
    if "подкаст" in lemmas or "аудиоразбор" in lemmas:
        found.append("подкаст")
    if "плейлист" in lemmas or "подборка" in lemmas:
        found.append("плейлист")
    if "профессия" in lemmas:
        found.append("профессия")

    return merge_unique(found)


def extract_formats_explicit(text: str, content_types: list[str]) -> list[str]:
    lemmas = lemmatize_tokens(text)
    normalized = normalize_text(text)
    formats: list[str] = []

    text_signals = {"текст", "текстовый", "читать", "почитать", "чтение"}
    audio_signals = {"аудио", "аудиоформат", "слушать", "послушать", "подкаст"}

    if lemmas.intersection(text_signals) or contains_phrase(normalized, ["для чтения"]):
        formats.append("текст")
    if lemmas.intersection(audio_signals):
        formats.append("аудио")

    if not formats:
        if content_types and set(content_types).issubset(TEXT_ONLY_CONTENT_TYPES):
            formats.append("текст")
        elif content_types and set(content_types).issubset(AUDIO_CONTENT_TYPES):
            formats.append("аудио")

    return merge_unique(formats)


def extract_sources_explicit(text: str) -> list[str]:
    lemmas = lemmatize_tokens(text)
    normalized = normalize_text(text)
    sources: list[str] = []

    if (
        "интернет" in lemmas
        or "онлайн" in lemmas
        or "внешний" in lemmas
        or contains_phrase(normalized, ["открытые источники", "внешние источники", "интернет-источник", "интернет источник"])
    ):
        sources.append("интернет")

    if (
        "внутренний" in lemmas
        or "корпоративный" in lemmas
        or contains_phrase(normalized, ["внутренний ресурс", "внутренние ресурсы", "корпоративная база", "база знаний", "внутренний портал"])
    ):
        sources.append("внутренний ресурс")

    return merge_unique(sources)


def extract_rating_min(text: str) -> Optional[float]:
    normalized = normalize_text(text).replace(",", ".")

    patterns = [
        r"рейтинг(?:ом|а|у|е)?\s*(?:не\s*ниже|не\s*меньше|от|>=|≥|больше|выше)\s*(\d+(?:\.\d+)?)",
        r"(?:не\s*ниже|не\s*меньше|от|>=|≥|больше|выше)\s*(\d+(?:\.\d+)?)\s*(?:по\s*)?(?:рейтингу|рейтинг|звезд|звезды|звездочек)",
        r"оценк[а-я]*\s*(?:не\s*ниже|не\s*меньше|от|>=|≥|больше|выше)\s*(\d+(?:\.\d+)?)",
        r"(?:с\s*)?рейтинг(?:ом|а|у|е)?\s*(\d+(?:\.\d+)?)\s*\+",
        r"(\d+(?:\.\d+)?)\s*\+\s*(?:по\s*)?(?:рейтингу|рейтинг|звезд|звезды|звездочек)?",
    ]

    for pattern in patterns:
        match = re.search(pattern, normalized)
        if match:
            value = float(match.group(1))
            if 1 <= value <= 5:
                return value

    return None


def extract_duration(text: str) -> tuple[Optional[int], Optional[str]]:
    normalized = normalize_text(text)

    if contains_phrase(normalized, ["до 15 минут", "до пятнадцати минут", "на 10 минут", "на 15 минут", "очень корот"]):
        return 0, DURATION_LABELS[0]

    if contains_phrase(normalized, ["до часа", "не больше часа", "не дольше часа", "не более часа", "до 60 минут", "короткий", "короткие", "короткую"]):
        return 1, DURATION_LABELS[1]

    if contains_phrase(
        normalized,
        [
            "до пары часов",
            "не дольше пары часов",
            "не больше пары часов",
            "не более пары часов",
            "пару часов",
            "до двух часов",
            "до 2 часов",
            "не дольше 2 часов",
            "не больше 2 часов",
            "до трех часов",
            "до трёх часов",
            "до 3 часов",
            "не дольше трех часов",
            "не дольше трёх часов",
            "не дольше 3 часов",
            "не очень длин",
        ],
    ):
        return 2, DURATION_LABELS[2]

    if contains_phrase(normalized, ["до дня", "полдня", "3-8 часов", "3–8 часов", "на несколько часов"]):
        return 3, DURATION_LABELS[3]

    if contains_phrase(normalized, ["от 8 часов", "больше 8 часов", "более 8 часов", "полный курс", "полная программа", "длинная программа"]):
        return 4, DURATION_LABELS[4]

    return None, None


def semantic_fallback_content_types(text: str, matcher: VectorDictionaryMatcher) -> tuple[list[str], dict[str, Any]]:
    result = matcher.content_type_matcher.match_many(
        text,
        min_score=float(os.getenv("QP_CONTENT_TYPE_MIN_SCORE", "0.70")),
        margin_over_none=float(os.getenv("QP_CONTENT_TYPE_MARGIN_OVER_NONE", "0.10")),
        close_to_best_delta=float(os.getenv("QP_CONTENT_TYPE_CLOSE_TO_BEST_DELTA", "0.04")),
        max_values=3,
    )
    return result.values, {
        "values": result.values,
        "debug": result.debug,
        "none_score": result.none_score,
        "best_score": result.score,
        "margin_over_none": result.margin_over_none,
        "mode": "semantic_fallback",
    }


def semantic_fallback_one(text: str, enum_matcher: SemanticEnumMatcher, min_score: float, margin: float) -> tuple[list[str], dict[str, Any]]:
    result = enum_matcher.match_one(text, min_score=min_score, margin_over_none=margin)
    values = [] if result.value is None else [result.value]
    return values, {
        "values": values,
        "debug": result.debug,
        "none_score": result.none_score,
        "best_score": result.score,
        "margin_over_none": result.margin_over_none,
        "mode": "semantic_fallback",
    }


def build_rewritten_query(parsed: ParsedQuery) -> str:
    parts = []
    parts.extend(parsed.categories)
    parts.extend(parsed.skills)
    if not parts:
        parts.append(parsed.raw_query)
    return " ".join(merge_unique(parts))


def parse_user_query_vectorized(query: str, matcher: VectorDictionaryMatcher | None = None) -> ParsedQuery:
    matcher = matcher or VectorDictionaryMatcher()
    text = normalize_text(query)

    _, category_debug = matcher.match_categories(query)
    _, skill_debug = matcher.match_skills(query)

    product_intent = has_product_intent(text)

    exact_categories = exact_match_aliases(text, CATEGORY_ALIASES, allowed_names=set(matcher.category_names))
    product_categories = infer_product_categories(set(matcher.category_names)) if product_intent else []

    if product_categories:
        categories = product_categories
    elif product_intent:
        # Если продуктовой категории нет в справочнике, не ставим ошибочный жесткий фильтр
        # по UX/e-commerce. Семантический поиск и навыки найдут кандидатов шире.
        categories = []
    elif exact_categories:
        categories = exact_categories
    else:
        categories = select_by_margin(
            category_debug,
            min_score=matcher.category_threshold,
            max_delta_from_best=float(os.getenv("QP_CATEGORY_MAX_DELTA_FROM_BEST", "0.08")),
            max_items=int(os.getenv("QP_MAX_CATEGORIES", "2")),
        )

    exact_skills = exact_match_aliases(text, SKILL_ALIASES, allowed_names=set(matcher.skill_names))
    product_skills = infer_product_skills(matcher.skill_names) if product_intent else []

    vector_skills = select_by_margin(
        skill_debug,
        min_score=matcher.skill_threshold,
        max_delta_from_best=float(os.getenv("QP_SKILL_MAX_DELTA_FROM_BEST", "0.07")),
        max_items=int(os.getenv("QP_MAX_SKILLS", "5")),
    )

    if product_intent:
        skills = merge_unique(product_skills + exact_skills + vector_skills)[: int(os.getenv("QP_MAX_SKILLS", "5"))]
    elif exact_skills:
        skills = merge_unique(exact_skills + vector_skills)[: int(os.getenv("QP_MAX_SKILLS", "5"))]
    else:
        skills = vector_skills

    content_types = extract_content_types_explicit(text)
    if content_types:
        content_type_debug = {"values": content_types, "mode": "explicit_lemmatized"}
    else:
        content_types, content_type_debug = semantic_fallback_content_types(text, matcher)

    formats = extract_formats_explicit(text, content_types)
    if formats:
        format_debug = {"values": formats, "mode": "explicit_or_inferred_from_content_type"}
    else:
        formats, format_debug = semantic_fallback_one(
            text,
            matcher.format_matcher,
            min_score=float(os.getenv("QP_FORMAT_MIN_SCORE", "0.76")),
            margin=float(os.getenv("QP_FORMAT_MARGIN_OVER_NONE", "0.13")),
        )

    sources = extract_sources_explicit(text)
    if sources:
        source_debug = {"values": sources, "mode": "explicit_lemmatized"}
    else:
        sources, source_debug = semantic_fallback_one(
            text,
            matcher.source_matcher,
            min_score=float(os.getenv("QP_SOURCE_MIN_SCORE", "0.80")),
            margin=float(os.getenv("QP_SOURCE_MARGIN_OVER_NONE", "0.16")),
        )

    duration_max_rank, duration_max_label = extract_duration(text)
    rating_min = extract_rating_min(text)

    parsed = ParsedQuery(
        raw_query=query,
        rewritten_query="",
        categories=categories,
        content_types=content_types,
        formats=formats,
        sources=sources,
        duration_max_rank=duration_max_rank,
        duration_max_label=duration_max_label,
        rating_min=rating_min,
        skills=skills,
        debug_scores={
            "parser_version": PARSER_VERSION,
            "product_intent": product_intent,
            "categories": category_debug,
            "skills": skill_debug,
            "content_types": content_type_debug,
            "formats": format_debug,
            "sources": source_debug,
            "thresholds": {
                "category_threshold": matcher.category_threshold,
                "skill_threshold": matcher.skill_threshold,
                "content_type_min_score": float(os.getenv("QP_CONTENT_TYPE_MIN_SCORE", "0.70")),
                "content_type_margin_over_none": float(os.getenv("QP_CONTENT_TYPE_MARGIN_OVER_NONE", "0.10")),
                "format_min_score": float(os.getenv("QP_FORMAT_MIN_SCORE", "0.76")),
                "source_min_score": float(os.getenv("QP_SOURCE_MIN_SCORE", "0.80")),
            },
        },
    )
    parsed.rewritten_query = build_rewritten_query(parsed)
    return parsed


def parsed_query_to_dict(parsed: ParsedQuery) -> dict[str, Any]:
    return asdict(parsed)


def build_chroma_where(parsed: ParsedQuery) -> Optional[dict[str, Any]]:
    conditions: list[dict[str, Any]] = []

    if parsed.rating_min is not None:
        conditions.append({"rating": {"$gte": parsed.rating_min}})
    if parsed.formats:
        conditions.append({"format": {"$in": parsed.formats}})
    if parsed.content_types:
        conditions.append({"content_type": {"$in": parsed.content_types}})
    if parsed.sources:
        conditions.append({"source": {"$in": parsed.sources}})
    if parsed.duration_max_rank is not None:
        conditions.append({"duration_rank": {"$lte": parsed.duration_max_rank}})
    if parsed.categories:
        conditions.append({"category": {"$in": parsed.categories}})

    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", required=True)
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()

    matcher = VectorDictionaryMatcher(data_dir=args.data_dir)
    parsed = parse_user_query_vectorized(args.query, matcher=matcher)
    print(json.dumps(parsed_query_to_dict(parsed), ensure_ascii=False, indent=2))
    print("\nChroma filter:")
    print(json.dumps(build_chroma_where(parsed), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
