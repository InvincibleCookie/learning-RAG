from __future__ import annotations

import json

import streamlit as st

from answer_generator_gigachat import generate_answer
from retriever_langchain import LearningContentLangChainRetriever


@st.cache_resource(show_spinner=False)
def get_retriever(persist_dir: str, collection_name: str) -> LearningContentLangChainRetriever:
    return LearningContentLangChainRetriever(
        persist_dir=persist_dir,
        collection_name=collection_name,
    )


def render_result_card(item: dict) -> None:
    with st.container(border=True):
        st.subheader(f"{item['rank']}. {item['title']}")
        st.write(item.get("description", ""))
        st.markdown(
            " | ".join(
                [
                    f"**ID:** {item.get('content_id')}",
                    f"**Категория:** {item.get('category')}",
                    f"**Тип:** {item.get('content_type')}",
                    f"**Формат:** {item.get('format')}",
                    f"**Источник:** {item.get('source')}",
                    f"**Длительность:** {item.get('duration')}",
                    f"**Рейтинг:** {item.get('rating')}",
                ]
            )
        )
        st.caption(f"Навыки: {item.get('skills')}")
        st.caption(f"Теги: {item.get('tags')}")
        st.info(item.get("explanation", ""))
        st.json(
            {
                "distance": item.get("distance"),
                "final_score": item.get("final_score"),
                "semantic_score": item.get("semantic_score"),
                "metadata_score": item.get("metadata_score"),
                "skill_score": item.get("skill_score"),
                "rating_score": item.get("rating_score"),
            },
            expanded=False,
        )


def main() -> None:
    st.set_page_config(page_title="Learning RAG", page_icon="📚", layout="wide")
    st.title("📚 Learning RAG")
    st.caption("Поиск и GigaChat-ответ по синтетическому каталогу обучающих материалов")

    with st.sidebar:
        st.header("Настройки")
        top_k = st.slider("Top-K", min_value=1, max_value=20, value=5)
        initial_k = st.slider("Initial K", min_value=top_k, max_value=100, value=max(40, top_k))
        persist_dir = st.text_input("Chroma persist dir", value="chroma_langchain_db")
        collection_name = st.text_input("Collection name", value="learning_content")
        use_llm = st.toggle("Вызывать GigaChat для ответа", value=True)
        show_debug = st.toggle("Показывать debug", value=True)

    query = st.text_area(
        "Запрос",
        value="Посоветуй текстовые материалы по дашбордам, метрикам и SQL с рейтингом не ниже 4",
        height=100,
    )
    run = st.button("Найти материалы", type="primary")

    if not run:
        st.stop()

    if not query.strip():
        st.warning("Введите запрос.")
        st.stop()

    with st.spinner("Ищу материалы и формирую ответ..."):
        retriever = get_retriever(persist_dir=persist_dir, collection_name=collection_name)
        payload = retriever.search(query=query, top_k=top_k, initial_k=initial_k)
        answer_payload = generate_answer(
            query=query,
            retrieval_payload=payload,
            max_cards=top_k,
            use_llm=use_llm,
        )

    st.header("Ответ GigaChat" if use_llm else "Детерминированный ответ")
    if answer_payload["status"] == "no_data":
        st.error("Подходящие материалы не найдены.")
    else:
        st.success("Подходящие материалы найдены.")
    st.write(answer_payload["answer"])

    if answer_payload["status"] == "no_data":
        st.header("Карточки результатов")
        st.info(
            "Найденные Chroma кандидаты были отсечены no-data проверкой, "
            "поэтому они не показываются как рекомендации."
        )
    else:
        st.header("Карточки результатов")
        for item in payload["results"]:
            render_result_card(item)

    if show_debug:
        st.header("Debug")
        tabs = ["Parsed query", "Chroma filter", "Answer diagnostics"]
        if answer_payload["status"] == "no_data":
            tabs.append("Rejected candidates")
        tab_objects = st.tabs(tabs)

        with tab_objects[0]:
            st.json(payload["parsed_query"])
        with tab_objects[1]:
            st.code(json.dumps(payload["where"], ensure_ascii=False, indent=2), language="json")
        with tab_objects[2]:
            st.json(answer_payload)
        if answer_payload["status"] == "no_data":
            with tab_objects[3]:
                st.warning("Эти кандидаты показаны только для отладки и не являются рекомендациями.")
                for item in payload["results"]:
                    render_result_card(item)


if __name__ == "__main__":
    main()
