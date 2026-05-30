# Learning RAG: каталог обучающих материалов

Проект показывает работу рекомендательной системы для каталога обучающих материалов. Пользователь пишет запрос обычным языком, а система находит подходящие карточки, учитывает фильтры и формирует ответ через GigaChat.

Система умеет:

- хранить карточки материалов в CSV и JSON;
- строить векторное хранилище Chroma через LangChain и векторные представления GigaChat;
- выделять из запроса ограничения по формату, длительности, рейтингу, источнику, категории и навыкам;
- искать подходящие материалы и пересортировывать найденные карточки по смысловой близости, метаданным, навыкам и рейтингу;
- отвечать через GigaChat только по найденным карточкам;
- честно сообщать, что подходящих материалов нет, если запрос относится к теме вне каталога.

## 1. Что нужно заранее

1. Python 3.10+.
2. Доступ к GigaChat API для построения векторных представлений и финального ответа.
3. Необязательно: ключ OpenAI API, только если отдельно используется утилита `src/card_text_generator_openai.py` для генерации текстов карточек.

В репозитории уже есть готовые данные:

```text
data/synthetic_content.csv
data/synthetic_content.json
```

Для обычного запуска поиска пересоздавать набор данных не нужно.

## 2. Установка зависимостей

### macOS/Linux

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Если PowerShell запрещает запуск скрипта активации, один раз разрешите локальные скрипты для текущего пользователя:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

## 3. Настройка `.env`

Скопируйте пример настроек:

### macOS/Linux

```bash
cp .env.example .env
```

### Windows PowerShell

```powershell
Copy-Item .env.example .env
```

Затем откройте `.env` и заполните значения.

Минимальный набор переменных для поиска, построения Chroma и ответа GigaChat:

```env
GIGACHAT_CREDENTIALS=your_gigachat_credentials
GIGACHAT_SCOPE=GIGACHAT_API_PERS
GIGACHAT_VERIFY_SSL_CERTS=false
GIGACHAT_EMBEDDING_MODEL=EmbeddingsGigaR
GIGACHAT_CHAT_MODEL=GigaChat
NO_DATA_FINAL_SCORE_THRESHOLD=0.45
NO_DATA_SEMANTIC_SCORE_THRESHOLD=0.40
NO_DATA_MIN_QUERY_TERM_COVERAGE=0.25
NO_DATA_MIN_MATCHED_QUERY_TERMS=2
NO_DATA_MIN_TERMS_FOR_LEXICAL_GATE=3
NO_DATA_LEXICAL_TOP_N=3
```

| Переменная | Для чего нужна |
|---|---|
| `GIGACHAT_CREDENTIALS` | Данные доступа к GigaChat API. Без них не заработают построение векторных представлений, поиск и ответ GigaChat. |
| `GIGACHAT_SCOPE` | Область доступа GigaChat API. Для персонального доступа обычно используется `GIGACHAT_API_PERS`. |
| `GIGACHAT_VERIFY_SSL_CERTS` | Проверка SSL-сертификатов. Для локального запуска можно оставить `false`. |
| `GIGACHAT_EMBEDDING_MODEL` | Модель для векторных представлений. В проекте ожидается `EmbeddingsGigaR`. |
| `GIGACHAT_CHAT_MODEL` | Модель GigaChat для финального ответа. Базовое значение: `GigaChat`. |
| `NO_DATA_FINAL_SCORE_THRESHOLD` | Минимальный итоговый балл лучшего результата, ниже которого система отвечает `no_data`. |
| `NO_DATA_SEMANTIC_SCORE_THRESHOLD` | Минимальный смысловой балл лучшего результата, ниже которого система отвечает `no_data`. |
| `NO_DATA_MIN_QUERY_TERM_COVERAGE` | Минимальная доля значимых терминов запроса, которые должны встретиться в верхних найденных карточках. |
| `NO_DATA_MIN_MATCHED_QUERY_TERMS` | Минимальное число значимых терминов запроса, подтверждённых найденными карточками. |
| `NO_DATA_MIN_TERMS_FOR_LEXICAL_GATE` | Проверка по словам включается только для запросов с достаточным числом значимых терминов. |
| `NO_DATA_LEXICAL_TOP_N` | Сколько верхних карточек использовать для проверки покрытия терминов запроса. |

OpenAI-поля не нужны для обычного запуска. Они используются только для отдельной утилиты генерации текстов карточек:

```env
OPENAI_API_KEY=your_openai_api_key
OPENAI_TEXT_GENERATION_MODEL=gpt-5.4-mini
```

Важно: `.env` содержит секреты и не должен попадать в Git.

## 4. Быстрый запуск готового каталога

### Шаг 1. Собрать векторное хранилище Chroma

```bash
python src/build_vectorstore_langchain.py \
  --data-path data/synthetic_content.csv \
  --persist-dir chroma_langchain_db \
  --collection-name learning_content \
  --batch-size 32 \
  --recreate
```

Windows PowerShell:

```powershell
python src/build_vectorstore_langchain.py `
  --data-path data/synthetic_content.csv `
  --persist-dir chroma_langchain_db `
  --collection-name learning_content `
  --batch-size 32 `
  --recreate
```

После успешного запуска появится или обновится папка:

```text
chroma_langchain_db/
```

### Шаг 2. Проверить поиск без ответа GigaChat

```bash
python src/search_langchain_retriever_demo.py \
  --query "Посоветуй текстовые материалы по дашбордам, метрикам и SQL с рейтингом не ниже 4" \
  --top-k 5 \
  --initial-k 50
```

Windows PowerShell:

```powershell
python src/search_langchain_retriever_demo.py `
  --query "Посоветуй текстовые материалы по дашбордам, метрикам и SQL с рейтингом не ниже 4" `
  --top-k 5 `
  --initial-k 50
```

Команда покажет:

- разобранный запрос;
- фильтр Chroma;
- найденные карточки;
- составляющие итогового балла;
- объяснение, почему материал подходит.

### Шаг 3. Запустить поиск с ответом GigaChat

```bash
python src/search_with_gigachat_answer_demo.py \
  --query "Посоветуй материалы по системному мышлению до двух часов" \
  --top-k 5 \
  --initial-k 50
```

Windows PowerShell:

```powershell
python src/search_with_gigachat_answer_demo.py `
  --query "Посоветуй материалы по системному мышлению до двух часов" `
  --top-k 5 `
  --initial-k 50
```

Для проверки без вызова чат-модели GigaChat используйте локальный режим ответа:

```bash
python src/search_with_gigachat_answer_demo.py \
  --query "Посоветуй материалы по системному мышлению до двух часов" \
  --top-k 5 \
  --initial-k 50 \
  --no-llm
```

Если система вернула статус `no_data`, найденные Chroma-кандидаты не печатаются как рекомендации. Чтобы посмотреть отсечённые карточки, добавьте флаг `--show-rejected-candidates`:

```bash
python src/search_with_gigachat_answer_demo.py \
  --query "Найди материалы по квантовой химии: молекулярные орбитали и спектроскопия" \
  --top-k 5 \
  --initial-k 50 \
  --no-llm \
  --show-rejected-candidates
```

## 5. Запуск Streamlit-интерфейса

```bash
streamlit run src/app_streamlit.py
```

В интерфейсе можно:

- ввести запрос;
- настроить количество результатов и размер первичного набора поиска;
- включить или выключить ответ GigaChat;
- увидеть итоговый ответ;
- посмотреть карточки найденных материалов;
- при статусе `no_data` увидеть сообщение об отсутствии подходящих материалов вместо случайных рекомендаций;
- открыть отладочные сведения: разобранный запрос, фильтр Chroma, диагностику и отсечённые карточки.

Если подходящих карточек нет, интерфейс покажет сообщение:

```text
Подходящие материалы не найдены.
```

## 6. Проверка запросов без подходящих материалов

В проекте есть набор запросов по темам вне каталога:

```text
data/eval_no_data_queries.json
```

Он нужен, чтобы проверить, что система не предлагает случайные материалы.

Запуск оценки на обычных запросах и запросах без подходящих материалов:

```bash
python src/metrics_langchain.py \
  --eval-path data/eval_queries.json \
  --no-data-eval-path data/eval_no_data_queries.json \
  --data-path data/synthetic_content.csv \
  --top-k 10 \
  --initial-k 50 \
  --output-path data/eval_results_langchain.json
```

Windows PowerShell:

```powershell
python src/metrics_langchain.py `
  --eval-path data/eval_queries.json `
  --no-data-eval-path data/eval_no_data_queries.json `
  --data-path data/synthetic_content.csv `
  --top-k 10 `
  --initial-k 50 `
  --output-path data/eval_results_langchain.json
```

В результате появятся показатели:

- `negative_no_data_accuracy` / `no_data_accuracy` — доля запросов вне каталога, где система правильно вернула `no_data`;
- `negative_false_positive_rate` / `false_positive_rate` — доля запросов вне каталога, где система ошибочно предложила материалы;
- `positive_false_no_data_rate` — доля обычных запросов, которые система ошибочно отсеяла как `no_data`;
- `query_term_coverage`, `matched_query_terms`, `no_data_reason` в `per_query` — подробности проверки значимых терминов;
- `mean_no_data_latency_ms` — среднее время обработки запросов без подходящих материалов.

Если запросы без подходящих материалов лежат в общем файле оценки, пометьте их так:

```json
{
  "query_id": "q_negative_001",
  "query_type": "negative",
  "query": "Найди материалы по квантовой химии..."
}
```

Для таких запросов поле `expected` не нужно. Скрипт `src/metrics_langchain.py` посчитает их отдельно.

## 7. Создание оценочных запросов

Если нужно пересобрать `data/eval_queries.json`, используйте генератор оценочных запросов:

```bash
python src/create_grounded_eval_queries.py \
  --data-path data/synthetic_content.csv \
  --output-path data/eval_queries.json \
  --target-queries 20 \
  --min-relevant 5
```

Windows PowerShell:

```powershell
python src/create_grounded_eval_queries.py `
  --data-path data/synthetic_content.csv `
  --output-path data/eval_queries.json `
  --target-queries 20 `
  --min-relevant 5
```

После изменения `data/eval_queries.json` можно заново запускать `src/metrics_langchain.py`.

## 8. Пересоздание набора данных

Обычно это не требуется, потому что готовый набор данных уже лежит в `data/`.

Генератор `src/generate_dataset.py` создаёт структурированные карточки и назначает навыки через векторные представления. По умолчанию он использует GigaChat, поэтому для него нужны заполненные GigaChat-поля в `.env`.

Запуск с GigaChat:

```bash
python src/generate_dataset.py \
  --n 1500 \
  --seed 42 \
  --output-dir data \
  --embedding-provider gigachat
```

Для быстрой локальной проверки без внешнего API можно использовать локальное хеширование:

```bash
python src/generate_dataset.py \
  --n 1500 \
  --seed 42 \
  --output-dir data \
  --embedding-provider local
```

После пересоздания набора данных обязательно пересоберите Chroma:

```bash
python src/build_vectorstore_langchain.py \
  --data-path data/synthetic_content.csv \
  --persist-dir chroma_langchain_db \
  --collection-name learning_content \
  --batch-size 32 \
  --recreate
```

## 9. Типовой порядок запуска с нуля

1. Создать и активировать виртуальное окружение.
2. Установить зависимости: `python -m pip install -r requirements.txt`.
3. Скопировать `.env.example` в `.env`.
4. Заполнить `GIGACHAT_CREDENTIALS` и остальные GigaChat-поля в `.env`.
5. Собрать Chroma через `src/build_vectorstore_langchain.py`.
6. Проверить поиск через `src/search_langchain_retriever_demo.py`.
7. Проверить ответ GigaChat через `src/search_with_gigachat_answer_demo.py`.
8. Запустить интерфейс: `streamlit run src/app_streamlit.py`.
9. При необходимости посчитать метрики через `src/metrics_langchain.py`.

## 10. Проверка GigaChat-ответов по ожидаемым карточкам

Для проверки не только поиска, но и итогового ответа GigaChat используется файл:

```text
data/gigachat_answer_eval.json
```

В нём для каждого запроса указано, какие карточки должны попасть в рекомендации:

- `expected_status`: `ok` или `no_data`;
- `expected_content_ids`: допустимые `content_id` для ответа;
- `expected_cards`: карточки с названием, типом, длительностью, рейтингом и навыками;
- `query_type`: `positive` или `negative`.

Метрики ответа считаются отдельной командой:

```bash
python src/metrics_gigachat_answer.py \
  --eval-path data/gigachat_answer_eval.json \
  --output-path data/gigachat_answer_eval_results.json \
  --top-k 5 \
  --initial-k 50 \
  --max-answer-cards 5
```

Windows PowerShell:

```powershell
python src/metrics_gigachat_answer.py `
  --eval-path data/gigachat_answer_eval.json `
  --output-path data/gigachat_answer_eval_results.json `
  --top-k 5 `
  --initial-k 50 `
  --max-answer-cards 5
```

Для локальной проверки без вызова чат-модели можно добавить `--no-llm`. В этом режиме проверяется локальная сборка ответа, но поиск всё равно требует GigaChat для векторных представлений и заранее собранную Chroma.

Основные показатели:

- `status_accuracy` — правильно ли ответчик вернул `ok` или `no_data`;
- `positive_mean_precision` — доля выведенных карточек, которые входят в ожидаемый набор;
- `positive_mean_recall` — какая доля ожидаемых карточек была выведена;
- `positive_hit_rate` — есть ли хотя бы одна ожидаемая карточка в ответе;
- `positive_retrieval_expected_hit_rate` и `positive_retrieval_expected_recall` — были ли ожидаемые карточки доступны среди найденных кандидатов;
- `positive_prompt_expected_hit_rate` и `positive_prompt_expected_recall` — были ли ожидаемые карточки переданы GigaChat;
- `negative_no_data_accuracy` — корректность отказа для запросов вне каталога;
- `answer_groundedness` — использует ли ответ только найденные карточки.

## 11. Как устроена система

### 11.1. Общая схема

```text
CSV-каталог
→ построение Chroma
→ запрос пользователя
→ разбор запроса
→ фильтр Chroma
→ смысловой поиск
→ reranking результатов
→ проверка наличия подходящих материалов
→ ответ GigaChat или сообщение об отсутствии материалов
```

Основные файлы:

| Файл | Роль |
|---|---|
| `src/build_vectorstore_langchain.py` | Собирает Chroma из `data/synthetic_content.csv`. |
| `src/query_parser_vectorized.py` | Разбирает запрос и извлекает ограничения. |
| `src/semantic_enum_matcher.py` | Сопоставляет категории, навыки и другие справочные значения по смыслу. |
| `src/retriever_langchain.py` | Выполняет поиск, reranking и проверку `no_data`. |
| `src/answer_generator_gigachat.py` | Формирует ответ GigaChat по найденным карточкам. |
| `src/app_streamlit.py` | Запускает веб-интерфейс. |
| `src/metrics_langchain.py` | Считает метрики поиска и отказа по запросам вне каталога. |
| `src/metrics_gigachat_answer.py` | Считает метрики итогового ответа. |

### 11.2. Данные карточки

В набор данныхе каждая карточка содержит:

| Поле | Содержание |
|---|---|
| `title` | Название материала. |
| `description` | Краткое описание. |
| `duration_category`, `duration_rank` | Длительность и её порядковый номер. |
| `content_type` | Тип материала. |
| `format` | Формат: текст, видео, интерактивный формат и так далее. |
| `source` | Источник материала. |
| `category` | Категория. |
| `tags` | Теги. |
| `skill_ids`, `skills` | Навыки из справочника. |
| `rating` | Рейтинг от 1 до 5. |
| `difficulty`, `audience` | Сложность и аудитория. |
| `search_text` | Текст, по которому строится поиск. |

### 11.3. Разбор запроса и фильтры

Парсер запроса решает две задачи:

1. извлечь явные ограничения пользователя;
2. не добавлять фильтр там, где пользователь его не задавал.

Например, запрос:

```text
Посоветуй текстовые материалы по SQL с рейтингом не ниже 4
```

должен дать фильтр `format=текст` и `rating_min=4`, но не должен автоматически превращать слово «материалы» в конкретный тип контента.

Для этого используются:

- правила для длительности и рейтинга;
- смысловое сопоставление по справочникам категорий и навыков;
- осторожное сопоставление значений `content_type`, `format`, `source`;
- специальное значение `__none__`, которое означает, что пользователь явно не указал поле.

### 11.4. reranking результатов

После смыслового поиска применяется итоговый балл:

```text
final_score =
  0.55 * semantic_score
+ 0.20 * metadata_score
+ 0.15 * skill_score
+ 0.10 * rating_score
```

Смысл составляющих:

- `semantic_score` — насколько карточка близка к запросу по смыслу;
- `metadata_score` — насколько карточка соответствует фильтрам;
- `skill_score` — насколько совпадают навыки;
- `rating_score` — насколько высок рейтинг карточки.

Такой подход полезен для запросов, где одновременно есть тема, формат, длительность, рейтинг, источник и навыки.

### 11.5. Проверка отсутствия подходящих материалов

Решение `no_data` принимается после поиска и reranking'а. Используются пороги:

- `NO_DATA_FINAL_SCORE_THRESHOLD=0.45`;
- `NO_DATA_SEMANTIC_SCORE_THRESHOLD=0.40`;
- `NO_DATA_MIN_QUERY_TERM_COVERAGE=0.25`;
- `NO_DATA_MIN_MATCHED_QUERY_TERMS=2`;
- `NO_DATA_MIN_TERMS_FOR_LEXICAL_GATE=3`;
- `NO_DATA_LEXICAL_TOP_N=3`.

Одного высокого смыслового балла недостаточно: запросы про темы вне каталога иногда похожи на общие технические темы. Поэтому система дополнительно проверяет, встречаются ли значимые термины запроса в верхних найденных карточках. Если они почти не подтверждаются текстом карточек, система возвращает `no_data`.

### 11.6. Ответ GigaChat

GigaChat вызывается только после поиска:

```text
найденные карточки
→ диагностика релевантности
→ запрос к GigaChat с карточками
→ ответ
→ проверка, что ответ основан на карточках
```

Системная инструкция запрещает придумывать материалы, ссылки, авторов, платформы и факты вне найденных карточек. В запрос передаются только найденные карточки, а ответ должен перечислить материалы с `content_id`, названием, типом, длительностью, рейтингом и объяснением.

Генератор ответа проверяет, что итоговый текст упоминает `content_id` переданных карточек. Если GigaChat пропустил часть карточек, модуль добавляет короткий список на основе тех же найденных данных.

## 12. Результаты проверки поиска и `no_data`

Команда оценки:

```powershell
python src/metrics_langchain.py `
  --eval-path data/self_made_eval.json `
  --no-data-eval-path data/eval_no_data_queries.json `
  --data-path data/synthetic_content.csv `
  --top-k 10 `
  --initial-k 80 `
  --output-path data/eval_results_langchain_self_made.json
```

Полученные показатели:

| Метрика | Значение | Смысл |
|---|---:|---|
| `positive_queries` | 20 | Количество обычных запросов |
| `negative_queries` | 5 | Количество запросов без подходящих материалов |
| `hit_rate@10` | 0.9500 | В 95% обычных запросов найден хотя бы один ожидаемый материал |
| `mean_recall@10` | 0.4400 | В среднем найдено 44% ожидаемых карточек |
| `negative_no_data_accuracy` | 1.0000 | Все запросы вне каталога корректно получили `no_data` |
| `negative_false_positive_rate` | 0.0000 | Система не предложила случайные карточки для запросов вне каталога |
| `positive_false_no_data_rate` | 0.0000 | Обычные запросы не были ошибочно отсечены |
| `mean_latency_ms` | 1175.1779 | Среднее время обработки одного запроса |

## 13. Результаты проверки ответов GigaChat

Команда оценки:

```powershell
python src/metrics_gigachat_answer.py `
  --eval-path data/gigachat_answer_eval.json `
  --output-path data/gigachat_answer_eval_results_top10.json `
  --top-k 10 `
  --initial-k 80 `
  --max-answer-cards 5
```

Полученные показатели:

| Метрика | Значение | Смысл |
|---|---:|---|
| `total_queries` | 25 | Всего запросов в проверке ответа |
| `positive_queries` | 20 | Обычные запросы |
| `negative_queries` | 5 | Запросы без подходящих материалов |
| `status_accuracy` | 1.0000 | Ответчик правильно выбрал `ok` или `no_data` |
| `negative_no_data_accuracy` | 1.0000 | Для всех запросов вне каталога возвращён `no_data` |
| `positive_mean_precision` | 0.2800 | Доля выведенных карточек, входящих в ожидаемый набор |
| `positive_mean_recall` | 0.2800 | Доля ожидаемых карточек, выведенных в ответе |
| `positive_hit_rate` | 0.8500 | В 85% обычных запросов ответ содержит хотя бы одну ожидаемую карточку |
| `positive_retrieval_expected_recall` | 0.4400 | Доля ожидаемых карточек, найденных поиском |
| `positive_retrieval_expected_hit_rate` | 0.9500 | В 95% обычных запросов поиск нашёл хотя бы одну ожидаемую карточку |
| `positive_prompt_expected_recall` | 0.2800 | Доля ожидаемых карточек, переданных GigaChat |
| `positive_prompt_expected_hit_rate` | 0.8500 | В 85% обычных запросов хотя бы одна ожидаемая карточка дошла до GigaChat |
| `positive_available_mean_recall` | 1.0000 | Если ожидаемая карточка была передана GigaChat, она была упомянута в ответе |
| `answer_groundedness` | 1.0000 | Ответ основан только на найденных карточках |
| `mean_latency_ms` | 2597.3578 | Среднее время поиска и ответа GigaChat |

## 14. Что можно улучшить

1. Улучшить reranking, чтобы нужные карточки чаще попадали в первые результаты.
2. Расширить ожидаемый набор карточек: для каждого запроса добавить больше релевантных альтернатив.
3. Расширить ручной набор проверочных запросов сложными фильтрами и конфликтующими ограничениями.
4. Настроить пороги `no_data` на большем наборе запросов вне каталога.
5. Ускорить обработку: кешировать разбор запроса и векторные представления, а также уменьшить число вызовов GigaChat при оценке.
