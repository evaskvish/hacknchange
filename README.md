# Юридический ИИ-ассистент

Веб-приложение для поиска ответов по закрытой базе из 21 учебного юридического документа. Ассистент использует RAG-пайплайн, учитывает контекст диалога, даты и редакции документов. Ответы содержат проверяемые цитаты: по ссылке из чата исходный документ открывается в соседней панели.

Проект создан для кейса ПСБ на Changellenge >> Hack&Change 2026.

## Архитектура

```text
Браузер :8080
    │
    ▼
Nginx + React 19 / TypeScript
    │  /api/*
    ▼
FastAPI gateway :8000
    ├── каталог 21 документа + SQLite
    ├── проверка цитат, лимиты и валидация
    │
    ▼
внутренний AI/RAG-сервис :8001
    ├── BM25 + dense embeddings + опциональный reranker
    └── OpenAI-совместимый API
```

- `frontend/` — SPA на React/Vite. История чатов хранится только в IndexedDB браузера.
- `legal_ai_fastapi_ready/app/main.py` — публичный API gateway и каталог документов.
- `legal_ai_fastapi_ready/app/team_ml.py` — адаптер ML-ядра ко внутреннему API.
- `solution.py`, `parsing.py`, `embeddings.py`, `api_layer.py` — общий RAG-конвейер веб-демо и сабмита.
- `legal_ai_fastapi_ready/knowledge-base/` — фиксированная база знаний с manifest и SHA-256.
- `scripts/evaluate.py` — локальная проверка сабмита на демо-наборе.
- `TASK.md` — исходная дорожная карта и ход работ команды, ранее хранившиеся в `README.md`.

## Быстрый запуск через Docker

Нужны Docker Engine и Docker Compose v2. Из корня репозитория:

```bash
cp .env.example .env
```

Заполните в `.env` три обязательных значения:

```dotenv
LLM_BASE_URL=https://your-provider.example/v1
LLM_API_KEY=your-local-secret
LLM_MODEL=deepseek/deepseek-v4.1-flash
```

Затем поднимите весь стек одной командой:

```bash
docker compose up --build
```

После запуска:

- веб-интерфейс: <http://localhost:8080>;
- API и healthcheck: <http://localhost:8000/health/ready>;
- Swagger UI: <http://localhost:8000/docs>.

Остановка:

```bash
docker compose down
```

Каталог SQLite хранится в Docker volume `catalog_data`. При обычном `docker compose down` том сохраняется; флаг `-v` удалит его.

### Внешний API: сервис, модели и подключение ключа

| Функция | Сервис/API | Модель | Переменные |
|---|---|---|---|
| Генерация ответа | OpenAI-совместимый API организаторов или выбранного провайдера, endpoint `/chat/completions` | `deepseek/deepseek-v4.1-flash` | `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` |
| Dense-поиск | Тот же OpenAI-совместимый API, endpoint `/embeddings` | `baai/bge-m3` | `EMB_MODEL`, опционально `EMBEDDER_API_KEY` |
| Реранкинг | Опциональный совместимый rerank API | Задаётся провайдером | `RERANKER_BASE_URL`, `RERANKER_API_KEY`, `RERANKER_MODEL` |

Проект не привязан к конкретной компании-провайдеру: нужен сервис, совместимый с форматом OpenAI API. В `LLM_BASE_URL` указывается полный API-префикс, обычно с `/v1`. Если провайдер использует другой ID той же модели, в `LLM_MODEL` нужно указать ID из документации провайдера.

Порядок подключения ключа:

1. Получите API-ключ у выбранного провайдера и уточните у него URL `/v1` и ID моделей.
2. Создайте локальный `.env`:

   ```bash
   cp .env.example .env
   ```

3. Заполните в `.env`:

   ```dotenv
   LLM_BASE_URL=https://your-provider.example/v1
   LLM_API_KEY=your-local-secret
   LLM_MODEL=deepseek/deepseek-v4.1-flash
   EMB_MODEL=baai/bge-m3
   ```

4. Если провайдер не поддерживает `/embeddings` или `baai/bge-m3`, установите `USE_DENSE=0`: проект перейдёт на BM25.
5. Пересоздайте контейнеры, чтобы они получили новые переменные:

   ```bash
   docker compose up -d --build --force-recreate
   ```

6. Проверьте готовность:

   ```bash
   docker compose ps
   curl http://localhost:8000/health/ready
   ```

Ключ нужно хранить только в локальном `.env`. Файл игнорируется Git; действующие ключи и пароли в репозиторий и ZIP-архив сдачи не включаются.

## Переменные окружения

| Переменная | Назначение | По умолчанию |
|---|---|---|
| `LLM_BASE_URL` | Базовый URL OpenAI-совместимого API | — |
| `LLM_API_KEY` | Ключ внешнего API | — |
| `LLM_MODEL` | Идентификатор генеративной модели | `deepseek/deepseek-v4.1-flash` в `.env.example` |
| `EMB_MODEL` | Модель эмбеддингов | `baai/bge-m3` |
| `RERANKER_MODEL` | Модель реранкинга; пустая строка отключает его | выкл. |
| `ML_API_KEY` | Опциональный общий секрет backend ↔ AI | пусто |
| `MAX_WORKERS` | Число ML-потоков, 1–8 | `4` |
| `MAX_TOKENS` | Лимит токенов ответа, 256–8192 | `1024` |
| `TEMPERATURE` | Температура генерации, 0–2 | `0` |
| `AI_TIMEOUT_SECONDS` | Тайм-аут gateway в Docker, секунды | `240` |
| `MAX_CONCURRENT_AI` | Максимум одновременных AI-запросов | `5` |
| `RATE_PER_MINUTE` | Лимит AI-запросов на IP в минуту | `20` |
| `READINESS_NEEDS_ML` | Включать AI в `/health/ready` | `true` |
| `ENABLE_DOCS` | Публиковать Swagger/OpenAPI | `true` |

Дополнительные настройки поиска и реранкинга описаны рядом с их чтением в `solution.py`.

## API

- `GET /health/live` и `GET /health` — процесс backend работает.
- `GET /health/ready` — каталог загружен; при `READINESS_NEEDS_ML=true` также готов AI-сервис.
- `GET /api/documents` — список и поиск документов.
- `GET /api/documents/{documentId}` — исходный текст документа.
- `POST /api/chat/answer` — вопрос, история диалога, ответ, статус и проверенные источники.

Полный контракт и схемы доступны в Swagger после запуска.

## Зависимости

Версии всех прямых зависимостей зафиксированы:

- Python-ядро и сабмит: `requirements.txt`;
- FastAPI-сервис: `legal_ai_fastapi_ready/requirements.txt`;
- frontend: `frontend/package.json` и точный lock-файл `frontend/package-lock.json`.

### Python: RAG-ядро и сабмит

| Зависимость | Версия | Назначение |
|---|---:|---|
| `fastapi` | `0.143.2` | Создание HTTP API, маршрутов, middleware и Swagger/OpenAPI. |
| `uvicorn` | `0.54.0` | ASGI-сервер для запуска FastAPI-приложений. |
| `pydantic` | `2.14.2` | Валидация входных и выходных JSON-схем. |
| `python-multipart` | `0.0.20` | Поддержка multipart/form-data в FastAPI. |
| `python-dotenv` | `1.1.1` | Загрузка переменных из `.env` при локальном запуске. |
| `openai` | `3.45.0` | Клиент OpenAI-совместимых API моделей. |
| `httpx` | `0.28.1` | Синхронные и асинхронные HTTP-запросы к LLM и между backend/AI. |
| `requests` | `2.32.5` | Синхронные HTTP-запросы в вспомогательных сценариях. |
| `langchain` | `1.4.1` | Базовые компоненты для RAG-конвейеров. |
| `langchain-openai` | `1.7.4` | Интеграция LangChain с OpenAI-совместимыми моделями. |
| `langchain-text-splitters` | `1.1.3` | Разбиение больших текстов на фрагменты. |
| `numpy` | `2.2.6` | Работа с векторами и числовыми массивами. |
| `faiss-cpu` | `1.15.1` | Быстрый векторный поиск на CPU. |
| `chromadb` | `1.5.9` | Векторное хранилище и поиск по embeddings. |
| `rank-bm25` | `0.2.2` | Лексическое ранжирование фрагментов по BM25. |
| `bm25s` | `0.3.16` | Более быстрая реализация BM25-поиска. |
| `scikit-learn` | `1.9.1` | Алгоритмы обработки текстовых признаков и сходства. |
| `rapidfuzz` | `3.14.1` | Нечёткое сравнение строк и названий. |
| `pandas` | `2.3.3` | Чтение и обработка CSV-таблиц с вопросами и ответами. |
| `pypdf` | `6.21.4` | Извлечение текста из PDF-документов. |
| `python-docx` | `1.2.0` | Чтение DOCX-документов. |
| `beautifulsoup4` | `4.14.2` | Разбор HTML/XML и извлечение текста. |
| `lxml` | `6.0.2` | Быстрый XML/HTML-парсер. |
| `PyYAML` | `6.0.3` | Чтение и запись YAML-конфигураций. |
| `SQLAlchemy` | `2.0.44` | ORM и SQL-инструменты для сценариев с базой данных. |
| `tiktoken` | `0.12.0` | Подсчёт токенов промпта и ответа. |

Отдельный FastAPI gateway и AI-контейнер устанавливают минимальный набор из `legal_ai_fastapi_ready/requirements.txt`: `fastapi==0.143.2`, `uvicorn==0.54.0`, `pydantic==2.14.2` и `httpx==0.28.1`. Остальное RAG-ядро в текущей веб-сборке использует стандартную библиотеку Python и эти четыре пакета.

### Frontend

| Зависимость | В `package.json` | Точно в lock-файле | Назначение |
|---|---:|---:|---|
| `react` | `^19.3.1` | `19.3.1` | Библиотека компонентов пользовательского интерфейса. |
| `react-dom` | `^19.3.1` | `19.3.1` | Отрисовка React-приложения в DOM браузера. |
| `tailwindcss` | `^4.3.5` | `4.3.5` | Utility-first CSS и генерация стилей. |
| `@tailwindcss/vite` | `^4.3.5` | `4.3.5` | Подключение Tailwind CSS к Vite. |
| `typescript` | `~7.0.2` | `7.0.2` | Типизация и компиляция TypeScript/TSX. |
| `vite` | `^8.3.6` | `8.3.7` | Dev-сервер и production-сборка frontend. |
| `@vitejs/plugin-react` | `^6.1.2` | `6.3.0` | Обработка React/JSX в Vite. |
| `oxlint` | `^1.90.0` | `1.93.0` | Статическая проверка TypeScript/React-кода. |
| `@types/node` | `^24.19.2` | `24.19.2` | TypeScript-типы Node.js для Vite-конфигурации. |
| `@types/react` | `^19.3.0` | `19.3.0` | TypeScript-типы React. |
| `@types/react-dom` | `^19.3.0` | `19.3.0` | TypeScript-типы React DOM. |

Знак `^` или `~` в `package.json` задаёт допустимый диапазон. Команда `npm ci` берёт точные версии, включая транзитивные пакеты, из `package-lock.json`.

### Docker-образы

| Образ | Где используется | Назначение |
|---|---|---|
| `python:3.12-slim` | backend и AI | Python runtime и установка FastAPI-зависимостей. |
| `node:24-alpine` | build-стадия frontend | `npm ci`, TypeScript и Vite production build. |
| `nginx:alpine` | runtime-стадия frontend | Раздача SPA и proxy маршрута `/api/` в backend. |

SQLite входит в стандартную библиотеку Python. PostgreSQL и отдельный драйвер базы данных проекту не нужны.

Docker-сборка не требует локальной установки Python, Node.js или базы данных.

## Техническая проверка

Backend-тесты не требуют реального API-ключа:

```bash
cd legal_ai_fastapi_ready
python -m unittest discover -s tests -v
```

Сборка и линтинг frontend:

```bash
cd frontend
npm ci
npm run lint
npm run build
```

Проверка Compose-конфигурации:

```bash
docker compose config
```

## Порядок проверки основного сценария

1. Скопируйте `.env.example` в `.env`, заполните `LLM_BASE_URL`, `LLM_API_KEY` и `LLM_MODEL`, затем запустите весь стек:

   ```bash
   cp .env.example .env
   docker compose up -d --build
   ```

2. Убедитесь, что контейнеры `frontend`, `backend` и `ai` запущены:

   ```bash
   docker compose ps
   curl http://localhost:8000/health/ready
   ```

   Готовый backend возвращает `{"status":"ready","documents":21}`. Если указан `READINESS_NEEDS_ML=true`, проверка также требует доступную модель.

3. Откройте <http://localhost:8080> и убедитесь, что загрузились чат, панель истории и область просмотра документа.

4. Задайте вопрос с явно названным договором:

   > В какой срок проводится приёмка товара по качеству по договору поставки П-17-2024 «Альфа-Трейд»?

5. Проверьте результат:

   - в ответе указано `5 рабочих дней с даты поставки`;
   - показан источник — договор П-17-2024, пункт 6.1;
   - цитата дословно есть в исходном TXT-документе;
   - нажатие на источник открывает этот документ в правой панели.

6. Проверьте безопасный отказ: задайте непрофильный вопрос, например `Какая сегодня погода?`. Ассистент должен вернуть отказ со статусом `out_of_scope`, а не выдумывать ответ.

## Известные ограничения

- Это хакатонный прототип, а не замена профессиональной юридической консультации.
- Ассистент работает только с фиксированной учебной базой из 21 документа. Поиск в интернете и загрузка пользовательских документов не реализованы.
- Для генерации ответов нужен доступный OpenAI-совместимый API. Без `LLM_BASE_URL`, `LLM_API_KEY` и `LLM_MODEL` чат не формирует ответы.
- Dense-поиск требует доступный у провайдера endpoint embeddings и модель `EMB_MODEL`. При ошибке он откатывается к лексическому BM25-поиску, качество поиска при этом может снизиться.
- Реранкер опционален и фактически выключен, пока `RERANKER_MODEL` остаётся пустым.
- Backend проверяет наличие цитаты в исходном документе, но это не гарантирует полную юридическую корректность сгенерированного ответа.
- Авторизация и роли пользователей не реализованы. Не вводите в публичный стенд персональные, банковские и иные конфиденциальные данные.
- История чатов хранится в IndexedDB конкретного браузера; сервер не синхронизирует и не восстанавливает её на другом устройстве.
- Лимиты запросов хранятся в памяти одного backend-процесса. Для нескольких экземпляров нужен общий rate limiter на reverse proxy или внешнее хранилище.
