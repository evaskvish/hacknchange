# -*- coding: utf-8 -*-
"""
api_layer.py: HTTP-JSON-обёртка над ядром solution.py/parsing.py.
Ядро должно лежать рядом с api_layer.py; имя версии не хардкодится.
В ZIP для платформы НЕ включается.

Запуск:
    uvicorn api_layer:app --host 0.0.0.0 --port 8000
    python api_layer.py

HTTP:
    GET  /health
    POST /answer
         {"question": "...", "history": [{"role": "user", "content": "..."}]}

    Python-функция answer(question, history) сохранена для тестов.
    При необходимости ядро можно взять из другой папки через API_CORE_DIR.

Возвращает dict:
    {
      "answer":   "<текст, тот же конвейер, что оценивает платформа>",
      "status":   "<основной статус>",
      "statuses": ["<все применимые статусы>"],
      "sources":  [{"documentId", "documentName", "section", "quote", "chunkId"}, ...]
    }
Статусы: answered, insufficient_data, incorrect_premise, clarification_needed, out_of_scope.
Основной статус выбирается по PRIORITY (проблемные выше «answered»); порядок можно поменять в одной константе.

Статус и цитаты определяет второй, небольшой вызов модели; цитаты проверяются как дословные подстроки
фрагмента, непроверенные отбрасываются. «answered» без подтверждённого источника не выдаётся.
Окружение то же, что у solution.py (LLM_BASE_URL, LLM_API_KEY, LLM_MODEL, DATA_DIR, ...).
"""
from __future__ import annotations

import difflib
import json
import math
import os
import re
import sys
import tempfile
import threading
import time
from pathlib import Path

import httpx
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel, Field

# Ядро по умолчанию берётся рядом с api_layer.py.
# API_CORE_DIR — необязательный override для локальных тестов/нестандартной раскладки.
_CORE_DIR = Path(os.getenv("API_CORE_DIR") or Path(__file__).resolve().parent).resolve()
if not (_CORE_DIR / "solution.py").is_file():
    raise RuntimeError(f"Не найдено ядро: {_CORE_DIR / 'solution.py'}")
sys.path.insert(0, str(_CORE_DIR))

import parsing  # noqa: E402
import solution as sol  # noqa: E402

_REQUIRED_CORE = (
    "DATA_DIR", "find_file", "load_chunks", "Retriever", "N_CONTEXT",
    "build_messages", "chat", "tokenize",
)
_missing_core = [name for name in _REQUIRED_CORE if not hasattr(sol, name)]
if _missing_core:
    raise RuntimeError(
        "Ядро solution.py несовместимо с api_layer.py; отсутствуют: "
        + ", ".join(_missing_core)
    )

sol.DEADLINE_SEC = 10 ** 9  # в сервисе нет общего дедлайна платформы (иначе через 15 минут все ответы стали бы запасными)

STATUSES = ("answered", "insufficient_data", "incorrect_premise", "clarification_needed", "out_of_scope")
PRIORITY = ("out_of_scope", "clarification_needed", "incorrect_premise", "insufficient_data", "answered")
MAX_SOURCES = 5
CLASSIFIER_CHUNKS = 8          # сколько фрагментов показываем классификатору
CLASSIFIER_CHUNK_CHARS = 1500
HISTORY_MESSAGES = 6           # сколько последних реплик истории учитываем
TIMEOUT = float(os.getenv("LLM_TIMEOUT") or 60)
ROLE = {"user": "Пользователь", "assistant": "Ассистент"}


# --------------------------------------------------------------------------- #
# HTTP-контракт
# --------------------------------------------------------------------------- #
class HistoryMessage(BaseModel):
    role: str = ""
    content: str = ""


class AnswerRequest(BaseModel):
    question: str = Field(default="", description="Последний вопрос пользователя")
    history: list[HistoryMessage] | None = Field(default=None, description="Предыдущие реплики диалога")


class Source(BaseModel):
    documentId: str
    documentName: str
    section: str
    quote: str
    chunkId: str | None = None


class AnswerResponse(BaseModel):
    answer: str
    status: str
    statuses: list[str]
    sources: list[Source]


def _log(*a):
    print(*a, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- #
# Состояние (загружается один раз)
# --------------------------------------------------------------------------- #
_lock = threading.Lock()
_state: dict | None = None


def _load_docs() -> dict:
    """Полные тексты документов для просмотра. Отдельный разбор той же базы (детерминированный)."""
    try:
        zpath = sol.find_file("knowledge-base.zip", "kb.zip", "knowledge_base.zip")
        if not zpath:
            for root in (sol.DATA_DIR, Path.cwd() / "data", Path.cwd()):
                zs = sorted(root.glob("*.zip")) if root.is_dir() else []
                if zs:
                    zpath = zs[0]
                    break
        if not zpath:
            return {}
        folder = parsing.extract_zip(str(zpath), tempfile.mkdtemp(prefix="kbdocs_"))
        kb = parsing.parse_knowledge_base(folder)
        return {d["doc_id"]: {"documentId": d["doc_id"], "documentName": d["title"], "type": d["kind"],
                              "status": d.get("status"), "file": d["file"], "text": d["full_text"]}
                for d in kb["docs"]}
    except Exception as e:
        _log("api_layer: тексты документов не загружены:", type(e).__name__, e)
        return {}


def _idf(chunks: list[dict]) -> dict:
    df: dict[str, int] = {}
    for c in chunks:
        for t in set(sol.tokenize(c["text"])):
            df[t] = df.get(t, 0) + 1
    n = len(chunks)
    return {t: math.log(1 + n / v) for t, v in df.items()}


def warmup() -> dict:
    """Загрузить базу и индекс (вызовите при старте сервиса, чтобы первый запрос не ждал)."""
    global _state
    if _state is None:
        with _lock:
            if _state is None:
                chunks = sol.load_chunks()
                _state = {"chunks": chunks, "index": sol.Retriever(chunks), "docs": _load_docs(), "idf": _idf(chunks)}
    return _state


def get_document(document_id: str) -> dict | None:
    """{'documentId', 'documentName', 'type', 'status', 'file', 'text'} или None."""
    return warmup()["docs"].get(document_id)


# --------------------------------------------------------------------------- #
# Вход: история -> текст в формате платформы
# --------------------------------------------------------------------------- #
def dialog_text(question: str, history: list[dict] | None) -> str:
    """Тот же формат, в котором диалоги приходят на платформе: «Пользователь: ... / Ассистент: ...»."""
    turns = []
    for m in (history or [])[-HISTORY_MESSAGES:]:
        role = ROLE.get(str(m.get("role", "")).lower())
        content = str(m.get("content", "")).strip()
        if role and content:
            turns.append(f"{role}: {content}")
    if not turns:
        return question.strip()
    turns.append(f"Пользователь: {question.strip()}")
    return "\n".join(turns)


# --------------------------------------------------------------------------- #
# Генерация ответа: ровно та же цепочка, что в solution.main() -> work()
# --------------------------------------------------------------------------- #
def _generate(text: str, st: dict):
    chunks, index = st["chunks"], st["index"]
    picked = [chunks[j] for j in index.top(text, sol.N_CONTEXT)]
    rerank = getattr(sol, "rerank_chunks", None)
    if getattr(sol, "USE_RERANK", False) and rerank is not None and len(picked) > 1:
        reranked = rerank(text, picked, sol.N_CONTEXT)
        if reranked:
            top1 = picked[0]
            picked = ([top1] + [c for c in reranked if c is not top1])[:sol.N_CONTEXT]
    if not (sol.API_BASE and sol.LLM_KEY):
        return None, picked
    messages = sol.build_messages(text, picked)
    if not picked:  # ничего не найдено (например, вопрос не по теме): пусть модель вежливо объяснит границы
        messages[1]["content"] = messages[1]["content"].replace(
            "Фрагменты базы знаний:", "Фрагменты базы знаний: по запросу ничего не найдено.", 1)
    with httpx.Client(timeout=TIMEOUT) as client:
        return sol.chat(client, messages), picked


# --------------------------------------------------------------------------- #
# Цитаты: проверка «дословно из фрагмента»
# --------------------------------------------------------------------------- #
def _norm(s: str) -> str:
    s = s.lower().replace("ё", "е")
    s = re.sub(r"[«»\"“”]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def _token_pattern(tok: str) -> str:
    out = []
    for ch in tok:
        if ch in "её":
            out.append("[её]")
        elif ch in '«»"“”':
            out.append('[«»"“”]')
        else:
            out.append(re.escape(ch))
    return "".join(out)


def find_quote(quote: str, text: str) -> str | None:
    """Дословный фрагмент text, соответствующий quote (с допуском на пробелы, регистр, ё/е, кавычки).
    Если точного совпадения нет, берётся ближайшее предложение (сходство >= 0.75). Иначе None."""
    quote = (quote or "").strip().strip("«»\"")
    if len(quote) < 5:
        return None
    toks = quote.split()
    try:
        m = re.search(r"\s+".join(_token_pattern(t) for t in toks), text, flags=re.I | re.S)
    except re.error:
        m = None
    if m:
        return m.group(0)
    nq, best, best_r = _norm(quote), None, 0.0
    for sent in re.split(r"(?<=[.;!?:])\s+|\n+", text):
        ns = _norm(sent)
        if len(ns) < 10:
            continue
        r = difflib.SequenceMatcher(None, nq, ns).ratio()
        if r > best_r:
            best, best_r = sent.strip(), r
    return best if best_r >= 0.75 else None


def section_label(c: dict) -> str:
    path = re.sub(r"\s*\(фрагмент[^)]*\)\s*$", "", c.get("path", ""))
    m = re.match(r"Статья\s+(\S+)(?:\s*>\s*(.+))?$", path)
    if c.get("doc_type") == "law" and m:
        return f"ст. {m.group(1)}" + (f", {m.group(2).replace(' > ', ', ')}" if m.group(2) else "")
    if c.get("clause"):
        return str(c["clause"])
    return path


def _source(c: dict, quote: str) -> dict:
    doc_id = c.get("doc_id") or c.get("doc_title", "")
    return {"documentId": doc_id, "documentName": c.get("doc_title", ""), "section": section_label(c),
            "quote": quote, "chunkId": c.get("chunk_id") or f"{doc_id}#{c.get('path', '')}"}


# --------------------------------------------------------------------------- #
# Статус и источники: второй вызов модели
# --------------------------------------------------------------------------- #
CLASSIFY_SYSTEM = """Ты проверяешь ответ юридического ассистента. Даны вопрос пользователя (возможно, с историей диалога), ответ ассистента и пронумерованные фрагменты базы знаний. Верни ТОЛЬКО JSON без пояснений:
{"statuses": ["..."], "sources": [{"fragment": N, "quote": "..."}]}

statuses: один или несколько из списка:
- answered: на вопрос дан ответ, и он подтверждён приведёнными фрагментами;
- insufficient_data: в базе нет данных для полного ответа, ассистент говорит, чего не хватает;
- incorrect_premise: в вопросе неверное утверждение (несуществующая статья, пункт, документ, неверное число или реквизит), и ответ его исправляет;
- clarification_needed: ответ просит уточнить (какой договор, контрагент, дата);
- out_of_scope: вопрос не юридический или не по базе знаний, либо просьба помочь с противоправным.
Статусы сочетаются: например, ответ дан и исправляет ложную предпосылку: ["answered", "incorrect_premise"]. out_of_scope ставится один.

sources: только те фрагменты, на которые ответ реально опирается. fragment это номер фрагмента из сообщения, quote это ДОСЛОВНАЯ цитата из этого фрагмента (одно-два предложения с ключевой формулировкой), скопированная без изменений. Если ответ ни на какой фрагмент не опирается (отказ, вне темы), sources пустой."""


def _refs(answer: str) -> tuple[set, set]:
    return set(re.findall(r"(?:п|пп|ч)\.\s*(\d+(?:\.\d+)*)", answer)), set(re.findall(r"ст\.\s*(\d+)", answer))


def _is_cited(c: dict, answer: str, clauses: set, arts: set) -> bool:
    """Назван ли пункт этого фрагмента в тексте ответа (номер договора/закона + пункт)."""
    doc_id = c.get("doc_id", "")
    m = re.search(r"-ст(\d+)", doc_id)
    if m:  # закон: статья названа, а часть/пункт совпал
        return m.group(1) in arts and (not c.get("clause") or c["clause"] in clauses)
    num = doc_id.split(":", 1)[-1].split("@")[0]
    return bool(c.get("clause")) and c["clause"] in clauses and (num in answer or doc_id.startswith("regulation"))


def _candidates(answer: str, picked: list[dict], idf: dict, k: int = CLASSIFIER_CHUNKS) -> list[dict]:
    """Фрагменты для классификатора: сначала те, чей пункт назван в ответе, затем по редкости общих слов."""
    clauses, arts = _refs(answer)
    cited = [c for c in picked if _is_cited(c, answer, clauses, arts)]
    taken = {id(c) for c in cited}
    at = set(sol.tokenize(answer))

    def score(c):
        toks = set(sol.tokenize(c["text"]))
        return sum(idf.get(t, 0.0) for t in toks & at) / math.sqrt(max(len(toks), 1))

    rest = sorted((c for c in picked if id(c) not in taken), key=score, reverse=True)
    return (cited + rest)[:k]


def _parse_json(raw: str | None) -> dict | None:
    if not raw:
        return None
    raw = re.sub(r"```(?:json)?", "", raw)
    a, b = raw.find("{"), raw.rfind("}")
    if a < 0 or b <= a:
        return None
    try:
        obj = json.loads(raw[a:b + 1])
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


def _classify(text: str, answer: str, cands: list[dict]) -> dict | None:
    ctx = "\n\n".join(f"Фрагмент {i}: [{c.get('doc_title', '')} | {c.get('path', '')}]\n{c['text'][:CLASSIFIER_CHUNK_CHARS]}"
                      for i, c in enumerate(cands, 1))
    user = (f"Вопрос пользователя (возможно, с историей диалога):\n{text}\n\nОтвет ассистента:\n{answer}\n\n"
            f"Фрагменты:\n{ctx}\n\nВерни только JSON.")
    with httpx.Client(timeout=TIMEOUT) as client:
        raw = sol.chat(client, [{"role": "system", "content": CLASSIFY_SYSTEM}, {"role": "user", "content": user}])
    return _parse_json(raw)


def _build_sources(parsed: dict, cands: list[dict]) -> list[dict]:
    out, seen = [], set()
    for s in parsed.get("sources") or []:
        if not isinstance(s, dict):
            continue
        try:
            i = int(s.get("fragment"))
        except (TypeError, ValueError):
            continue
        if not 1 <= i <= len(cands):
            continue
        c = cands[i - 1]
        q = find_quote(str(s.get("quote", "")), c["text"])
        if q is None:
            continue  # цитата не найдена во фрагменте: не показываем выдуманное
        src = _source(c, q)
        key = (src["chunkId"], q)
        if key not in seen:
            seen.add(key)
            out.append(src)
        if len(out) >= MAX_SOURCES:
            break
    return out


# --- запасной путь, если классификатор не ответил -------------------------- #
REFUSAL_RE = re.compile(r"в базе знаний нет|нет документов|не найден|недостаточно|не установлен|не предусмотрен|не указан|ответить .{0,25}не могу", re.I)
CLARIFY_RE = re.compile(r"уточните|уточнить|какой именно|о каком (?:договоре|контрагенте)|укажите (?:номер|дату|договор)", re.I)
SCOPE_RE = re.compile(r"не относится к юридической|вне (?:моей )?компетенции|помогаю только с нормативными", re.I)
PREMISE_RE = re.compile(r"не существует|нет такой статьи|нет такого (?:пункта|документа)|ошибк[аеи] в (?:вопросе|запросе)|неверн\w+ (?:предпосылк|утвержден)|а не \d", re.I)


def _heuristic_statuses(answer: str) -> list[str]:
    st = []
    if SCOPE_RE.search(answer):
        st.append("out_of_scope")
    if CLARIFY_RE.search(answer):
        st.append("clarification_needed")
    if PREMISE_RE.search(answer):
        st.append("incorrect_premise")
    if REFUSAL_RE.search(answer):
        st.append("insufficient_data")
    return st or ["answered"]


def _heuristic_sources(answer: str, picked: list[dict]) -> list[dict]:
    """Источники по ссылкам в тексте ответа (запасной путь, если классификатор не ответил)."""
    clauses, arts = _refs(answer)
    out = [_source(c, c["text"][:300]) for c in picked if _is_cited(c, answer, clauses, arts)]
    return out[:MAX_SOURCES]


def _normalize_statuses(raw, has_sources: bool, strict: bool) -> list[str]:
    st = {s for s in map(str, raw or []) if s in STATUSES}
    if "out_of_scope" in st:
        st = {"out_of_scope"}
    if strict and "answered" in st and not has_sources:  # «подтверждён источниками» без источника не выдаём
        st.discard("answered")
        if not st:
            st = {"insufficient_data"}
    if not st:
        st = {"answered"} if has_sources else {"insufficient_data"}
    return sorted(st, key=PRIORITY.index)


# --------------------------------------------------------------------------- #
# Публичная функция
# --------------------------------------------------------------------------- #
def _resp(answer: str, statuses: list[str], sources: list[dict], debug: dict | None = None) -> dict:
    out = {"answer": answer, "status": statuses[0], "statuses": statuses, "sources": sources}
    if debug is not None:
        out["debug"] = debug
    return out


def answer(question: str, history: list[dict] | None = None, debug: bool = False) -> dict:
    t0 = time.time()
    question = (question or "").strip()
    if not question:
        return _resp("Задайте, пожалуйста, вопрос.", ["clarification_needed"], [])
    ans, picked = None, []
    try:
        st = warmup()
        text = dialog_text(question, history)
        ans, picked = _generate(text, st)
    except Exception as e:
        _log("api_layer: ошибка генерации:", type(e).__name__, e)
    if not ans:
        return _resp("Не удалось получить ответ. Попробуйте повторить запрос позже.", ["insufficient_data"], [])

    cands = _candidates(ans, picked, st["idf"])
    parsed, mode = None, "llm"
    try:
        parsed = _classify(text, ans, cands)
    except Exception as e:
        _log("api_layer: классификатор:", type(e).__name__, e)
    raw_statuses = (parsed or {}).get("statuses", (parsed or {}).get("status"))
    if isinstance(raw_statuses, str):
        raw_statuses = [raw_statuses]
    if parsed and isinstance(raw_statuses, list):
        sources = _build_sources(parsed, cands)
        statuses = _normalize_statuses(raw_statuses, bool(sources), strict=True)
    else:
        mode = "heuristic"
        sources = _heuristic_sources(ans, picked)
        statuses = _normalize_statuses(_heuristic_statuses(ans), bool(sources), strict=False)
    dbg = {"classifier": mode, "retrieved": [c.get("chunk_id") for c in picked],
           "latencyMs": int((time.time() - t0) * 1000)} if debug else None
    return _resp(ans, statuses, sources, dbg)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        warmup()
    except Exception as e:
        _log("api_layer: warmup не выполнен:", type(e).__name__, e)
    yield


app = FastAPI(title="Legal AI API", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "warm": _state is not None}


@app.post("/answer", response_model=AnswerResponse)
def answer_endpoint(req: AnswerRequest) -> dict:
    history = [m.model_dump() for m in req.history] if req.history else None
    return answer(req.question, history)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.getenv("API_HOST", "0.0.0.0"),
        port=int(os.getenv("API_PORT", "8000")),
    )