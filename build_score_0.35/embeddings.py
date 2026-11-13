# -*- coding: utf-8 -*-
"""
embeddings.py: плотный поиск (BAAI/bge-m3 через OpenAI-совместимый прокси) для первого сабмита и выше.

Что внутри:
  * EmbeddingClient: POST {base}/embeddings; батчи, параллельность, ретраи на 429/5xx/таймаут,
    автоматическое деление батча при 413/400, быстрый отказ при 401/403/404 и при серии сбоев;
  * хранилище векторов «хэш текста -> вектор»: умеет читать готовый индекс из архива
    (emb_index.gz) и писать кэш; считаются только те тексты, которых там нет;
  * VectorIndex: поиск по косинусу (numpy, если есть; иначе чистый Python);
  * rrf(): слияние нескольких ранжирований (BM25 + dense);

Любая ошибка здесь не должна ронять сабмит: вызывающий код откатывается на BM25.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import sys
import threading
import time
from array import array
from concurrent.futures import ThreadPoolExecutor
from operator import mul

import httpx

MAX_TEXT_CHARS = 6000
RETRYABLE = (429, 500, 502, 503, 504)
_BACKOFF_SCALE = float(os.getenv("EMB_BACKOFF_SCALE") or 1)  # для быстрых локальных тестов


def _log(*a):
    print(*a, file=sys.stderr, flush=True)


def model_tag(model: str) -> str:
    """'baai/bge-m3' и 'BAAI/bge-m3' считаем одной моделью."""
    return (model or "").lower().split("/")[-1]


def text_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:20]


def normalize(vec) -> array:
    n = math.sqrt(sum(float(x) * float(x) for x in vec)) or 1.0
    return array("f", (float(x) / n for x in vec))


# --------------------------------------------------------------------------- #
# Клиент
# --------------------------------------------------------------------------- #
class EmbeddingClient:
    BACKOFF = (2, 5, 10)  # паузы между повторами одного батча, секунды

    def __init__(self, base: str, key: str, model: str, timeout: float = 60.0,
                 workers: int = 3, batch: int = 16, deadline: float | None = None):
        self.base, self.key, self.model = base.rstrip("/"), key, model
        self.timeout, self.workers, self.batch, self.deadline = timeout, max(1, workers), max(1, batch), deadline
        self.abort_reason: str | None = None
        self.dim: int | None = None
        self._lock = threading.Lock()
        self._ok = 0
        self._fail_streak = 0
        self.calls = 0

    # -- служебное ---------------------------------------------------------- #
    def _expired(self) -> bool:
        return bool(self.deadline and time.time() > self.deadline)

    def _fatal(self, why: str) -> None:
        with self._lock:
            if not self.abort_reason:
                self.abort_reason = why
                _log("embeddings: остановка:", why)

    def _batch_failed(self) -> None:
        with self._lock:
            self._fail_streak += 1
            if self._fail_streak >= 3 and self._ok == 0:  # ни одного успеха и три провала подряд
                if not self.abort_reason:
                    self.abort_reason = "серия сбоев без единого успеха"
                    _log("embeddings: остановка:", self.abort_reason)

    # -- один запрос -------------------------------------------------------- #
    def _request(self, client: httpx.Client, texts: list[str]):
        """Возвращает список векторов, строку 'SPLIT' (батч слишком велик) или None (не удалось)."""
        for attempt in range(len(self.BACKOFF) + 1):
            if self.abort_reason or self._expired():
                return None
            try:
                with self._lock:
                    self.calls += 1
                r = client.post(self.base + "/embeddings",
                                headers={"Authorization": "Bearer " + self.key},
                                json={"model": self.model, "input": texts, "encoding_format": "float"})
                code = r.status_code
                if code in (401, 403, 404):
                    self._fatal(f"HTTP {code}")
                    return None
                if code in (400, 413, 422):
                    if len(texts) > 1:
                        return "SPLIT"
                    return None  # единственный текст не принимается: пропускаем его
                if code in RETRYABLE:
                    raise RuntimeError(f"HTTP {code}")
                if code >= 400:
                    raise RuntimeError(f"HTTP {code}")
                data = r.json()["data"]
                vecs: list = [None] * len(texts)
                for pos, item in enumerate(data):
                    idx = int(item.get("index", pos))
                    vecs[idx] = normalize(item["embedding"])
                if any(v is None for v in vecs):
                    raise ValueError("получены не все векторы")
                with self._lock:
                    d = len(vecs[0])
                    if self.dim is None:
                        self.dim = d
                    elif self.dim != d:
                        raise ValueError(f"размерность {d} != {self.dim}")
                    self._ok += 1
                    self._fail_streak = 0
                return vecs
            except Exception as e:  # сеть, разбор ответа, 429/5xx
                _log(f"embeddings: попытка {attempt + 1}: {type(e).__name__}: {str(e)[:80]}")
                if attempt < len(self.BACKOFF):
                    time.sleep(self.BACKOFF[attempt] * _BACKOFF_SCALE)
        self._batch_failed()
        return None

    def _embed_idx(self, client, texts: list[str], idxs: list[int], out: dict) -> None:
        res = self._request(client, [texts[i] for i in idxs])
        if res == "SPLIT":
            mid = len(idxs) // 2
            self._embed_idx(client, texts, idxs[:mid], out)
            self._embed_idx(client, texts, idxs[mid:], out)
        elif res:
            for i, v in zip(idxs, res):
                out[i] = v

    # -- публичный метод ---------------------------------------------------- #
    def embed(self, texts: list[str]) -> list[array | None]:
        """Векторы для текстов (None там, где получить не удалось)."""
        texts = [t[:MAX_TEXT_CHARS] if t.strip() else "." for t in texts]
        out: dict[int, array] = {}
        groups = [list(range(i, min(i + self.batch, len(texts)))) for i in range(0, len(texts), self.batch)]

        def run(idxs):
            if self.abort_reason or self._expired():
                return
            with httpx.Client(timeout=self.timeout) as client:
                self._embed_idx(client, texts, idxs, out)

        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            list(pool.map(run, groups))
        return [out.get(i) for i in range(len(texts))]


# --------------------------------------------------------------------------- #
# Хранилище векторов (готовый индекс в архиве / кэш)
# --------------------------------------------------------------------------- #
def save_store(path: str, tag: str, store: dict) -> None:
    if not store:
        return
    hashes = list(store)
    dim = len(store[hashes[0]])
    header = json.dumps({"v": 1, "model": tag, "dim": dim, "hashes": hashes}, ensure_ascii=False)
    tmp = path + ".tmp"
    with gzip.open(tmp, "wb") as f:
        f.write(header.encode("utf-8") + b"\n")
        for h in hashes:
            f.write(store[h].tobytes())
    os.replace(tmp, path)


def load_store(path: str, tag: str) -> dict:
    with gzip.open(path, "rb") as f:
        header = json.loads(f.readline().decode("utf-8"))
        if header.get("model") != tag:
            _log(f"embeddings: индекс {path} построен моделью {header.get('model')}, ожидалась {tag}: игнорирую")
            return {}
        dim, hashes = int(header["dim"]), header["hashes"]
        data = f.read()
    flat = array("f")
    flat.frombytes(data)
    if len(flat) != dim * len(hashes):
        raise ValueError("повреждённый файл индекса")
    return {h: flat[i * dim:(i + 1) * dim] for i, h in enumerate(hashes)}


def build_vectors(texts: list[str], client: EmbeddingClient | None, prebuilt: list[str] | None = None,
                  cache_path: str | None = None) -> tuple[list, dict]:
    """Векторы для texts: сначала из готового индекса/кэша (по хэшу текста), недостающее считает client."""
    tag = model_tag(client.model) if client else "bge-m3"
    store: dict = {}
    for p in (prebuilt or []) + ([cache_path] if cache_path else []):
        if p and os.path.isfile(p):
            try:
                store.update(load_store(p, tag))
            except Exception as e:
                _log(f"embeddings: не удалось прочитать {p}: {type(e).__name__}: {e}")
    keys = [text_hash(t[:MAX_TEXT_CHARS]) for t in texts]
    missing = [i for i, k in enumerate(keys) if k not in store]
    stats = {"total": len(texts), "reused": len(texts) - len(missing), "embedded": 0, "failed": 0,
             "abort": None, "calls": 0}
    if missing and client is not None:
        vecs = client.embed([texts[i] for i in missing])
        for i, v in zip(missing, vecs):
            if v is not None:
                store[keys[i]] = v
                stats["embedded"] += 1
        stats["calls"], stats["abort"] = client.calls, client.abort_reason
        if cache_path and stats["embedded"]:
            try:
                save_store(cache_path, tag, store)
            except Exception as e:
                _log("embeddings: кэш не записан:", type(e).__name__)
    out = [store.get(k) for k in keys]
    stats["failed"] = sum(v is None for v in out)
    return out, stats


# --------------------------------------------------------------------------- #
# Поиск
# --------------------------------------------------------------------------- #
class VectorIndex:
    def __init__(self, vecs: list):
        self.rows = [i for i, v in enumerate(vecs) if v is not None]
        if not self.rows:
            raise ValueError("нет ни одного вектора")
        dims = {len(vecs[i]) for i in self.rows}
        if len(dims) != 1:
            raise ValueError(f"разные размерности векторов: {sorted(dims)}")
        self.dim = dims.pop()
        try:
            import numpy as np
            self._np = np
            self.mat = np.array([vecs[i] for i in self.rows], dtype=np.float32)
        except ImportError:
            self._np = None
            self.vecs = [vecs[i] for i in self.rows]

    def top(self, qvec, k: int) -> list[int]:
        """Индексы чанков по убыванию косинуса."""
        if len(qvec) != self.dim:
            raise ValueError("размерность запроса не совпадает с индексом")
        if self._np is not None:
            np = self._np
            scores = self.mat @ np.asarray(qvec, dtype=np.float32)
            order = np.argsort(-scores)[:k]
            return [self.rows[int(j)] for j in order]
        scores = [sum(map(mul, v, qvec)) for v in self.vecs]
        order = sorted(range(len(scores)), key=lambda j: -scores[j])[:k]
        return [self.rows[j] for j in order]


def rrf(rankings: list[list[int]], weights: list[float] | None = None, k: int = 60) -> list[int]:
    """Reciprocal Rank Fusion: объединяет несколько списков индексов в один."""
    weights = weights or [1.0] * len(rankings)
    score: dict[int, float] = {}
    for w, ranking in zip(weights, rankings):
        for pos, idx in enumerate(ranking):
            score[idx] = score.get(idx, 0.0) + w / (k + pos + 1)
    return [i for i, _ in sorted(score.items(), key=lambda x: -x[1])]
