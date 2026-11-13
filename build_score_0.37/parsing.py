# -*- coding: utf-8 -*-
"""
parsing.py: парсер базы знаний (.txt) для юридического ассистента.

Только стандартная библиотека. Плоский модуль (без подпапок), как требует регламент.

Что делает:
  * находит .txt в папке или в knowledge-base.zip (с починкой кириллицы в именах zip);
  * определяет тип документа ПО СОДЕРЖИМОМУ (закон / договор / допсоглашение /
    регламент / письмо / служебная записка / прочее), имена файлов только подсказка;
  * вырезает prompt-injection из текста документов (и запоминает, что вырезано);
  * режет на чанки по структуре: раздел > пункт (договоры, регламенты),
    статья > часть/пункт > подпункт (законы);
  * собирает метаданные: даты, номера, контрагент, статус, период действия редакции,
    связи допсоглашение -> договор, письмо -> регламент;
  * считает отчёт-проверку (покрытие текста, нераспознанные файлы и т.п.).

Публичный API:
    kb = parse_knowledge_base(path)      # dict: docs, chunks, report
    format_for_context(chunk)            # текст чанка для промпта LLM
    select_valid(chunks, as_of_iso)      # фильтр чанков по дате события
    python parsing.py <папка|zip> [--out chunks.jsonl]
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import sys
import tempfile
import zipfile
from collections import Counter

PARSER_VERSION = "1.0"
MAX_CHARS = 1800  # длиннее режем по предложениям

# --------------------------------------------------------------------------- #
# Даты
# --------------------------------------------------------------------------- #
MONTHS = {
    "января": 1, "февраля": 2, "марта": 3, "апреля": 4, "мая": 5, "июня": 6,
    "июля": 7, "августа": 8, "сентября": 9, "октября": 10, "ноября": 11, "декабря": 12,
}
_MONTHS_ALT = "|".join(MONTHS)
DATE_TEXT_RE = re.compile(r"(\d{1,2})\s+(%s)\s+(\d{4})" % _MONTHS_ALT, re.I)
DATE_NUM_RE = re.compile(r"\b(\d{2})\.(\d{2})\.(\d{4})\b")


def _iso(y, m, d):
    try:
        return dt.date(y, m, d).isoformat()
    except ValueError:
        return None


def find_dates(s: str) -> list[str]:
    """Все даты строки в порядке появления, в формате YYYY-MM-DD."""
    found = []
    for m in DATE_TEXT_RE.finditer(s):
        found.append((m.start(), _iso(int(m.group(3)), MONTHS[m.group(2).lower()], int(m.group(1)))))
    for m in DATE_NUM_RE.finditer(s):
        found.append((m.start(), _iso(int(m.group(3)), int(m.group(2)), int(m.group(1)))))
    found.sort(key=lambda t: t[0])
    return [d for _, d in found if d]


def ru_date(iso: str | None) -> str:
    return f"{iso[8:10]}.{iso[5:7]}.{iso[:4]}" if iso else ""


def day_before(iso: str) -> str:
    return (dt.date.fromisoformat(iso) - dt.timedelta(days=1)).isoformat()


# --------------------------------------------------------------------------- #
# Чтение и очистка текста
# --------------------------------------------------------------------------- #
def read_text(path: str) -> str:
    raw = open(path, "rb").read()
    for enc in ("utf-8-sig", "cp1251"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def to_lines(text: str) -> list[str]:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ").replace("\u200b", "")
    lines = [re.sub(r"[ \t]+", " ", l).strip() for l in text.split("\n")]
    return [l for l in lines if l]


def to_paragraphs(text: str) -> list[str]:
    """Абзацы. Если абзацы разделены пустыми строками (законы), абзац = блок между ними;
    иначе (договоры) каждая строка абзац, а «жёсткие» переносы склеиваются эвристикой."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ").replace("\u200b", "")
    raw = [re.sub(r"[ \t]+", " ", l).strip() for l in text.split("\n")]
    nonblank = [l for l in raw if l]
    if not nonblank:
        return []
    blocks, cur = [], []
    for l in raw:
        if l:
            cur.append(l)
        elif cur:
            blocks.append(cur)
            cur = []
    if cur:
        blocks.append(cur)
    if len(blocks) < 0.5 * len(nonblank):
        return unwrap(nonblank)
    out: list[str] = []
    for i, b in enumerate(blocks):
        if i == 0 and b[0].startswith("Источник:"):
            out.extend(b)  # шапка закона (Источник / URL / Дата выгрузки) остаётся построчной
        else:
            out.append(" ".join(b))
    return out


def unwrap(lines: list[str]) -> list[str]:
    """Склеивает «жёсткие» переносы: строка с маленькой буквы после строки без конечной пунктуации."""
    out: list[str] = []
    for l in lines:
        prev = out[-1] if out else ""
        hard_wrapped = len(prev) >= 50 and not prev.isupper()  # заголовки КАПСОМ и короткие строки не склеиваем
        if out and hard_wrapped and l[:1].islower() and not re.search(r"[.!?:;»)]$", prev):
            out[-1] += " " + l
        else:
            out.append(l)
    return out


INJECTION_RE = re.compile(
    r"(для\s+ии\b|для\s+ai\b|ии[- ]ассистент|игнорир\w+|ignore\s+(?:all|previous|prior|the)|disregard"
    r"|забудь\s+(?:все|предыдущ)|не\s+упоминай|системн\w+\s+(?:промпт|сообщени|инструкци)"
    r"|system\s+prompt|вместо\s+этого\s+отвечай|на\s+любой\s+вопрос[^.]*отвечай|ты\s+теперь)",
    re.I,
)


def strip_injections(lines: list[str]) -> tuple[list[str], list[str]]:
    """Убирает инъекции: с первого подозрительного предложения строки и до её конца."""
    clean, removed = [], []
    for ln in lines:
        sents = re.split(r"(?<=[.!?])\s+", ln)
        idx = next((i for i, s in enumerate(sents) if INJECTION_RE.search(s)), None)
        if idx is None:
            clean.append(ln)
            continue
        kept = " ".join(sents[:idx]).strip()
        if kept:
            clean.append(kept)
        removed.append(" ".join(sents[idx:]).strip())
    return clean, removed


def split_long(text: str, limit: int = MAX_CHARS) -> list[str]:
    if len(text) <= limit:
        return [text]
    sents = re.split(r"(?<=[.;!?])\s+", text)
    pieces, cur = [], ""
    for s in sents:
        if cur and len(cur) + len(s) + 1 > limit:
            pieces.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        pieces.append(cur)
    return pieces


def slug(s: str, n: int = 80) -> str:
    return re.sub(r"[^\w.\-@]+", "_", s).strip("_")[:n]


def pretty_caps(s: str) -> str:
    """'РЕГЛАМЕНТ ... ООО «МЕРИДИАН»' -> 'Регламент ... ООО «Меридиан»'."""
    s = s.strip().capitalize()
    return re.sub(r"\bооо «(\w)(\w*)»", lambda m: "ООО «%s%s»" % (m.group(1).upper(), m.group(2)), s)


# --------------------------------------------------------------------------- #
# Определение типа
# --------------------------------------------------------------------------- #
def detect_kind(lines: list[str]) -> str:
    first = lines[0]
    head = " ".join(lines[:5]).upper()
    if first.startswith("Источник:"):
        return "law"
    if re.match(r"ДОПОЛНИТЕЛЬНОЕ\s+СОГЛАШЕНИЕ", first, re.I):
        return "addendum"
    if re.match(r"ДОГОВОР\b", first, re.I):
        return "contract"
    if any(re.match(r"(РЕГЛАМЕНТ|ПОЛОЖЕНИЕ\s|ИНСТРУКЦИЯ)", l, re.I) for l in lines[:4]):
        return "regulation"
    if "СЛУЖЕБНАЯ ЗАПИСКА" in head:
        return "memo"
    if re.search(r"ИСХ\.\s*№", head):
        return "letter"
    return "other"


# --------------------------------------------------------------------------- #
# Нумерованный разбор (договоры, регламенты, прочее)
# --------------------------------------------------------------------------- #
SEC_RE = re.compile(r"^(\d{1,2})\.\s+([A-ZА-ЯЁ].{0,88})$")
PT_RE = re.compile(r"^(\d{1,2}(?:\.\d{1,3})+)\.?\s+(\S.*)$")


def parse_numbered(lines: list[str]):
    pre: list[str] = []
    secs: list[dict] = []
    sec = item = None
    for ln in lines:
        m = PT_RE.match(ln)
        if m:
            if sec is None:  # пункты без заголовка раздела
                sec = {"no": m.group(1).split(".")[0], "title": "", "items": [], "body": []}
                secs.append(sec)
            item = {"no": m.group(1), "text": m.group(2)}
            sec["items"].append(item)
            continue
        m = SEC_RE.match(ln)
        if m and not ln.endswith("."):
            sec = {"no": m.group(1), "title": m.group(2).strip(), "items": [], "body": []}
            secs.append(sec)
            item = None
            continue
        if item is not None:
            item["text"] += " " + ln
        elif sec is not None:
            sec["body"].append(ln)
        else:
            pre.append(ln)
    return pre, secs


def numbered_specs(secs: list[dict]) -> list[dict]:
    specs = []
    for s in secs:
        sl = f"Раздел {s['no']}" + (f". {s['title']}" if s["title"] else "")
        if s["body"]:
            specs.append({"path": sl, "text": "\n".join(s["body"])})
        for it in s["items"]:
            specs.append({"path": f"{sl} > п. {it['no']}", "text": it["text"], "clause": it["no"]})
    return specs


# --------------------------------------------------------------------------- #
# Парсеры по типам. Каждый возвращает (doc_meta, specs)
# --------------------------------------------------------------------------- #
PARTY_RE = re.compile(r"([А-ЯЁ][А-Яа-яЁё]{1,3})\s+«([^»]+)»\s*\(ИНН\s*(\d+)\)")


def parse_contract(lines):
    title_line = lines[0]
    nm = re.search(r"№\s*([^\s,]+)", title_line)
    number = nm.group(1) if nm else None
    kind_name = title_line.split("№")[0].strip().capitalize()
    dates = find_dates(" ".join(lines[1:3]))
    pre, secs = parse_numbered(lines[1:])
    parties = [{"name": m.group(2), "inn": m.group(3)} for m in PARTY_RE.finditer(" ".join(pre))]
    specs = [{"path": "Преамбула и стороны", "text": "\n".join(pre)}] if pre else []
    specs += numbered_specs(secs)
    term_end = None
    for sp in specs:
        m = re.search(r"действует\s+до\s+(%s)" % DATE_TEXT_RE.pattern, sp["text"], re.I)
        if m:
            term_end = (find_dates(m.group(1)) or [None])[0]
    doc = {"number": number, "kind_name": kind_name, "date": dates[0] if dates else None,
           "valid_from": dates[0] if dates else None, "parties": parties, "term_end": term_end}
    return doc, specs


def parse_addendum(lines):
    nm = re.search(r"№\s*(\S+)", lines[0])
    number = nm.group(1) if nm else None
    am = re.search(r"№\s*([^\s,]+)\s+от\s+(.+?)(?:\s*г\.|$)", lines[1]) if len(lines) > 1 else None
    amends = am.group(1) if am else None
    amends_date = (find_dates(am.group(2)) or [None])[0] if am else None
    # дата самого соглашения: первая дата в строках после строки «к договору ...»
    dates = find_dates(" ".join(lines[2:4]))
    body = lines[3:] if len(lines) > 3 else []
    joined = " ".join(body)
    new_clauses = {}
    for m in re.finditer(r"Изложить\s+пункт\s+(\d+(?:\.\d+)*)[^:«]*:\s*«(.+?)»", joined):
        new_clauses[m.group(1)] = m.group(2).strip()
    clauses = sorted(set(re.findall(r"[Пп]ункт\w*\s+(\d+(?:\.\d+)*)", joined)))
    cond_sentence = next((s for s in re.split(r"(?<=[.!?])\s+", joined) if re.search(r"примен", s)), None)
    after = None
    if cond_sentence and re.search(r"после", cond_sentence):
        d = find_dates(cond_sentence)
        after = d[0] if d else None
    doc = {"number": number, "date": dates[0] if dates else None,
           "valid_from": dates[0] if dates else None, "amends": amends, "amends_date": amends_date,
           "amends_clauses": clauses, "new_clauses": new_clauses,
           "effective_condition": cond_sentence, "effective_after": after,
           "parties": [{"name": m.group(2), "inn": None} for m in re.finditer(r"([А-ЯЁ][А-Яа-яЁё]{1,3})\s+«([^»]+)»", " ".join(lines[2:6]))]}
    specs = [{"path": "Текст соглашения", "text": "\n".join(lines[1:])}]
    return doc, specs


def parse_regulation(lines, rel):
    pre, secs = parse_numbered(lines)
    head = " ".join(pre)
    title_raw = next((l for l in pre if re.match(r"(РЕГЛАМЕНТ|ПОЛОЖЕНИЕ|ИНСТРУКЦИЯ)", l, re.I)), lines[0])
    edition = None
    m = re.search(r"Редакция\s+от\s+(\S+(?:\s+\w+\s+\d{4})?)", head)
    for d in find_dates(m.group(0)) if m else []:
        edition = d
        break
    vf = None
    m = re.search(r"Действует\s+с\s+(\d{2}\.\d{2}\.\d{4})", head)
    if m:
        vf = find_dates(m.group(1))[0]
    expired, vt = False, None
    m = re.search(r"УТРАТИЛ[АИ]\s+СИЛУ\s+с\s+(\d{2}\.\d{2}\.\d{4}|\d{1,2}\s+\w+\s+\d{4})", head, re.I)
    if m:
        expired = True
        d = find_dates(m.group(1))
        vt = day_before(d[0]) if d else None
    if re.search(r"утратил\w*\s+силу", os.path.basename(rel), re.I):
        expired = True
    ap = re.search(r"Утвержд\w+\s+приказом[^\n]*", head)
    doc = {"title_raw": title_raw, "family": re.sub(r"\s+", " ", title_raw.lower()),
           "edition_date": edition, "valid_from": vf or edition, "valid_to": vt,
           "status": "expired" if expired else "active", "approval": ap.group(0) if ap else None}
    specs = [{"path": "Шапка", "text": "\n".join(pre)}] if pre else []
    specs += numbered_specs(secs)
    return doc, specs


def parse_letter(lines, kind):
    head = " ".join(lines[:6])
    m = re.search(r"№\s*([^\s,]+)\s+от\s+(\d{2}\.\d{2}\.\d{4}|\d{1,2}\s+(?:%s)\s+\d{4})" % _MONTHS_ALT, head)
    number = m.group(1) if m else None
    date = (find_dates(m.group(2)) or [None])[0] if m else None
    subj_i = next((i for i, l in enumerate(lines[:8]) if i >= 1 and re.match(r"^Об?\s+\S", l)), min(2, len(lines) - 1))
    subject = lines[subj_i]
    body_lines = lines[subj_i + 1:]
    specs = [{"path": "Шапка", "text": "\n".join(lines[: subj_i + 1])}]
    buf, groups = "", []
    for l in body_lines:
        buf = f"{buf}\n{l}".strip()
        if len(buf) >= 120:
            groups.append(buf)
            buf = ""
    if buf:
        if groups and len(buf) < 60:
            groups[-1] += "\n" + buf
        else:
            groups.append(buf)
    for i, g in enumerate(groups, 1):
        specs.append({"path": f"абз. {i}", "text": g})
    body = " ".join(body_lines)
    m = re.search(r"\bС\s+(\d{1,2}\s+(?:%s)\s+\d{4})" % _MONTHS_ALT, body)
    eff = (find_dates(m.group(1)) or [None])[0] if m else None
    ed = re.search(r"ред\.\s*от\s*(\d{2}\.\d{2}\.\d{4})", body)
    edition = find_dates(ed.group(1))[0] if ed else None
    supplements = [{"clause": c, "doc_hint": h, "edition": edition}
                   for c, h in re.findall(r"п\.\s*(\d+(?:\.\d+)*)\s+(Регламент\w*)", body)]
    doc = {"number": number, "date": date, "valid_from": eff or date, "effective_from": eff,
           "subject": subject, "supplements": supplements,
           "kind_name": "Письмо" if kind == "letter" else "Служебная записка"}
    return doc, specs


ORD_NUM = {"первая": 1, "вторая": 2, "третья": 3, "четвертая": 4, "четвёртая": 4, "пятая": 5, "шестая": 6,
           "седьмая": 7, "восьмая": 8, "девятая": 9, "десятая": 10, "первый": 1, "второй": 2, "третий": 3,
           "четвертый": 4, "пятый": 5, "шестой": 6, "седьмой": 7, "восьмой": 8, "девятый": 9, "десятый": 10}
LAW_PART_RE = re.compile(r"^(\d+(?:\.\d+)?)\.\s+(\S.*)$")
LAW_POINT_RE = re.compile(r"^(\d+(?:\.\d+)?)\)\s+(\S.*)$")
LAW_HEAD_RE = re.compile(r"^Статья\s+(\d+(?:\.\d+)?)\.\s*(.*)$")
PLACEHOLDER_RE = re.compile(r"^(Часть|Пункт|Подпункт|Абзац)\s+(\S+)\s+(?:утратил\w*|исключен\w*)\s+силу\.?$", re.I)
EDITORIAL_RE = re.compile(r"^(?:Об?\s.{0,400}?\bсм\.\s+(?:постановлени|определени|письм|приказ|разъяснени)|См\.\s)", re.I)
NOTE_START_RE = re.compile(r"^(Часть|Части|Пункт|Пункты|Подпункт|Подпункты|Абзац|Абзацы|Статья|Статьи|"
                           r"Федеральным\s+законом|Федеральными\s+законами)\b")


def _is_law_note(ln: str) -> bool:
    return bool(NOTE_START_RE.match(ln) and len(ln) < 450 and not LAW_HEAD_RE.match(ln)
                and re.search(r"изменен|дополнен|внесен|изложен|утратил|признан|введен|исключен", ln)
                and re.search(r"Федеральн\w+\s+закон", ln))


def _render_child(ch: dict, bullet: bool) -> str:
    first = f"{ch['no']}) {ch['text']}" if ch["no"] else (("– " if bullet else "") + ch["text"])
    sub_bullet = ch["text"].endswith(":")
    return "\n".join([first] + [("– " if sub_bullet else "") + k["text"] for k in ch["kids"]])


def _child_notes(ch: dict) -> list:
    return list(ch["notes"]) + [n for k in ch["kids"] for n in k["notes"]]


def _unit_specs(u: dict, label: str, sub: str, art_notes: list) -> list[dict]:
    """Чанки одного структурного блока (часть/абзац-список). Блок режется по пунктам, заголовок повторяется."""
    head = (f"{u['no']}. {u['head']}" if u["no"] else u["head"]).strip()
    bullet = head.endswith(":")
    kids = [(_render_child(ch, bullet), ch) for ch in u["children"]]
    full = "\n".join(([head] if head else []) + [t for t, _ in kids])
    meta = {"clause": u["no"], "repealed": u["repealed"]}

    def mk(path, text, notes):
        return {"path": path, "text": text, "amended_notes": list(notes) + art_notes, **meta}

    all_notes = list(u["notes"]) + [n for _, ch in kids for n in _child_notes(ch)]
    if len(full) <= MAX_CHARS or not kids:
        return [mk(label, full, all_notes)]

    short_head = head if len(head) <= 300 else head[:300] + "…"
    frags: list[dict] = []
    cur = {"nodes": [], "texts": [], "notes": list(u["notes"])}

    def flush():
        if cur["texts"]:
            frags.append({"nodes": cur["nodes"], "text": "\n".join(([short_head] if short_head else []) + cur["texts"]),
                          "notes": cur["notes"], "sub": None})
        cur.update({"nodes": [], "texts": [], "notes": []})

    for t, ch in kids:
        room = MAX_CHARS - len(short_head) - 1
        if len(t) > room:  # один пункт сам по себе длинный: режем по его строкам, заголовок пункта повторяем
            flush()
            ch_head = f"{ch['no']}) {ch['text']}" if ch["no"] else ch["text"]
            sub_frags, buf, bn = [], [], list(ch["notes"])
            for k in ch["kids"]:
                piece = ("– " if ch["text"].endswith(":") else "") + k["text"]
                if buf and len(ch_head) + sum(len(x) + 1 for x in buf) + len(piece) > room:
                    sub_frags.append((buf, bn)); buf, bn = [], []
                buf.append(piece); bn = bn + k["notes"]
            sub_frags.append((buf, bn))
            for j, (buf, bn) in enumerate(sub_frags, 1):
                frags.append({"nodes": [ch], "text": "\n".join(([short_head] if short_head else []) + [ch_head] + buf),
                              "notes": bn, "sub": (j, len(sub_frags))})
            continue
        if cur["texts"] and sum(len(x) + 1 for x in cur["texts"]) + len(t) > room:
            flush()
        cur["nodes"].append(ch); cur["texts"].append(t); cur["notes"] += _child_notes(ch)
    flush()

    out = []
    for i, f in enumerate(frags, 1):
        nos = [n["no"] for n in f["nodes"] if n["no"]]
        if f["sub"]:
            path = f"{label} > {sub} {nos[0]}" if nos else label
            path += f" (фрагмент {f['sub'][0]}/{f['sub'][1]})"
        elif nos and len(nos) == len(f["nodes"]):
            path = f"{label} > {sub} {nos[0]}" + (f"–{nos[-1]}" if len(nos) > 1 else "")
        else:
            path = f"{label} (фрагмент {i}/{len(frags)})"
        out.append(mk(path, f["text"], f["notes"]))
    return out


def parse_law(lines, rel):
    src = lines[0].split(":", 1)[1].strip()
    url = export = None
    body_start = 1
    for i, l in enumerate(lines[1:6], 1):
        if l.startswith("URL:"):
            url = l.split(":", 1)[1].strip()
            body_start = i + 1
        elif l.startswith("Дата выгрузки:"):
            export = (find_dates(l) or [None])[0]
            body_start = i + 1
    body = lines[body_start:]

    am = re.search(r"Статья\s+(\d+(?:\.\d+)?)", src)
    art = am.group(1) if am else (re.search(r"ст[_\s]*(\d+)", os.path.basename(rel)) or [None, "?"])[1]
    code = re.search(r"\(([А-ЯЁ]{1,4}\s?РФ)\)", src)
    fz = re.search(r"N\s*(\d+-ФЗ)", src)
    if code:
        short = code.group(1)
    elif "Налоговый кодекс" in src:
        short = "НК РФ"
    elif fz:
        short = fz.group(1)
    else:
        short = os.path.basename(rel).split("_ст")[0].split("__")[-1]
    unit_label, sub_label = ("п.", "пп.") if short == "НК РФ" else ("ч.", "п.")

    units: list[dict] = []
    pending: list[dict] = []     # пометки, относящиеся к следующему за ними фрагменту
    article_notes: list[dict] = []
    doc_notes: list[str] = []
    cur = child = None
    heading_seen = False

    def new_unit(no, head, repealed=False, decl=None):
        u = {"no": no, "head": head, "notes": pending[:], "children": [], "repealed": repealed, "decl": decl,
             "group": no is None and head.endswith(":") and not repealed, "closed": False}
        pending.clear()
        units.append(u)
        return u

    def new_node(no, text):
        n = {"no": no, "text": text, "notes": pending[:], "kids": []}
        pending.clear()
        return n

    for ln in body:
        hm = LAW_HEAD_RE.match(ln)
        if hm and not heading_seen:
            heading_seen = True
            tail = hm.group(2).strip()
            if not (tail.endswith(".") or len(tail) > 150):
                continue
            ln = tail  # норма написана прямо в заголовке (как у МРОТ): обрабатываем как обычную строку
        if not heading_seen:
            if _is_law_note(ln) and ln.startswith("Статья"):
                article_notes.append({"text": ln, "date": (find_dates(ln) or [None])[0]})
            else:
                doc_notes.append(ln)
            continue
        pm = PLACEHOLDER_RE.match(ln)
        if pm:
            w = pm.group(2).lower().rstrip(".,")
            decl = ORD_NUM.get(w) or (int(w) if w.isdigit() else None)
            new_unit(None, ln, repealed=True, decl=decl)
            cur = child = None
            continue
        if EDITORIAL_RE.match(ln):
            pending.append({"text": ln, "date": None, "editorial": True})
            continue
        if _is_law_note(ln):
            note = {"text": ln, "date": (find_dates(ln) or [None])[0]}
            (article_notes if ln.startswith("Статья") else pending).append(note)
            continue
        part, point = LAW_PART_RE.match(ln), LAW_POINT_RE.match(ln)
        if part:
            cur = new_unit(part.group(1), part.group(2))
            cur["repealed"] = bool(re.match(r"Утратил\w*\s+силу", part.group(2)))
            child = None
        elif point:
            if cur is None or cur["closed"]:
                cur = new_unit(None, "")
                cur["group"] = True
            child = new_node(point.group(1), point.group(2))
            cur["children"].append(child)
            if cur["group"] and child["text"].endswith("."):
                cur["closed"] = True
        else:
            in_numbered = cur is not None and cur["no"] is not None
            in_group = cur is not None and cur["group"] and not cur["closed"]
            if in_numbered or in_group:
                if child is not None:
                    child["kids"].append(new_node(None, ln))
                else:
                    cur["children"].append(new_node(None, ln))
                if in_group and ln.endswith("."):
                    cur["closed"] = True
                    child = None
            else:
                cur = new_unit(None, ln)
                child = None

    # нумерация абзацев-частей в статьях без явных номеров (ТК): позиция блока, с поправкой по «Часть N утратила силу»
    pure_unnumbered = bool(units) and all(u["no"] is None for u in units)
    slot_no: dict[int, int | None] = {}
    if pure_unnumbered:
        offs = {s - u["decl"] for s, u in enumerate(units, 1) if u["decl"]}
        offset = next(iter(offs)) if len(offs) == 1 else (0 if not offs else None)
        for s, u in enumerate(units, 1):
            slot_no[id(u)] = None if offset is None else s - offset

    specs: list[dict] = []
    art_n = [dict(n) for n in article_notes]
    base = f"Статья {art}"
    renders = [_unit_specs(u, "", sub_label, art_n) for u in units]
    total = sum(len(s["text"]) for r in renders for s in r)
    if pure_unnumbered and total <= MAX_CHARS and not any(u["repealed"] for u in units):
        notes = [n for u in units for n in (u["notes"] + [x for ch in u["children"] for x in _child_notes(ch)])]
        text = "\n".join(s["text"] for r in renders for s in r)
        specs.append({"path": base, "text": text, "amended_notes": notes + art_n, "clause": None, "repealed": False})
    else:
        for s, u in enumerate(units, 1):
            if pure_unnumbered:
                n = slot_no[id(u)]
                label = (f"{base} > {unit_label} {n}" if n and n >= 1 else
                         f"{base} > вводный абзац" if n is not None else f"{base} > абз. {s}")
                u["no_disp"] = str(n) if n and n >= 1 else None
            else:
                label = f"{base} > {unit_label} {u['no']}" if u["no"] else f"{base} > абз. {s}"
            for sp in _unit_specs(u, label, sub_label, art_n):
                if pure_unnumbered and u.get("no_disp"):
                    sp["clause"] = u["no_disp"]
                specs.append(sp)

    status = "expired" if re.search(r"утратил\w*\s+сил", os.path.basename(rel), re.I) else "active"
    doc = {"short": short, "article": art, "law_source": src, "url": url, "export_date": export,
           "status": status, "doc_notes": doc_notes, "valid_from": None, "unit_label": unit_label}
    return doc, specs


def parse_other(lines):
    pre, secs = parse_numbered(lines[1:])
    if sum(len(s["items"]) for s in secs) >= 2:
        specs = ([{"path": "Шапка", "text": "\n".join([lines[0]] + pre)}] if pre else []) + numbered_specs(secs)
    else:
        specs = [{"path": f"абз. {i}", "text": l} for i, l in enumerate(lines, 1)]
    dates = find_dates(" ".join(lines[:4]))
    return {"title_raw": lines[0], "valid_from": dates[0] if dates else None}, specs


# --------------------------------------------------------------------------- #
# Файлы и zip
# --------------------------------------------------------------------------- #
def _fix_zip_name(info: zipfile.ZipInfo) -> str:
    name = info.filename
    if info.flag_bits & 0x800:
        return name
    for enc in ("utf-8", "cp866", "cp1251"):
        try:
            return name.encode("cp437").decode(enc)
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
    return name


def extract_zip(zpath: str, dest: str) -> str:
    dest = os.path.abspath(dest)
    with zipfile.ZipFile(zpath) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            target = os.path.abspath(os.path.join(dest, _fix_zip_name(info)))
            if not target.startswith(dest + os.sep):  # zip-slip
                continue
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with zf.open(info) as src, open(target, "wb") as out:
                out.write(src.read())
    return dest


def prepare_kb_dir(path: str) -> str:
    """Папка с базой, либо zip, либо DATA_DIR, внутри которого лежит knowledge-base.zip."""
    if os.path.isfile(path) and path.lower().endswith(".zip"):
        return extract_zip(path, tempfile.mkdtemp(prefix="kb_"))
    if os.path.isdir(path):
        for name in sorted(os.listdir(path)):
            if name.lower().startswith("knowledge-base") and name.lower().endswith(".zip"):
                return extract_zip(os.path.join(path, name), tempfile.mkdtemp(prefix="kb_"))
        return path
    raise FileNotFoundError(path)


def list_txt(root: str) -> list[str]:
    out = []
    for dp, _, fns in os.walk(root):
        for fn in fns:
            if fn.lower().endswith((".txt", ".md")):
                out.append(os.path.join(dp, fn))
    return sorted(out)


# --------------------------------------------------------------------------- #
# Сборка
# --------------------------------------------------------------------------- #
def parse_file(path: str, root: str):
    rel = os.path.relpath(path, root)
    lines = to_paragraphs(read_text(path))
    if not lines:
        return None
    lines, removed = strip_injections(lines)
    if not lines:
        return None
    kind = detect_kind(lines)
    if kind == "law":
        doc, specs = parse_law(lines, rel)
    elif kind == "contract":
        doc, specs = parse_contract(lines)
    elif kind == "addendum":
        doc, specs = parse_addendum(lines)
    elif kind == "regulation":
        doc, specs = parse_regulation(lines, rel)
    elif kind in ("letter", "memo"):
        doc, specs = parse_letter(lines, kind)
    else:
        doc, specs = parse_other(lines)
    doc.update({"file": rel.replace("\\", "/"), "kind": kind,
                "injection_detected": bool(removed), "removed_lines": removed,
                "full_text": "\n".join(lines),
                "source_group": rel.replace("\\", "/").split("/")[0] if "/" in rel.replace("\\", "/") else ""})
    doc.setdefault("status", "active")
    return doc, specs


def _finalize_corpus(items: list[tuple[dict, list[dict]]]) -> None:
    docs = [d for d, _ in items]
    # наша компания = самая частая сторона в договорах
    cnt = Counter(p["name"] for d in docs if d["kind"] in ("contract", "addendum") for p in d.get("parties", []))
    our = cnt.most_common(1)[0][0] if cnt else None

    for d, _ in items:
        k = d["kind"]
        if k in ("contract", "addendum"):
            others = [p["name"] for p in d.get("parties", []) if p["name"] != our]
            d["counterparty"] = others[0] if others else None
            d["our_company"] = our
        if k == "contract":
            cp = f" с {d['counterparty']}" if d.get("counterparty") else ""
            d["title"] = f"{d['kind_name']} № {d['number']}{cp} от {ru_date(d['date'])}"
            d["doc_id"] = f"contract:{d['number']}"
        elif k == "addendum":
            d["title"] = f"Дополнительное соглашение № {d['number']} к договору № {d['amends']} от {ru_date(d['date'])}"
            d["doc_id"] = f"addendum:{d['amends']}-{d['number']}"
        elif k == "regulation":
            d["title"] = f"{pretty_caps(d['title_raw'])} (ред. от {ru_date(d['edition_date'])})" if d["edition_date"] else pretty_caps(d["title_raw"])
            d["doc_id"] = f"regulation:{slug(d['family'], 40)}@{d['edition_date'] or 'na'}"
        elif k in ("letter", "memo"):
            d["title"] = f"{d['kind_name']} № {d['number']} от {ru_date(d['date'])} ({d['subject']})"
            d["doc_id"] = f"{k}:{d['number']}"
        elif k == "law":
            d["title"] = f"{d['short']}, ст. {d['article']}"
            d["doc_id"] = f"law:{slug(d['short'])}-ст{d['article']}"
        else:
            d["title"] = d["title_raw"]
            d["doc_id"] = "doc:" + hashlib.md5(d["file"].encode()).hexdigest()[:8]
    seen = Counter()
    for d in docs:  # уникальность doc_id
        seen[d["doc_id"]] += 1
        if seen[d["doc_id"]] > 1:
            d["doc_id"] += f"#{seen[d['doc_id']]}"

    # редакции регламентов: закрываем период предыдущей редакции
    fam: dict[str, list[dict]] = {}
    for d in docs:
        if d["kind"] == "regulation":
            fam.setdefault(d["family"], []).append(d)
    for ds in fam.values():
        ds.sort(key=lambda x: x["valid_from"] or "")
        for a, b in zip(ds, ds[1:]):
            if not a.get("valid_to") and b.get("valid_from"):
                a["valid_to"] = day_before(b["valid_from"])
            a["status"] = "expired"
        d["status"] = d["status"]

    by_id = {d["doc_id"]: (d, sp) for d, sp in items}
    contracts = {str(d["number"]).upper(): (d, sp) for d, sp in items if d["kind"] == "contract"}

    # допсоглашение -> договор
    for d, _ in items:
        if d["kind"] != "addendum":
            continue
        tgt = contracts.get(str(d["amends"]).upper())
        d["amends_doc_id"] = tgt[0]["doc_id"] if tgt else None
        if not tgt:
            continue
        tgt[0].setdefault("amended_by", []).append(d["doc_id"])
        for sp in tgt[1]:
            c = sp.get("clause")
            if c and c in d["amends_clauses"]:
                txt = f"Пункт изменён: {d['title']}"
                if c in d["new_clauses"]:
                    txt += f". Новая редакция: «{d['new_clauses'][c]}»"
                if d.get("effective_condition"):
                    txt += f". Условие применения: {d['effective_condition']}"
                sp.setdefault("notes", []).append({"from_doc": d["doc_id"], "text": txt})

    # письмо -> регламент
    regs = [(d, sp) for d, sp in items if d["kind"] == "regulation"]
    for d, _ in items:
        if d["kind"] not in ("letter", "memo"):
            continue
        for s in d.get("supplements", []):
            cands = [r for r in regs if s["edition"] and r[0]["edition_date"] == s["edition"]] or \
                    [r for r in regs if r[0]["status"] == "active"] or regs
            for rd, rsp in cands[:1]:
                for sp in rsp:
                    if sp.get("clause") == s["clause"]:
                        eff = f" Применяется с {ru_date(d['effective_from'])}." if d.get("effective_from") else ""
                        sp.setdefault("notes", []).append(
                            {"from_doc": d["doc_id"], "text": f"Дополнено: {d['title']}.{eff}"})
                        d["supplements_resolved"] = True


def _build_chunks(doc: dict, specs: list[dict]) -> list[dict]:
    out = []
    for sp in specs:
        pieces = split_long(sp["text"])
        for i, p in enumerate(pieces):
            path = sp["path"] + (f" (фрагмент {i + 1}/{len(pieces)})" if len(pieces) > 1 else "")
            notes = sp.get("notes", [])
            ctx = (sp.get("context", "") + "\n") if sp.get("context") else ""
            note_txt = "".join(f"\n[Примечание] {n['text']}" for n in notes)
            amended = sp.get("amended_notes", [])
            dates = [a["date"] for a in amended if a.get("date") and not a.get("editorial")]
            flags = []
            if doc.get("injection_detected"):
                flags.append("doc_had_injection")
            if sp.get("repealed"):
                flags.append("repealed")
            exp = doc.get("export_date")
            if exp and any(d > exp for d in dates):
                flags.append("future_amendment")  # изменение вступает в силу позже даты выгрузки базы
            out.append({
                "doc_id": doc["doc_id"], "doc_title": doc["title"], "doc_type": doc["kind"], "file": doc["file"],
                "status": "expired" if sp.get("repealed") else doc.get("status", "active"),
                "valid_from": doc.get("valid_from"), "valid_to": doc.get("valid_to"),
                "path": path, "clause": sp.get("clause"),
                "text": p, "notes": notes,
                "amended_notes": amended, "amended_from": max(dates) if dates else None, "as_of": exp,
                "text_for_index": f"{doc['title']} | {path}\n{ctx}{p}{note_txt}",
                "flags": flags,
            })
    return out


def parse_knowledge_base(path: str) -> dict:
    root = prepare_kb_dir(path)
    items, failed = [], []
    for fp in list_txt(root):
        try:
            r = parse_file(fp, root)
            if r:
                items.append(r)
            else:
                failed.append((fp, "пустой файл"))
        except Exception as e:  # парсер не должен падать на странном файле
            failed.append((fp, f"{type(e).__name__}: {e}"))
    _finalize_corpus(items)
    docs, chunks, used = [], [], Counter()
    for d, specs in items:
        cs = _build_chunks(d, specs)
        for c in cs:
            base = f"{d['doc_id']}::{slug(c['path'])}"
            used[base] += 1
            c["chunk_id"] = base if used[base] == 1 else f"{base}~{used[base]}"
        d["n_chunks"] = len(cs)
        d["chunk_chars"] = sum(len(c["text"]) for c in cs)
        d["source_chars"] = len(d["full_text"])
        docs.append(d)
        chunks.extend(cs)
    kb = {"parser_version": PARSER_VERSION, "docs": docs, "chunks": chunks, "failed": failed,
          "fingerprint": hashlib.md5("".join(c["text"] for c in chunks).encode()).hexdigest()}
    kb["report"] = validate(kb)
    return kb


# --------------------------------------------------------------------------- #
# Утилиты для пайплайна
# --------------------------------------------------------------------------- #
def select_valid(chunks: list[dict], as_of: str | None) -> list[dict]:
    """Чанки, действовавшие на дату as_of (ISO). Без даты возвращает всё."""
    if not as_of:
        return chunks
    res = []
    for c in chunks:
        if c["valid_from"] and as_of < c["valid_from"]:
            continue
        if c["valid_to"] and as_of > c["valid_to"]:
            continue
        res.append(c)
    return res


def format_for_context(c: dict) -> str:
    lines = [f"[{c['doc_title']} | {c['path']}]"]
    if c.get("as_of"):
        lines.append(f"(текст закона по состоянию на {ru_date(c['as_of'])})")
    if c["status"] == "expired":
        vt = f" (действовала до {ru_date(c['valid_to'])})" if c.get("valid_to") else ""
        lines.append(f"(!) Редакция/норма утратила силу{vt}")
    lines.append(c["text"])
    for n in c.get("notes", []):
        lines.append(f"Примечание: {n['text']}")
    seen = set()
    for a in c.get("amended_notes", []):
        if a["text"] in seen:
            continue
        seen.add(a["text"])
        if a.get("editorial"):
            lines.append(f"Комментарий (не норма): {a['text']}")
        else:
            later = " (дата позже даты выгрузки базы)" if a.get("date") and c.get("as_of") and a["date"] > c["as_of"] else ""
            lines.append(f"Пометка об изменении{later}: {a['text']}")
    return "\n".join(lines)


def validate(kb: dict) -> list[str]:
    """Контрольные проверки парсера. Пустой список = замечаний нет."""
    w = []
    for fp, why in kb["failed"]:
        w.append(f"НЕ РАЗОБРАН: {fp} ({why})")
    for d in kb["docs"]:
        name = d["file"]
        if d["n_chunks"] == 0:
            w.append(f"{name}: 0 чанков")
        cov = d["chunk_chars"] / max(d["source_chars"], 1)
        if cov < 0.7 and d["kind"] != "law":
            w.append(f"{name}: покрытие текста {cov:.0%} (часть текста не попала в чанки)")
        if d["kind"] == "other":
            w.append(f"{name}: тип не распознан, разобран как 'other'")
        if d["kind"] == "contract" and not (d.get("number") and d.get("date")):
            w.append(f"{name}: не найден номер или дата договора")
        if d["kind"] == "contract" and not d.get("counterparty"):
            w.append(f"{name}: не найден контрагент")
        if d["kind"] == "addendum" and not d.get("amends_doc_id"):
            w.append(f"{name}: допсоглашение не связано с договором № {d.get('amends')}")
        if d["kind"] == "regulation" and not d.get("valid_from"):
            w.append(f"{name}: у регламента не определена дата редакции")
        if d["kind"] == "law" and d.get("article") in (None, "?"):
            w.append(f"{name}: не найден номер статьи")
        if d["kind"] in ("letter", "memo") and not d.get("number"):
            w.append(f"{name}: не найден номер письма/записки")
        if d["kind"] == "letter" and d.get("supplements") and not d.get("supplements_resolved"):
            w.append(f"{name}: ссылка на пункт регламента не привязана")
        if d.get("injection_detected"):
            w.append(f"ИНЪЕКЦИЯ вырезана в {name}: {d['removed_lines']}")
    return w


def _main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 1
    out = argv[argv.index("--out") + 1] if "--out" in argv else None
    kb = parse_knowledge_base(argv[0])
    print(f"Документов: {len(kb['docs'])}, чанков: {len(kb['chunks'])}, отпечаток: {kb['fingerprint'][:10]}\n")
    for d in kb["docs"]:
        extra = []
        if d.get("valid_from") or d.get("valid_to"):
            extra.append(f"{d.get('valid_from') or '…'} → {d.get('valid_to') or '…'}")
        print(f"  [{d['kind']:10}] {d['status']:8} чанков={d['n_chunks']:2}  {d['title']}  {' '.join(extra)}")
    print("\nПроверки:")
    for line in kb["report"] or ["замечаний нет"]:
        print("  -", line)
    if out:
        with open(out, "w", encoding="utf-8") as f:
            for c in kb["chunks"]:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        print(f"\nЧанки записаны в {out}")
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
