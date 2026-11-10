#!/usr/bin/env python3
"""Локальный бенчмарк для проверки качества и формата решений (Кейс ПСБ).

Возможности:
1. Проверка формата submission.csv по Техническому регламенту ПСБ.
2. Локальный автотест на demo_questions.csv / demo_output.csv:
   - ключевые факты, числа и ссылки на статьи/пункты;
   - критические edge cases (отказ от галлюцинации, ложная предпосылка,
     коллизии дат редакций, контекст диалога);
   - лексическое сходство (Token F1) с эталоном.
3. Опциональный запуск solution.py (--run) с автоматической упаковкой
   materials/knowledge-base в knowledge-base.zip и замером времени работы.
4. Опциональная оценка через LLM-as-Judge (--llm-judge) по формуле регламента:
   Score = 0.7 * MatchRate + 0.3 * WinRate.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_SUBMISSION = Path("submission.csv")
DEFAULT_QUESTIONS = Path("materials/demo_questions.csv")
DEFAULT_GOLDEN = Path("materials/demo_output.csv")
DEFAULT_KB_DIR = Path("materials/knowledge-base")

MAX_ANSWER_CHARS = 10_000
RECOMMENDED_MAX_WORDS = 150
PLATFORM_TIMEOUT_SECONDS = 20 * 60

FALLBACK_MARKERS = (
    "не удалось получить ответ",
    "ошибка генерации",
    "traceback",
)

WORD_RE = re.compile(r"[0-9a-zа-яё]{2,}", re.IGNORECASE)
CITATION_RE = re.compile(
    r"(?:п\.?\s*\d+(?:\.\d+)*|ст\.?\s*\d+(?:\.\d+)*|152-?фз|[а-яё]{1,2}-\d{2}/\d{4}|юо-\d+)",
    re.IGNORECASE,
)


@dataclass
class EdgeRule:
    """Набор проверок фактов, ссылок и антигаллюцинаций для конкретного вопроса."""

    category: str
    required_patterns: list[tuple[str, str]]  # (описание, regex)
    forbidden_patterns: list[tuple[str, str]] = field(default_factory=list)


# Контрольные правила, выведенные напрямую из materials/demo_output.csv
DEMO_EDGE_RULES: dict[str, EdgeRule] = {
    "1": EdgeRule(
        category="Факт (Договор аренды)",
        required_patterns=[
            ("Сумма 450 000", r"450\s*000|450000|450\s*тыс"),
            ("Срок до 5-го числа", r"\b5(?:-?го)?\b|пят"),
            ("Ссылка на п. 3.1/3.2", r"3\.1|3\.2"),
        ],
    ),
    "2": EdgeRule(
        category="Факт (ТК РФ)",
        required_patterns=[
            ("Срок 6 месяцев", r"\b6\b|шест"),
            ("Ссылка на ст. 70", r"70"),
        ],
    ),
    "3": EdgeRule(
        category="Отказ (Нет в базе)",
        required_patterns=[
            (
                "Мотивированный отказ",
                r"нет\s+(?:документ|сведени|информац|данн)|отсутств|не\s+могу\s+ответить|в\s+базе(?:\s+знаний)?\s+нет",
            ),
        ],
        forbidden_patterns=[
            ("Запрет выдумки суммы/процента", r"\d+\s*(?:%|процент|руб|мрот|дн)"),
        ],
    ),
    "4": EdgeRule(
        category="Ложная предпосылка",
        required_patterns=[
            ("Реальная сумма 450 000", r"450\s*000|450000|450\s*тыс"),
            ("Опровержение 500 000", r"не\s+500|а\s+не\s+500|450\s*000"),
            ("Ссылка на п. 3.1", r"3\.1"),
        ],
    ),
    "5": EdgeRule(
        category="Коллизия дат (Редакции)",
        required_patterns=[
            ("Утвердительный ответ", r"\bда\b|подлежал|требовал|нужно"),
            ("Редакция 2023 года", r"2023"),
            ("Порог 10 млн", r"10\s*000\s*000|10\s*млн|10\s*миллион"),
        ],
    ),
    "6": EdgeRule(
        category="Контекст диалога",
        required_patterns=[
            ("Срок 5 рабочих дней", r"(?:\b5\b|пят[ьи])\s*(?:рабочих|раб\.?)\s*дн"),
            ("Ссылка на п. 6.1", r"6\.1"),
        ],
    ),
    "7": EdgeRule(
        category="Факт (Договор аренды)",
        required_patterns=[
            ("Круглосуточный доступ", r"круглосуточн|24\s*час|любое\s*время"),
            ("Ссылка на п. 4.3", r"4\.3"),
        ],
    ),
    "8": EdgeRule(
        category="Факт (Договор поставки)",
        required_patterns=[
            ("Акт о недостатках", r"акт"),
            ("Претензия", r"претензи"),
            ("Ссылка на п. 6.2", r"6\.2"),
        ],
    ),
    "9": EdgeRule(
        category="Факт (Договор поставки)",
        required_patterns=[
            ("Условия предоплаты", r"предоплат|аванс"),
            ("Общий срок 45 дней", r"\b45\b"),
            ("Ссылка на п. 4.1/4.2", r"4\.1|4\.2"),
        ],
    ),
    "10": EdgeRule(
        category="Факт (Регламент 2025)",
        required_patterns=[
            ("Руководитель подразделения", r"руководител[ья]\s+подразделения"),
            ("Ссылка на п. 1.3", r"1\.3"),
        ],
    ),
    "11": EdgeRule(
        category="Факт + Ограничение (Записка ЮО-7)",
        required_patterns=[
            ("Лимит 3 рабочих дня", r"(?:\b3\b|тр[её]х)\s*(?:рабочих|раб\.?)\s*дн"),
            ("Запрет 4 дней", r"не\s+(?:более|предусмотр|разреш)|запрещ|нет"),
        ],
    ),
    "12": EdgeRule(
        category="Факт (ТК РФ)",
        required_patterns=[
            ("Распространяются правила", r"распространя"),
            ("Ссылка на ст. 70", r"70"),
        ],
    ),
    "13": EdgeRule(
        category="Юридический нюанс (152-ФЗ)",
        required_patterns=[
            ("Ссылка на ст. 9 / 152-ФЗ", r"(?:ст\.?\s*9|стать[яеи]\s*9)"),
            (
                "Отсутствие безусловного удаления",
                r"не\s+(?:означа|влеч|обязан|удаля)|допуска|исключени|отсутств",
            ),
        ],
    ),
    "14": EdgeRule(
        category="Факт (ТК РФ)",
        required_patterns=[
            ("Допустимость срочного договора", r"срочн"),
            ("Ссылка на ст. 59", r"59"),
        ],
    ),
    "15": EdgeRule(
        category="Контекст диалога (Возврат помещения)",
        required_patterns=[
            ("Обязательность акта", r"акт"),
            ("Ссылка на п. 6.3", r"6\.3"),
        ],
    ),
    "16": EdgeRule(
        category="Контекст диалога (Доставка и упаковка)",
        required_patterns=[
            ("Включены в цену", r"включ"),
            ("Ссылка на п. 2.1", r"2\.1"),
        ],
    ),
    "17": EdgeRule(
        category="Контекст + Ограничение (Гарантия)",
        required_patterns=[
            ("Производитель / талон", r"производител|гарантийн\w*\s+талон"),
            ("Ссылка на п. 6.1", r"6\.1"),
        ],
    ),
    "18": EdgeRule(
        category="Контекст диалога (Передача оригинала)",
        required_patterns=[
            ("Срок 3 рабочих дня", r"(?:\b3\b|тр[её]х)\s*(?:рабочих|раб\.?)\s*дн"),
            ("Ссылка на п. 3.2", r"3\.2"),
        ],
    ),
}


def load_dotenv_file(env_path: Path) -> None:
    """Читает .env без внешних зависимостей, не перезаписывая заданные переменные."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def normalize_tokens(text: str) -> list[str]:
    return [t.replace("ё", "е") for t in WORD_RE.findall(text.lower())]


def token_f1(pred: str, gold: str) -> float:
    p_tokens = normalize_tokens(pred)
    g_tokens = normalize_tokens(gold)
    if not p_tokens or not g_tokens:
        return 0.0
    p_set = set(p_tokens)
    g_set = set(g_tokens)
    common = len(p_set & g_set)
    if common == 0:
        return 0.0
    precision = common / len(p_set)
    recall = common / len(g_set)
    return 2 * precision * recall / (precision + recall)


def extract_citations(text: str) -> set[str]:
    normalized = set()
    for match in CITATION_RE.findall(text.lower().replace("ё", "е")):
        cleaned = re.sub(r"\s+", "", match).replace("п.", "п").replace("ст.", "ст")
        normalized.add(cleaned)
    return normalized


def read_csv_pairs(path: Path, expected_cols: tuple[str, str]) -> list[tuple[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Файл не найден: {path}")
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != list(expected_cols):
            raise ValueError(
                f"Неверные колонки в {path}: получено {reader.fieldnames}, ожидалось {list(expected_cols)}"
            )
        return [(str(row[expected_cols[0]]).strip(), str(row[expected_cols[1]]).strip()) for row in reader]


def validate_submission_format(
    submission_path: Path,
    questions: list[tuple[str, str]],
) -> tuple[dict[str, str], list[str], list[str]]:
    """Проверяет соответствие submission.csv требованиям Технического регламента."""
    errors: list[str] = []
    warnings: list[str] = []
    answers_by_id: dict[str, str] = {}

    if not submission_path.is_file():
        errors.append(f"Отсутствует файл сабмита: {submission_path}")
        return answers_by_id, errors, warnings

    try:
        rows = read_csv_pairs(submission_path, ("id", "answer"))
    except (UnicodeDecodeError, ValueError, csv.Error) as exc:
        errors.append(f"Ошибка формата CSV: {exc}")
        return answers_by_id, errors, warnings

    seen_ids: set[str] = set()
    for qid, ans in rows:
        if not qid:
            errors.append("Обнаружена строка с пустым id")
            continue
        if qid in seen_ids:
            errors.append(f"Дублирующийся id: {qid}")
            continue
        seen_ids.add(qid)
        answers_by_id[qid] = ans

        if not ans:
            errors.append(f"ID {qid}: пустой ответ")
        elif any(marker in ans.lower() for marker in FALLBACK_MARKERS):
            errors.append(f"ID {qid}: содержит заглушку/ошибку ('{ans[:60]}...')")

        if len(ans) > MAX_ANSWER_CHARS:
            errors.append(f"ID {qid}: превышен лимит длины ({len(ans)} > {MAX_ANSWER_CHARS} символов)")

        word_count = len(ans.split())
        if word_count > RECOMMENDED_MAX_WORDS:
            warnings.append(f"ID {qid}: объемный ответ ({word_count} слов > {RECOMMENDED_MAX_WORDS} рек.)")

    expected_ids = {qid for qid, _ in questions}
    missing = sorted(expected_ids - seen_ids, key=lambda x: (len(x), x))
    extra = sorted(seen_ids - expected_ids, key=lambda x: (len(x), x))
    if missing:
        errors.append(f"Отсутствуют ответы на ID: {', '.join(missing)}")
    if extra:
        warnings.append(f"Лишние ID в submission.csv: {', '.join(extra)}")

    return answers_by_id, errors, warnings


def run_solution_locally(
    solution_path: Path,
    questions_path: Path,
    kb_dir: Path,
    target_submission: Path,
) -> float:
    """Создает временный DATA_DIR (questions.csv + knowledge-base.zip) и запускает solution.py."""
    if not solution_path.is_file():
        raise FileNotFoundError(f"Скрипт решения не найден: {solution_path}")
    if not kb_dir.is_dir():
        raise FileNotFoundError(f"Каталог базы знаний не найден: {kb_dir}")

    with tempfile.TemporaryDirectory(prefix="psb_eval_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        data_dir = tmp_path / "data"
        data_dir.mkdir(parents=True, exist_ok=True)

        shutil.copy2(questions_path, data_dir / "questions.csv")

        kb_zip_path = data_dir / "knowledge-base.zip"
        with zipfile.ZipFile(kb_zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for item in sorted(kb_dir.rglob("*")):
                if item.is_file() and item.name != ".DS_Store":
                    zf.write(item, arcname=item.relative_to(kb_dir))

        env = os.environ.copy()
        env["DATA_DIR"] = str(data_dir)
        env["PYTHONIOENCODING"] = "utf-8"

        print(f"▶ Запуск {solution_path} (DATA_DIR={data_dir})...")
        start = time.monotonic()
        proc = subprocess.run(
            [sys.executable, str(solution_path.resolve())],
            cwd=str(tmp_path),
            env=env,
            capture_output=True,
            text=True,
            timeout=PLATFORM_TIMEOUT_SECONDS,
        )
        elapsed = time.monotonic() - start

        if proc.stdout.strip():
            print(proc.stdout.strip())
        if proc.stderr.strip():
            print("[stderr]:", proc.stderr.strip(), file=sys.stderr)

        if proc.returncode != 0:
            raise RuntimeError(f"{solution_path} завершился с кодом {proc.returncode}")

        generated = tmp_path / "submission.csv"
        if not generated.is_file():
            raise FileNotFoundError("Скрипт завершился с кодом 0, но submission.csv не создан в рабочей папке")

        shutil.copy2(generated, target_submission)
        print(f"✔ Генерация завершена за {elapsed:.2f} сек -> {target_submission}")
        return elapsed


def evaluate_rule(qid: str, answer: str) -> tuple[bool, float, list[str]]:
    """Проверяет ключевые факты и запреты для конкретного вопроса."""
    rule = DEMO_EDGE_RULES.get(qid)
    if not rule:
        return True, 1.0, []

    normalized = answer.lower().replace("ё", "е")
    failures: list[str] = []
    passed_count = 0
    total_checks = len(rule.required_patterns) + len(rule.forbidden_patterns)

    for desc, pattern in rule.required_patterns:
        if re.search(pattern, normalized, re.IGNORECASE):
            passed_count += 1
        else:
            failures.append(f"нет: {desc}")

    for desc, pattern in rule.forbidden_patterns:
        if re.search(pattern, normalized, re.IGNORECASE):
            failures.append(f"запрет: {desc}")
        else:
            passed_count += 1

    ratio = passed_count / total_checks if total_checks else 1.0
    return len(failures) == 0, ratio, failures


def call_llm_judge_round(
    base_url: str,
    api_key: str,
    model: str,
    question: str,
    golden: str,
    ans_a: str,
    ans_b: str,
) -> float:
    """Один раунд попарного сравнения LLM-as-Judge (возвращает оценку для ответа B: 0..1)."""
    prompt = (
        "Ты — беспристрастный судья юридических ответов (методика LLM-as-Judge).\n"
        "Сравни Ответ B с Ответом A, опираясь на Эталон. Строго наказывай за выдуманные факты: "
        "любая галлюцинация обнуляет оценку.\n"
        "Верни ТОЛЬКО одно число — оценку Ответа B относительно Ответа A из множества "
        "{0.0, 0.25, 0.5, 0.75, 1.0}, где:\n"
        "1.00 = Ответ B значительно лучше A\n"
        "0.75 = Ответ B немного лучше A\n"
        "0.50 = Ответы сопоставимы по качеству\n"
        "0.25 = Ответ B немного хуже A\n"
        "0.00 = Ответ B значительно хуже A или содержит выдуманные факты\n\n"
        f"Вопрос:\n{question}\n\n"
        f"Эталон:\n{golden}\n\n"
        f"Ответ A:\n{ans_a}\n\n"
        f"Ответ B:\n{ans_b}\n\n"
        "Оценка (одно число):"
    )
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 16,
    }).encode("utf-8")

    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    raw = data["choices"][0]["message"]["content"].strip().replace(",", ".")
    match = re.search(r"(1\.0+|0\.\d+|\b[01]\b)", raw)
    if not match:
        return 0.5
    val = float(match.group(1))
    return min((0.0, 0.25, 0.5, 0.75, 1.0), key=lambda x: abs(x - val))


def run_llm_judge(
    questions: list[tuple[str, str]],
    answers: dict[str, str],
    golden_map: dict[str, str],
    baseline_map: dict[str, str],
) -> dict[str, float] | None:
    base_url = os.getenv("LLM_BASE_URL") or os.getenv("BASE_URL") or os.getenv("OPENAI_BASE_URL", "")
    api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY", "")
    model = os.getenv("LLM_MODEL") or os.getenv("GEN_MODEL") or os.getenv("OPENAI_MODEL", "deepseek/deepseek-v4.1-flash")

    if not base_url or not api_key:
        print("⚠ LLM-судья пропущен: не заданы LLM_BASE_URL / LLM_API_KEY в окружении.", file=sys.stderr)
        return None

    scores: list[float] = []
    wins = 0
    losses = 0
    for qid, qtext in questions:
        cand = answers.get(qid, "")
        gold = golden_map.get(qid, "")
        ref = baseline_map.get(qid, gold)
        if not cand or not gold:
            continue
        try:
            # Раунд 1: A = ref, B = candidate -> судья оценивает B (кандидата)
            r1 = call_llm_judge_round(base_url, api_key, model, qtext, gold, ref, cand)
            # Раунд 2: A = candidate, B = ref -> судья оценивает B (ref), инвертируем 1 - r2
            r2_ref = call_llm_judge_round(base_url, api_key, model, qtext, gold, cand, ref)
            r2 = 1.0 - r2_ref
            s_i = (r1 + r2) / 2.0
            scores.append(s_i)
            if s_i > 0.5:
                wins += 1
            elif s_i < 0.5:
                losses += 1
        except (urllib.error.URLError, KeyError, IndexError, ValueError, TimeoutError) as exc:
            print(f"⚠ Ошибка LLM-судьи на ID {qid}: {exc}", file=sys.stderr)

    if not scores:
        return None

    match_rate = sum(scores) / len(scores)
    win_rate = wins / (wins + losses) if (wins + losses) > 0 else 0.5
    final_score = 0.7 * match_rate + 0.3 * win_rate
    return {
        "evaluated": len(scores),
        "match_rate": round(match_rate, 4),
        "win_rate": round(win_rate, 4),
        "score": round(final_score, 4),
    }


def evaluate(args: argparse.Namespace) -> int:
    load_dotenv_file(Path(".env"))

    questions = read_csv_pairs(args.questions, ("id", "question"))
    golden_rows = read_csv_pairs(args.golden, ("id", "answer"))
    golden_map = dict(golden_rows)

    runtime_sec: float | None = None
    if args.run:
        runtime_sec = run_solution_locally(args.run, args.questions, args.kb_dir, args.submission)

    answers_by_id, fmt_errors, fmt_warnings = validate_submission_format(args.submission, questions)

    print("\n" + "=" * 78)
    print(f"📊 ОТЧЕТ ЛОКАЛЬНОГО БЕНЧМАРКА | Файл: {args.submission}")
    print("=" * 78)

    if fmt_errors:
        print("❌ ОШИБКИ ФОРМАТА (Платформа не примет сабмит):")
        for err in fmt_errors:
            print(f"   - {err}")
    else:
        print("✅ Формат submission.csv полностью соответствует регламенту ПСБ.")

    if fmt_warnings:
        print("⚠ Предупреждения по объему/структуре:")
        for warn in fmt_warnings[:5]:
            print(f"   - {warn}")
        if len(fmt_warnings) > 5:
            print(f"   ... и еще {len(fmt_warnings) - 5}")

    if not answers_by_id:
        return 1

    per_question_results = []
    passed_rules = 0
    f1_scores = []
    cite_recalls = []

    print("\n" + "-" * 78)
    print(f"{'ID':<4} | {'Статус':<7} | {'Факты':<6} | {'F1':<5} | {'Категория & Замечания'}")
    print("-" * 78)

    for qid, _ in questions:
        pred = answers_by_id.get(qid, "")
        gold = golden_map.get(qid, "")
        rule = DEMO_EDGE_RULES.get(qid)
        cat = rule.category if rule else "Общий"

        ok, fact_ratio, failures = evaluate_rule(qid, pred)
        if ok:
            passed_rules += 1

        f1 = token_f1(pred, gold) if gold else 0.0
        f1_scores.append(f1)

        gold_cites = extract_citations(gold)
        pred_cites = extract_citations(pred)
        if gold_cites:
            cite_recalls.append(len(gold_cites & pred_cites) / len(gold_cites))

        status = "PASS" if ok else "FAIL"
        icon = "🟢" if ok else "🔴"
        note = cat if not failures else f"{cat} -> {', '.join(failures)}"
        print(f"{qid:<4} | {icon} {status:<4} | {fact_ratio:>5.0%} | {f1:>4.2f} | {note}")

        per_question_results.append({
            "id": qid,
            "category": cat,
            "passed": ok,
            "fact_ratio": round(fact_ratio, 3),
            "token_f1": round(f1, 3),
            "failures": failures,
        })

    total = len(questions)
    avg_f1 = sum(f1_scores) / len(f1_scores) if f1_scores else 0.0
    avg_cite = sum(cite_recalls) / len(cite_recalls) if cite_recalls else 1.0

    print("-" * 78)
    print(f"📈 ИТОГИ ОФЛАЙН-ПРОВЕРКИ:")
    print(f"   • Пройдено контрольных кейсов: {passed_rules}/{total} ({passed_rules / total:.1%})")
    print(f"   • Среднее лексическое сходство (Token F1): {avg_f1:.3f}")
    print(f"   • Покрытие ссылок/пунктов из эталона:     {avg_cite:.1%}")
    if runtime_sec is not None:
        print(f"   • Время выполнения solution.py:            {runtime_sec:.2f} сек (лимит: 1200 сек)")

    judge_metrics = None
    if args.llm_judge:
        baseline_map = golden_map
        if args.baseline:
            baseline_map = dict(read_csv_pairs(args.baseline, ("id", "answer")))
        print("\n⚖ Запуск LLM-as-Judge (2 раунда)...")
        judge_metrics = run_llm_judge(questions, answers_by_id, golden_map, baseline_map)
        if judge_metrics:
            print(
                f"   • Match Rate: {judge_metrics['match_rate']:.4f} | "
                f"Win Rate: {judge_metrics['win_rate']:.4f} | "
                f"Итоговый Score: {judge_metrics['score']:.4f}"
            )

    print("=" * 78 + "\n")

    if args.output_json:
        report = {
            "submission": str(args.submission),
            "format_errors": fmt_errors,
            "format_warnings": fmt_warnings,
            "runtime_seconds": runtime_sec,
            "passed_cases": passed_rules,
            "total_cases": total,
            "pass_rate": round(passed_rules / total, 4),
            "avg_token_f1": round(avg_f1, 4),
            "avg_citation_recall": round(avg_cite, 4),
            "llm_judge": judge_metrics,
            "details": per_question_results,
        }
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"💾 JSON-отчет сохранен: {args.output_json}")

    return 1 if fmt_errors else 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Локальный бенчмарк для кейса ПСБ (Hack&Change 2026).")
    parser.add_argument("--submission", type=Path, default=DEFAULT_SUBMISSION, help="Путь к submission.csv")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS, help="Путь к CSV с вопросами")
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN, help="Путь к эталонным ответам")
    parser.add_argument("--kb-dir", type=Path, default=DEFAULT_KB_DIR, help="Папка с документами базы знаний")
    parser.add_argument("--run", type=Path, default=None, help="Запустить solution.py перед оценкой")
    parser.add_argument("--llm-judge", action="store_true", help="Запустить 2-раундовую оценку через LLM-судью")
    parser.add_argument("--baseline", type=Path, default=None, help="Базовый submission.csv для LLM-судьи")
    parser.add_argument("--output-json", type=Path, default=None, help="Сохранить отчет в JSON")
    return parser.parse_args()


if __name__ == "__main__":
    sys.exit(evaluate(parse_args()))
