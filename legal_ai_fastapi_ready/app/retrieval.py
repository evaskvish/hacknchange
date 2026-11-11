"""Lexical ranking over overlapping passages of the case corpus."""
import math
import re
from collections import Counter
from dataclasses import dataclass

WORD_RE = re.compile(r"[0-9a-zа-я]+", re.IGNORECASE)


def words(text: str) -> list[str]:
    terms = WORD_RE.findall(text.lower().replace("ё", "е"))
    # Нормализуем распространённые русские окончания, сохраняя короткие
    # идентификаторы, номера пунктов и исходную форму для точного поиска.
    stems = [re.sub(r"(иями|ами|ями|ого|ему|ому|ыми|ими|ая|ое|ые|ой|ый|ей|ом|ам|ов|ах|ях|[ауыеиюя])$", "", term)
             for term in terms if len(term) >= 5]
    return terms + ["~" + stem for stem in stems if len(stem) >= 4]


@dataclass(frozen=True)
class Passage:
    name: str
    heading: str
    text: str


def split_document(name: str, text: str) -> list[Passage]:
    heading = "\n".join(text.splitlines()[:8])[:650]
    passages = []
    start = 0
    while start < len(text):
        end = min(start + 1650, len(text))
        if end < len(text):
            boundary = text.rfind("\n", start + 900, end)
            if boundary >= 0:
                end = boundary + 1
        passages.append(Passage(name, heading, text[start:end].strip()))
        if end == len(text):
            break
        next_line = text.find("\n", end - 360, end - 120)
        start = next_line + 1 if next_line >= 0 else end - 300
    return passages


class SearchIndex:
    def __init__(self, documents: list[tuple[str, str]]) -> None:
        self.passages = [p for name, text in documents for p in split_document(name, text)]
        self.counts = [Counter(words(p.text)) for p in self.passages]
        self.titles = [set(words(p.name + " " + p.heading)) for p in self.passages]
        self.lengths = [sum(row.values()) for row in self.counts]
        self.average = max(1, sum(self.lengths) / len(self.lengths))
        frequency = Counter(term for row in self.counts for term in row)
        self.idf = {term: math.log1p((len(self.passages) - count + 0.5) / (count + 0.5))
                    for term, count in frequency.items()}

    def search(self, current: str, history: str) -> list[Passage]:
        query = dict.fromkeys(words(history), 0.30)
        query.update(dict.fromkeys(words(current), 1.0))
        scores = []
        for i, row in enumerate(self.counts):
            length_norm = 0.45 + 0.75 * self.lengths[i] / self.average
            score = sum(
                weight * self.idf.get(term, 0.0)
                * (2.2 * row[term] / (row[term] + length_norm)
                   + (0.45 if term in self.titles[i] else 0.0))
                for term, weight in query.items()
            )
            scores.append(score)
        ranked = sorted(range(len(scores)), key=lambda i: -scores[i])
        selected = []
        per_document = Counter()
        for i in ranked:
            passage = self.passages[i]
            if scores[i] > 0 and per_document[passage.name] < 3:
                selected.append(passage)
                per_document[passage.name] += 1
            if len(selected) == 12:
                break
        return selected


