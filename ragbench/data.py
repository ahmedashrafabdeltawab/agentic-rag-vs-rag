"""Questions that need 1, 2, 3 or 4 lookups, all over one shared corpus (MuSiQue)."""

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW = DATA_DIR / "musique_dev.jsonl"
URL = "https://huggingface.co/datasets/dgslibisey/MuSiQue/resolve/main/musique_ans_v1.0_dev.jsonl"


@dataclass(frozen=True)
class Passage:
    title: str
    text: str


@dataclass(frozen=True)
class Question:
    id: str
    text: str
    answers: tuple[str, ...]
    hops: int
    support: tuple[int, ...]  # corpus rows holding the facts needed


def download() -> None:
    import httpx

    DATA_DIR.mkdir(exist_ok=True)
    with httpx.stream("GET", URL, follow_redirects=True, timeout=60) as reply:
        reply.raise_for_status()
        with open(RAW, "wb") as file:
            for chunk in reply.iter_bytes():
                file.write(chunk)


def build_corpus(rows: list[dict]) -> dict[Passage, int]:
    corpus: dict[Passage, int] = {}
    for row in rows:
        for p in row["paragraphs"]:
            corpus.setdefault(Passage(p["title"], p["paragraph_text"]), len(corpus))
    return corpus


def multi_hop(row: dict, corpus: dict[Passage, int]) -> Question:
    support = tuple(
        corpus[Passage(p["title"], p["paragraph_text"])]
        for p in row["paragraphs"]
        if p["is_supporting"]
    )
    return Question(
        id=row["id"],
        text=row["question"],
        answers=(row["answer"], *row["answer_aliases"]),
        hops=int(row["id"][0]),
        support=support,
    )


def single_hop(row: dict, corpus: dict[Passage, int]) -> Question | None:
    """The first step of a multi-hop question, when it reads as a real question.

    Some steps are only relation templates such as "Green >> performer".
    """
    step = row["question_decomposition"][0]
    if ">>" in step["question"] or "#" in step["question"]:
        return None
    p = row["paragraphs"][step["paragraph_support_idx"]]
    return Question(
        id=f"1hop__{step['id']}",
        text=step["question"],
        answers=(step["answer"],),
        hops=1,
        support=(corpus[Passage(p["title"], p["paragraph_text"])],),
    )


def sample_questions(
    rows: list[dict], corpus: dict[Passage, int], per_level: int, seed: int
) -> list[Question]:
    rng = random.Random(seed)
    rows = rng.sample(rows, len(rows))
    chosen: dict[int, list[Question]] = {1: [], 2: [], 3: [], 4: []}
    used_for_single = set()
    seen_text = set()
    for row in rows:
        if len(chosen[1]) == per_level:
            break
        question = single_hop(row, corpus)
        if question and question.text.lower() not in seen_text:
            chosen[1].append(question)
            seen_text.add(question.text.lower())
            used_for_single.add(row["id"])
    for row in rows:
        level = chosen[int(row["id"][0])]
        # A question and its own first step would not be independent.
        if row["id"] not in used_for_single and len(level) < per_level:
            level.append(multi_hop(row, corpus))
    return [q for level in chosen.values() for q in level]


def prepare(per_level: int = 75, dev_per_level: int = 20, seed: int = 7) -> None:
    """Write the corpus, the test questions and a few others for trying out prompts."""
    with open(RAW, encoding="utf-8") as file:
        rows = [json.loads(line) for line in file]
    corpus = build_corpus(rows)
    both = sample_questions(rows, corpus, per_level + dev_per_level, seed)
    questions, dev = [], []
    for start in range(0, len(both), per_level + dev_per_level):
        questions += both[start : start + per_level]
        dev += both[start + per_level : start + per_level + dev_per_level]
    for name, items in (("corpus", corpus), ("questions", questions), ("dev", dev)):
        with open(DATA_DIR / f"{name}.jsonl", "w", encoding="utf-8") as file:
            for item in items:
                file.write(json.dumps(asdict(item), ensure_ascii=False) + "\n")
    print(f"{len(corpus)} passages, {len(questions)} questions")


def load(part: str = "questions") -> tuple[list[Passage], list[Question]]:
    def read(name):
        with open(DATA_DIR / f"{name}.jsonl", encoding="utf-8") as file:
            return [json.loads(line) for line in file]

    passages = [Passage(**row) for row in read("corpus")]
    questions = [
        Question(**{**row, "answers": tuple(row["answers"]), "support": tuple(row["support"])})
        for row in read(part)
    ]
    return passages, questions
