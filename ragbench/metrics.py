"""Answer scoring (SQuAD rules) and paired bootstrap intervals."""

import re
import string
from collections import Counter

import numpy as np

_ARTICLES = re.compile(r"\b(a|an|the)\b")


def normalize(text: str) -> str:
    text = "".join(c for c in text.lower() if c not in string.punctuation)
    return " ".join(_ARTICLES.sub(" ", text).split())


def exact_match(prediction: str, answers) -> float:
    return float(any(normalize(prediction) == normalize(a) for a in answers))


def token_f1(prediction: str, answers) -> float:
    def f1(answer: str) -> float:
        predicted, gold = normalize(prediction).split(), normalize(answer).split()
        if not predicted or not gold:
            return float(predicted == gold)
        common = sum((Counter(predicted) & Counter(gold)).values())
        return 2 * common / (len(predicted) + len(gold))

    return max(f1(a) for a in answers)


def support_recall(shown: list[int], support) -> float:
    """Share of the needed passages that the model was actually shown."""
    return len(set(shown) & set(support)) / len(set(support))


def bootstrap_ci(values, n_resamples: int = 10_000, seed: int = 0) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    picks = np.random.default_rng(seed).integers(0, len(values), (n_resamples, len(values)))
    low, high = np.percentile(values[picks].mean(axis=1), [2.5, 97.5])
    return float(low), float(high)
