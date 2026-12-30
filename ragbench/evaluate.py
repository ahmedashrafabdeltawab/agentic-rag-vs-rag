"""Run every system on every question and report quality and cost by difficulty."""

import json
from pathlib import Path

import numpy as np

from .data import load
from .llm import MODEL, OllamaLLM
from .metrics import bootstrap_ci, exact_match, support_recall, token_f1
from .retriever import DenseRetriever
from .systems import AgenticRAG, ClosedBook, NotingAgent, PlainRAG, PlannedRAG, Router

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
ANSWERS = RESULTS_DIR / "answers.jsonl"
FIELDS = ("f1", "em", "support_recall", "calls", "tokens", "seconds", "broken")
COMPARISONS = [
    ("agent", "rag_5"),
    ("agent", "rag_15"),
    ("agent", "rag_15_reason"),
    ("agent_notes", "agent"),
    ("agent_notes", "rag_5"),
    ("agent_notes", "rag_15_reason"),
    ("planner", "rag_5"),
    ("planner", "rag_15"),
    ("planner", "agent"),
    ("planner", "agent_notes"),
    ("planner", "rag_15_reason"),
    ("rag_15_reason", "rag_15"),
    ("rag_15", "rag_5"),
    ("router", "agent"),
    ("router", "rag_15_reason"),
]


def build_systems(llm=None, part: str = "questions"):
    passages, questions = load(part)
    parts = (llm or OllamaLLM(), DenseRetriever(passages), passages)
    plain, agent = PlainRAG(*parts, k=5), AgenticRAG(*parts)
    systems = {
        "closed_book": ClosedBook(*parts),
        "rag_5": plain,
        "rag_15": PlainRAG(*parts, k=15),  # as many passages as the agent can ever see
        "rag_15_reason": PlainRAG(*parts, k=15, reason=True),
        "agent": agent,
        "planner": PlannedRAG(*parts),
        "router": Router(plain, agent),
    }
    if part == "dev":  # tried on the development questions only, where it did worse
        systems["agent_notes"] = NotingAgent(*parts)
    return systems, questions


def summarise(rows: list[dict]) -> dict:
    return {
        "n": len(rows),
        **{f: float(np.mean([r[f] for r in rows])) for f in FIELDS},
        "f1_ci95": bootstrap_ci([r["f1"] for r in rows]),
    }


def run(dev: bool = False) -> dict:
    systems, questions = build_systems(part="dev" if dev else "questions")
    rows = []
    for name, system in systems.items():
        for q in questions:
            result = system.answer(q.text)
            rows.append(
                {
                    "system": name,
                    "id": q.id,
                    "hops": q.hops,
                    "question": q.text,
                    "gold": q.answers[0],
                    "answer": result.answer,
                    "f1": token_f1(result.answer, q.answers),
                    "em": exact_match(result.answer, q.answers),
                    "support_recall": support_recall(result.passages, q.support),
                    "calls": result.calls,
                    "tokens": result.tokens,
                    "seconds": result.seconds,
                    "broken": result.broken,
                    "trace": result.trace,
                }
            )
        done = summarise([r for r in rows if r["system"] == name])
        print(f"{name}: F1 {done['f1']:.3f}, {done['seconds']:.1f} s/question", flush=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    if not dev:
        with open(ANSWERS, "w", encoding="utf-8") as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
    found = report(rows)
    name = "dev.json" if dev else "metrics.json"
    (RESULTS_DIR / name).write_text(json.dumps(found, indent=2), encoding="utf-8")
    return found


def again() -> dict:
    """The report from the saved answers, without running any model."""
    with open(ANSWERS, encoding="utf-8") as file:
        found = report([json.loads(line) for line in file])
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(found, indent=2), encoding="utf-8")
    return found


def behaviour(rows: list[dict]) -> dict:
    """What the systems did, to explain their scores."""
    of = {(r["system"], r["id"]): r for r in rows}
    systems = list(dict.fromkeys(r["system"] for r in rows))
    agent = [r for r in rows if r["system"] == "agent"]
    chains = [r for r in rows if r["hops"] > 1]
    one_fact = [r for r in rows if r["system"] == "planner" and r["hops"] == 1]
    split = [r for r in one_fact if len(r["trace"]) > 2]  # the plan itself, then the steps
    kept = [r for r in one_fact if len(r["trace"]) <= 2]

    def mean(items) -> float | None:
        return float(np.mean([r["f1"] for r in items])) if items else None

    def seen(system: str, whole: bool) -> list[dict]:
        return [r for r in chains if r["system"] == system and (r["support_recall"] == 1) == whole]

    def plain(items) -> list[dict]:
        return [of["rag_5", r["id"]] for r in items]

    return {
        "agent_stopped_by_the_code": sum(
            r["trace"][-1]["action"] == "forced answer" for r in agent
        ),
        "agent_repeated_a_query": sum(
            any(t["action"] == "repeated" for t in r["trace"]) for r in agent
        ),
        "planner_on_one_fact_questions": {
            name: {"questions": len(items), "f1": mean(items), "rag_5_f1": mean(plain(items))}
            for name, items in (("split", split), ("kept_whole", kept))
        },
        "chained_questions": {
            s: {
                "found_everything": len(seen(s, True)),
                "f1_then": mean(seen(s, True)),
                "f1_otherwise": mean(seen(s, False)),
            }
            for s in systems
        },
    }


def report(rows: list[dict]) -> dict:
    systems = list(dict.fromkeys(r["system"] for r in rows))

    def f1_of(system, hops=None):
        return np.array(
            [
                r["f1"]
                for r in rows
                if r["system"] == system
                and (hops is None or r["hops"] == hops or (hops == "2 to 4" and r["hops"] > 1))
            ]
        )

    routed = [(r["hops"], r["trace"][0]["input"]) for r in rows if r["system"] == "router"]
    return {
        "model": MODEL,
        "questions": len({r["id"] for r in rows}),
        "overall": {s: summarise([r for r in rows if r["system"] == s]) for s in systems},
        "by_hops": {
            s: {
                h: summarise([r for r in rows if r["system"] == s and r["hops"] == h])
                for h in (1, 2, 3, 4)
            }
            for s in systems
        },
        "paired_f1_difference": [
            {
                "system": a,
                "versus": b,
                "hops": h or "all",
                "mean": float(diff.mean()),
                "ci95": bootstrap_ci(diff),
            }
            for a, b in COMPARISONS
            if a in systems and b in systems
            for h in (None, 1, 2, 3, 4, "2 to 4")
            for diff in [f1_of(a, h) - f1_of(b, h)]
        ],
        "router_sent_to_agent": {
            h: float(np.mean([route == "multi" for x, route in routed if x == h]))
            for h in (1, 2, 3, 4)
        },
        "behaviour": behaviour(rows),
    }


def print_report(report: dict) -> None:
    print(f"\n{'F1 by lookups needed':<22}{'1':>7}{'2':>7}{'3':>7}{'4':>7}{'all':>8}", end="")
    print(f"{'recall':>8}{'calls':>7}{'tokens':>8}{'sec':>6}")
    for name, total in report["overall"].items():
        levels = "".join(f"{report['by_hops'][name][h]['f1']:>7.3f}" for h in (1, 2, 3, 4))
        print(
            f"{name:<22}{levels}{total['f1']:>8.3f}{total['support_recall']:>8.3f}"
            f"{total['calls']:>7.1f}{total['tokens']:>8.0f}{total['seconds']:>6.1f}"
        )
    print("\nPaired F1 differences (95% CI)")
    for d in report["paired_f1_difference"]:
        low, high = d["ci95"]
        print(
            f"  {d['system']} - {d['versus']} ({d['hops']}): "
            f"{d['mean']:+.3f} [{low:+.3f}, {high:+.3f}]"
        )
    print("\nShare the router sent to the agent:", report["router_sent_to_agent"])
    print(json.dumps(report["behaviour"], indent=1))
