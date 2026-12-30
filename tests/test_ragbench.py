import json

import pytest

from ragbench.data import Passage, build_corpus, sample_questions, single_hop
from ragbench.llm import OllamaLLM, Reply
from ragbench.metrics import exact_match, support_recall, token_f1
from ragbench.systems import AgenticRAG, NotingAgent, PlainRAG, PlannedRAG, Router

PASSAGES = [Passage(f"T{i}", f"text {i}") for i in range(20)]


class FakeLLM:
    """Replays scripted replies and records the prompts it was sent."""

    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def ask(self, prompt, schema):
        self.prompts.append(prompt)
        return Reply(self.replies.pop(0), tokens=10, seconds=0.5)


class FakeRetriever:
    def __init__(self, results):
        self.results, self.queries = results, []

    def search(self, query, k):
        self.queries.append(query)
        return self.results.get(query, [0, 1, 2, 3, 4])[:k]


def step(action, value):
    return {"thought": "", "action": action, "input": value}


def test_plain_rag_searches_once_with_the_question():
    retriever = FakeRetriever({"q": [7, 8, 9]})
    result = PlainRAG(FakeLLM({"answer": "x"}), retriever, PASSAGES, k=2).answer("q")
    assert (result.answer, result.passages, result.calls) == ("x", [7, 8], 1)
    assert retriever.queries == ["q"]


def test_agent_chains_searches_and_shows_earlier_passages():
    llm = FakeLLM(step("search", "film"), step("search", "director"), step("answer", "Paris"))
    retriever = FakeRetriever({"q": [0], "film": [1, 2], "director": [2, 3]})
    result = AgenticRAG(llm, retriever, PASSAGES).answer("q")
    assert result.answer == "Paris"
    assert result.passages == [0, 1, 2, 3]
    assert (result.calls, result.tokens, result.seconds) == (3, 30, 1.5)
    assert "text 1" in llm.prompts[2] and "- film" in llm.prompts[2]


def test_agent_sees_passages_before_its_first_decision():
    llm = FakeLLM(step("answer", "from source"))
    retriever = FakeRetriever({"q": [4]})
    assert AgenticRAG(llm, retriever, PASSAGES).answer("q").answer == "from source"
    assert "text 4" in llm.prompts[0]


def test_agent_is_told_about_a_repeated_query_and_then_stopped():
    llm = FakeLLM(
        step("search", "Film"), step("search", "film "), step("search", "FILM"), {"answer": "best"}
    )
    retriever = FakeRetriever({})
    result = AgenticRAG(llm, retriever, PASSAGES).answer("q")
    assert (result.answer, result.calls) == ("best", 4)
    assert retriever.queries == ["q", "Film"]
    assert "just repeated" not in llm.prompts[1] and "just repeated" in llm.prompts[2]


def test_notes_join_the_history_and_go_with_the_right_query():
    def note(learned, action, value):
        return {"learned": learned, "missing": "x", "action": action, "input": value}

    llm = FakeLLM(note("made by Ann", "search", "Ann"), note("born in Rome", "answer", "Rome"))
    result = NotingAgent(llm, FakeRetriever({"q": [0], "Ann": [1]}), PASSAGES).answer("q")
    assert (result.answer, result.calls) == ("Rome", 2)
    assert 'searched "q"\n' in llm.prompts[0]
    assert 'searched "q" -> learned: made by Ann\n2. searched "Ann"\n' in llm.prompts[1]


def test_agent_respects_the_search_limit():
    llm = FakeLLM(*[step("search", f"s{i}") for i in range(2)], {"answer": "end"})
    retriever = FakeRetriever({})
    result = AgenticRAG(llm, retriever, PASSAGES, max_searches=3).answer("q")
    assert result.answer == "end"
    assert len(retriever.queries) == 3


def test_agent_survives_truncated_replies():
    llm = FakeLLM({}, {}, {"answer": "still here"})
    assert AgenticRAG(llm, FakeRetriever({}), PASSAGES).answer("q").answer == "still here"


def test_planner_puts_earlier_answers_into_later_questions():
    llm = FakeLLM(
        {"steps": ["Who made it?", "Where was #1 born?"]}, {"answer": "Ann"}, {"answer": "Rome"}
    )
    retriever = FakeRetriever({"Who made it?": [1], "Where was Ann born?": [2]})
    result = PlannedRAG(llm, retriever, PASSAGES).answer("Where was its maker born?")
    assert (result.answer, result.calls, result.passages) == ("Rome", 3, [1, 2])


def test_planner_keeps_a_simple_question_as_it_is():
    llm = FakeLLM({"steps": ["Reworded?"]}, {"answer": "x"})
    retriever = FakeRetriever({})
    PlannedRAG(llm, retriever, PASSAGES).answer("Original?")
    assert retriever.queries == ["Original?"]


@pytest.mark.parametrize("route, calls", [("single", 2), ("multi", 3)])
def test_router_picks_the_system_and_counts_its_own_call(route, calls):
    replies = [{"answer": "x"}] if route == "single" else [step("search", "a"), step("answer", "x")]
    llm, retriever = FakeLLM({"route": route}, *replies), FakeRetriever({})
    router = Router(PlainRAG(llm, retriever, PASSAGES), AgenticRAG(llm, retriever, PASSAGES))
    result = router.answer("q")
    assert (result.answer, result.calls, result.trace[0]["input"]) == ("x", calls, route)


def test_answer_scoring():
    assert exact_match("The Beatles!", ["beatles"]) == 1
    assert token_f1("Barack Hussein Obama", ["Barack Obama"]) == pytest.approx(0.8)
    assert token_f1("", ["x"]) == 0
    assert token_f1("NYC", ["New York City", "NYC"]) == 1
    assert support_recall([1, 2, 3], (3, 9)) == 0.5


def row(n, hops, first="Who made it?"):
    return {
        "id": f"{hops}hop__{n}",
        "question": f"q{n}",
        "answer": "a",
        "answer_aliases": [],
        "paragraphs": [
            {"title": "shared", "paragraph_text": "s", "is_supporting": False},
            {"title": f"p{n}", "paragraph_text": "t", "is_supporting": True},
        ],
        "question_decomposition": [
            {"id": n, "question": first, "answer": "b", "paragraph_support_idx": 1}
        ],
    }


def test_corpus_has_no_duplicates_and_templates_are_skipped():
    rows = [row(1, 2), row(2, 2, "Green >> performer")]
    corpus = build_corpus(rows)
    assert len(corpus) == 3
    assert single_hop(rows[0], corpus).support == (corpus[Passage("p1", "t")],)
    assert single_hop(rows[1], corpus) is None


def test_sampled_single_hop_questions_never_come_from_a_sampled_multi_hop_one():
    rows = [row(n, 2 + n % 3, f"Who made {n}?") for n in range(60)]
    questions = sample_questions(rows, build_corpus(rows), per_level=5, seed=1)
    assert [sum(q.hops == h for q in questions) for h in (1, 2, 3, 4)] == [5, 5, 5, 5]
    single = {q.id.split("__")[1] for q in questions if q.hops == 1}
    assert not single & {q.id.split("__")[1] for q in questions if q.hops > 1}


def test_llm_cache_avoids_a_second_call(tmp_path):
    llm = OllamaLLM(cache_dir=tmp_path)
    sent = []

    class Client:
        status_code = 200

        def post(self, url, json):
            sent.append(json)
            return self

        def raise_for_status(self):
            pass

        def json(self):
            content = json.dumps({"answer": "x"})
            return {"message": {"content": content}, "eval_count": 5, "eval_duration": 2e9}

    llm.client = Client()
    first, second = llm.ask("p", {}), llm.ask("p", {})
    assert first == second == Reply({"answer": "x"}, 5, 2.0)
    assert len(sent) == 1


def test_a_stuck_model_counts_as_a_broken_answer(tmp_path):
    class Client:
        status_code = 500
        text = '{"error":"prediction aborted, token repeat limit reached"}'

        def post(self, url, json):
            return self

    llm = OllamaLLM(cache_dir=tmp_path)
    llm.client = Client()
    reply = llm.ask("p", {})
    assert reply.broken and reply.data == {}
