"""The competing systems. Each one turns a question into an answer plus its cost."""

from dataclasses import dataclass, field

from .data import Passage

THOUGHT = {"type": "string", "maxLength": 300}  # without a limit it can fill the whole reply
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
}
REASONED_SCHEMA = {
    "type": "object",
    "properties": {"thought": THOUGHT, "answer": {"type": "string"}},
    "required": ["thought", "answer"],
}
STEP_SCHEMA = {
    "type": "object",
    "properties": {
        "thought": THOUGHT,
        "action": {"type": "string", "enum": ["search", "answer"]},
        "input": {"type": "string"},
    },
    "required": ["thought", "action", "input"],
}
NOTE = {"type": "string", "maxLength": 200}
NOTES_SCHEMA = {
    "type": "object",
    "properties": {"learned": NOTE, "missing": NOTE, **STEP_SCHEMA["properties"]},
    "required": ["learned", "missing", "action", "input"],
}
del NOTES_SCHEMA["properties"]["thought"]
PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "steps": {"type": "array", "items": {"type": "string", "maxLength": 200}, "maxItems": 4}
    },
    "required": ["steps"],
}
PLAN_PROMPT = """Split a question into the simplest questions that must be answered in order.
Each one asks for a single fact. Write #1 for the answer of the first one, #2 for the second.
The last one must give the final answer. A question that needs one fact stays as it is.

Question: Who founded Nokia?
{{"steps": ["Who founded Nokia?"]}}

Question: In which year did the founder of the company that made the 3310 phone die?
{{"steps": ["Which company made the 3310 phone?", "Who founded #1?", "In which year did #2 die?"]}}

Question: What is the population of the birthplace of the singer of Halo?
{{"steps": ["Who sings Halo?", "Where was #1 born?", "What is the population of #2?"]}}

Question: {question}"""
ROUTE_SCHEMA = {
    "type": "object",
    "properties": {"route": {"type": "string", "enum": ["single", "multi"]}},
    "required": ["route"],
}

SHORT = "Answer with only the name, date, number or short phrase asked for, not a sentence."
THINK = "Reply as JSON. Start with thought: one short sentence, at most 25 words."


@dataclass
class Result:
    answer: str
    passages: list[int] = field(default_factory=list)  # everything the model was shown
    calls: int = 0
    tokens: int = 0
    seconds: float = 0.0
    broken: int = 0  # replies that were not complete JSON
    trace: list[dict] = field(default_factory=list)

    def add(self, reply) -> None:
        self.calls += 1
        self.tokens += reply.tokens
        self.seconds += reply.seconds
        self.broken += getattr(reply, "broken", False)


class System:
    def __init__(self, llm, retriever, passages: list[Passage]):
        self.llm, self.retriever, self.passages = llm, retriever, passages

    def format(self, rows: list[int]) -> str:
        return "\n\n".join(
            f"[{n}] {self.passages[i].title}\n{self.passages[i].text}"
            for n, i in enumerate(rows, start=1)
        )


class ClosedBook(System):
    """No retrieval: shows how much the model already knows."""

    def answer(self, question: str) -> Result:
        reply = self.llm.ask(f"{SHORT}\n\nQuestion: {question}", ANSWER_SCHEMA)
        result = Result(reply.data.get("answer", ""))
        result.add(reply)
        return result


class PlainRAG(System):
    """Search once with the question itself, then answer.

    With `reason`, the model may write a thought first, as the agent does. That separates
    the gain from thinking and the gain from searching again.
    """

    def __init__(self, *args, k: int = 5, reason: bool = False):
        super().__init__(*args)
        self.k, self.reason = k, reason

    def answer(self, question: str) -> Result:
        rows = self.retriever.search(question, self.k)
        task = f"Use the passages to answer the question. {SHORT}"
        if self.reason:
            task += f"\n{THINK} Then answer."
        reply = self.llm.ask(
            f"{task}\n\nPassages:\n{self.format(rows)}\n\nQuestion: {question}",
            REASONED_SCHEMA if self.reason else ANSWER_SCHEMA,
        )
        result = Result(reply.data.get("answer", ""), rows)
        result.add(reply)
        return result


class AgenticRAG(System):
    """The model decides what to search for, reads, and repeats until it can answer.

    The first search is the question itself, so the agent never knows less than plain RAG.
    """

    schema = STEP_SCHEMA

    def __init__(self, *args, k: int = 3, max_searches: int = 5):
        super().__init__(*args)
        self.k, self.max_searches = k, max_searches

    def answer(self, question: str) -> Result:
        result = Result("")
        queries: list[str] = []
        notes: list[str] = []  # one per query, only used by the agent that keeps notes
        notes.append("")
        self._search(question, queries, result, {"action": "search", "thought": ""})
        refused = 0
        while len(queries) < self.max_searches and refused < 2:
            prompt = self._prompt(question, queries, notes, result.passages, refused)
            reply = self.llm.ask(prompt, self.schema)
            result.add(reply)
            self._remember(notes, reply.data)
            step = {"action": "answer", "input": "", "thought": "", **reply.data}
            if step["action"] == "answer" and step["input"].strip():
                result.trace.append(step)
                result.answer = step["input"]
                return result
            query = step["input"].strip()
            if not query or query.lower() in (q.lower() for q in queries):
                refused += 1  # small models love to repeat themselves: say so and ask again
                result.trace.append(step | {"action": "repeated"})
                continue
            refused = 0
            notes.append("")
            self._search(query, queries, result, step)

        reply = self.llm.ask(
            f"Use the passages to answer the question. {SHORT}\n{THINK} Then answer.\n\n"
            f"Passages:\n{self.format(result.passages)}\n\nQuestion: {question}",
            REASONED_SCHEMA,
        )
        result.add(reply)
        result.answer = reply.data.get("answer", "")
        result.trace.append({"action": "forced answer", "input": result.answer, "thought": ""})
        return result

    def _remember(self, notes: list[str], reply: dict) -> None:
        """This agent keeps no notes."""

    def _search(self, query: str, queries: list[str], result: Result, step: dict) -> None:
        queries.append(query)
        found = self.retriever.search(query, self.k)
        result.trace.append(step | {"input": query, "found": found})
        result.passages += [i for i in found if i not in result.passages]

    def _prompt(self, question, queries, notes, rows, refused) -> str:
        history = "\n".join(f"- {q}" for q in queries)
        warning = (
            "You just repeated an earlier query. Search for something else, using a name "
            "from the passages, or answer.\n\n"
        )
        return (
            "You answer questions by searching an encyclopedia, one fact at a time.\n"
            "If the question depends on an unknown person, place or thing, search for that "
            "first, then use its name in the next search.\n"
            f"{THINK} Then choose one action:\n"
            '- "search": input is a short search query for ONE missing fact. '
            "Do not repeat an earlier query.\n"
            f'- "answer": only when the passages contain the answer. {SHORT}\n\n'
            f"Earlier queries:\n{history}\n\n"
            f"Passages found so far:\n{self.format(rows)}\n\n"
            f"{warning if refused else ''}Question: {question}"
        )


class NotingAgent(AgenticRAG):
    """The same loop, but the model writes down what each search taught it.

    Without notes a small model faces almost the same prompt after every search, and tends to
    send the same query again. The notes change the prompt and name the next thing to look for.
    """

    schema = NOTES_SCHEMA

    def _remember(self, notes: list[str], reply: dict) -> None:
        notes[-1] = str(reply.get("learned", "")).strip()

    def _prompt(self, question, queries, notes, rows, refused) -> str:
        history = "\n".join(
            f'{n}. searched "{q}"' + (f" -> learned: {note}" if note else "")
            for n, (q, note) in enumerate(zip(queries, notes, strict=True), start=1)
        )
        warning = (
            f'You already searched "{queries[-1]}" and saw its results. Do not send it again: '
            "search for a different name, or answer.\n\n"
        )
        return (
            "You answer questions by searching an encyclopedia, one fact at a time.\n"
            "Reply as JSON:\n"
            "- learned: the fact the passages give that helps, with the exact name. Short.\n"
            '- missing: the one fact still needed, or "nothing".\n'
            '- action: "search" when a fact is missing, "answer" when nothing is.\n'
            "- input: for search, a short query for the missing fact that uses the names already "
            f"learned. For answer, the final answer. {SHORT}\n\n"
            f"Passages found so far:\n{self.format(rows)}\n\n"
            f"Steps so far:\n{history}\n\n"
            f"{warning if refused else ''}Question: {question}"
        )


class PlannedRAG(System):
    """Split the question into simple ones first, then answer them in order.

    The code does the looping, not the model: each step is one search and one short reading
    task. A question that needs no splitting costs one call more than plain RAG.
    """

    def __init__(self, *args, k: int = 5, max_steps: int = 4):
        super().__init__(*args)
        self.k, self.max_steps = k, max_steps

    def answer(self, question: str) -> Result:
        reply = self.llm.ask(PLAN_PROMPT.format(question=question), PLAN_SCHEMA)
        result = Result("")
        result.add(reply)
        steps = [str(s) for s in reply.data.get("steps", []) if str(s).strip()]
        steps = steps[: self.max_steps] or [question]
        if len(steps) == 1:
            steps = [question]  # nothing to split: keep the original wording
        result.trace.append({"action": "plan", "input": " | ".join(steps), "thought": ""})
        answers: list[str] = []
        for step in steps:
            for n, known in enumerate(answers, start=1):
                step = step.replace(f"#{n}", known)
            rows = self.retriever.search(step, self.k)
            reply = self.llm.ask(
                f"Use the passages to answer the question. {SHORT}\n\n"
                f"Passages:\n{self.format(rows)}\n\nQuestion: {step}",
                ANSWER_SCHEMA,
            )
            result.add(reply)
            answers.append(str(reply.data.get("answer", "")).strip())
            result.passages += [i for i in rows if i not in result.passages]
            result.trace.append(
                {"action": "lookup", "input": f"{step} → {answers[-1]}", "found": rows}
            )
        result.answer = answers[-1]
        return result


class Router(System):
    """Send simple questions to plain RAG and chained ones to the agent."""

    def __init__(self, plain: PlainRAG, agent: AgenticRAG):
        super().__init__(plain.llm, plain.retriever, plain.passages)
        self.plain, self.agent = plain, agent

    def answer(self, question: str) -> Result:
        reply = self.llm.ask(
            "Decide how many lookups a question needs.\n"
            '"single": one fact about something the question names directly. '
            'Example: "Who founded Nokia?"\n'
            '"multi": the question describes something without naming it, so that must be found '
            'first. Example: "Who founded the company that made the 3310 phone?"\n\n'
            f"Question: {question}",
            ROUTE_SCHEMA,
        )
        route = reply.data.get("route", "multi")
        result = (self.agent if route == "multi" else self.plain).answer(question)
        result.add(reply)
        result.trace.insert(0, {"action": "route", "input": route, "thought": ""})
        return result
