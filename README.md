# RAG vs Agentic RAG: when is the agent worth it?

Seven ways to answer the same 300 questions, from "ask the model" to an agent that searches in a loop. The free agent beat plain RAG, but **not** plain RAG that was allowed to think for one sentence. What did help was a fixed plan, and only for questions that chain two facts.

![Demo: a chained question, answered by plain RAG, a free agent and a planner](media/demo-1.png)

[Watch the demo video](media/demo.mp4). It replays saved model replies, so the answers appear at once. The seconds shown are the time the model really took.

## Problem

"When did the father of Dahyabhai Patel die?" needs two lookups: who the father was, then when he died. Plain RAG searches once, with the words of the question, and never learns the name it should search for next. Agentic RAG can search again, but it makes several model calls, so it is slower and less predictable. The useful question is when that pays off.

## The systems

| System | What it does |
|---|---|
| Closed book | No search. Shows what the model already knows |
| RAG, 5 or 15 passages | One search, one answer |
| RAG, 15 passages, thinks first | The same, but the model writes one short thought before the answer |
| Free agent | The model decides after every search: search again or answer (at most 5 searches) |
| Planner | The model splits the question first, then the code runs one search and one short answer per step |
| Router | The model sends easy questions to plain RAG and the others to the free agent |

"Thinks first" matters. The agent also writes thoughts, so without this row its gain from *thinking* would be counted as a gain from *searching again*.

All of them use the same model (Qwen3 4B), the same embeddings (bge-m3) and the same 21,100 Wikipedia passages. The questions come from [MuSiQue](https://github.com/StonyBrookNLP/musique): 75 for each number of lookups from 1 to 4.

## Results

Token F1 (how much of the right answer was given), by the number of lookups a question needs:

| System | 1 | 2 | 3 | 4 | All | Model calls | Seconds |
|---|---|---|---|---|---|---|---|
| Closed book | 0.198 | 0.095 | 0.032 | 0.054 | 0.095 | 1 | 1.1 |
| RAG, 5 passages | 0.781 | 0.239 | 0.219 | 0.150 | 0.347 | 1 | **0.9** |
| RAG, 15 passages | 0.767 | 0.267 | 0.271 | 0.097 | 0.350 | 1 | 1.7 |
| RAG, 15 passages, thinks first | **0.814** | 0.370 | 0.260 | 0.105 | 0.387 | 1 | 2.6 |
| Free agent | 0.799 | 0.354 | 0.314 | 0.129 | **0.399** | 4.4 | 5.4 |
| Planner | 0.645 | **0.478** | **0.344** | 0.096 | 0.391 | 3.9 | 3.0 |
| Router | 0.781 | 0.282 | 0.272 | 0.143 | 0.370 | 4.2 | 4.2 |

Differences on the same questions, with 95% intervals:

| Comparison | Questions | F1 difference |
|---|---|---|
| Free agent − RAG, 5 passages | all | +0.052 [0.013, 0.091] |
| Free agent − RAG that thinks first | all | +0.012 [−0.028, 0.051], no clear gain |
| Planner − RAG, 5 passages | 1 lookup | **−0.136** [−0.230, −0.044] |
| Planner − RAG, 5 passages | 2 lookups | **+0.239** [0.132, 0.349] |
| Planner − free agent | 2 lookups | +0.124 [0.018, 0.235] |

- **Three times more passages changed nothing** (+0.003). One sentence of thinking did (+0.037 [0.005, 0.069]).
- **The planner finds more.** On chained questions it reached every needed passage in 88 of 225 cases, plain RAG in 27.
- **The planner breaks easy questions.** It split 49 of the 75 one-lookup questions for no reason. On those it scored 0.557 and plain RAG 0.765. "Where was Camille Cottin born?" became "Who is Camille Cottin?" and then "Where was French film, television and stage actress born?".
- **Nobody solved four lookups.** One wrong step spoils all the later ones.

### The free agent was rarely free

In 253 of 300 questions the agent never decided to answer. In 272 it sent a query that it had already sent. It was told so, usually repeated it once more, and the code ended the loop and asked for an answer.

I suspected my prompt and wrote a second agent that notes what each search taught it. On 80 separate development questions it did worse, 0.244 against 0.391, because it decided too early that nothing was missing. So the first agent went to the test. A larger model may well behave differently.

## When to use which

This is what I would do with a small local model, based on the numbers above:

| Your questions | Use | Why |
|---|---|---|
| One fact, named in the question | Plain RAG | Close to the best score, 0.9 s, one call |
| Mixed, and you can wait 2 to 3 s | RAG that thinks first | Level with the agents, one call, easy to debug |
| Mostly chains of two facts | Planner | Twice the score of plain RAG, and every step can be read |
| Steps that cannot be planned, or different tools | Free agent | Not tested here. Set a search limit and stop repeats |
| Long chains | None of these as they are | At most 0.15 with this model. Try a stronger one first |

Before building an agent, count how many of your real questions need more than one lookup.

## Limitations

- One small model. The ranking of the systems can change with a bigger one.
- MuSiQue questions are built by joining facts, and many sound unnatural. Real users ask more one-lookup questions than this test does, so the "All" column is not a forecast.
- 75 questions per level give wide intervals.
- Token F1 punishes right answers that are phrased differently.
- Seconds are model time on a laptop RTX 3050 Ti. Searching is not included.

## Run it

You need Python 3.12 and [Ollama](https://ollama.com). A 4 GB graphics card is enough.

```bash
ollama pull qwen3:4b
ollama pull bge-m3
pip install -r requirements.txt
python -m ragbench.cli prepare          # download the questions and passages
python -m ragbench.cli evaluate --dev   # 80 development questions
python -m ragbench.cli evaluate         # the 300 test questions, about 1.5 hours
python -m ragbench.cli report           # rebuild the tables from the saved answers
streamlit run app.py
```

Every answer with its steps is in `results/answers.jsonl`. The tests need no model:

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## Project layout

```
ragbench/
  data.py        questions with 1 to 4 lookups, shared passages
  retriever.py   bge-m3 embeddings, exact search
  llm.py         Ollama client, JSON replies, disk cache
  systems.py     the seven systems, and the agent with notes
  metrics.py     F1, evidence found, bootstrap intervals
  evaluate.py    comparisons and behaviour
app.py           Streamlit comparison
tests/
```

## Credits

- MuSiQue: Trivedi et al., TACL 2022, CC BY 4.0.
- The agent loop follows the idea of ReAct (Yao et al., 2023), the planner that of question decomposition.
- Code: MIT.
