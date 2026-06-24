# Deep Research Agent

A genuinely *agentic* research system in Python — **not** a search-and-summarize
bot. It decomposes a hard question, runs a hand-rolled control loop that decides
which tool to call at each step, **reflects on whether it has enough after every
result**, accumulates findings in memory, and synthesizes a cited answer. It
stops when it's confident or when it hits an iteration budget.

The control loop is hand-rolled — **no LangGraph, no CrewAI** — on purpose. The
interesting engineering (planning, tool routing, self-evaluation, cost control)
is the part you can only talk about credibly if you built it yourself.

```bash
python run.py "Compare the tradeoffs between ReAct and Plan-and-Execute agent architectures, and when each fails"
```

---

## What makes it an agent (and not a pipeline)

A pipeline runs a fixed sequence. This agent **decides** at each step and
**self-corrects**. The control loop:

```
┌──────────────────────────────────────────────────────────────┐
│                        ORCHESTRATOR                            │
│                   (the control loop = the agent)              │
│                                                                │
│   decompose(question) → sub-questions                         │
│   while not done and iterations < budget:                     │
│     1. PLAN / DECIDE → next sub-goal + which tool + input     │
│     2. ACT           → call the tool                          │
│     3. UPDATE        → write finding + sources to memory      │
│     4. REFLECT       → enough? gap? redirect?  ◄── agentic core│
│     5. if confident  → mark sub-question answered             │
│   synthesize(memory) → cited final answer                     │
└──────────────────────────────────────────────────────────────┘
        │              │                 │
        ▼              ▼                 ▼
  ┌───────────┐  ┌────────────┐   ┌────────────┐
  │vector_    │  │ web_search │   │   read_    │   ← TOOLS
  │retrieve   │  │  (Tavily)  │   │  document  │
  └───────────┘  └────────────┘   └────────────┘
        │
        ▼
  ┌──────────────────────────────────────┐
  │  MEMORY (shared scratchpad)          │
  │  • sub-questions + status             │
  │  • findings (grounded in tool output) │
  │  • sources (for citations)            │
  └──────────────────────────────────────┘
```

The **REFLECT** step is the difference. After each tool call, a separate LLM call
judges *"is this sub-question sufficiently answered, or what's the specific
gap?"* (`src/reflector.py`). That sufficiency judgment is the control signal that
lets the agent retry differently, switch tools, or stop — without it, adding
tools to an LLM just yields a longer pipeline.

---

## Run it in one command

```bash
./run.sh                                  # setup + index + demo question
./run.sh "your research question?"        # custom question
./run.sh eval                             # run the evaluation harness
./run.sh test                             # offline unit tests
```

`run.sh` creates the venv, installs deps, builds the index, and runs the agent —
all in one go. It **defaults to a local Ollama model so it needs no API key.**
Switch to Claude with `DRA_LLM_PROVIDER=anthropic ./run.sh "..."`.

## Pluggable LLM provider (test locally, ship on Claude)

The LLM backend is one env var (`src/llm.py`):

| `DRA_LLM_PROVIDER` | Backend | Use for |
| --- | --- | --- |
| `ollama` | local Ollama model (default in `run.sh`) | testing the whole loop free, no key |
| `anthropic` | Claude `claude-opus-4-8` | production-quality answers |

The *same* JSON schema constrains the planner/reflector on both providers (Claude
via `output_config.format`, Ollama via its `format` field), so switching is a
one-line change, not a rewrite.

## Manual quickstart

```bash
# 1. install
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. choose a provider
#    a) local, no key:   export DRA_LLM_PROVIDER=ollama
#    b) Claude:          cp .env.example .env   # add ANTHROPIC_API_KEY

# 3. build the local vector store from the bundled corpus
python -m ingest.ingest                 # TF-IDF (default), or
DRA_EMBED_BACKEND=ollama python -m ingest.ingest   # semantic, via nomic-embed-text

# 4. run
python run.py "Compare ReAct and Plan-and-Execute, and when each fails"

# 5. measure reliability
python -m eval.run_eval

# offline plumbing tests (no API key)
python tests/test_core.py
```

Without `TAVILY_API_KEY` the agent simply runs on `vector_retrieve` alone — the
planner is only told about *available* tools, so it degrades gracefully. The
bundled corpus (`ingest/docs/`) covers agent architectures, so the demo question
is fully answerable offline.

---

## Design decisions

### Loop architecture: a deliberate ReAct / Plan-and-Execute hybrid
- **Plan-and-Execute** decomposes up front → long-horizon coherence and fewer
  calls, but is **rigid**: it can't adapt when execution surfaces new info.
- **ReAct** interleaves reasoning and acting → **adaptive**, but myopic: it can
  **loop** and lose long-horizon structure.

This agent takes the best of both: it **decomposes once** (Plan) for structure,
then runs a **ReAct-style inner loop with reflection** (Execute + adapt) over the
sub-questions. The reflector's gap analysis is effectively per-step re-planning —
the standard fix for plan-and-execute rigidity. See
`ingest/docs/plan_and_execute.md` and `react.md` for the underlying tradeoffs.

### Structured outputs instead of JSON-parsing free text
Planner and reflector use the Anthropic API's `output_config.format` with a JSON
schema, so responses are **constrained** to the schema by the API — no regex, no
"please return valid JSON," no parse failures (`src/llm.py`).

### Claude Opus 4.8 + adaptive thinking
The most capable model, with adaptive thinking on. We capture the model's
*summarized thinking* at each step into the trace — that's what makes the
reasoning legible for a demo. Thinking effort is a config-level **cost lever**.

### Citations grounded in tool output
The synthesizer can only cite the numbered sources that tools actually returned
(`src/synthesizer.py` + `Memory.sources`), which structurally prevents
hallucinated citations.

### From-scratch vector store with a pluggable embedding backend
Rather than pull a heavyweight vector DB, retrieval is implemented directly —
embed → normalize → cosine similarity (`src/vectorstore.py`). The embedding
backend is pluggable: **TF-IDF** by default (pure scikit-learn, installs on any
platform incl. Python 3.13 / Intel macOS where torch wheels don't exist), and
**sentence-transformers** as an opt-in upgrade (`requirements-optional.txt`,
`DRA_EMBED_BACKEND=sbert`). Owning the retrieval code is also a better
demonstration of understanding RAG mechanics than calling a black box.

---

## Where it fails (and what's mitigated)

Honest accounting — these are the real failure modes of agents like this
(`ingest/docs/agent_failure_modes.md`):

| Failure mode | Status in this build |
| --- | --- |
| **Infinite loops / non-termination** | Mitigated: hard `MAX_ITERATIONS` budget; planner can declare `done`. |
| **Premature stopping** | Mitigated: reflector must return `enough=true` **and** `confidence ≥ 0.6` to close a sub-question. |
| **Hallucinated citations** | Mitigated: synthesizer is restricted to the provided source list. |
| **Cost blowup** | Mitigated: iteration budget, prompt caching of system prompts, short structured intermediate outputs, tunable effort. |
| **Goal drift** | Mitigated: question + sub-question status live in memory and are re-fed each step. |
| **Context overflow** | Partially: tool outputs are truncated; findings are summarized in `render_state`. Long runs could still grow — see "What's next." |
| **Bad tool routing** | Mitigated: tools are gated by precondition — `read_document` is removed from the planner's schema until a real URL exists in memory, so the model can't invent one to read. A wrong pick among the rest costs one iteration before the reflector redirects. |
| **Non-determinism** | This is *why* `eval/` exists — you measure reliability, you don't assume it. |

---

## Cost & reliability controls

- **Iteration budget** (`MAX_ITERATIONS`, default 8) — hard cap on the loop.
- **Early stopping** — the loop exits as soon as every sub-question clears the
  confidence threshold, rather than always spending the full budget.
- **Prompt caching** — system prompts are byte-stable across iterations and
  marked as cached blocks, so repeated calls pay ~0.1× on the cached prefix.
- **Effort lever** — `DRA_EFFORT` (low/medium/high) trades tokens for depth.
- **Cost reporting** — every run prints token usage and an estimated `$` cost;
  the eval harness aggregates cost across the set.

---

## Evaluation harness

`eval/run_eval.py` runs the full agent over a fixed question set
(`eval/questions.yaml`) and scores each answer by **key-fact recall** — the
fraction of expected facts that appear in the answer — then reports per-question
and aggregate scores plus cost. It's deliberately simple and transparent: the
point is to *measure* a non-deterministic system so you can track reliability as
you change prompts, tools, or the loop. (Swapping the substring check for an
LLM-judge is a drop-in change; the harness shape is the same.)

---

## Project layout

```
run.sh                     # one-command: setup + index + run (defaults to Ollama)
run.py                     # CLI entrypoint
src/
  orchestrator.py          # THE control loop (start here)
  planner.py               # decompose() + next_action()  (structured)
  reflector.py             # sufficiency check            (the agentic core)
  synthesizer.py           # final cited answer
  memory.py                # shared scratchpad + sources
  llm.py                   # pluggable provider: anthropic | ollama
  vectorstore.py           # from-scratch index: embeddings + cosine similarity
  trace.py                 # live + JSON reasoning trace
  config.py                # all tunable knobs (provider, budgets, model, effort)
  tools/
    base.py                # uniform Tool interface + registry
    vector_retrieve.py     # local vector search (offline)
    web_search.py          # Tavily
    read_document.py       # fetch + extract a URL
ingest/
  ingest.py                # build the vector store
  docs/                    # bundled corpus (agent architectures)
eval/
  questions.yaml           # test set + expected key facts
  run_eval.py              # scoring script
tests/test_core.py         # offline plumbing tests
```

---

## What I'd do next

- **Re-planning at the plan level** — let the agent add/split sub-questions
  mid-run, not just adapt within them.
- **Better memory** — summarize-and-compact findings for very long runs; dedup
  near-identical findings.
- **Human-in-the-loop checkpoints** — pause for approval before expensive web
  searches or before finalizing.
- **Parallel sub-question execution** — independent sub-questions can fan out.
- **LLM-judge eval** — richer scoring than substring recall, plus citation-
  faithfulness checks (does each [n] actually support its claim?).
- **Multi-agent** — a dedicated critic agent separate from the inline reflector.

---

## License

Released under the [MIT License](LICENSE).
