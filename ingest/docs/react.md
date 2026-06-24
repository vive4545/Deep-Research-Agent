# ReAct: Reasoning and Acting

ReAct (Yao et al., 2022, "ReAct: Synergizing Reasoning and Acting in Language
Models") is an agent pattern that interleaves *reasoning traces* (thoughts) with
*actions* (tool calls) in a single, tightly-coupled loop. At each step the model
emits a Thought ("I should look up X"), an Action ("search[X]"), and then
receives an Observation (the tool result), which feeds the next Thought.

## Why it works
Because reasoning and acting are interleaved, the model can use freshly observed
information to revise its plan on the fly. The reasoning trace keeps the model
grounded — it explains *why* it is taking each action — which reduces
hallucination relative to acting without reasoning, and improves over
chain-of-thought-only prompting on tasks that need external information.

## Where ReAct fits
- Tool-use and retrieval-heavy tasks (question answering, web navigation).
- Short-to-medium horizon tasks where adaptivity matters more than a global plan.
- Situations where the next action genuinely depends on the last observation.

## Failure modes
- **Looping / getting stuck:** because each step is myopic, the agent can repeat
  near-identical thought-action cycles without making progress, especially when a
  tool keeps returning unhelpful observations.
- **Error propagation:** a wrong early observation or misread result derails the
  whole trajectory, since there is no separate global plan to fall back on.
- **No long-horizon structure:** ReAct optimizes the next step, not the overall
  trajectory, so it can lose the thread on tasks needing many coordinated steps.
- **Prompt sensitivity / cost:** performance is sensitive to exemplar quality,
  and the step-by-step trace consumes many tokens over a long run.

Reflexion and other self-critique layers are often added on top of ReAct to
mitigate looping by letting the agent reflect on failed trajectories.
