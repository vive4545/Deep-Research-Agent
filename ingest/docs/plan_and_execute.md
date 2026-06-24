# Plan-and-Execute Agents

Plan-and-Execute agents separate planning from execution. A *planner* first
decomposes the task into an explicit, ordered list of steps (a plan); an
*executor* then carries out each step, often using tools, without re-invoking the
planner on every step. The pattern is associated with "Plan-and-Solve" prompting
(Wang et al., 2023) and popularized in agent frameworks (e.g. BabyAGI-style
plan-then-act loops, LangChain's Plan-and-Execute).

## Why it works
- **Long-horizon coherence:** committing to a global plan up front keeps the
  agent oriented toward the overall goal instead of optimizing one step at a time.
- **Efficiency:** the expensive planning call happens once (or rarely) rather
  than at every step, so for multi-step tasks it can use far fewer LLM calls than
  a step-by-step ReAct loop.
- **Separation of concerns:** a strong, slow model can plan while a cheaper/faster
  model executes individual steps — a useful cost lever.

## Where it fits
- Multi-step, decomposable tasks whose structure is largely knowable in advance.
- Workflows where you want auditability: the plan is an inspectable artifact.

## Failure modes
- **Rigid plans / poor adaptivity:** the biggest weakness. If execution surfaces
  information that invalidates the plan, a pure plan-and-execute agent cannot
  easily incorporate it without a re-planning mechanism.
- **Cascading planner errors:** a flawed initial decomposition (missing a step,
  wrong ordering, wrong assumptions) propagates through the whole run.
- **Brittle on ambiguous tasks:** tasks that can't be decomposed cleanly up front
  (open-ended research, exploratory debugging) expose the rigidity.

## The common fix: re-planning
Practical systems add a re-planning step — after executing each step (or on
failure), the planner is re-invoked with the latest results to revise the
remaining plan. This blends plan-and-execute's long-horizon structure with
ReAct's adaptivity, and is closer to how robust research agents are built.
